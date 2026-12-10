"""Real-time replay. Arrivals stop at 50 s; metrics include draining all requests."""
import argparse,hashlib,json,sys,time,traceback
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path
from vollm.guard import require_gpu_job
from vollm.native_backend import SGLangOmniBackend
from vollm.cost import MeasuredCost
from vollm.scheduler import AdaptiveScheduler,parse_active_limit
from vollm.baselines import NoPreemption,DirectPreemption,Sarathi
from vollm.executor import StatefulExecutor
from vollm.metrics import summarize
from vollm.state import Phase
from vollm.provenance import check_ready,profile_manifest,code_manifest


def parse_args(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--trace',required=True);p.add_argument('--samples',default='artifacts/data/samples.json');p.add_argument('--profile',default='artifacts/profile');p.add_argument('--policy',default='fg');p.add_argument('--out',required=True);p.add_argument('--max-active',type=parse_active_limit,default=None,help='auto (default): latency/resource admission; integer: legacy fixed cap');p.add_argument('--encoder-batch-limit',type=int,required=True);p.add_argument('--decoder-split-threshold',type=int,required=True);p.add_argument('--margin-ms',type=float,default=0.,help='Explicit legacy/sensitivity margin; default uses full 333 ms budget');p.add_argument('--smoke',action='store_true');return p.parse_args(argv)

def run(a,backend=None):
    require_gpu_job();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    if not a.smoke:
        validation=check_ready(a.profile)
        for key in ['max_active','encoder_batch_limit','decoder_split_threshold','margin_ms']:
            if validation['settings'][key]!=getattr(a,key):raise RuntimeError('Benchmark settings differ from validated holdout: '+key)
    trace=json.loads(Path(a.trace).read_text());manifest=json.loads(Path(a.samples).read_text())
    if hashlib.sha256(Path(a.samples).read_bytes()).hexdigest()!=trace['sample_manifest_sha256']:raise RuntimeError('Trace sample manifest changed')
    byid={s['sample_id']:s for s in manifest['samples']}
    import torch
    torch.set_num_threads(4)
    backend=backend or SGLangOmniBackend();cost=MeasuredCost(a.profile,encoder_batch_limit=a.encoder_batch_limit,decoder_split_threshold=a.decoder_split_threshold)
    options=dict(max_active=a.max_active,margin_ms=a.margin_ms)
    if a.policy in ['fg','coarse']:scheduler=AdaptiveScheduler(cost,fine_grained=a.policy=='fg',**options)
    elif a.policy=='no-preemption':scheduler=NoPreemption(cost,**options)
    elif a.policy=='direct':scheduler=DirectPreemption(cost,**options)
    elif a.policy.startswith('ss'):scheduler=Sarathi(cost,int(a.policy[2:]),**options)
    else:raise ValueError('Unknown scheduling policy')
    # Warm real kernels before starting the arrival clock. Record the choice below.
    warm=backend.make_request('warmup',0,manifest['samples'][0]['audio_path'],max_new_tokens=8)
    backend.encode([warm],0,backend.encoder_layers)
    backend.llm_mixed([(warm,0,warm.prompt_tokens)],[])
    backend.speech_decode([warm])
    for _ in range(7):
        backend.llm_mixed([],[warm]);backend.speech_decode([warm])
    backend.synchronize();backend.release(warm)
    audit={'cycles':0,'partial_encoder_spans':0,'partial_prefill_chunks':0,'max_generation_batch':0,'scheduler_cpu_ms':0.0,'profile_upper_ms':0.0,'actual_cycle_ms':0.0,'deadline_recovery_cycles':0}
    metadata={'trace_sha256':hashlib.sha256(Path(a.trace).read_bytes()).hexdigest(),'args':vars(a),'status':'running','engineering_smoke':a.smoke,'warmup_generation_steps':8,'all_requests_drained':False,'profile_manifest':profile_manifest(a.profile),'code_manifest':code_manifest(),'schedule_audit':audit}
    metadata['runtime_lease']=json.loads(Path('/work/.runtime/lease.json').read_text())
    (out/'run.json').write_text(json.dumps(metadata,indent=2));events=[]
    start=time.perf_counter_ns()
    clock=lambda:(time.perf_counter_ns()-start)/1e6
    with (out/'events.jsonl').open('w',buffering=1) as log,(out/'cycles.jsonl').open('w',buffering=1) as cycles:
        def emit(event):events.append(event);log.write(json.dumps(event,ensure_ascii=False)+'\n')
        executor=StatefulExecutor(backend,cost,emit,clock_ms=clock)
        pending=list(trace['events']);requests=[];cursor=0;preprocessing={}
        cpu_pool=ThreadPoolExecutor(max_workers=4)
        try:
            while cursor<len(pending) or preprocessing or any(r.phase!=Phase.DONE for r in requests):
                now=clock()
                while cursor<len(pending) and pending[cursor]['arrival_ms']<=now:
                    e=pending[cursor];source=byid[e['sample_id']]
                    future=cpu_pool.submit(backend.make_request,e['rid'],e['arrival_ms'],source['audio_path'])
                    preprocessing[e['rid']]=future
                    emit({'type':'arrival','rid':e['rid'],'time_ms':e['arrival_ms'],'observed_ms':clock(),'sample_id':e['sample_id']});cursor+=1
                for rid,future in list(preprocessing.items()):
                    if future.done():
                        request=future.result();requests.append(request);del preprocessing[rid]
                        emit({'type':'ready','rid':rid,'time_ms':clock(),'preprocessing_ms':request.cache['preprocessing_ms'],'prompt_tokens':request.prompt_tokens})
                live=[r for r in requests if r.phase!=Phase.DONE]
                if not live:
                    time.sleep(.001)
                    continue
                now=clock();plan=scheduler.plan(live,now);scheduler_ms=clock()-now
                if not plan.encode and not plan.prefill and not plan.ongoing:raise RuntimeError('No schedulable progress; profile/capacity invalid')
                lookup={r.rid:r for r in live}
                audit['cycles']+=1
                audit['deadline_recovery_cycles']+=int(plan.predicted_deadline_miss)
                audit['partial_encoder_spans']+=sum(w.stop-w.start<backend.encoder_layers for w in plan.encode)
                audit['partial_prefill_chunks']+=sum(w.start>0 or w.stop<lookup[w.rid].prompt_tokens for w in plan.prefill)
                audit['max_generation_batch']=max(audit['max_generation_batch'],len(plan.ongoing)+sum(w.stop==lookup[w.rid].prompt_tokens for w in plan.prefill))
                audit['scheduler_cpu_ms']+=scheduler_ms
                audit['profile_upper_ms']+=plan.predicted_ms
                result=executor.execute(plan,live);result['scheduler_ms']=scheduler_ms
                audit['actual_cycle_ms']+=result['elapsed_ms']
                cycles.write(json.dumps({'plan':asdict(plan),'result':result})+'\n')
            summary=summarize(events)
            metadata.update(status='succeeded',all_requests_drained=True)
            (out/'metrics.json').write_text(json.dumps(summary,indent=2))
        except BaseException as exc:
            metadata.update(status='failed',error=str(exc),traceback=traceback.format_exc())
            raise
        finally:
            cpu_pool.shutdown(wait=True,cancel_futures=True)
            metadata['finished_ms']=clock();(out/'run.json').write_text(json.dumps(metadata,indent=2))
            for r in requests:
                if r.cache:backend.release(r)
    print(json.dumps(summary,indent=2))
    return summary

def main():
    run(parse_args())
if __name__=='__main__':main()
