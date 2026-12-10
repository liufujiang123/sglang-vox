"""Holdout measurements on official real speech; checks predicted budget vs execution."""
import argparse,json,time
from dataclasses import asdict
from pathlib import Path
import torch
from vollm.guard import require_gpu_job
from vollm.native_backend import SGLangOmniBackend
from vollm.cost import MeasuredCost
from vollm.scheduler import AdaptiveScheduler,parse_active_limit
from vollm.executor import StatefulExecutor
from vollm.state import Phase
from vollm.provenance import profile_manifest,code_manifest

def main():
    p=argparse.ArgumentParser();p.add_argument('--profile',default='artifacts/profile');p.add_argument('--max-active',type=parse_active_limit,default=None,help='auto (default) or legacy fixed cap');p.add_argument('--encoder-batch-limit',type=int,required=True);p.add_argument('--decoder-split-threshold',type=int,required=True);p.add_argument('--margin-ms',type=float,default=0.,help='Explicit legacy/sensitivity margin; default uses full 333 ms budget');p.add_argument('--holdout-size',type=int,default=64);a=p.parse_args()
    require_gpu_job()
    result=json.loads(Path('artifacts/backend-validation.json').read_text())
    if result.get('status')!='passed':raise RuntimeError('Backend equivalence must pass first')
    torch.set_num_threads(4);b=SGLangOmniBackend()
    cost=MeasuredCost(a.profile,encoder_batch_limit=a.encoder_batch_limit,decoder_split_threshold=a.decoder_split_threshold)
    scheduler=AdaptiveScheduler(cost,max_active=a.max_active,margin_ms=a.margin_ms)
    audio=sorted(Path('upstream/llama-omni/omni_speech/infer/examples/question_wav').glob('*.wav'))
    if not audio or a.holdout_size<1:raise ValueError('holdout audio or size is invalid')
    # Warm the same modules before timing the independent multi-request holdout.
    warm=b.make_request('holdout-warmup',0,audio[0],max_new_tokens=8)
    b.encode([warm],0,b.encoder_layers);b.llm_mixed([(warm,0,warm.prompt_tokens)],[])
    b.speech_decode([warm])
    for _ in range(7):b.llm_mixed([],[warm]);b.speech_decode([warm])
    b.synchronize();b.release(warm)
    holdout_audio=[audio[i%len(audio)] for i in range(a.holdout_size)]
    rs=[b.make_request(f'holdout-{i}',0,path) for i,path in enumerate(holdout_audio)]
    events=[];cycles=[];start=time.perf_counter_ns();clock=lambda:(time.perf_counter_ns()-start)/1e6
    ex=StatefulExecutor(b,cost,events.append,clock_ms=clock)
    while any(r.phase!=Phase.DONE for r in rs):
        live=[r for r in rs if r.phase!=Phase.DONE];plan=scheduler.plan(live,clock())
        if not plan.encode and not plan.prefill and not plan.ongoing:raise RuntimeError('Holdout makes no progress')
        record=ex.execute(plan,live);record['plan']=asdict(plan);cycles.append(record)
        # Prediction residuals are diagnostics, not an exact upper-bound
        # contract. With zero margin even a small positive residual is normal.
        # Judge QoE from actual nonempty speech emissions after draining.
    gaps=[e['time_ms']-e['previous_emit_ms'] for e in events if e['type']=='speech' and e['previous_emit_ms'] is not None]
    emitted={e['rid'] for e in events if e['type']=='speech'}
    missing=sorted(r.rid for r in rs if r.rid not in emitted)
    if missing or not gaps or max(gaps)>333.:
        dest=Path(a.profile)
        reason='missing_speech' if missing else ('no_emission_intervals' if not gaps else 'actual_emission_deadline')
        failure={'status':'failed','reason':reason,'max_gap_ms':max(gaps,default=None),'missing_speech_requests':missing,
                 'settings':vars(a),'runtime_lease':json.loads(Path('/work/.runtime/lease.json').read_text()),
                 'completed_unix':time.time()}
        (dest/'holdout-failure.json').write_text(json.dumps(failure,indent=2))
        (dest/'holdout-cycles.json').write_text(json.dumps(cycles,indent=2))
        (dest/'holdout-events.json').write_text(json.dumps(events,indent=2))
        raise RuntimeError('Holdout failed: '+reason)
    verdict={'status':'passed','profile_manifest':profile_manifest(a.profile),'code_manifest':code_manifest(),'max_gap_ms':max(gaps) if gaps else None,'cycles':len(cycles),'request_count':len(rs),'unique_audio_count':len(audio),'settings':vars(a),'backend_validation':result,'completed_unix':time.time(),'scope':'burst holdout cycling through official example audios; does not establish Figure 13 result equivalence'}
    verdict['runtime_lease']=json.loads(Path('/work/.runtime/lease.json').read_text())
    errors=[c['elapsed_ms']-c['predicted_ms'] for c in cycles]
    verdict['prediction_errors_ms']={'mean_absolute':sum(abs(e) for e in errors)/len(errors),
                                    'max_underestimate':max(0.,max(errors)),'max_overestimate':max(0.,max(-e for e in errors)),
                                    'underestimated_cycles':sum(e>0 for e in errors),
                                    'cycles_beyond_configured_margin':sum(e>a.margin_ms for e in errors)}
    (Path(a.profile)/'holdout-events.json').write_text(json.dumps(events,indent=2))
    dest=Path(a.profile);(dest/'holdout-cycles.json').write_text(json.dumps(cycles,indent=2));(dest/'validated.json').write_text(json.dumps(verdict,indent=2));print(json.dumps(verdict,indent=2))
if __name__=='__main__':main()
