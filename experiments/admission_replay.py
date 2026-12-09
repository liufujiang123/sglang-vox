"""CPU diagnosis using measured A800 costs, never a GPU performance result.

Replay the exact arrivals, generation counts and nonempty CTC step indices of
one recorded run. Only the schedule changes; output content is not simulated.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
import time
from pathlib import Path

from vollm.cost import MeasuredCost
from vollm.scheduler import AdaptiveScheduler
from vollm.state import Phase,Request


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(trace,source,profile,*,fine,max_active,encoder_batch,split,margin):
    arrivals=json.loads(Path(trace).read_text())['events']
    lengths={};prompts={};emitting={}
    for line in (Path(source)/'events.jsonl').open():
        event=json.loads(line);rid=event.get('rid')
        if event['type']=='ready':prompts[rid]=event['prompt_tokens']
        elif event['type']=='done':lengths[rid]=event['generated']
        elif event['type']=='speech':emitting.setdefault(rid,set()).add(event['generation_step'])
    if any(e['rid'] not in lengths or e['rid'] not in prompts for e in arrivals):
        raise ValueError('Recorded source must contain every completed trace request')
    cost=MeasuredCost(profile,encoder_batch_limit=encoder_batch,decoder_split_threshold=split)
    scheduler=AdaptiveScheduler(cost,max_active=max_active,margin_ms=margin,fine_grained=fine)
    rs=[];cursor=0;now=0.;audit=Counter();first=[];gaps=[]
    while cursor<len(arrivals) or any(r.phase!=Phase.DONE for r in rs):
        while cursor<len(arrivals) and arrivals[cursor]['arrival_ms']<=now:
            event=arrivals[cursor];rid=event['rid']
            rs.append(Request(rid,event['arrival_ms'],prompts[rid]))
            cursor+=1
        live=[r for r in rs if r.phase!=Phase.DONE]
        if not live:
            now=arrivals[cursor]['arrival_ms'];continue
        started=time.perf_counter()
        plan=scheduler.plan(live,now);lookup={r.rid:r for r in live}
        planning_ms=(time.perf_counter()-started)*1000
        audit['scheduler_cpu_ms']+=planning_ms
        audit['max_scheduler_cpu_ms']=max(audit['max_scheduler_cpu_ms'],planning_ms)
        if not (plan.encode or plan.prefill or plan.ongoing) or not math.isfinite(plan.predicted_ms):
            raise RuntimeError('Replay cannot make finite, profiled progress')
        offsets=cost.emission_offsets(plan,lookup)
        audit['cycles']+=1
        audit['predicted_deadline_recovery_cycles']+=int(plan.predicted_deadline_miss)
        audit['partial_encoder_spans']+=sum(w.stop-w.start<32 for w in plan.encode)
        audit['partial_prefill_chunks']+=sum(w.start>0 or w.stop<lookup[w.rid].prompt_tokens for w in plan.prefill)
        if len(plan.ongoing)>=4:
            audit['ongoing_at_least_four_cycles']+=1
            audit['ongoing_at_least_four_with_prefill']+=bool(plan.prefill)
            audit['ongoing_at_least_four_with_encoder']+=bool(plan.encode)
        for w in plan.encode:
            r=lookup[w.rid];r.encoder_layer=w.stop
            if w.stop==32:r.phase=Phase.PREFILL
        speech=[lookup[rid] for rid in plan.ongoing]
        for w in plan.prefill:
            r=lookup[w.rid];r.prefill_done=w.stop
            if w.stop==r.prompt_tokens:r.phase=Phase.GENERATE;speech.append(r)
        audit['max_generation_batch']=max(audit['max_generation_batch'],len(speech))
        for r in speech:
            r.generated+=1
            if r.generated in emitting.get(r.rid,set()):
                stamp=now+offsets[r.rid]
                if r.last_emit_ms is not None:gaps.append(stamp-r.last_emit_ms)
                else:first.append(stamp-r.arrival_ms)
                r.last_emit_ms=stamp
            if r.generated>=lengths[r.rid]:r.phase=Phase.DONE
        now+=plan.predicted_ms
    return {'policy':'fg' if fine else 'coarse','legacy_max_active':max_active,
            'request_count':len(arrivals),'audit':dict(audit),
            'model_only_mean_response_ms':sum(first)/len(first),
            'model_only_max_itl_ms':max(gaps,default=0),
            'model_only_violation_fraction':sum(g>333 for g in gaps)/len(gaps) if gaps else 0,
            'all_requests_drained':True}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--trace',required=True);p.add_argument('--source',required=True)
    p.add_argument('--profile',required=True);p.add_argument('--out',required=True)
    p.add_argument('--encoder-batch',type=int,default=4);p.add_argument('--split',type=int,default=4)
    p.add_argument('--margin-ms',type=float,default=50)
    a=p.parse_args()
    rows=[]
    for cap in [4,None]:
        for fine in [False,True]:
            result=replay(a.trace,a.source,a.profile,fine=fine,max_active=cap,
                          encoder_batch=a.encoder_batch,split=a.split,margin=a.margin_ms)
            rows.append(result);print(json.dumps(result),flush=True)
    report={'scope':'CPU model-only diagnosis, not measured GPU performance or ITL validation',
            'assumptions':'Reuses recorded generation lengths and nonempty CTC steps; ignores CPU preparation, runtime jitter and schedule-dependent numerical changes',
            'trace_sha256':sha(a.trace),'source_events_sha256':sha(Path(a.source)/'events.jsonl'),
            'profile':a.profile,'results':rows}
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
