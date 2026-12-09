"""Offline scheduler diagnosis using measured surfaces and recorded lengths.

Predicted times are a simulation, never a performance measurement.
"""
import argparse,json
from collections import Counter
from pathlib import Path
from vollm.cost import MeasuredCost
from vollm.scheduler import AdaptiveScheduler
from vollm.state import Phase,Request


def main():
    p=argparse.ArgumentParser();p.add_argument('--cap',type=int,default=32)
    p.add_argument('--encoder-batch',type=int,default=16)
    p.add_argument('--split',type=int,default=8)
    p.add_argument('--burst',action='store_true')
    a=p.parse_args()
    lengths={}
    old=Path('artifacts/runs/spokennativqa')
    for f in old.rglob('events.jsonl'):
        rid_to_sample={}
        for line in f.open():
            event=json.loads(line)
            if event['type']=='arrival':rid_to_sample[event['rid']]=event['sample_id']
            elif event['type']=='done':lengths.setdefault(rid_to_sample[event['rid']],event['generated'])
    samples=json.loads(Path('artifacts/data/spokennativqa/samples.json').read_text())['samples'][:64]
    from tools.make_traces import make_trace
    for rate in [4,6,8]:
        for fine in [False,True]:
            arrivals=make_trace(rate,10,42,[s['sample_id'] for s in samples])
            if a.burst:
                arrivals=[{'rid':str(i),'arrival_ms':0.,'sample_id':s['sample_id']} for i,s in enumerate(samples)]
            rs=[];cursor=0;now=0.;audit=Counter();first=[]
            cost=MeasuredCost('artifacts/profile',encoder_batch_limit=a.encoder_batch,decoder_split_threshold=a.split)
            scheduler=AdaptiveScheduler(cost,max_active=a.cap,fine_grained=fine,margin_ms=5)
            try:
                while cursor<len(arrivals) or any(r.phase!=Phase.DONE for r in rs):
                    while cursor<len(arrivals) and arrivals[cursor]['arrival_ms']<=now:
                        e=arrivals[cursor];r=Request(e['rid'],e['arrival_ms'],362)
                        r.cache['length']=lengths.get(e['sample_id'],28);rs.append(r);cursor+=1
                    live=[r for r in rs if r.phase!=Phase.DONE]
                    if not live:
                        now=arrivals[cursor]['arrival_ms'];continue
                    plan=scheduler.plan(live,now);lookup={r.rid:r for r in live}
                    if not (plan.encode or plan.prefill or plan.ongoing):raise RuntimeError('no progress')
                    now+=plan.predicted_ms
                    audit['cycles']+=1;audit['partial_encoder']+=sum(w.stop-w.start<32 for w in plan.encode)
                    audit['partial_prefill']+=sum(w.start>0 or w.stop<362 for w in plan.prefill)
                    for w in plan.encode:
                        r=lookup[w.rid];r.encoder_layer=w.stop
                        if w.stop==32:r.phase=Phase.PREFILL
                    speech=[lookup[rid] for rid in plan.ongoing]
                    for w in plan.prefill:
                        r=lookup[w.rid];r.prefill_done=w.stop
                        if w.stop==362:r.phase=Phase.GENERATE;speech.append(r);first.append(now-r.arrival_ms)
                    audit['max_generation_batch']=max(audit['max_generation_batch'],len(speech))
                    for r in speech:
                        r.generated+=1;r.last_emit_ms=now
                        if r.generated>=r.cache['length']:r.phase=Phase.DONE
                print(rate,'fg' if fine else 'coarse','SIMULATED',round(sum(first)/len(first),2),dict(audit))
            except Exception as exc:print(rate,'fg' if fine else 'coarse','SIMULATION_FAILED',str(exc),dict(audit))


if __name__=='__main__':main()
