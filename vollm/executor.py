"""Stateful module batching; encoder activations, KV and hidden histories persist."""
from collections import defaultdict
from typing import Protocol
import time
from .state import Phase

class Backend(Protocol):
    encoder_layers:int
    def encode(self,requests,start,stop): ...
    def llm_mixed(self,prefill,ongoing): ...
    def speech_decode(self,requests): ...
    def synchronize(self): ...
    def release(self,request): ...

class StatefulExecutor:
    def __init__(self,backend,cost,emit,clock_ms=None):
        self.backend=backend; self.cost=cost; self.emit=emit
        self.clock=clock_ms or (lambda:time.perf_counter_ns()/1e6)
    def execute(self,plan,requests):
        byid={r.rid:r for r in requests}
        if len(byid)!=len(requests): raise ValueError('duplicate request ids')
        stage_ms={'encoder':0.0,'llm':0.0,'speech_decoder':0.0}
        groups=defaultdict(list)
        seen=set()
        for w in plan.encode:
            r=byid[w.rid]
            if w.rid in seen or r.phase!=Phase.ENCODE or r.encoder_layer!=w.start or not w.start<w.stop<=self.backend.encoder_layers:
                raise ValueError('stale/invalid encoder plan')
            seen.add(w.rid);groups[(w.start,w.stop)].append(r)
        encoder_limit=getattr(self.cost,'encoder_batch_limit',None) or max(1,len(requests))
        for (start,stop),batch in groups.items():
            for offset in range(0,len(batch),encoder_limit):
                microbatch=batch[offset:offset+encoder_limit]
                stage_start=self.clock()
                self.backend.encode(microbatch,start,stop)
                stage_ms['encoder']+=self.clock()-stage_start
                for r in microbatch:
                    r.encoder_layer=stop
                    if stop==self.backend.encoder_layers: r.phase=Phase.PREFILL
        prefill=[]; newcomers=[];seen=set()
        for w in plan.prefill:
            r=byid[w.rid]
            if w.rid in seen or r.phase!=Phase.PREFILL or r.prefill_done!=w.start or not w.start<w.stop<=r.prompt_tokens:
                raise ValueError('stale/invalid prefill plan')
            seen.add(w.rid);prefill.append((r,w.start,w.stop))
        ongoing=[byid[rid] for rid in plan.ongoing]
        if len(set(plan.ongoing))!=len(ongoing) or any(r.phase!=Phase.GENERATE for r in ongoing):
            raise ValueError('stale/invalid ongoing plan')
        if prefill or ongoing:
            stage_start=self.clock()
            self.backend.llm_mixed(prefill,ongoing)
            stage_ms['llm']+=self.clock()-stage_start
            for r,start,stop in prefill:
                r.prefill_done=stop
                if stop==r.prompt_tokens: r.phase=Phase.GENERATE; newcomers.append(r)
        speech=ongoing+newcomers
        # The decoder always sees complete hidden histories and remains indivisible per request.
        for ids in self.cost.decoder_groups([r.rid for r in speech]):
            batch=[byid[rid] for rid in ids]
            stage_start=self.clock()
            outputs=self.backend.speech_decode(batch)
            if len(outputs)!=len(batch): raise RuntimeError('decoder output count mismatch')
            self.backend.synchronize()
            stage_ms['speech_decoder']+=self.clock()-stage_start
            stamp=self.clock()
            for r,out in zip(batch,outputs):
                r.generated+=1
                units=out.get('units',[])
                if units:
                    first=r.first_emit_ms is None
                    if first: r.first_emit_ms=stamp
                    self.emit({'type':'speech','rid':r.rid,'time_ms':stamp,'arrival_ms':r.arrival_ms,'first':first,'previous_emit_ms':r.last_emit_ms,'unit_count':len(units),'units':units,'generation_step':r.generated})
                    r.last_emit_ms=stamp
                if out.get('eos') or r.generated>=r.max_new_tokens:
                    r.phase=Phase.DONE
                    self.emit({'type':'done','rid':r.rid,'time_ms':stamp,'generated':r.generated})
                    self.backend.release(r)
        return {'predicted_ms':plan.predicted_ms,'elapsed_ms':self.clock()-plan.started_ms,
                'budget_ms':plan.budget_ms,'stage_ms':stage_ms}
