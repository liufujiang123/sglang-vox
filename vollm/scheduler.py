"""Algorithm 1 ordering with conservative measured budget accounting."""
from __future__ import annotations
from copy import deepcopy
from collections import defaultdict
from typing import Protocol
from .state import Request,Phase,Plan,EncodeWork,PrefillWork
from .profile import OutsideProfile

class Overload(RuntimeError): pass

def parse_active_limit(value):
    """'auto' uses latency/resource admission; integers replay legacy caps."""
    if value is None or str(value).lower() in ('auto', 'none'):
        return None
    limit=int(value)
    if limit<1: raise ValueError('active limit must be positive or auto')
    return limit

class CostModel(Protocol):
    encoder_layers: int
    encoder_batch_limit: int
    def estimate(self,plan:Plan,requests:dict[str,Request])->float: ...

class AdaptiveScheduler:
    def __init__(self,cost:CostModel,*,constraint_ms=333.,margin_ms=5.,fine_grained=True,max_active=None,strict_deadlines=False):
        self.cost=cost; self.constraint=constraint_ms; self.margin=margin_ms
        self.fine_grained=fine_grained; self.max_active=max_active
        self.strict_deadlines=strict_deadlines
        if constraint_ms<=margin_ms or (max_active is not None and max_active<1): raise ValueError('invalid scheduler limits')
    def plan(self,requests:list[Request],now_ms:float)->Plan:
        live=sorted((r for r in requests if r.phase!=Phase.DONE),key=lambda r:(r.arrival_ms,r.rid))
        byid={r.rid:r for r in live}
        if len(byid)!=len(live): raise ValueError('duplicate request ids')
        ongoing=sorted((r for r in live if r.phase==Phase.GENERATE),
                       key=lambda r:(r.last_emit_ms if r.last_emit_ms is not None else now_ms,r.arrival_ms,r.rid))
        due=[r.last_emit_ms+self.constraint-now_ms for r in ongoing if r.last_emit_ms is not None]
        staggered=hasattr(self.cost,'emission_offsets')
        budget=(self.constraint if staggered else min([self.constraint]+due))-self.margin
        p=Plan(ongoing=[r.rid for r in ongoing],budget_ms=budget,started_ms=now_ms)
        def price(candidate):
            if hasattr(self.cost,'fits_resources') and not self.cost.fits_resources(candidate,byid):
                return float('inf')
            try: return self.cost.estimate(candidate,byid)
            except OutsideProfile: return float('inf')
        def meets_emission_deadlines(candidate):
            if not staggered:return True
            try:offsets=self.cost.emission_offsets(candidate,byid)
            except OutsideProfile:return False
            return all(r.last_emit_ms is None or
                       offsets[r.rid]<=r.last_emit_ms+self.constraint-now_ms-self.margin
                       for r in ongoing)
        def accept(candidate,*,enforce_capacity=True):
            # The generation cap applies only when a prefill completes and
            # admits a new decode request. Encoder work and partial prefills
            # can run in spare budget while the decode batch is full.
            completed_prefills=sum(
                1 for w in candidate.prefill
                if w.stop==byid[w.rid].prompt_tokens
            )
            if enforce_capacity and self.max_active is not None and len(candidate.ongoing)+completed_prefills>self.max_active:
                return None
            value=price(candidate)
            if value<=budget and meets_emission_deadlines(candidate):
                if (enforce_capacity and self.max_active is None and completed_prefills
                        and hasattr(self.cost,'generation_reserve_ms')):
                    try: reserve=self.cost.generation_reserve_ms(candidate,byid)
                    except OutsideProfile:return None
                    if reserve>self.constraint-self.margin:return None
                candidate.predicted_ms=value; return candidate
            return None
        base=price(p)
        if ongoing and (base>budget or budget<=0 or not meets_emission_deadlines(p)):
            if self.strict_deadlines:
                raise Overload(f'ongoing work needs {base:.3f} ms, remaining deadline budget is {budget:.3f} ms')
            # An estimate cannot cancel already running requests. Prioritize
            # their next decode, admit no new work, and record any *actual*
            # emission violation in the benchmark rather than dropping work.
            p.predicted_ms=base;p.predicted_deadline_miss=True
            return p
        p.predicted_ms=base
        if not live: return p
        suspended=[r for r in live if r.phase==Phase.ENCODE and r.encoder_layer>0]
        ready=[r for r in live if r.phase==Phase.PREFILL]
        waiting=[r for r in live if r.phase==Phase.ENCODE and r.encoder_layer==0]
        def add_prefill(r,current):
            admitted=len(current.ongoing)+sum(w.stop==byid[w.rid].prompt_tokens for w in current.prefill)
            # Capacity only forbids *completing* a prefill, which would add a
            # new generation request. A partial chunk can still share this
            # cycle with ongoing decodes and resume later. The previous early
            # return incorrectly disabled the paper's chunked-prefill path
            # whenever the active generation cap was full.
            def candidate(stop,*,enforce_capacity=True):
                trial=deepcopy(current)
                trial.prefill.append(PrefillWork(r.rid,r.prefill_done,stop))
                return accept(trial,enforce_capacity=enforce_capacity)
            if self.max_active is not None and admitted>=self.max_active:
                # If the full prefill fits the time budget and only the
                # admission cap blocks it, don't run an artificial n-1 chunk
                # followed by a one-token completion. Partial prefill is
                # useful here only when the full request also misses budget.
                if candidate(r.prompt_tokens,enforce_capacity=False):
                    return current,False
            full=candidate(r.prompt_tokens)
            if full:return full,True
            if self.max_active is None and candidate(r.prompt_tokens,enforce_capacity=False):
                # Only future-generation admission blocks this otherwise
                # feasible full prefill. A prompt_length-1 chunk would hide
                # that decision rather than fill a real latency gap.
                return current,False
            if not self.fine_grained:
                return current,False
            # Monotone upper-envelope costs permit logarithmic chunk search.
            low=r.prefill_done+1;high=r.prompt_tokens-1;best=None;best_stop=0
            while low<=high:
                middle=(low+high)//2;trial=candidate(middle)
                if trial is not None: best=trial;best_stop=middle;low=middle+1
                else: high=middle-1
            if best:
                complete=best_stop==r.prompt_tokens
                return best,complete
            return current,False
        def add_encoding(group,current):
            start=group[0].encoder_layer
            for batch_size in range(min(len(group),self.cost.encoder_batch_limit),0,-1):
                stops=range(self.cost.encoder_layers,start,-1) if self.fine_grained else [self.cost.encoder_layers]
                for stop in stops:
                    trial=deepcopy(current)
                    trial.encode.extend(EncodeWork(r.rid,start,stop) for r in group[:batch_size])
                    got=accept(trial)
                    if got: return got,group[:batch_size],stop==self.cost.encoder_layers
            return current,[],False
        groups=defaultdict(list)
        for r in suspended: groups[r.encoder_layer].append(r)
        for group in groups.values():
            p,selected,complete=add_encoding(group,p)
            if not complete or len(selected)!=len(group): return p
            ready.extend(selected)
        ready.sort(key=lambda r:(r.arrival_ms,r.rid))
        for r in ready:
            p,complete=add_prefill(r,p)
            if not complete: return p
        index=0
        while index<len(waiting):
            r=waiting[index]
            candidate=deepcopy(p); candidate.encode.append(EncodeWork(r.rid,0,self.cost.encoder_layers))
            candidate.prefill.append(PrefillWork(r.rid,0,r.prompt_tokens))
            full=accept(candidate)
            if full: p=full; index+=1; continue
            admitted=len(p.ongoing)+sum(w.stop==byid[w.rid].prompt_tokens for w in p.prefill)
            admission_only_block=(self.max_active is None and
                                  accept(candidate,enforce_capacity=False) is not None)
            if (self.fine_grained and not admission_only_block and
                    (self.max_active is None or admitted<self.max_active)):
                encoded=deepcopy(p); encoded.encode.append(EncodeWork(r.rid,0,self.cost.encoder_layers))
                accepted_encoding=accept(encoded)
                if accepted_encoding:
                    p,complete=add_prefill(r,accepted_encoding)
                    return p
            p,_,_=add_encoding(waiting[index:],p)
            break
        return p
