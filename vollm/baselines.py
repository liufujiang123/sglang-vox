"""Explicitly reconstructed baselines; no access to the authors' private code."""
from .scheduler import AdaptiveScheduler
from .profile import OutsideProfile
from .state import Phase,Plan,EncodeWork,PrefillWork

class NoPreemption:
    def __init__(self,cost,**kwargs):self.adaptive=AdaptiveScheduler(cost,fine_grained=False,**kwargs)
    def plan(self,rs,now_ms):
        ongoing=[r for r in rs if r.phase==Phase.GENERATE]
        return self.adaptive.plan(ongoing if ongoing else rs,now_ms)

class DirectPreemption:
    def __init__(self,cost,max_active=None,**kwargs):self.cost=cost;self.max_active=max_active or getattr(cost,'max_resident_requests',32)
    def plan(self,rs,now_ms):
        ongoing=[r for r in rs if r.phase==Phase.GENERATE]
        waiting=sorted((r for r in rs if r.phase in [Phase.ENCODE,Phase.PREFILL]),key=lambda r:(r.arrival_ms,r.rid))
        slots=max(0,self.max_active-len(ongoing))
        selected=waiting[:slots]
        p=Plan(started_ms=now_ms,budget_ms=333.)
        if selected:
            for r in selected:
                if r.phase==Phase.ENCODE:p.encode.append(EncodeWork(r.rid,r.encoder_layer,self.cost.encoder_layers))
                p.prefill.append(PrefillWork(r.rid,r.prefill_done,r.prompt_tokens))
        else:p.ongoing=[r.rid for r in ongoing]
        try:p.predicted_ms=self.cost.estimate(p,{r.rid:r for r in rs})
        except OutsideProfile:p.predicted_ms=None
        return p

class Sarathi:
    def __init__(self,cost,chunk_size,max_active=None,**kwargs):self.cost=cost;self.chunk_size=chunk_size;self.max_active=max_active or getattr(cost,'max_resident_requests',32)
    def plan(self,rs,now_ms):
        ongoing=[r for r in rs if r.phase==Phase.GENERATE]
        waiting=sorted((r for r in rs if r.phase in [Phase.ENCODE,Phase.PREFILL]),key=lambda r:(r.arrival_ms,r.rid))
        p=Plan(ongoing=[r.rid for r in ongoing],started_ms=now_ms,budget_ms=333.)
        tokens=self.chunk_size;slots=max(0,self.max_active-len(ongoing))
        for r in waiting[:slots]:
            if tokens<=0:break
            if r.phase==Phase.ENCODE:p.encode.append(EncodeWork(r.rid,r.encoder_layer,self.cost.encoder_layers))
            stop=min(r.prompt_tokens,r.prefill_done+tokens)
            p.prefill.append(PrefillWork(r.rid,r.prefill_done,stop));tokens-=stop-r.prefill_done
        try:p.predicted_ms=self.cost.estimate(p,{r.rid:r for r in rs})
        except OutsideProfile:p.predicted_ms=None
        return p
