from collections import defaultdict
from pathlib import Path
from .profile import LatencySurface

class MeasuredCost:
    """Surfaces must be measured with the same model, kernels, precision and GPU."""
    encoder_layers=32
    def __init__(self,directory,*,encoder_batch_limit,decoder_split_threshold,max_resident_requests=32,kv_token_capacity=81920):
        self.encoder_batch_limit=encoder_batch_limit
        self.decoder_split_threshold=decoder_split_threshold
        self.max_resident_requests=max_resident_requests
        self.kv_token_capacity=kv_token_capacity
        if min(encoder_batch_limit,decoder_split_threshold,max_resident_requests,kv_token_capacity)<1:
            raise ValueError('resource and batch limits must be positive')
        self.surfaces={name:LatencySurface.load(Path(directory)/(name+'.json')) for name in ['encoder_start','encoder_layer','encoder_finish','llm','speech_decoder']}
        decode=Path(directory)/'llm_decode.json'
        if decode.exists():self.surfaces['llm_decode']=LatencySurface.load(decode)
    def decoder_groups(self,rids):
        if len(rids)>self.decoder_split_threshold:
            mid=(len(rids)+1)//2
            return self.decoder_groups(rids[:mid])+self.decoder_groups(rids[mid:])
        return [rids] if rids else []
    def estimate(self,p,requests):
        return self._estimate(p,requests)[0]
    def fits_resources(self,p,requests):
        # A partial prefill already occupies a request slot and KV cache.
        # Reserve its complete prompt + generation limit to prevent later OOM;
        # these are physical backend limits, not a tuned decode concurrency cap.
        resident={r.rid for r in requests.values()
                  if r.prefill_done>0 or r.phase.value=='generate' or 'pool_id' in r.cache}
        resident.update(p.ongoing)
        resident.update(w.rid for w in p.prefill)
        return (len(resident)<=self.max_resident_requests and
                sum(requests[rid].prompt_tokens+requests[rid].max_new_tokens
                    for rid in resident)<=self.kv_token_capacity)
    def emission_offsets(self,p,requests):
        return self._estimate(p,requests)[1]
    def _estimate(self,p,requests):
        total=0.; groups=defaultdict(list)
        for work in p.encode: groups[(work.start,work.stop)].append(work)
        for (start,stop),group in groups.items():
            # The executor must honor the profiled encoder batch limit even
            # when several scheduler additions share the same layer span.
            # Price those as separate microbatches, including start/finish
            # costs for every actual call.
            for offset in range(0,len(group),self.encoder_batch_limit):
                b=min(self.encoder_batch_limit,len(group)-offset)
                if start==0: total+=self.surfaces['encoder_start'].estimate(b)
                total+=(stop-start)*self.surfaces['encoder_layer'].estimate(b)
                if stop==self.encoder_layers: total+=self.surfaces['encoder_finish'].estimate(b)
        if p.ongoing or p.prefill:
            b=len(p.ongoing)+len(p.prefill)
            query=len(p.ongoing)+sum(w.stop-w.start for w in p.prefill)
            context=max([requests[rid].context+1 for rid in p.ongoing]+[w.stop for w in p.prefill])
            if not p.prefill and 'llm_decode' in self.surfaces:
                total+=self.surfaces['llm_decode'].estimate(b,context)
            else:total+=self.surfaces['llm'].estimate(b,query,context)
        speech=list(p.ongoing)+[w.rid for w in p.prefill if w.stop==requests[w.rid].prompt_tokens]
        emissions={}
        for group in self.decoder_groups(speech):
            total+=self.surfaces['speech_decoder'].estimate(len(group),max(requests[rid].generated+1 for rid in group))
            for rid in group:emissions[rid]=total
        return total,emissions
