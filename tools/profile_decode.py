"""Measure native SGLang DECODE separately from packed prefill/MIXED."""
import argparse,json
from pathlib import Path
import torch
from vollm.guard import require_gpu_job
from vollm.native_backend import SGLangOmniBackend
from vollm.profile import Sample,LatencySurface,measure_cuda
from vollm.state import Request


def measure_decode(backend,dest,warmup=5,repeats=20):
    samples=[]
    for batch in [1,2,4,8,16,32]:
        for context in [128,256,512,1024,2304]:
            requests=[]
            for i in range(batch):
                r=Request(f'decode-profile-{i}',0,context-1)
                r.cache={'kv_len':0,'kv_slots':[],'hidden_history':[],'unit_count':0,
                         'prompt_embeds':torch.zeros(context-1,4096,device='cuda',dtype=torch.float16)}
                requests.append(r)
            backend.llm_mixed([(r,0,context-1) for r in requests],[])
            def call():
                before=[(r.cache['kv_len'],len(r.cache['kv_slots']),len(r.cache['hidden_history'])) for r in requests]
                backend.llm_mixed([],requests)
                for r,(old,slots,hidden) in zip(requests,before):
                    added=r.cache['kv_slots'][slots:]
                    if added:backend.runner.token_to_kv_pool.free(torch.cat(added))
                    del r.cache['kv_slots'][slots:];del r.cache['hidden_history'][hidden:];r.cache['kv_len']=old
            wall,gpu=measure_cuda(call,warmup=warmup,repeats=repeats)
            samples.append(Sample((batch,context),wall,gpu))
            print('DECODE',batch,context,'wall_max_ms',max(wall),flush=True)
            for r in requests:backend.release(r)
    meta=json.loads((Path(dest)/'environment.json').read_text())
    meta.update(forward_mode='DECODE',cuda_graph=True,warmup=warmup,repeats=repeats)
    LatencySurface(samples).dump(Path(dest)/'llm_decode.json',meta)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeats',type=int,default=20);a=p.parse_args()
    require_gpu_job();torch.set_num_threads(4)
    measure_decode(SGLangOmniBackend(),a.out,a.warmup,a.repeats)


if __name__=='__main__':main()
