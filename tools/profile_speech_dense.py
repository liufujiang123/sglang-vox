"""Dense CTC measurements for the small decoder groups used at runtime."""
import argparse,json,time
from pathlib import Path
from types import SimpleNamespace
import torch
from vollm.guard import require_gpu_job
from vollm.native_backend import SGLangOmniBackend
from vollm.profile import Sample,LatencySurface,measure_cuda


def measure_speech(backend,dest,max_batch=4,warmup=5,repeats=20):
    points=[]
    for batch in range(1,max_batch+1):
        for length in [1,2,4,8,16,24,32,40,48,64,80,96,112,128,160,192,224,256]:
            requests=[]
            for _ in range(batch):
                hidden=torch.randn(length,4096,device='cuda',dtype=torch.float16)
                requests.append(SimpleNamespace(cache={
                    'hidden_history':list(hidden.split(1,dim=0)),
                    'unit_count':0,
                    'next_token':torch.tensor(0,device='cuda'),
                }))
            def call():
                for request in requests:request.cache['unit_count']=0
                # Match the executor path: CTC forward, D2H synchronization,
                # CTC collapse, unit delta construction, and final sync.
                backend.speech_decode(requests)
                backend.synchronize()
            wall,gpu=measure_cuda(call,warmup=warmup,repeats=repeats)
            points.append(Sample((batch,length),wall,gpu))
            print('DENSE_CTC',batch,length,'wall_max_ms',max(wall),flush=True)
    meta=json.loads((Path(dest)/'environment.json').read_text())
    meta.update(created_unix=time.time(),warmup=warmup,repeats=repeats,
                small_batch_grid='all integer batches through '+str(max_batch),
                measurement_scope='end-to-end backend.speech_decode including CTC forward, device-to-host transfer, CTC collapse, and synchronization')
    LatencySurface(points).dump(Path(dest)/'speech_decoder.json',meta)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True)
    p.add_argument('--max-batch',type=int,default=4);p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeats',type=int,default=20)
    a=p.parse_args();require_gpu_job();torch.set_num_threads(4)
    measure_speech(SGLangOmniBackend(),a.out,a.max_batch,a.warmup,a.repeats)


if __name__=='__main__':main()
