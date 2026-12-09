"""Profile real checkpoint modules; produces no synthetic performance results."""
import argparse,hashlib,json,platform,subprocess,time
from pathlib import Path
import torch
from vollm.guard import require_gpu_job
from vollm.profile import Sample,LatencySurface,measure_cuda,bounded_zigzag
from vollm.state import Request
from vollm.native_backend import SGLangOmniBackend

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',default='artifacts/profile');p.add_argument('--warmup',type=int,default=5);p.add_argument('--repeats',type=int,default=20);a=p.parse_args()
    require_gpu_job();dest=Path(a.out);dest.mkdir(parents=True,exist_ok=True)
    backend=SGLangOmniBackend();meta={'measured':True,'model_revision':'4844429b4f81bc9cd93dcf5b1f0c66b8925fbab8','torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'warmup':a.warmup,'repeats':a.repeats,'created_unix':time.time(),'dtype':'float16','sglang':'0.3.4.post2','cuda_graph':True,'attention_backend':'flashinfer','max_total_tokens':81920}
    (dest/'environment.json').write_text(json.dumps(meta,indent=2))
    (dest/'pip-freeze.txt').write_text(subprocess.check_output(['python','-m','pip','freeze'],text=True))
    def sample(coords,call):
        wall,gpu=measure_cuda(call,warmup=a.warmup,repeats=a.repeats)
        print(coords,'wall_max_ms',max(wall),flush=True)
        return Sample(coords,wall,gpu)
    batch_axis=[1,2,4,8,16,32]
    start=[];layer=[];finish=[]
    for b in batch_axis:
        mel=torch.zeros((b,128,3000),dtype=torch.float16,device='cpu')
        def bootstrap():
            x=mel.to('cuda');x=torch.nn.functional.gelu(backend.encoder.conv1(x));x=torch.nn.functional.gelu(backend.encoder.conv2(x));return x.permute(0,2,1)+backend.encoder.positional_embedding
        start.append(sample((b,),bootstrap))
        x=bootstrap()
        measurements=[sample((b,),lambda block=block:block(x)) for block in backend.encoder.blocks]
        worst=max(measurements,key=lambda s:s.upper_ms);layer.append(worst)
        finish.append(sample((b,),lambda:backend.projector(backend.encoder.ln_post(x))))
    for name,ss in [('encoder_start',start),('encoder_layer',layer),('encoder_finish',finish)]:LatencySurface(ss).dump(dest/(name+'.json'),meta)
    def decoder_measure(coords):
        b,n=coords;histories=[torch.randn(n,4096,device='cuda',dtype=torch.float16) for _ in range(b)]
        return sample(coords,lambda:backend.decoder(histories))
    ss,skipped=bounded_zigzag((batch_axis,[1,2,4,8,16,32,64,80,128,192,256]),decoder_measure,333.)
    LatencySurface(ss).dump(dest/'speech_decoder.json',dict(meta,skipped=skipped,monotonic_boundary_assumption=True))
    # Packed prefill and decode use the same native EXTEND/MIXED kernels.
    ss=[]
    for b in batch_axis:
        for query in sorted(set([b,32,64,128,256,512,1024,2048])):
            if query<b:continue
            qlens=[query//b+(i<query%b) for i in range(b)]
            for context in [128,256,512,1024,2304]:
                if max(qlens)>context:continue
                rs=[]
                for i,n in enumerate(qlens):
                    r=Request(f'profile-{i}',0,context)
                    r.cache={'kv_len':0,'kv_slots':[],'hidden_history':[],'unit_count':0,'prompt_embeds':torch.zeros(context,4096,device='cuda',dtype=torch.float16)}
                    rs.append(r)
                setup=[(r,0,context-n) for r,n in zip(rs,qlens) if context>n]
                if setup:backend.llm_mixed(setup,[])
                def call():
                    before=[(r.cache['kv_len'],len(r.cache['kv_slots']),len(r.cache['hidden_history'])) for r in rs]
                    backend.llm_mixed([(r,context-n,context) for r,n in zip(rs,qlens)],[])
                    # Restore the prepared prefix; include cleanup cost conservatively.
                    for r,(old,slots,hidden) in zip(rs,before):
                        added=r.cache['kv_slots'][slots:]
                        if added:backend.runner.token_to_kv_pool.free(torch.cat(added))
                        del r.cache['kv_slots'][slots:];del r.cache['hidden_history'][hidden:];r.cache['kv_len']=old
                ss.append(sample((b,query,context),call))
                for r in rs:backend.release(r)
    LatencySurface(ss).dump(dest/'llm.json',meta)
    from tools.profile_decode import measure_decode
    measure_decode(backend,dest,a.warmup,a.repeats)
    print('Actual GPU profiling complete; holdout validation remains required.',flush=True)
if __name__=='__main__':main()
