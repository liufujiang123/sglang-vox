import importlib.metadata,json,time
from pathlib import Path
from vollm.guard import require_gpu_job
require_gpu_job()
import torch,flashinfer,whisper
from sglang.srt.model_executor.model_runner import ModelRunner
from vollm.native_backend import SGLangOmniBackend
expected={'torch':'2.4.0','sglang':'0.3.4.post2','transformers':'4.45.2','vllm':'0.6.3.post1','flashinfer':'0.1.6+cu121torch2.4'}
versions={key:importlib.metadata.version(key) for key in expected}
for key,value in expected.items():
 if versions[key].split('+')[0]!=value.split('+')[0]:raise RuntimeError(f'Unexpected {key}: '+versions[key])
if torch.cuda.device_count()!=1 or torch.cuda.get_device_capability()!=(8,0):raise RuntimeError('Require one A800 / sm80')
a=torch.ones((1024,1024),device='cuda',dtype=torch.float16);out=a@a;torch.cuda.synchronize()
if float(out[0,0])!=1024:raise RuntimeError('FP16 CUDA matmul sanity check failed')
result={'status':'passed','versions':versions,'gpu':torch.cuda.get_device_name(0),'cuda':torch.version.cuda,'sm':list(torch.cuda.get_device_capability()),'time_unix':time.time(),'kind':'environment validation, not paper performance result'}
Path('artifacts/environment-check.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
