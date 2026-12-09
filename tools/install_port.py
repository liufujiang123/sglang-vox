import importlib.metadata
from pathlib import Path
import sglang
version=importlib.metadata.version('sglang')
if version!='0.3.4.post2':raise SystemExit(f'Unsupported SGLang {version}; require paper version 0.3.4.post2')
dest=Path(sglang.__file__).parent/'srt/models/vollm_omni.py'
dest.write_text('from vollm.native_model import OmniSpeech2SLlamaForCausalLM\nEntryClass = OmniSpeech2SLlamaForCausalLM\n')
print('Registered paper model architecture in pinned SGLang.')
