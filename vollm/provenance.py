import hashlib,json
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def code_manifest():return {str(p):sha(p) for base in ['vollm','tools'] for p in sorted(Path(base).glob('*.py'))}
def profile_manifest(directory):
    names=['encoder_start','encoder_layer','encoder_finish','llm','speech_decoder','environment']
    if (Path(directory)/'llm_decode.json').exists():names.append('llm_decode')
    return {n:sha(Path(directory)/(n+'.json')) for n in names}
def check_ready(directory):
    backend=json.loads(Path('artifacts/backend-validation.json').read_text())
    profile=json.loads((Path(directory)/'validated.json').read_text())
    if backend.get('status')!='passed' or profile.get('status')!='passed':raise RuntimeError('Validation did not pass')
    if profile.get('profile_manifest')!=profile_manifest(directory):raise RuntimeError('Measured profiles changed after validation')
    if profile.get('code_manifest')!=code_manifest():raise RuntimeError('Implementation changed after validation')
    return profile
