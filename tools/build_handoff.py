"""Export a credential-free handoff tree; keep large assets out of source Git."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tarfile
import tempfile

ROOT=Path(__file__).resolve().parents[1]
SECRET=re.compile(rb'(?:hf_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)')


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def files_under(path):
    return [p for p in path.rglob('*') if p.is_file() and not p.is_symlink()
            and not any(x in p.parts for x in ['.git','__pycache__','.secrets'])
            and p.suffix not in ['.pyc','.partial']]


def scan(path):
    if path.suffix.lower() in ['.py','.json','.jsonl','.txt','.md','.log','.toml','.yml','.yaml'] or path.name.startswith('.'):
        if SECRET.search(path.read_bytes()):raise ValueError('Credential-like material; inspect privately: '+str(path))


def bundle(name,paths,dest):
    paths=sorted(set(paths));records=[]
    for path in paths:
        scan(path)
        records.append({'path':str(path.relative_to(ROOT)),'bytes':path.stat().st_size,'sha256':sha(path)})
    with tempfile.NamedTemporaryFile(suffix='.tar.gz') as temp:
        with open(temp.name,'wb') as raw,gzip.GzipFile(fileobj=raw,mode='wb',filename='',mtime=0) as gz:
            with tarfile.open(fileobj=gz,mode='w|') as archive:
                for path in paths:
                    info=archive.gettarinfo(str(path),arcname=str(path.relative_to(ROOT)))
                    info.uid=info.gid=0;info.uname=info.gname='';info.mode=0o644;info.mtime=0
                    with path.open('rb') as source:archive.addfile(info,source)
        source=Path(temp.name);archive_sha=sha(source);archive_size=source.stat().st_size
        parts=[]
        with source.open('rb') as stream:
            number=0
            while True:
                data=stream.read(1024*1024)
                if not data:break
                path=dest/'handoff'/name/f'{name}.tar.gz.part{number:03d}'
                path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(data)
                parts.append({'path':str(path.relative_to(dest)),'bytes':len(data),'sha256':sha(path)});number+=1
    return {'name':name,'format':'concatenated parts of tar.gz','bytes':archive_size,
            'sha256':archive_sha,'parts':parts,'files':records}


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    dest=a.out.resolve()
    if dest==ROOT or ROOT in dest.parents:raise ValueError('Export must be outside the working repository')
    if dest.exists():raise FileExistsError('Use a new export directory: '+str(dest))
    dest.mkdir(parents=True)
    source=[]
    for name in ['vollm','tools','tests','experiments','data_prep','configs','docs','ops']:
        source+=files_under(ROOT/name)
    for name in ['README.md','WORK_GUIDE.md','AGENTS.md','THIRD_PARTY_NOTICES.md','LICENSE',
                 'Dockerfile','requirements.txt','.gitignore','.dockerignore','paper.txt',
                 'VoLLM_Smoothness-aware_Serving_of_LLM-powered_Voice_QampA_via_Adaptive_Preemption.pdf']:
        source.append(ROOT/name)
    for path in source:
        scan(path);target=dest/path.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(path,target)
    evidence=[]
    for path in files_under(ROOT/'artifacts'):
        rel=path.relative_to(ROOT/'artifacts')
        if rel.parts[0]=='data':
            if path.name in ['samples.json','selected-audio.json']:evidence.append(path)
        elif rel.parts[0]=='metadata':
            if path.name in ['Llama-3.1-8B-Omni.json','Multiturn-Speech-Conversations.json','GLM-4_dialogue_dataset.json']:
                evidence.append(path)
        elif rel.parts[0]=='downloads':
            if path.name=='model-ready.json':evidence.append(path)
        elif path.suffix in ['.json','.jsonl','.txt','.md','.log']:
            evidence.append(path)
    audio=files_under(ROOT/'artifacts/data/instructs2s/canonical-audio')
    dependencies=files_under(ROOT/'upstream')
    bundles=[bundle('evidence',evidence,dest),bundle('audio',audio,dest),bundle('upstream',dependencies,dest)]
    manifest={'format_version':1,'scope':'Independent VoLLM reproduction checkpoint; GPU5 auto-admission pairs complete, reserve and decoder batching under follow-up',
              'excluded':['model weights','download caches','full datasets','credentials','old runtime lease/PIDs/state','Git metadata'],
              'restore_command':'python tools/restore_handoff.py','bundles':bundles}
    (dest/'handoff/manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    records=[{'path':str(path.relative_to(dest)),'bytes':path.stat().st_size,'sha256':sha(path)}
             for path in sorted(files_under(dest))]
    (dest/'handoff/FILES.json').write_text(json.dumps(records,indent=2))
    print(json.dumps({'out':str(dest),'source_files':len(source),'bundles':[
        {'name':x['name'],'parts':len(x['parts']),'files':len(x['files']),'bytes':x['bytes']} for x in bundles]},indent=2))


if __name__=='__main__':main()
