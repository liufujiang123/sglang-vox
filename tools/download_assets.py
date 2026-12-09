"""Pinned downloads via the explicitly configured loopback proxy; no direct fallback."""
import concurrent.futures, hashlib, json, os, time
from pathlib import Path
from urllib.parse import quote, urlsplit
import requests

PROXY = os.environ.get('ASSET_PROXY', 'http://127.0.0.1:11117')
parsed = urlsplit(PROXY)
if parsed.hostname not in {'127.0.0.1', 'localhost', '::1'} or parsed.scheme not in {'http','https','socks5h'}:
    raise SystemExit('An explicit local reverse proxy is required')
ROOT=Path('/work')

def session():
    s=requests.Session(); s.trust_env=False
    s.proxies={'http':PROXY,'https':PROXY}
    token=os.environ.get('HF_TOKEN')
    if token:s.headers['Authorization']='Bearer '+token
    return s

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024), b''): h.update(b)
    return h.hexdigest()

def download(job):
    url,path,size,sha=job; path=ROOT/path; path.parent.mkdir(parents=True,exist_ok=True)
    receipt=path.with_suffix(path.suffix+'.verified.json')
    if path.exists() and (size is None or path.stat().st_size==size):
        if not sha or digest(path)==sha:
            print('verified existing',path.relative_to(ROOT),flush=True); return
        raise RuntimeError(f'Existing file has incorrect hash: {path}')
    part=path.with_suffix(path.suffix+'.partial')
    for attempt in range(12):
        try:
            offset=part.stat().st_size if part.exists() else 0
            if size is not None and offset==size: break
            with session().get(url,headers={'Range':f'bytes={offset}-','Accept-Encoding':'identity'} if offset else {'Accept-Encoding':'identity'},stream=True,timeout=(20,90)) as r:
                if r.status_code in (401,403):
                    raise PermissionError('Hugging Face access denied; an approved account is required')
                r.raise_for_status()
                if offset and r.status_code!=206: offset=0
                if offset and not r.headers.get('Content-Range','').startswith(f'bytes {offset}-'):
                    raise RuntimeError('Invalid resume range')
                with part.open('ab' if offset else 'wb') as f:
                    last=time.monotonic()
                    for block in r.iter_content(4*1024*1024):
                        f.write(block)
                        if time.monotonic()-last>30:
                            print(path.name, f.tell(), '/',size,flush=True); last=time.monotonic()
            if size is not None and part.stat().st_size!=size: raise RuntimeError('Incomplete download')
            break
        except PermissionError:
            raise
        except Exception as e:
            print('retry',path.name,attempt,type(e).__name__,str(e)[:160],flush=True)
            if attempt==11: raise
            time.sleep(min(attempt+1,10))
    actual=digest(part)
    if sha and actual!=sha: raise RuntimeError(f'SHA256 mismatch {path}')
    part.replace(path)
    receipt.write_text(json.dumps({'url':url,'sha256':actual,'bytes':path.stat().st_size,'via_local_proxy':True},indent=2))
    print('completed',path.relative_to(ROOT),flush=True)


def main():
    jobs=[]
    for kind,repo,select in [
      ('models','ICTNLP/Llama-3.1-8B-Omni',lambda n:n.endswith('.safetensors') or n in {'config.json','generation_config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','README.md'}),
    ]:
        d=json.loads((ROOT/'artifacts/metadata'/f'{repo.split("/")[-1]}.json').read_text())
        for x in d['siblings']:
            n=x['rfilename']
            if not select(n): continue
            prefix='datasets/' if kind=='datasets' else ''
            url=f'https://huggingface.co/{prefix}{repo}/resolve/{d["sha"]}/{quote(n)}'
            jobs.append((url,Path('assets')/repo.split('/')[-1]/n,x.get('size'),x.get('lfs',{}).get('sha256')))
    print('proxy',PROXY,'total_bytes',sum(x[2] or 0 for x in jobs),'files',len(jobs),flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for _ in pool.map(download,jobs): pass
    print('all selected model assets verified',flush=True)

if __name__=='__main__':main()
