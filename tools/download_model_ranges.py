"""Resumable parallel HTTP ranges, pinned checkpoint, local proxy only."""
import concurrent.futures,hashlib,json,os,threading,time
from pathlib import Path
from download_assets import session,digest,download

ROOT=Path('/work');CHUNK=16*1024*1024
WORKERS=int(os.environ.get('ASSET_RANGE_WORKERS','4'))
MAX_ATTEMPTS=20

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)

def fetch_range(task):
    url,part,start,end,size,journal=task
    marker=journal/f'{start}-{end}.json'
    if marker.exists():return end-start+1
    for attempt in range(MAX_ATTEMPTS):
        try:
            with session().get(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'},stream=True,timeout=(20,45)) as response:
                if response.status_code in (401,403):raise PermissionError('Checkpoint download authorization denied')
                response.raise_for_status()
                if response.status_code!=206 or response.headers.get('Content-Range')!=f'bytes {start}-{end}/{size}':
                    raise RuntimeError('Server returned an unexpected byte range')
                descriptor=os.open(part,os.O_RDWR|os.O_CREAT,0o644);position=start;h=hashlib.sha256()
                try:
                    for block in response.iter_content(1024*1024):
                        if position+len(block)>end+1:raise RuntimeError('Range overflow')
                        h.update(block);view=memoryview(block)
                        while view:
                            written=os.pwrite(descriptor,view,position)
                            if written<=0:raise IOError('Failed positional write')
                            position+=written;view=view[written:]
                    if position!=end+1:raise IOError('Truncated range')
                    os.fsync(descriptor)
                finally:os.close(descriptor)
            atomic(marker,{'start':start,'end':end,'sha256':h.hexdigest()})
            return end-start+1
        except PermissionError:raise
        except Exception as exc:
            print('range retry',part.name,start,attempt,type(exc).__name__,flush=True)
            if attempt==MAX_ATTEMPTS-1:raise
            time.sleep(min(2*(attempt+1),20))

def main():
    metadata=json.loads((ROOT/'artifacts/metadata/Llama-3.1-8B-Omni.json').read_text());base=ROOT/'assets/Llama-3.1-8B-Omni'
    tasks=[];files=[]
    for entry in metadata['siblings']:
        name=entry['rfilename'];url=f'https://huggingface.co/ICTNLP/Llama-3.1-8B-Omni/resolve/{metadata["sha"]}/{name}'
        wanted=name.endswith('.safetensors') or name in {'config.json','generation_config.json','model.safetensors.index.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','README.md'}
        if not wanted:continue
        if not name.endswith('.safetensors'):
            download((url,Path('assets/Llama-3.1-8B-Omni')/name,entry['size'],entry.get('lfs',{}).get('sha256')));continue
        target=base/name;size=entry['size'];expected=entry['lfs']['sha256'];receipt=target.with_suffix(target.suffix+'.verified.json')
        if target.exists() and receipt.exists():
            r=json.loads(receipt.read_text())
            if target.stat().st_size==size and r['sha256']==expected:print('verified existing',name,flush=True);continue
            raise RuntimeError('Existing checkpoint receipt mismatch')
        part=target.with_suffix(target.suffix+'.partial');journal=base/(name+'.ranges');journal.mkdir(exist_ok=True)
        state=journal/'state.json'
        if state.exists():
            info=json.loads(state.read_text())
            if info['size']!=size or info['sha256']!=expected:raise RuntimeError('Range journal identity mismatch')
            prefix=info['prefix']
        else:
            prefix=part.stat().st_size if part.exists() else 0
            if prefix>size:raise RuntimeError('Existing partial checkpoint exceeds expected size')
            atomic(state,{'prefix':prefix,'size':size,'sha256':expected})
        file_tasks=[]
        for start in range(prefix,size,CHUNK):
            task=(url,part,start,min(start+CHUNK,size)-1,size,journal);file_tasks.append(task)
            if not (journal/f'{task[2]}-{task[3]}.json').exists():tasks.append(task)
        files.append((target,part,size,expected,journal,file_tasks,url))
    pending=sum(t[3]-t[2]+1 for t in tasks);print('pending_bytes',pending,'ranges',len(tasks),'workers',WORKERS,flush=True)
    start_time=time.monotonic();finished=0;last=start_time
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for future in concurrent.futures.as_completed([pool.submit(fetch_range,t) for t in tasks]):
            finished+=future.result();now=time.monotonic()
            if now-last>=20:
                print('range_progress_bytes',finished,'/',pending,'MiB_per_s',round(finished/(now-start_time)/1024**2,2),flush=True);last=now
    for target,part,size,expected,journal,file_tasks,url in files:
        if not all((journal/f'{t[2]}-{t[3]}.json').exists() for t in file_tasks):raise RuntimeError('Unfinished checkpoint ranges')
        print('checking_sha256',target.name,flush=True)
        actual=digest(part)
        if actual!=expected:raise RuntimeError('Checkpoint SHA256 mismatch: '+target.name)
        part.replace(target);atomic(target.with_suffix(target.suffix+'.verified.json'),{'url':url,'sha256':actual,'bytes':size,'via_local_proxy':True,'range_download':True})
        print('verified',target.name,flush=True)
    atomic(ROOT/'artifacts/downloads/model-ready.json',{'status':'verified','revision':metadata['sha'],'time_unix':time.time()})
    print('all checkpoint assets verified',flush=True)
if __name__=='__main__':main()
