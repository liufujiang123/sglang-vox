"""Download a tiny prefix subset of the author's speech instruction corpus.

Uses strict proxy-only HTTP ranges with a persistent compressed prefix cache.
The first archive member is metadata, so reaching any WAV requires reading that
compressed prefix. Never fetch the complete 10 GiB part or 345 GB corpus.
"""
import argparse,codecs,hashlib,io,json,re,sys,tarfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from range_file import ProxyRangeFile


class CachedPrefix(ProxyRangeFile):
    block=4*1024*1024
    def __init__(self,url,size,dest,max_bytes,offline=False):
        super().__init__(url,size);self.dest=dest;dest.mkdir(parents=True,exist_ok=True)
        self.max_bytes=max_bytes;self.offline=offline
    def read(self,n=-1):
        if n<0:raise ValueError('Whole-file reads disabled')
        n=min(n,max(0,self.size-self.position));start=self.position;pieces=[]
        while n:
            index=self.position//self.block;offset=self.position%self.block
            count=min(self.block,self.size-index*self.block)
            if (index+1)*self.block>self.max_bytes:raise RuntimeError('Compressed subset download budget exhausted')
            path=self.dest/f'{index:05d}.bin';hashfile=path.with_suffix('.sha256')
            if path.exists():
                content=path.read_bytes()
                if len(content)!=count or hashlib.sha256(content).hexdigest()!=hashfile.read_text().strip():
                    raise ValueError('Corrupt compressed prefix block')
            else:
                if self.offline:raise RuntimeError('Offline metadata pass attempted an uncached block')
                pos=self.position;super().seek(index*self.block);content=super().read(count);self.position=pos
                temp=path.with_suffix('.part');temp.write_bytes(content);temp.replace(path)
                hashfile.write_text(hashlib.sha256(content).hexdigest())
                print('CACHED_PREFIX_MB',round((index+1)*self.block/1024**2,1),flush=True)
            amount=min(n,count-offset);pieces.append(content[offset:offset+amount]);self.position+=amount;n-=amount
        return b''.join(pieces)


def objects(file):
    utf8=codecs.getincrementaldecoder('utf-8')();buffer='';decoder=json.JSONDecoder();started=False
    while True:
        raw=file.read(65536);chunk=utf8.decode(raw,final=not raw)
        if not chunk and not buffer.strip():break
        buffer+=chunk
        if not started:
            buffer=buffer.lstrip()
            if not buffer.startswith('['):raise ValueError('Expected JSON array')
            buffer=buffer[1:];started=True
        while True:
            buffer=buffer.lstrip(' \n\r\t,')
            if buffer.startswith(']'):return
            try:item,end=decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                if not chunk:raise
                break
            yield item;buffer=buffer[end:]


def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=64)
    p.add_argument('--out',default='artifacts/data/instructs2s');p.add_argument('--max-download-mb',type=int,default=512)
    a=p.parse_args();dest=Path(a.out);audio=dest/'audio';audio.mkdir(parents=True,exist_ok=True)
    meta=json.loads(Path('artifacts/metadata/Multiturn-Speech-Conversations.json').read_text())
    revision=meta['sha'];entry=next(x for x in meta['siblings'] if x['rfilename']=='en_part_00')
    url=f'https://huggingface.co/datasets/ICTNLP/InstructS2S-200K/resolve/{revision}/en_part_00'
    kwargs=dict(url=url,size=entry['size'],dest=dest/'compressed-prefix',max_bytes=a.max_download_mb*1024**2)
    raw=CachedPrefix(**kwargs);source=io.BufferedReader(raw,buffer_size=4*1024*1024)
    selected={};metadata_member=None
    with tarfile.open(fileobj=source,mode='r|gz') as archive:
        for member in archive:
            if member.isfile() and member.name.endswith('.json'):
                metadata_member=member.name
                print('ARCHIVE_METADATA',member.name,member.size,flush=True)
            if not member.isfile() or not member.name.endswith('-1-user.wav'):continue
            match=re.search(r'(instruct_en_\d+)-1-user\.wav$',member.name)
            if not match:continue
            sample_id=match.group(1)
            if sample_id in selected:continue
            content=archive.extractfile(member).read();target=audio/(sample_id+'.wav');target.write_bytes(content)
            selected[sample_id]={'sample_id':sample_id,'audio_path':str(target.resolve()),'archive_member':member.name,
                                 'source_audio_sha256':hashlib.sha256(content).hexdigest(),'source_audio_bytes':len(content)}
            print('SELECTED',len(selected),sample_id,flush=True)
            if len(selected)>=a.limit:break
    if len(selected)<a.limit:raise RuntimeError('Insufficient selected WAVs in the downloaded prefix')
    (dest/'selected-audio.json').write_text(json.dumps(selected,indent=2))
    fetched=raw.bytes_received
    # Read the cached compressed metadata again to recover only selected rows.
    # This pass is explicitly offline and cannot trigger more network traffic.
    raw2=CachedPrefix(**kwargs,offline=True);source2=io.BufferedReader(raw2,buffer_size=4*1024*1024)
    annotations={}
    with tarfile.open(fileobj=source2,mode='r|gz') as archive:
        for member in archive:
            if member.name!=metadata_member:continue
            for row in objects(archive.extractfile(member)):
                if row['id'] in selected:annotations[row['id']]=row
                if len(annotations)==len(selected):break
            break
    if set(annotations)!=set(selected):raise ValueError('Audio subset is missing pinned source annotations')
    import soundfile as sf
    samples=[]
    for sid,record in selected.items():
        info=sf.info(record['audio_path']);conversation=annotations[sid].get('conversation',annotations[sid].get('conversations'))
        record.update(duration_seconds=info.duration,sample_rate=info.samplerate,channels=info.channels,
                      question=conversation[0]['text'],answer=conversation[1]['text'],source_conversation_id=sid)
        samples.append(record)
    blocks=[{'name':p.name,'bytes':p.stat().st_size,'sha256':p.with_suffix('.sha256').read_text().strip()} for p in sorted((dest/'compressed-prefix').glob('*.bin'))]
    manifest={'dataset':'ICTNLP/InstructS2S-200K','revision':revision,'split':'train','license':'CC-BY-NC-4.0',
              'selection':'First 64 distinct first-user-turn WAVs in pinned tar stream; no performance-based filtering',
              'archive':{'part':'en_part_00','full_part_bytes':entry['size'],'full_part_sha256':entry['lfs']['sha256'],
                         'full_part_hash_verified':False,'metadata_member':metadata_member,'network_bytes_this_run':fetched,
                         'cached_prefix_bytes':sum(b['bytes'] for b in blocks),'blocks':blocks},'samples':samples}
    (dest/'samples.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps({'samples':len(samples),'network_bytes':fetched,'compressed_prefix_bytes':sum(b['bytes'] for b in blocks)},indent=2),flush=True)


if __name__=='__main__':main()
