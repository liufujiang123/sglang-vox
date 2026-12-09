"""Read only necessary parquet row groups and columns. Never fetch the full corpus."""
import argparse,hashlib,io,json,math,os,sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly
from range_file import ProxyRangeFile

def main():
    p=argparse.ArgumentParser();p.add_argument('--limit',type=int,default=512);p.add_argument('--out',default='artifacts/data');p.add_argument('--token-stdin',action='store_true');p.add_argument('--endpoint',default='https://huggingface.co');a=p.parse_args()
    if a.token_stdin:os.environ['HF_TOKEN']=sys.stdin.readline().strip()
    if a.limit<1 or a.limit>2000:raise ValueError('Initial evaluation subset is limited to 1..2000 samples')
    if a.endpoint not in ['https://huggingface.co','https://hf-mirror.com']:raise ValueError('Unverified endpoint')
    d=json.loads(Path('artifacts/metadata/GLM-4_dialogue_dataset.json').read_text());name='data/train-00000-of-00267.parquet'
    entry=next(x for x in d['siblings'] if x['rfilename']==name)
    url=f'{a.endpoint}/datasets/Allen172/GLM-4_dialogue_dataset/resolve/{d["sha"]}/{name}'
    dest=Path(a.out);(dest/'audio').mkdir(parents=True,exist_ok=True)
    source=ProxyRangeFile(url,entry['size']);parquet=pq.ParquetFile(source,pre_buffer=False,page_checksum_verification=True)
    samples=[];rowgroups=[]
    for group in range(parquet.num_row_groups):
        # Codec columns can account for significant bytes and are never requested.
        rows=parquet.read_row_group(group,columns=['audio_path','input_text','label_text'],use_threads=False).to_pylist();rowgroups.append(group)
        for row in rows:
            raw=row['audio_path']['bytes']
            if raw is None:raise ValueError('Missing embedded audio')
            audio,rate=sf.read(io.BytesIO(raw),dtype='float32',always_2d=True);audio=audio.mean(axis=1)
            if rate!=16000:
                g=math.gcd(rate,16000);audio=resample_poly(audio,16000//g,rate//g)
            index=len(samples);path=dest/'audio'/f'{index:06d}.wav';sf.write(path,audio,16000,subtype='PCM_16')
            samples.append({'sample_id':f'train-00000:{index}','audio_path':str(path),'source_audio_sha256':hashlib.sha256(raw).hexdigest(),'audio_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'duration_seconds':len(audio)/16000,'input_text':row.get('input_text'),'label_text':row.get('label_text')})
            if len(samples)==a.limit:break
        if len(samples)==a.limit:break
    result={'dataset':'Allen172/GLM-4_dialogue_dataset','revision':d['sha'],'expected_full_shard_sha256':entry['lfs']['sha256'],'full_shard_hash_verified':False,'range_access':{'row_groups':rowgroups,'columns':['audio_path','input_text','label_text'],'bytes_transferred':source.bytes_received,'range_requests':source.requests,'entire_corpus_bytes':129351493806},'subset_note':'Contiguous initial subset; paper sample order unpublished. Parquet row groups may contain adjacent unused samples. Only selected audio files are retained.','samples':samples}
    (dest/'samples.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps({'samples':len(samples),'bytes_transferred':source.bytes_received,'range_requests':source.requests}))
if __name__=='__main__':main()
