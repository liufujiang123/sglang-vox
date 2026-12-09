"""Decode authorized local parquet audio into a versioned, auditable sample manifest."""
import argparse,hashlib,io,json,math
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy.signal import resample_poly

def main():
    p=argparse.ArgumentParser();p.add_argument('--parquet',default='assets/GLM-4_dialogue_dataset/data/train-00000-of-00267.parquet');p.add_argument('--limit',type=int,default=2000);p.add_argument('--out',default='artifacts/data');a=p.parse_args()
    source=Path(a.parquet)
    if not source.is_file():raise SystemExit('Authorized dataset shard is unavailable; no substitute is generated')
    receipt=json.loads(source.with_suffix(source.suffix+'.verified.json').read_text())
    dest=Path(a.out);(dest/'audio').mkdir(parents=True,exist_ok=True)
    data=pq.ParquetFile(source);samples=[]
    for batch in data.iter_batches(batch_size=32):
        for row in batch.to_pylist():
            index=len(samples);audio=row['audio_path'];content=audio.get('bytes')
            if content is None:raise RuntimeError('Parquet audio must contain authorized embedded bytes')
            waveform,rate=sf.read(io.BytesIO(content),dtype='float32',always_2d=True)
            waveform=waveform.mean(axis=1)
            if rate!=16000:
                g=math.gcd(rate,16000);waveform=resample_poly(waveform,16000//g,rate//g)
            if not len(waveform) or not np.isfinite(waveform).all():raise RuntimeError('Invalid audio')
            path=dest/'audio'/f'{index:06d}.wav';sf.write(path,waveform,16000,subtype='PCM_16')
            samples.append({'sample_id':f'train-00000:{index}','audio_path':str(path),'source_audio_sha256':hashlib.sha256(content).hexdigest(),'audio_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'duration_seconds':len(waveform)/16000,'input_text':row.get('input_text'),'label_text':row.get('label_text')})
            if len(samples)>=a.limit:break
        if len(samples)>=a.limit:break
    manifest={'dataset':'Allen172/GLM-4_dialogue_dataset','revision':'828f964a6f3e50a6c2c0c40a5641ee6baf036d90','source_parquet_sha256':receipt['sha256'],'subset_note':'Initial fixed shard, a reconstruction choice; original paper sample list is unpublished.','samples':samples}
    (dest/'samples.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Prepared',len(samples),'authorized audio samples.')
if __name__=='__main__':main()
