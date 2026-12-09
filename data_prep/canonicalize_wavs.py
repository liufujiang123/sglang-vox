"""Canonicalize source WAVs with the official FFmpeg decode/resample path once."""
import argparse,hashlib,json,subprocess
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--samples',required=True);a=p.parse_args()
    path=Path(a.samples);manifest=json.loads(path.read_text());dest=path.parent/'canonical-audio';dest.mkdir(exist_ok=True)
    for sample in manifest['samples']:
        source=sample.get('source_audio_path',sample['audio_path']);target=dest/(sample['sample_id']+'.wav')
        subprocess.run(['ffmpeg','-nostdin','-v','error','-y','-i',source,'-ac','1','-ar','16000','-c:a','pcm_s16le',str(target)],check=True)
        sample.update(source_audio_path=source,audio_path=str(target.resolve()),audio_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                      sample_rate=16000,channels=1)
    manifest['canonicalization']='Official FFmpeg mono 16kHz s16le decode path, applied once before all paired runs'
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Canonicalized',len(manifest['samples']),'source WAVs using FFmpeg.')


if __name__=='__main__':main()
