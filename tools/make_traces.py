"""Freeze Poisson arrival traces once; all baselines consume the same files."""
import argparse,hashlib,json,random
from pathlib import Path

def make_trace(rate,seconds,seed,sample_ids):
    if rate<=0 or seconds<=0 or not sample_ids: raise ValueError('invalid workload')
    arrivals=random.Random(seed); samples=random.Random(seed+1000003)
    now=0.;events=[]
    while True:
        now+=arrivals.expovariate(rate)
        if now>=seconds: break
        events.append({'rid':str(len(events)),'arrival_ms':now*1000,'sample_id':samples.choice(sample_ids)})
    return events

def main():
    p=argparse.ArgumentParser();p.add_argument('--samples',required=True);p.add_argument('--out',default='artifacts/traces');args=p.parse_args()
    manifest=json.loads(Path(args.samples).read_text())
    ids=[x['sample_id'] for x in manifest['samples']]
    paper=json.loads(Path('configs/paper.json').read_text());w=paper['workload']
    dest=Path(args.out);dest.mkdir(parents=True,exist_ok=True)
    for rate in w['arrival_rates_per_second']:
        for seed in w['seeds']:
            events=make_trace(rate,w['arrival_window_seconds'],seed,ids)
            body={'rate':rate,'duration_seconds':w['arrival_window_seconds'],'seed':seed,'sample_manifest_sha256':hashlib.sha256(Path(args.samples).read_bytes()).hexdigest(),'events':events}
            (dest/f'lambda-{rate}-seed-{seed}.json').write_text(json.dumps(body,indent=2))
    print('Saved 25 immutable arrival traces.')
if __name__=='__main__':main()
