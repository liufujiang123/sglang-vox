"""Compare paired real runs; refuses smoke, incomplete and confounded measurements."""
import argparse,json,statistics
from collections import defaultdict
from pathlib import Path
from scipy.stats import t

def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',default='artifacts/runs');p.add_argument('--out',default='artifacts/ablation-comparison.json');a=p.parse_args()
    groups=defaultdict(dict)
    for runfile in Path(a.runs).rglob('run.json'):
        run=json.loads(runfile.read_text());policy=run['args']['policy']
        if policy not in ['fg','coarse']:continue
        if run['status']!='succeeded' or not run['all_requests_drained'] or run['engineering_smoke']:raise RuntimeError(f'Invalid paper comparison run: {runfile.parent}')
        trace=json.loads(Path(run['args']['trace']).read_text());key=(trace['rate'],trace['seed'])
        if policy in groups[key]:raise RuntimeError(f'Duplicate run {key}/{policy}; explicit selection required')
        groups[key][policy]=(run,json.loads((runfile.parent/'metrics.json').read_text()))
    results=defaultdict(list)
    for (rate,seed),pair in groups.items():
        if set(pair)!=set(['fg','coarse']):raise RuntimeError(f'Unpaired trace {rate}/{seed}')
        x,m=pair['fg'];y,n=pair['coarse']
        for field in ['trace_sha256','profile_manifest','code_manifest']:
            if x[field]!=y[field]:raise RuntimeError(f'Confounded {field}')
        for field in ['max_active','encoder_batch_limit','decoder_split_threshold','margin_ms']:
            default=5.0 if field=='margin_ms' else None
            if x['args'].get(field,default)!=y['args'].get(field,default):raise RuntimeError(f'Confounded setting {field}')
        results[rate].append({'seed':seed,'fg_mean_ms':m['mean_response_ms'],'coarse_mean_ms':n['mean_response_ms'],'gain_percent':100*(1-m['mean_response_ms']/n['mean_response_ms']),'fg_violation_fraction':m['violation_fraction'],'coarse_violation_fraction':n['violation_fraction']})
    if not results:raise RuntimeError('No completed paired ablation results')
    target=json.loads(Path('configs/paper.json').read_text())['paper_ablation']['a800_reduction_percent_by_lambda']
    output=[]
    for rate,rows in sorted(results.items()):
        gains=[r['gain_percent'] for r in rows];mean=statistics.mean(gains)
        half=t.ppf(.975,len(rows)-1)*statistics.stdev(gains)/(len(rows)**.5) if len(rows)>1 else None
        output.append({'lambda':rate,'paper_gain_percent':target[str(rate)],'measured_mean_gain_percent':mean,'difference_percentage_points':mean-target[str(rate)],'paired_95ci_percent':[mean-half,mean+half] if half is not None else None,'runs':rows})
    Path(a.out).write_text(json.dumps(output,indent=2));print(json.dumps(output,indent=2))
if __name__=='__main__':main()
