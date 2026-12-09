"""Fixed small-workload paired experiment, with a shared loaded checkpoint.

This is a diagnostic pilot (10 s arrivals by default), not Figure 13's 50 s
workload. The frozen input and alternating policy order are written before GPU
work. Never select samples, seeds, or settings from their measured speedup.
"""
import argparse
import hashlib
import json
import random
import statistics
import time
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prepare(a):
    from tools.make_traces import make_trace
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    original=json.loads(Path(a.samples).read_text())
    selected=dict(original)
    selected['samples']=original['samples'][:a.sample_count]
    selected['pilot_selection']='First fixed entries in the versioned source manifest; no outcome-based selection'
    samples=root/'samples.json';samples.write_text(json.dumps(selected,ensure_ascii=False,indent=2))
    ids=[x['sample_id'] for x in selected['samples']]
    tasks=[]
    for rate in a.rates:
        for seed in a.seeds:
            trace=root/f'lambda-{rate}-seed-{seed}.json'
            body={'rate':rate,'seed':seed,'duration_seconds':a.seconds,'sample_manifest_sha256':sha(samples),
                  'scope':'Small workload pilot; not the paper 50-second experiment',
                  'events':make_trace(rate,a.seconds,seed,ids)}
            trace.write_text(json.dumps(body,indent=2))
            order=['fg','coarse'] if (a.seeds.index(seed)+a.rates.index(rate))%2==0 else ['coarse','fg']
            for policy in order:
                tasks.append({'rate':rate,'seed':seed,'policy':policy,'trace':str(trace),
                              'out':str(root/'runs'/f'lambda-{rate}-seed-{seed}'/policy)})
    spec={'scope':'Diagnostic pilot on real A800 and real speech; no claim of Figure 13 reproduction',
          'samples':str(samples),'sample_count':len(ids),'rates':a.rates,'seeds':a.seeds,
          'arrival_seconds':a.seconds,'created_unix':time.time(),'tasks':tasks,
          'script_sha256':sha(__file__)}
    (root/'spec.json').write_text(json.dumps(spec,indent=2))
    print(json.dumps({'prepared':len(tasks),'spec':str(root/'spec.json')},indent=2),flush=True)


def aggregate(root):
    from scipy.stats import t
    spec=json.loads((root/'spec.json').read_text());pairs={};jobs=[]
    for task in spec['tasks']:
        dest=Path(task['out']);run=json.loads((dest/'run.json').read_text());metric=json.loads((dest/'metrics.json').read_text())
        if run['status']!='succeeded' or not run['all_requests_drained']:
            raise RuntimeError('Incomplete pilot run: '+str(dest))
        pairs.setdefault((task['rate'],task['seed']),{})[task['policy']]=(run,metric)
        jobs.append({'rate':task['rate'],'seed':task['seed'],'policy':task['policy'],
                     'request_count':metric['request_count'],'audit':run['schedule_audit'],
                     'violation_fraction':metric['violation_fraction'],'max_gap_ms':metric['max_emission_gap_ms'],
                     'mean_response_ms':metric['mean_response_ms']})
    summary=[]
    for rate in spec['rates']:
        rows=[]
        for seed in spec['seeds']:
            pair=pairs[(rate,seed)];fg,fm=pair['fg'];co,cm=pair['coarse']
            for key in ['trace_sha256','profile_manifest','code_manifest']:
                if fg[key]!=co[key]:raise RuntimeError('Confounded pilot '+key)
            for key in ['max_active','encoder_batch_limit','decoder_split_threshold','margin_ms']:
                if fg['args'][key]!=co['args'][key]:raise RuntimeError('Confounded pilot '+key)
            rows.append({'seed':seed,'fg_ms':fm['mean_response_ms'],'coarse_ms':cm['mean_response_ms'],
                         'gain_percent':100*(1-fm['mean_response_ms']/cm['mean_response_ms'])})
        gains=[x['gain_percent'] for x in rows];mean=statistics.mean(gains)
        half=float(t.ppf(.975,len(gains)-1))*statistics.stdev(gains)/(len(gains)**.5) if len(gains)>1 else None
        summary.append({'rate':rate,'paired_mean_gain_percent':mean,
                        'paired_95ci_percent':[mean-half,mean+half] if half is not None else None,'pairs':rows})
    result={'scope':spec['scope'],'status':'completed','spec_sha256':sha(root/'spec.json'),
            'completed_unix':time.time(),'settings':json.loads((root/'settings.json').read_text()),
            'summary':summary,'jobs':jobs}
    (root/'results.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(summary,indent=2),flush=True)
    return result


def execute(a):
    from vollm.guard import require_gpu_job
    from vollm.native_backend import SGLangOmniBackend
    from vollm.provenance import check_ready
    from tools.run_benchmark import run,parse_args
    require_gpu_job();root=Path(a.out);spec=json.loads((root/'spec.json').read_text())
    validation=check_ready(a.profile);settings=validation['settings']
    (root/'settings.json').write_text(json.dumps(settings,indent=2))
    backend=SGLangOmniBackend()
    for i,task in enumerate(spec['tasks']):
        argv=['--trace',task['trace'],'--samples',spec['samples'],'--profile',a.profile,
              '--policy',task['policy'],'--out',task['out']]
        for key in ['max_active','encoder_batch_limit','decoder_split_threshold','margin_ms']:
            argv += ['--'+key.replace('_','-'),str(settings[key])]
        print('PILOT',i+1,'/',len(spec['tasks']),task,flush=True)
        run(parse_args(argv),backend=backend)
        (root/'progress.json').write_text(json.dumps({'completed_jobs':i+1,'total_jobs':len(spec['tasks']),
                                                     'last':task,'updated_unix':time.time()},indent=2))
    aggregate(root)


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','run','aggregate'])
    p.add_argument('--out',required=True);p.add_argument('--profile',default='artifacts/profile')
    p.add_argument('--samples',default='artifacts/data/spokennativqa/samples.json')
    p.add_argument('--sample-count',type=int,default=64);p.add_argument('--seconds',type=float,default=10)
    p.add_argument('--rates',type=int,nargs='+',default=[4,5,6,7,8]);p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    a=p.parse_args()
    if a.action=='prepare':prepare(a)
    elif a.action=='run':execute(a)
    else:aggregate(Path(a.out))


if __name__=='__main__':main()
