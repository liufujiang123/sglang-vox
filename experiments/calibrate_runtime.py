"""Select the largest concurrency cap meeting measured speech deadlines.

Calibration uses only the independent official model examples, never the
evaluation subset or target speedup. These are engineering settings.
"""
import argparse,hashlib,json,time
from pathlib import Path


def main():
    from vollm.guard import require_gpu_job
    from vollm.native_backend import SGLangOmniBackend
    from tools.run_benchmark import run,parse_args
    from tools.make_traces import make_trace
    require_gpu_job()
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--profile',required=True);a=p.parse_args()
    root=Path(a.out);root.mkdir(parents=True,exist_ok=True)
    samples=Path('artifacts/examples/samples.json');manifest=json.loads(samples.read_text());ids=[x['sample_id'] for x in manifest['samples']]
    traces=[]
    for name,events in [
        ('burst64',[{'rid':str(i),'arrival_ms':0.,'sample_id':ids[i%len(ids)]} for i in range(64)]),
        ('poisson8',make_trace(8,10,9247,ids)),
    ]:
        trace=root/(name+'.json')
        trace.write_text(json.dumps({'rate':8,'seed':9247,'duration_seconds':10 if name!='burst64' else 0,
                                    'sample_manifest_sha256':hashlib.sha256(samples.read_bytes()).hexdigest(),'events':events},indent=2))
        traces.append((name,str(trace)))
    backend=SGLangOmniBackend();attempts=[];selected=None
    for cap in [32,24,16,8,4]:
        passed=True;records=[]
        for name,trace in traces:
            dest=root/f'cap-{cap}'/name
            args=parse_args(['--trace',trace,'--samples',str(samples),'--profile',a.profile,'--policy','fg','--out',str(dest),
                             '--max-active',str(cap),'--encoder-batch-limit','16','--decoder-split-threshold','4','--margin-ms','16','--smoke'])
            print('CALIBRATION',cap,name,flush=True)
            metric=run(args,backend=backend)
            good=metric['violation_fraction']==0 and metric['max_emission_gap_ms']<=333
            records.append({'trace':name,'metrics':metric,'passed':good})
            passed &= good
        attempts.append({'cap':cap,'passed':passed,'measurements':records})
        (root/'progress.json').write_text(json.dumps({'attempts':attempts},indent=2))
        if passed:selected=cap;break
    if selected is None:raise RuntimeError('No concurrency candidate met actual emission deadlines on independent examples')
    result={'status':'passed','created_unix':time.time(),
            'selection_rule':'Largest cap passing both independent official-example burst64 and Poisson8 traces with zero actual emission violations',
            'settings':{'max_active':selected,'encoder_batch_limit':16,'decoder_split_threshold':4,'margin_ms':16},
            'evaluation_dataset_used':False,'attempts':attempts}
    (root/'selected.json').write_text(json.dumps(result,indent=2));print(json.dumps(result['settings'],indent=2),flush=True)


if __name__=='__main__':main()
