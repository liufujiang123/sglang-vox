"""Compare both sides of the joint scheduling ablation on packaged examples only."""
import json,subprocess,sys,time
from pathlib import Path
from vollm.guard import require_gpu_job
from vollm.provenance import check_ready

def main():
 require_gpu_job();validation=check_ready('artifacts/profile')
 calibration=validation['settings']
 common=['--trace','artifacts/examples/trace.json','--samples','artifacts/examples/samples.json','--profile','artifacts/profile','--max-active',str(calibration['max_active']),'--encoder-batch-limit',str(calibration['encoder_batch_limit']),'--decoder-split-threshold',str(calibration['decoder_split_threshold']),'--smoke']
 runs={};start=time.time()
 for policy in ['fg','coarse']:
  out=Path('artifacts/runs/examples')/policy
  cmd=[sys.executable,'tools/run_benchmark.py',*common,'--policy',policy,'--out',str(out)]
  proc=subprocess.run(cmd)
  run=json.loads((out/'run.json').read_text()) if (out/'run.json').exists() else {'status':'missing'}
  metric=json.loads((out/'metrics.json').read_text()) if (out/'metrics.json').exists() else None
  runs[policy]={'returncode':proc.returncode,'run':run,'metrics':metric}
  if proc.returncode:raise RuntimeError('Example integration run failed: '+policy)
 result={'status':'completed','scope':'10 packaged official model examples; joint fine-grained ablation smoke only; not the paper dataset, not a Figure 13 estimate','started_unix':start,'finished_unix':time.time(),'settings':calibration,'runs':runs}
 if runs['fg']['metrics'] and runs['coarse']['metrics']:
  x=runs['fg']['metrics']['mean_response_ms'];y=runs['coarse']['metrics']['mean_response_ms']
  result['observed_smoke_gain_percent']=100*(1-x/y) if y else None
 Path('artifacts/example-component-smoke.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
