"""Queued real-checkpoint validation, A800 profiling, calibration, and holdout."""
import json,subprocess,sys,time,traceback
from pathlib import Path

ROOT=Path('/work')
def main():
 receipt=ROOT/'artifacts/downloads/model-ready.json'
 if not receipt.exists():raise SystemExit('Pinned checkpoint has not completed SHA256 verification')
 d=json.loads(receipt.read_text())
 if d.get('status')!='verified' or d.get('revision')!='4844429b4f81bc9cd93dcf5b1f0c66b8925fbab8':raise SystemExit('Checkpoint receipt does not match the pinned model revision')
 stages=[
  ('environment',['tools/check_environment.py']),
  ('register_model',['tools/install_port.py']),
  ('backend_equivalence',['tools/validate_backend.py']),
  ('a800_profiles',['tools/profile_model.py','--out','artifacts/profile','--warmup','5','--repeats','20']),
  ('calibration',['tools/calibrate_profile.py','--profile','artifacts/profile','--out','artifacts/calibration.json','--target-ms','333']),
 ]
 log=[];manifest={'status':'running','checkpoint_receipt':d,'started_unix':time.time(),'stages':log}
 out=ROOT/'artifacts/experiment-pipeline.json';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(manifest,indent=2))
 try:
  for name,args in stages:
   started=time.time();print('STAGE',name,'START',flush=True)
   p=subprocess.run([sys.executable,*args],cwd=ROOT,text=True)
   record={'name':name,'returncode':p.returncode,'started_unix':started,'finished_unix':time.time()};log.append(record)
   out.write_text(json.dumps(manifest,indent=2))
   if p.returncode:raise RuntimeError('Stage failed: '+name)
  calibration=json.loads((ROOT/'artifacts/calibration.json').read_text())['settings']
  # The calibrated legacy cap is diagnostic, not Algorithm 1 admission.
  calibration=dict(calibration,max_active=None,margin_ms=0.)
  holdout=['tools/validate_profile.py','--profile','artifacts/profile','--max-active','auto','--encoder-batch-limit',str(calibration['encoder_batch_limit']),'--decoder-split-threshold',str(calibration['decoder_split_threshold']),'--margin-ms','0']
  started=time.time();print('STAGE official_example_holdout START',flush=True)
  p=subprocess.run([sys.executable,*holdout],cwd=ROOT,text=True)
  log.append({'name':'official_example_holdout','returncode':p.returncode,'started_unix':started,'finished_unix':time.time(),'settings':calibration})
  if p.returncode:raise RuntimeError('Official example holdout failed; do not run statistical ablation yet')
  name='example_component_smoke';started=time.time();print('STAGE',name,'START',flush=True)
  p=subprocess.run([sys.executable,'tools/compare_examples.py'],cwd=ROOT,text=True)
  log.append({'name':name,'returncode':p.returncode,'started_unix':started,'finished_unix':time.time()})
  if p.returncode:raise RuntimeError('Packaged-example integrated smoke failed')
  manifest.update(status='passed',finished_unix=time.time(),scope='real checkpoint and A800 measurements; packaged-example component smoke only; Figure 13 reproduction still requires the paper dataset')
  out.write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
 except BaseException as exc:
  manifest.update(status='failed',error=str(exc),traceback=traceback.format_exc(),finished_unix=time.time())
  out.write_text(json.dumps(manifest,indent=2));raise
if __name__=='__main__':main()
