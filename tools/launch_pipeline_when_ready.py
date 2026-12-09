"""CPU-only watcher: enqueue once the pinned model is fully verified."""
import json,os,time,uuid
from pathlib import Path
ROOT=Path('/work');RUNTIME=ROOT/'.runtime';OUT=ROOT/'artifacts/experiment-launch.json'
def atomic(path,data):
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)
def main():
 lease=json.loads((RUNTIME/'lease.json').read_text());deadline=lease['deadline_unix']
 claim=RUNTIME/'pipeline-launch.claim'
 fd=os.open(claim,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o644)
 os.close(fd)
 try:
  receipt=ROOT/'artifacts/downloads/model-ready.json'
  while time.time()<deadline:
   state=json.loads((RUNTIME/'status.json').read_text())
   if receipt.exists() and state.get('state')=='reserved':
    model=json.loads(receipt.read_text())
    if model.get('status')!='verified' or model.get('revision')!='4844429b4f81bc9cd93dcf5b1f0c66b8925fbab8':
     raise RuntimeError('Unexpected model receipt')
    queue=Path(state['queue_directory']).resolve()
    if queue.parent!=RUNTIME.resolve():raise RuntimeError('Queue directory outside runtime')
    queue.mkdir(exist_ok=True)
    job=f'{time.time_ns()}-{uuid.uuid4().hex[:8]}-pipeline'
    tmp=queue/(job+'.tmp');final=queue/(job+'.json')
    with tmp.open('x') as f:
     json.dump({'argv':['python','tools/experiment_pipeline.py'],'timeout_seconds':21600},f);f.flush();os.fsync(f.fileno())
    tmp.replace(final)
    atomic(OUT,{'status':'queued','job_id':job,'queue_directory':str(queue),'model_receipt':model,'timeout_seconds':21600,'queued_unix':time.time()})
    print('Queued full-checkpoint A800 experiment pipeline:',job,flush=True)
    return
   time.sleep(5)
  atomic(OUT,{'status':'lease_expired_before_model_ready','deadline_unix':deadline,'time_unix':time.time()})
 except BaseException as exc:
  atomic(OUT,{'status':'launcher_failed','error':repr(exc),'time_unix':time.time()})
  raise
if __name__=='__main__':main()
