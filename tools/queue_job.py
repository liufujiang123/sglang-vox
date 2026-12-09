"""Submit GPU work before memory is released. Execution occurs inside Docker."""
import argparse,json,os,time,uuid
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--timeout',type=float,default=3600);p.add_argument('--wait',action='store_true');p.add_argument('argv',nargs=argparse.REMAINDER);a=p.parse_args()
    argv=a.argv[1:] if a.argv[:1]==['--'] else a.argv
    if not argv:p.error('missing experiment command')
    root=Path('/work/.runtime')
    state=json.loads((root/'status.json').read_text())
    if time.time()>=state['deadline_unix'] or state['state'] in ['expired','stopped']:
        raise SystemExit('GPU lease is no longer active')
    job_id=f'{time.time_ns()}-{uuid.uuid4().hex[:8]}'
    tmp=Path(state.get('queue_directory',str(root/'queue')))/(job_id+'.tmp');final=tmp.with_suffix('.json')
    with tmp.open('x') as f:
        json.dump({'argv':argv,'timeout_seconds':a.timeout},f);f.flush();os.fsync(f.fileno())
    tmp.rename(final);print('queued',job_id,flush=True)
    if a.wait:
        result=root/'results'/(job_id+'.json')
        while not result.exists():
            if time.time()>state['deadline_unix']+a.timeout+10:raise SystemExit('lease expired before completion')
            time.sleep(.25)
        d=json.loads(result.read_text());print(json.dumps(d,indent=2))
        raise SystemExit(d.get('returncode',0 if d['status']=='succeeded' else 1))
if __name__=='__main__':main()
