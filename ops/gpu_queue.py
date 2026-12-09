import argparse, gc, json, os, signal, subprocess, time
from pathlib import Path
import torch

ROOT = Path('/work/.runtime')
QUEUE = ROOT / 'queue'
RESULTS = ROOT / 'results'
STOP = False
CHILD = None

def atomic(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temporary.replace(path)

def shutdown(signum, frame):
    global STOP
    STOP = True
    if CHILD is not None and CHILD.poll() is None:
        os.killpg(CHILD.pid, signal.SIGTERM)

for sig in (signal.SIGTERM, signal.SIGINT):
    signal.signal(sig, shutdown)

def main():
    global CHILD, QUEUE
    parser = argparse.ArgumentParser()
    parser.add_argument('--hours', type=float, default=10)
    parser.add_argument('--queue-dir', default=str(QUEUE))
    args = parser.parse_args()
    QUEUE=Path(args.queue_dir).resolve()
    if QUEUE.parent != ROOT:raise ValueError('Queue must be in the runtime directory')
    if not 0 < args.hours <= 10:
        raise SystemExit('hours must be in (0,10]')
    ROOT.mkdir(exist_ok=True); QUEUE.mkdir(exist_ok=True); RESULTS.mkdir(exist_ok=True)
    import fcntl
    lock = open(ROOT / 'service.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    lease = ROOT / 'lease.json'
    gpu_uuid=os.getenv('NVIDIA_VISIBLE_DEVICES','')
    if not gpu_uuid.startswith('GPU-') or ',' in gpu_uuid:
        raise SystemExit('Runtime must expose one explicit GPU UUID')
    visible=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines()
    if visible!=[gpu_uuid]:raise SystemExit('Visible GPU does not match the runtime binding')
    existing=subprocess.check_output(['nvidia-smi','--id='+gpu_uuid,'--query-compute-apps=pid','--format=csv,noheader'],text=True).strip()
    if existing:raise SystemExit('Target GPU has existing compute processes; refusing shared execution')
    if lease.exists():
        prior=json.loads(lease.read_text())
        if prior.get('gpu_uuid')!=gpu_uuid:
            raise SystemExit('Existing lease belongs to a different GPU; archive expired state before starting a new window')
        deadline = prior['deadline_unix']
    else:
        start = time.time(); deadline = start + args.hours * 3600
        atomic(lease, {'start_unix': start, 'deadline_unix': deadline, 'gpu_uuid': gpu_uuid})
    reserve = None
    torch.cuda.set_device(0)
    state = {'deadline_unix': deadline, 'pid': os.getpid(), 'queue_directory': str(QUEUE),'gpu_uuid':gpu_uuid}
    while not STOP and time.time() < deadline:
        if reserve is None:
            try:
                free, total = torch.cuda.mem_get_info()
                size = min(76 * 1024**3, free - 1024**3)
                if size < 512 * 1024**2:
                    atomic(ROOT / 'status.json', dict(state, state='waiting_for_memory', free_bytes=free))
                    time.sleep(1); continue
                reserve = torch.empty(size, dtype=torch.uint8, device='cuda')
                atomic(ROOT / 'status.json', dict(state, state='reserved', reserved_bytes=size, since_unix=time.time()))
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache(); time.sleep(1); continue
        jobs = sorted(QUEUE.glob('*.json'))
        if not jobs:
            time.sleep(0.1); continue
        job_path = jobs[0]
        claimed = job_path.with_suffix('.running')
        job_path.rename(claimed)
        try:
            job = json.loads(claimed.read_text())
            if not isinstance(job['argv'], list) or not job['argv'] or not all(isinstance(x, str) for x in job['argv']):
                raise ValueError('argv must be a nonempty list of strings')
            timeout = float(job.get('timeout_seconds', 3600))
            if timeout <= 0: raise ValueError('timeout must be positive')
        except Exception as exc:
            atomic(RESULTS / job_path.name, {'status':'invalid', 'error':str(exc)})
            claimed.unlink(); continue
        reserve = None; gc.collect(); torch.cuda.empty_cache()
        atomic(ROOT / 'status.json', dict(state, state='experiment', job_id=job_path.stem, since_unix=time.time()))
        result = {'job_id': job_path.stem, 'argv': job['argv'], 'started_unix': time.time()}
        try:
            with open(RESULTS / (job_path.stem + '.log'), 'ab', buffering=0) as log:
                CHILD = subprocess.Popen(job['argv'], cwd='/work', env=dict(os.environ, CUDA_VISIBLE_DEVICES='0'), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                try:
                    result['returncode'] = CHILD.wait(timeout=timeout)
                    result['status'] = 'succeeded' if result['returncode'] == 0 else 'failed'
                except subprocess.TimeoutExpired:
                    result['status'] = 'timeout'
                    os.killpg(CHILD.pid, signal.SIGTERM)
                    try: CHILD.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        os.killpg(CHILD.pid, signal.SIGKILL); CHILD.wait()
        except Exception as exc:
            result.update(status='failed', error=repr(exc))
        finally:
            if CHILD is not None:
                try: os.killpg(CHILD.pid, signal.SIGKILL)
                except ProcessLookupError: pass
            CHILD = None
            result['finished_unix'] = time.time()
            # The very next loop operation restores memory before processing another job.
            atomic(RESULTS / job_path.name, result)
            claimed.unlink(missing_ok=True)
    reserve = None; gc.collect(); torch.cuda.empty_cache()
    atomic(ROOT / 'status.json', dict(state, state='expired' if time.time() >= deadline else 'stopped', since_unix=time.time()))

if __name__ == '__main__': main()
