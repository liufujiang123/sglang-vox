import json,os,time,subprocess
from pathlib import Path

def require_gpu_job():
    p=Path('/work/.runtime/status.json')
    if not p.exists():raise RuntimeError('GPU work must be submitted through the experiment queue')
    state=json.loads(p.read_text())
    if state.get('state')!='experiment':raise RuntimeError('GPU memory has not been released by the queue service')
    if time.time()>=state['deadline_unix']:raise RuntimeError('GPU lease expired')
    visible=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines()
    if visible!=['GPU-48bfce1e-ea20-abcf-5b31-6c1444d06380']:raise RuntimeError('Experiment container must expose GPU0 exclusively')
