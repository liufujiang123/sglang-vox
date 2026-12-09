import json,os,time,subprocess
from pathlib import Path

def require_gpu_job():
    p=Path('/work/.runtime/status.json')
    if not p.exists():raise RuntimeError('GPU work must be submitted through the experiment queue')
    state=json.loads(p.read_text())
    if state.get('state')!='experiment':raise RuntimeError('GPU memory has not been released by the queue service')
    if time.time()>=state['deadline_unix']:raise RuntimeError('GPU lease expired')
    lease=json.loads(p.with_name('lease.json').read_text())
    expected=lease.get('gpu_uuid')
    if not isinstance(expected,str) or not expected.startswith('GPU-'):
        raise RuntimeError('Runtime lease must bind an explicit GPU UUID')
    if state.get('gpu_uuid')!=expected or state['deadline_unix']!=lease['deadline_unix']:
        raise RuntimeError('Runtime status does not match the active GPU lease')
    visible=subprocess.check_output(['nvidia-smi','--query-gpu=uuid','--format=csv,noheader'],text=True).strip().splitlines()
    if visible!=[expected]:raise RuntimeError('Experiment container must expose the leased GPU exclusively')
