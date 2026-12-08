"""Objective-independent atomic output and host resource sampling."""
import datetime
import json
import os
from pathlib import Path
import subprocess

def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()


def resources(previous):
    now=list(map(int,Path('/proc/stat').read_text().splitlines()[0].split()[1:9]))
    cpu=None
    if previous:
        delta=[b-a for a,b in zip(previous,now)]
        cpu=100*(1-(delta[3]+delta[4])/max(1,sum(delta)))
    mem=next(int(x.split()[1])//1024 for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:'))
    out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,memory.total,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=10)
    free,total,gpu=[int(x.strip()) for x in out.splitlines()[0].split(',')]
    return dict(utc=utc(),cpu_busy_percent=cpu,mem_available_mib=mem,gpu_free_mib=free,gpu_total_mib=total,gpu_busy_percent=gpu),now


