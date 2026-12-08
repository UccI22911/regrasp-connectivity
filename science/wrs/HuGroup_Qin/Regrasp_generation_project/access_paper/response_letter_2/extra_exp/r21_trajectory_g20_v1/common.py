from pathlib import Path
import contextlib,fcntl,hashlib,json,os,socket,time
from lambda_mechanism_v1.common import atomic,append,read,digest,identity,utc,PYTHON,EXTRA
from . import VERSION
ROOT=EXTRA/'results/r21_trajectory_g20_20261119_v1'
OLD=EXTRA/'results/r21_allmode_g20_direct_mesh_v4_20261116'
HOSTS=dict(local=dict(cpus=list(range(2,24)),workers=22,gpu_leases=1,reserve_ram_mib=12288,reserve_gpu_mib=3072),remote=dict(cpus=list(range(1,20)),workers=19,gpu_leases=3,reserve_ram_mib=12288,reserve_gpu_mib=4096))
@contextlib.contextmanager
def lock(path,blocking=True):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB))
        yield

def validate(host=None,full=True):
    m=read(ROOT/'manifest.json');assert m['version']==VERSION
    assert m['id']==identity({k:v for k,v in m.items() if k!='id'})
    if full:
        for p,h in {**m['sources'],**m['inputs']}.items():
            if digest(p)!=h:raise RuntimeError('Frozen source/input changed: '+p)
    return m

def ready(t,m):
    d=ROOT/'tasks'/t['id'];c=d/'complete.json'
    if not c.exists():return False
    v=read(c);assert v['manifest_id']==m['id'] and v['result_sha256']==digest(d/'result.json')
    return True

class ResourceStop(Exception):pass

def available_mib():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))/1024

def guard():
    if available_mib()<12288:raise ResourceStop('MemAvailable below12GiB')

@contextlib.contextmanager
def gpu_lease(host):
    import torch
    slots=HOSTS[host]['gpu_leases'];handles=[];start=time.monotonic()
    while True:
        guard()
        for i in range(slots):
            p=ROOT/f'dispatch_{host}/gpu_{i}.lock';p.parent.mkdir(parents=True,exist_ok=True);f=p.open('a')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:f.close();continue
            handles=[f];break
        if handles:break
        time.sleep(.1)
    try:
        free,_=torch.cuda.mem_get_info()
        if free/1048576 < HOSTS[host]['reserve_gpu_mib']:raise ResourceStop('GPU reserve reached')
        yield time.monotonic()-start
        torch.cuda.synchronize()
    finally:
        for f in handles:f.close()

def worker_manifest(host):
    m=validate(host,full=False);g=read(ROOT/f'preflight_{host}.json');assert g['passed'] and g['manifest_id']==m['id']
    for p,h in m['sources'].items():
        if digest(p)!=h:raise RuntimeError('Frozen source changed: '+p)
    for p,stamp in g['stamps'].items():
        st=Path(p).stat()
        if [st.st_size,st.st_mtime_ns,st.st_ctime_ns]!=stamp:raise RuntimeError('Frozen source/input changed after preflight: '+p)
    return m
