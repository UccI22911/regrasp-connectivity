from pathlib import Path
import contextlib,datetime,fcntl,hashlib,json,os,time
from . import VERSION
EXTRA=Path(__file__).resolve().parents[1]
PROJ=EXTRA.parents[2]
ROOT=EXTRA/'results/table14_fixedN_20261121_v2'
PYTHON='/home/lqin/miniconda3/envs/wrs/bin/python'
ARMS=('sum','reg','smax')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def identity(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.tmp')
 with q.open('w') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
 q.replace(p)
def append(p,v):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps(dict(utc=utc(),**v))+'\n')
@contextlib.contextmanager
def lock(p,blocking=True):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:fcntl.flock(f,fcntl.LOCK_EX|(0 if blocking else fcntl.LOCK_NB));yield
class ResourceStop(Exception):pass
def guard():
 mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
 if mem<12288:raise ResourceStop('MemAvailable below12GiB')
def validate(full=False):
 m=read(ROOT/'manifest.json');assert m['version']==VERSION and m['id']==identity({k:v for k,v in m.items() if k!='id'})
 for p,h in m['sources'].items():
  if digest(p)!=h:raise RuntimeError('Source mismatch: '+p)
 if full:
  for p,h in m['inputs'].items():
   if digest(p)!=h:raise RuntimeError('Input mismatch: '+p)
 return m
def check_inputs(t):
 for p,h in t['inputs'].items():
  if digest(p)!=h:raise RuntimeError('Input mismatch: '+p)
def ready(t,m):
 p=ROOT/'tasks'/t['id'];c=p/'complete.json'
 if not c.exists():return False
 v=read(c);assert v['manifest_id']==m['id'] and v['result_sha256']==digest(p/'result.json')
 return True
@contextlib.contextmanager
def gpu_lease():
 import torch
 handle=None
 while handle is None:
  guard()
  for i in range(3):
   f=(EXTRA/f'results/r21_trajectory_g20_20261119_v1/dispatch_remote/gpu_{i}.lock').open('a')
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:f.close();continue
   handle=f;break
  if handle is None:time.sleep(.3)
 try:
  if torch.cuda.mem_get_info()[0]/1048576<5296:raise ResourceStop('GPU headroom')
  yield
  torch.cuda.synchronize()
 finally:torch.cuda.empty_cache();handle.close()
