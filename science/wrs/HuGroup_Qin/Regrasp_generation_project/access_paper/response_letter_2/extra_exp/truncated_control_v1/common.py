from __future__ import annotations
import contextlib, datetime, fcntl, hashlib, json, os, socket, subprocess, time
from pathlib import Path
from . import VERSION
CONTROL_REF = Path(__file__).resolve().parents[1]/'results/generation_controls_20261121_v1'
CONTROL_REF_ID = '5c5077e3b0cc4443c0ea685394f6490d34fc670be71195281ca585fb02225f10'

EXTRA = Path(__file__).resolve().parents[1]
REF = EXTRA/'results/table14_fixedN_20261121_v2'
ROOT = EXTRA/'results/truncated_control_20261122_v1'
PYTHON = '/home/lqin/miniconda3/envs/wrs/bin/python'
REF_ID = 'ca453adaa82005f00a120a1f735f0e01a4f8c03c0136edea461a397c248f89df'
HOSTS = ('local', 'remote')
LIMITS = {'local': {'cpus': list(range(2,24)), 'workers':22, 'gpu_workers':0},
          'remote': {'cpus':list(range(1,20)), 'workers':19, 'gpu_workers':3}}

def host_environment(host):
    cpus=set(LIMITS[host]['cpus']) & os.sched_getaffinity(0)
    assert cpus,('No unreserved CPU available',host)
    os.sched_setaffinity(0,cpus)
    for name in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[name]='1'
    os.environ.setdefault('MPLCONFIGDIR','/tmp/generation_controls_mpl')

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(path): return json.loads(Path(path).read_text())
def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()
def identity(value): return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(path,value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f'.tmp.{os.getpid()}')
    with tmp.open('w') as f:
        json.dump(value,f,indent=2,allow_nan=False); f.flush(); os.fsync(f.fileno())
    tmp.replace(path)
def append(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write(json.dumps({'utc':utc(),**value},allow_nan=False)+'\n');f.flush()
@contextlib.contextmanager
def lock(path,blocking=False,shared=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a') as f:
        fcntl.flock(f,(fcntl.LOCK_SH if shared else fcntl.LOCK_EX)|(0 if blocking else fcntl.LOCK_NB));yield

class ResourceStop(Exception): pass
def mem_available():
    return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
def gpu_free():
    out=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10)
    return int(out.splitlines()[0].strip())
def guard(gpu=False,admission=False):
    if mem_available() < 12288+(1024 if admission else 0): raise ResourceStop('MemAvailable below protected reserve')
    if gpu and gpu_free()<4096+(1536 if admission else 0): raise ResourceStop('Remote GPU headroom below protected reserve')
@contextlib.contextmanager
def gpu_lease():
    import torch
    handle=None
    while handle is None:
        guard(gpu=True,admission=True)
        for slot in range(3):
            p=EXTRA/f'results/r21_trajectory_g20_20261119_v1/dispatch_remote/gpu_{slot}.lock'
            f=p.open('a')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:f.close();continue
            handle=f;break
        if handle is None:time.sleep(.5)
    try:guard(gpu=True,admission=True);yield
    finally:
        torch.cuda.empty_cache();handle.close()

def reference_manifest():
    m=read(REF/'manifest.json')
    assert m['id']==REF_ID==identity({k:v for k,v in m.items() if k!='id'})
    c=read(REF/'completion.json');assert c['final_audit_pass'] and c['completed_queries']==5443
    for name in ['summary','analysis','decision']:
        assert c[name+'_sha256']==digest(REF/(name+'.json'))
    return m
def validate(root=ROOT,full=False):
    root=Path(root);m=read(root/'manifest.json')
    assert m['version']==VERSION and m['id']==identity({k:v for k,v in m.items() if k!='id'})
    assert m['reference_manifest_id']==REF_ID and m['controls_reference_manifest_id']==CONTROL_REF_ID
    for path,sha in m['sources'].items():assert digest(path)==sha,('Changed source',path)
    for path,sha in m['reference_core'].items():assert digest(path)==sha,('Changed reference core',path)
    if full:
        for path,sha in m['inputs'].items():assert digest(path)==sha,('Changed input',path)
    return m
def task_by_id(m,key):return next(t for t in m['tasks'] if t['id']==key)
def check_reference(t,full=True):
    p=REF/'tasks'/t['id']
    for name,sha in t['reference'].items():
        if full or name.endswith('.json'):assert digest(p/name)==sha,(t['id'],name)
    for path,sha in t['inputs'].items():assert digest(path)==sha,path
    return p
def files_record(folder,names):return {name:digest(Path(folder)/name) for name in names}
def write_completion(folder,m,names):
    folder=Path(folder)
    atomic(folder/'artifact_hashes.json',dict(manifest_id=m['id'],files=files_record(folder,names)))
    atomic(folder/'complete.json',dict(manifest_id=m['id'],artifact_sha256=digest(folder/'artifact_hashes.json'),passed=True,utc=utc()))
def audited(folder,m,deep=False):
    folder=Path(folder)
    if not (folder/'complete.json').exists():return False
    c=read(folder/'complete.json'); assert c['manifest_id']==m['id'] and c['passed']
    assert c['artifact_sha256']==digest(folder/'artifact_hashes.json')
    a=read(folder/'artifact_hashes.json');assert a['manifest_id']==m['id']
    for name,sha in a['files'].items():
        p=Path(name)
        assert not p.is_absolute() and '..' not in p.parts,name
        assert (folder/p).exists(),(folder,name)
        if deep:assert digest(folder/p)==sha,(folder,name)
    return True
def available(folder,m):
    # An atomic transfer may expose the marker just before its sibling files.
    try:return audited(folder,m,deep=True)
    except (FileNotFoundError,AssertionError):return False

def host_completion_paths(root,m,host):
    root=Path(root);paths=set()
    for t in m['tasks']:
        if host=='remote':paths.add(f"prepared/{t['id']}/complete.json")
        if t['verification_host']==host:paths.add(f"verified_{host}/{t['id']}/complete.json")
    return paths

def validate_host_audit(root,m,host):
    root=Path(root);a=read(root/f'host_audit_{host}.json')
    assert a['manifest_id']==m['id'] and a['host_role']==host and a['all_paths_sha_pass']
    expected=host_completion_paths(root,m,host)
    assert set(a['completion_sha256'])==expected and a['completed_folders']==len(expected),(host,'Incomplete host audit')
    for name,sha in a['completion_sha256'].items():assert digest(root/name)==sha,(host,name)
    return a
def metrics(counts):
    assert len(counts)==50 and all(type(c) is int and c>=0 for c in counts)
    good=sum(c>0 for c in counts)
    return dict(selected_count=50,valid_count=good,SV50=2.*good,Zero50=100.-2.*good,S50=int(good>0),Cmin50=sum(counts)/50.)
def process_start(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:return None
def progress(folder,phase,**kw):
    atomic(Path(folder)/'progress.json',dict(manifest_id=kw.pop('manifest_id',None),utc=utc(),host=socket.gethostname(),pid=os.getpid(),phase=phase,**kw))
