from __future__ import annotations
import contextlib, datetime, fcntl, hashlib, json, os, socket, subprocess, time
from pathlib import Path
from . import VERSION

EXTRA=Path(__file__).resolve().parents[1]
ROOT=EXTRA/'results/verified_horizon_20261122_v1'
REF=EXTRA/'results/table14_fixedN_20261121_v2'
REF_ID='ca453adaa82005f00a120a1f735f0e01a4f8c03c0136edea461a397c248f89df'
PYTHON='/home/lqin/miniconda3/envs/wrs/bin/python'
ARMS=('sum','reg','smax')
HOSTS=('local','remote')
LIMITS={'local':dict(cpus=list(range(2,24)),workers=22,gpu_workers=0),
        'remote':dict(cpus=list(range(1,20)),workers=19,gpu_workers=3)}

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def identity(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def atomic(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.tmp.{os.getpid()}')
    with tmp.open('w') as f:json.dump(v,f,indent=2,allow_nan=False);f.flush();os.fsync(f.fileno())
    tmp.replace(p)
def append(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps({'utc':utc(),**v},allow_nan=False)+'\n');f.flush()
@contextlib.contextmanager
def lock(p,blocking=False,shared=False):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('a') as f:
        fcntl.flock(f,(fcntl.LOCK_SH if shared else fcntl.LOCK_EX)|(0 if blocking else fcntl.LOCK_NB));yield
def host_environment(host):
    cpus=set(LIMITS[host]['cpus'])&os.sched_getaffinity(0);assert cpus
    os.sched_setaffinity(0,cpus)
    for n in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[n]='1'
    os.environ.setdefault('MPLCONFIGDIR','/tmp/verified_horizon_mpl')
def mem_available():return int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
def gpu_free():return int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()[0])
class ResourceStop(Exception):pass
def guard(gpu=False,admission=False):
    if mem_available()<12288+(1024 if admission else 0):raise ResourceStop('MemAvailable protected reserve')
    if gpu and gpu_free()<4096+(1536 if admission else 0):raise ResourceStop('Remote GPU protected reserve')
@contextlib.contextmanager
def gpu_lease():
    import torch
    handle=None
    while handle is None:
        guard(True,True)
        for slot in range(3):
            f=(EXTRA/f'results/r21_trajectory_g20_20261119_v1/dispatch_remote/gpu_{slot}.lock').open('a')
            try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:f.close();continue
            handle=f;break
        if handle is None:time.sleep(.5)
    try:guard(True,True);yield
    finally:torch.cuda.empty_cache();handle.close()
def process_start(pid):
    try:return Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
    except FileNotFoundError:return None
def progress(p,phase,**kw):atomic(Path(p)/'progress.json',dict(utc=utc(),pid=os.getpid(),host=socket.gethostname(),phase=phase,**kw))
def seal(folder,m,names):
    folder=Path(folder)
    atomic(folder/'artifact_hashes.json',dict(manifest_id=m['id'],files={n:digest(folder/n) for n in names}))
    atomic(folder/'complete.json',dict(manifest_id=m['id'],artifact_sha256=digest(folder/'artifact_hashes.json'),passed=True,utc=utc()))
def audited(folder,m,deep=False):
    folder=Path(folder)
    if not (folder/'complete.json').exists():return False
    c=read(folder/'complete.json');assert c['manifest_id']==m['id'] and c['passed']
    assert c['artifact_sha256']==digest(folder/'artifact_hashes.json')
    a=read(folder/'artifact_hashes.json');assert a['manifest_id']==m['id']
    for name,sha in a['files'].items():
        p=Path(name);assert not p.is_absolute() and '..' not in p.parts
        assert (folder/p).is_file(),(folder,name)
        if deep:assert digest(folder/p)==sha,(folder,name)
    return True
def reference_manifest():
    m=read(REF/'manifest.json');assert m['id']==REF_ID==identity({k:v for k,v in m.items() if k!='id'})
    c=read(REF/'completion.json');assert c['final_audit_pass'] and c['completed_queries']==5443
    for name in ['summary','analysis','decision']:assert c[name+'_sha256']==digest(REF/(name+'.json'))
    return m
def validate(root=ROOT,full=False):
    root=Path(root);m=read(root/'manifest.json')
    assert m['version']==VERSION and m['id']==identity({k:v for k,v in m.items() if k!='id'})
    assert m['reference_manifest_id']==REF_ID
    for p,sha in m['sources'].items():assert digest(p)==sha,('Changed source',p)
    for p,sha in m['reference_core'].items():assert digest(p)==sha,('Changed reference',p)
    if full:
        for p,sha in m['inputs'].items():assert digest(p)==sha,('Changed input',p)
    return m
_CHECKED_INPUTS=set()
def check_input(path,sha,force=False):
    stat=Path(path).stat();key=(path,sha,stat.st_size,stat.st_mtime_ns)
    if force or key not in _CHECKED_INPUTS:
        assert digest(path)==sha,path;_CHECKED_INPUTS.add(key)
def reference_path(t,deep=False):
    p=REF/'tasks'/t['id']
    for n,sha in t['reference'].items():
        if deep or n.endswith('.json'):assert digest(p/n)==sha,(t['id'],n)
    for path,sha in t['inputs'].items():check_input(path,sha)
    return p
def stage_id(t,n):return f"{t['id']}__N{n}"
def stage_folder(root,t,n,kind='prepared'):return Path(root)/kind/stage_id(t,n)
def verification_folder(root,t,n):return stage_folder(root,t,n,'verified_'+t['verification_host'])
def metrics(counts):
    assert len(counts)==50 and all(type(c) is int and c>=0 for c in counts)
    good=sum(c>0 for c in counts)
    first=next((i for i,c in enumerate(counts) if c>0),None)
    return dict(S50=int(good>0),SV50=2.*good,Zero50=100.-2.*good,Cmin50=sum(counts)/50.,
                first_valid_rank=None if first is None else first+1,logical_first_pass_checks=50 if first is None else first+1)
def active_after(previous,n):
    # This function deliberately receives no h, predicted energies, or graph N.
    assert 1<=n<=3
    if n==1:assert previous is None;return list(ARMS)
    assert previous['N']==n-1
    return [a for a in ARMS if a in previous['rows'] and previous['rows'][a]['S50']==0]
def stage_request(root,t,n,m):
    if n==1:return list(ARMS),None
    p=verification_folder(root,t,n-1)
    if not audited(p,m):return None,None
    prev=read(p/'result.json')
    assert prev['task']==t['id'] and prev['N']==n-1
    return active_after(prev,n),dict(path=str(p/'complete.json'),sha256=digest(p/'complete.json'))
def lookup(m,key):return next(t for t in m['tasks'] if t['id']==key)
def query_folder(root,t):return Path(root)/('queries_'+t['verification_host'])/t['id']
def finalize_query(root,t,m):
    folder=query_folder(root,t)
    if audited(folder,m):return True
    outcomes={};stages=[]
    for n in range(1,4):
        p=verification_folder(root,t,n)
        if not audited(p,m):return False
        r=read(p/'result.json');expected=active_after(None if n==1 else previous,n)
        assert r['task']==t['id'] and r['N']==n and list(r['rows'])==expected
        stages.append(dict(N=n,verified_complete=str(p/'complete.json'),sha256=digest(p/'complete.json')))
        for arm,row in r['rows'].items():
            assert arm not in outcomes
            if row['S50'] or n==3:
                visited=n
                chosen=row['selected_indices'][row['first_valid_rank']-1] if row['S50'] else None
                outcomes[arm]=dict(success=row['S50'],returned_N=n if row['S50'] else None,visited_horizons=visited,
                                   generated_candidates=1000*visited,update_steps=10*visited,analytical_candidates=50*visited,
                                   stop_reason='analytically_verified' if row['S50'] else 'N_max_budget_exhausted',
                                   returned_candidate_index=chosen,returned_batch=row['batch'] if row['S50'] else None)
        previous=r
        if len(outcomes)==3:break
    assert set(outcomes)==set(ARMS)
    atomic(folder/'result.json',dict(manifest_id=m['id'],task=t['id'],object=t['object'],query=t['query'],graph_N=t['N'],
                                   outcomes=outcomes,stages=stages,online_end_to_end_seconds=None,utc=utc()))
    seal(folder,m,['result.json']);return True
