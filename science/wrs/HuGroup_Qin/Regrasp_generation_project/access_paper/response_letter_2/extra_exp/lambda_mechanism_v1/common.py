from pathlib import Path
import json,hashlib,os,tempfile,datetime,contextlib,fcntl
EXTRA=Path(__file__).resolve().parents[1]
ROOT=EXTRA/'results/lambda_mechanism_20261119_v1'
PYTHON='/home/lqin/miniconda3/envs/wrs/bin/python'
HOSTS={'local':dict(reserve_cpus=2,workers=20,gpu_slots=1,reserve_gpu_mib=3072,reserve_ram_mib=12288), 'remote':dict(reserve_cpus=1,workers=17,gpu_slots=3,reserve_gpu_mib=4096,reserve_ram_mib=12288)}
SCIENCE=dict(objective_version='paper-pairwise-qsum-v1',alpha=1.,lambdas=[0.,.1,.5,1.],seeds=[42,142,242],pools=['g20','full'],batch_size=1000,steps=20,lr=.3,noise=.1,checkpoints=[0,5,10,15,20],primary_step=20,checkpoint_probe_count=32,primary_verification='all 1000 candidates at step20; fixed first32 unranked candidate IDs at earlier checkpoints',fixed_N=True,early_return=False,model='same corrected TableI model for both optimization pools',reference_pool='complete TableI known pool; Mug195/others200',subset='one fixed random nested20 set per object, independent of optimization seeds and outcomes',query_selection='first2 registered queries per object/N in r21_staged_g20_n123_v2 manifest, fewer if unavailable, no outcome-based replacement',primary='full-batch exact Cmin/nonzero; common full-pool J+ top50 secondary',geometry='same full feasible grasp-set/IK/collision definitions as corrected paper; no RRT or motion-success claim',inference='query-level paired contrasts; seeds averaged within query; pool-subset generalization not established')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def identity(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def atomic(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 fd,tmp=tempfile.mkstemp(dir=p.parent,prefix=p.name+'.')
 try:
  with os.fdopen(fd,'w') as f:json.dump(x,f,indent=2,ensure_ascii=False,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
  os.replace(tmp,p)
 finally:
  if os.path.exists(tmp):os.unlink(tmp)
def append(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(x,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
@contextlib.contextmanager
def lock(p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);yield

def validate(root=ROOT,files=True):
 m=read(Path(root)/'manifest.json')
 assert m['science']==SCIENCE and m['hosts']==HOSTS
 assert m['id']==identity({k:v for k,v in m.items() if k!='id'})
 if files:
  for p,h in {**m['sources'],**m['inputs']}.items():
   if digest(p)!=h:raise RuntimeError('Frozen source/input differs: '+p)
 return m

def native():
 import sys
 old=EXTRA.parents[1]/'response_letter/extra_exp'
 if str(old) not in sys.path:sys.path.insert(0,str(old))
 import lib as L
 import _common as C
 import paper_one_step_support as M
 from paper_sequence_objective import install
 install(L,C)
 from r21_native_memory import configure_headless_memory
 configure_headless_memory()
 return L,C,M.T

def condition(pool,lam):return f'{pool}_l{lam:g}'
def resources():
 import subprocess
 mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
 g=subprocess.check_output(['nvidia-smi','--query-gpu=memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()[0].split(',')
 return dict(mem_available_mib=mem,gpu_free_mib=int(g[0]),gpu_util_percent=int(g[1]))
