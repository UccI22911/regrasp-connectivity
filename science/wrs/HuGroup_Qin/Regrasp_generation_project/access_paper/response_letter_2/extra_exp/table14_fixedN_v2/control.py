from .common import *
import argparse,collections,socket,subprocess,sys
def preflight():
 m=validate(full=True)
 import torch
 assert torch.cuda.is_available() and os.cpu_count()>=20
 atomic(ROOT/'preflight_remote.json',dict(manifest_id=m['id'],passed=True,utc=utc(),host=socket.gethostname(),sources=len(m['sources']),inputs=len(m['inputs']),gpu=torch.cuda.get_device_name(),python=sys.version,torch=torch.__version__))
 print('Remote source/input preflight passed',m['id'],flush=True)
def smoke():
 m=validate();selected=[]
 for obj,n in [('bottle',1),('bottle',2),('bottle',3),('cracker_box',1)]:selected.append(next(t for t in m['tasks'] if t['object']==obj and t['N']==n))
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
 for t in selected:
  for mode in ['generate','verify']:
   ee=dict(env)
   if mode=='verify':ee['CUDA_VISIBLE_DEVICES']=''
   print('SMOKE',mode,t['id'],flush=True)
   subprocess.run(['taskset','-c','1',PYTHON,'-m','table14_fixedN_v2.worker',mode,t['id'],'--smoke'],cwd=EXTRA,env=ee,check=True)
  assert read(ROOT/'smoke'/t['id']/'smoke_pass.json')['passed']
 atomic(ROOT/'smoke_complete.json',dict(manifest_id=m['id'],tasks=[t['id'] for t in selected],method_groups=12,passed=True,utc=utc()))
def dispatch():
 from paper_runtime import resources
 m=validate();assert read(ROOT/'smoke_complete.json')['manifest_id']==m['id'];cpus=list(range(1,20));os.sched_setaffinity(0,set(cpus));folder=ROOT/'dispatch_remote';folder.mkdir(exist_ok=True);live={};fails=collections.Counter();cool={};old=None;protections=0
 env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLCONFIGDIR='/tmp/table14_fixedN_mpl',PYTHONUNBUFFERED='1')
 with lock(folder/'dispatch.lock',False):
  while True:
   for key,x in list(live.items()):
    rc=x['proc'].poll()
    if rc is None:continue
    x['log'].close();del live[key];append(folder/'events.jsonl',dict(event='worker_exit',task=key,mode=x['mode'],rc=rc))
    if rc==75:protections+=1;cool[key]=time.time()+45
    elif rc:fails[key]+=1;cool[key]=time.time()+60
   done=[t['id'] for t in m['tasks'] if ready(t,m)];res,old=resources(old);used={x['cpu'] for x in live.values()};free=[c for c in cpus if c not in used]
   pending=[t for t in m['tasks'] if t['id'] not in done and t['id'] not in live and fails[t['id']]<2 and time.time()>=cool.get(t['id'],0)]
   # Prioritize CPU verification so generation does not hide missing scientific outcomes.
   pending.sort(key=lambda t:0 if (ROOT/'tasks'/t['id']/'generated.json').exists() else 1)
   generating=sum(x['mode']=='generate' for x in live.values())
   for t in pending:
    if not free or res['mem_available_mib']<14336:break
    p=ROOT/'tasks'/t['id'];mode='verify' if (p/'generated.json').exists() else 'generate'
    if mode=='generate' and (generating>=3 or res['gpu_free_mib']<5296):continue
    cpu=free.pop(0);log=(folder/(t['id']+'_'+mode+'.log')).open('a');ee=dict(env)
    if mode=='verify':ee['CUDA_VISIBLE_DEVICES']=''
    proc=subprocess.Popen(['taskset','-c',str(cpu),PYTHON,'-m','table14_fixedN_v2.worker',mode,t['id']],cwd=EXTRA,env=ee,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    live[t['id']]=dict(proc=proc,mode=mode,cpu=cpu,log=log);append(folder/'events.jsonl',dict(event='worker_start',task=t['id'],mode=mode,pid=proc.pid,cpu=cpu));break
   unfinished=[t for t in m['tasks'] if t['id'] not in done]
   state='complete' if not unfinished else 'attention_required' if not live and all(fails[t['id']]>=2 for t in unfinished) else 'running'
   status=dict(utc=utc(),manifest_id=m['id'],state=state,total=5443,complete=len(done),method_groups_complete=3*len(done),active=[dict(task=k,pid=v['proc'].pid,mode=v['mode'],cpu=v['cpu']) for k,v in live.items()],resources=res,failures=dict(fails),protection_interruptions=protections)
   atomic(folder/'status.json',status);append(folder/'resource_samples.jsonl',status)
   if state=='complete':
    from .summary import summarize
    summarize(m,final=True);return
   if state=='attention_required':return
   time.sleep(3)
if __name__=='__main__':
 q=argparse.ArgumentParser();q.add_argument('mode',choices=['preflight','smoke','dispatch']);args=q.parse_args();globals()[args.mode]()
