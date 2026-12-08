from __future__ import annotations
import argparse, subprocess, traceback
from .common import *

def worker_alive(r,root):
    pid=r['pid']
    if process_start(pid)!=r['start']:return False
    try:
        state=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    except FileNotFoundError:return False
    return state not in ('Z','X') and 'verified_horizon_v1.worker' in cmd and str(root) in cmd
def discover(root,host,m):
    tasks={t['id']:t for t in m['tasks']}
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            argv=(p/'cmdline').read_bytes().decode(errors='surrogateescape').strip('\0').split('\0')
            i=argv.index('verified_horizon_v1.worker');assert argv[i-1]=='-m';args=argv[i+1:]
            mode,key,ns=args[:3];n=int(ns)
            if mode not in ['prepare','verify'] or key not in tasks or n not in [1,2,3]:continue
            if Path(args[args.index('--root')+1]).resolve()!=Path(root).resolve():continue
            if args[args.index('--host')+1]!=host:continue
            if mode=='prepare':assert host=='remote'
            else:assert tasks[key]['verification_host']==host
            pid=int(p.name);r=dict(pid=pid,start=process_start(pid),task=key,N=n,mode=mode,cpu=sorted(os.sched_getaffinity(pid)))
            if worker_alive(r,root):yield r
        except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,IndexError):continue
def output(root,t,n,mode):return stage_folder(root,t,n) if mode=='prepare' else verification_folder(root,t,n)
def admit(mode,active,generating,mem,gpu,host):
    return active<LIMITS[host]['workers'] and mem>=13312 and (mode!='prepare' or (host=='remote' and generating<3 and gpu is not None and gpu>=5632))
def audit_paths(root,m,host):
    root=Path(root);paths=set()
    for t in m['tasks']:
        q=query_folder(root,t)
        if t['verification_host']==host:
            assert audited(q,m,True);paths.add(str(q.relative_to(root))+'/complete.json')
        if host=='remote' or t['verification_host']==host:
            assert audited(q,m,True)
            for s in read(q/'result.json')['stages']:
                n=s['N']
                if host=='remote':paths.add(str(stage_folder(root,t,n).relative_to(root))+'/complete.json')
                if t['verification_host']==host:paths.add(str(verification_folder(root,t,n).relative_to(root))+'/complete.json')
    return paths
def host_audit(root,m,host):
    paths=audit_paths(root,m,host);records={}
    for name in sorted(paths):
        p=Path(root)/name;assert audited(p.parent,m,True);records[name]=digest(p)
    atomic(Path(root)/f'host_audit_{host}.json',dict(manifest_id=m['id'],host_role=host,host=socket.gethostname(),all_paths_sha_pass=True,
                                                completion_sha256=records,completed_folders=len(records),utc=utc()))

def dispatch(host,root=ROOT):
    root=Path(root);host_environment(host);m=validate(root);byid={t['id']:t for t in m['tasks']}
    for kind in ['preflight','smoke_pass']:
        value=read(root/f'{kind}_{host}.json');assert value['manifest_id']==m['id'] and value['passed']
    folder=root/('dispatch_'+host);folder.mkdir(parents=True,exist_ok=True)
    previous=read(folder/'status.json') if (folder/'status.json').exists() else {}
    assert not previous or previous['manifest_id']==m['id']
    attention=previous.get('attention',{});protections=previous.get('protection_interruptions',0)
    live={};cooldown={};seen_p=set();seen_v=set();done=set();last_sample=0.
    cpus=sorted(os.sched_getaffinity(0));own=[t for t in m['tasks'] if t['verification_host']==host]
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1')
    with lock(folder/'dispatch.lock'):
        while True:
            for r in discover(root,host,m):
                token=f"{r['mode']}/{r['task']}/{r['N']}";assert set(r['cpu'])<=set(cpus)
                if token not in live:
                    live[token]=dict(record=r,proc=None,log=None,beg=time.time());append(folder/'events.jsonl',dict(event='worker_adopted',**r))
                else:assert live[token]['record']['pid']==r['pid']
            for token,item in list(live.items()):
                r=item['record'];proc=item['proc'];rc=proc.poll() if proc else None
                if proc is None and not worker_alive(r,root):
                    p=output(root,byid[r['task']],r['N'],r['mode'])
                    pr=read(p/'progress.json') if (p/'progress.json').exists() else {}
                    rc=0 if audited(p,m) else 75 if pr.get('pid')==r['pid'] and pr.get('phase')=='resource_interruption' else 1
                if rc is None:continue
                if item['log']:item['log'].close()
                del live[token];append(folder/'events.jsonl',dict(event='worker_exit',rc=rc,worker_wall_seconds=time.time()-item['beg'],**r))
                if rc in [73,75]:
                    cooldown[token]=time.time()+30
                    if rc==75:protections+=1
                elif rc:attention[token]=dict(rc=rc,utc=utc())
            pending=[];cached_budget=300
            try:
                with lock(root/'transfer.lock',shared=True):
                    for t in m['tasks']:
                        key=t['id']
                        if key in done:continue
                        if audited(query_folder(root,t),m):done.add(key);continue
                        previous_result=None
                        for n in range(1,4):
                            sid=stage_id(t,n);vp=verification_folder(root,t,n);pp=stage_folder(root,t,n)
                            if sid not in seen_v and audited(vp,m,True):seen_v.add(sid)
                            if sid in seen_v:
                                previous_result=read(vp/'result.json')
                                remaining=active_after(previous_result,n+1) if n<3 else []
                                if not remaining:
                                    if t['verification_host']==host and finalize_query(root,t,m):done.add(key)
                                    break
                                continue
                            arms,dep=stage_request(root,t,n,m)
                            if not arms:break
                            if sid not in seen_p and audited(pp,m,True):seen_p.add(sid)
                            if sid not in seen_p and host=='remote':
                                if n==t['N'] and cached_budget>0:
                                    from .science import prepare_stage
                                    prepare_stage(t,n,arms,dep,m,pp);seen_p.add(sid);cached_budget-=1
                                elif n!=t['N']:pending.append(('prepare',t,n))
                            if sid in seen_p and t['verification_host']==host:
                                if n==t['N'] and cached_budget>0:
                                    from .science import verify_stage
                                    old_cuda=os.environ.get('CUDA_VISIBLE_DEVICES');os.environ['CUDA_VISIBLE_DEVICES']=''
                                    try:verify_stage(t,n,arms,dep,m,pp,vp)
                                    finally:
                                        if old_cuda is None:os.environ.pop('CUDA_VISIBLE_DEVICES',None)
                                        else:os.environ['CUDA_VISIBLE_DEVICES']=old_cuda
                                    seen_v.add(sid);cached_budget-=1
                                    if finalize_query(root,t,m):done.add(key)
                                else:pending.append(('verify',t,n))
                            break
            except BlockingIOError:pass
            mem=mem_available();gpu=gpu_free() if host=='remote' else None
            resource=dict(MemAvailable_MiB=mem,GPU_free_MiB=gpu)
            busy={c for item in live.values() for c in item['record']['cpu']};free=[c for c in cpus if c not in busy]
            generating=sum(x['record']['mode']=='prepare' for x in live.values())
            pending.sort(key=lambda row:row[0]!='verify')
            for mode,t,n in pending:
                token=f"{mode}/{t['id']}/{n}"
                if not free:break
                if token in live or token in attention or time.time()<cooldown.get(token,0):continue
                if not admit(mode,len(live),generating,mem,gpu,host):continue
                cpu=free.pop(0);stream=(folder/(stage_id(t,n)+'.'+mode+'.log')).open('a');ee=dict(env)
                if mode=='verify':ee['CUDA_VISIBLE_DEVICES']=''
                cmd=['taskset','-c',str(cpu),PYTHON,'-m','verified_horizon_v1.worker',mode,t['id'],str(n),'--host',host,'--root',str(root)]
                proc=subprocess.Popen(cmd,cwd=EXTRA,env=ee,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                record=dict(pid=proc.pid,start=process_start(proc.pid),manifest_id=m['id'],task=t['id'],N=n,mode=mode,cpu=[cpu])
                live[token]=dict(record=record,proc=proc,log=stream,beg=time.time());mem-=1024
                if mode=='prepare':generating+=1;gpu-=1536
                append(folder/'events.jsonl',dict(event='worker_start',**record))
            own_done=sum(t['id'] in done for t in own)
            finished=not live and own_done==len(own) and (host=='local' or len(done)==len(m['tasks']))
            if finished:
                with lock(root/'transfer.lock',blocking=True,shared=True):host_audit(root,m,host)
            state='complete' if finished else 'attention_required' if attention else 'running'
            status=dict(manifest_id=m['id'],utc=utc(),host_role=host,host=socket.gethostname(),state=state,total_queries=5443,
                        prepared_stages=len(seen_p),verified_stages=len(seen_v),complete_queries_observed=len(done),
                        assigned_queries=len(own),own_complete_queries=own_done,active=[x['record'] for x in live.values()],pending=len(pending),
                        attention=attention,protection_interruptions=protections,resources=resource,limits=LIMITS[host])
            atomic(folder/'status.json',status)
            if time.time()-last_sample>=10:append(folder/'resource_samples.jsonl',status);last_sample=time.time()
            if finished:return
            if attention and not live and all(f"{mode}/{t['id']}/{n}" in attention for mode,t,n in pending):return
            time.sleep(1)
def main():
    p=argparse.ArgumentParser();p.add_argument('--host',choices=HOSTS,required=True);p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args()
    try:dispatch(a.host,a.root)
    except BlockingIOError:raise SystemExit(73)
    except Exception:
        folder=a.root/('dispatch_'+a.host);error=dict(utc=utc(),traceback=traceback.format_exc());atomic(folder/'error.json',error)
        prior=read(folder/'status.json') if (folder/'status.json').exists() else {}
        atomic(folder/'status.json',dict(prior,state='attention_required',fatal_error=error,utc=utc()));raise
if __name__=='__main__':main()
