"""Bounded dual-host pipeline. Never controls any older service or worker."""
from __future__ import annotations
import argparse, os, socket, subprocess, time, traceback
from pathlib import Path
from .common import *

def needs_gpu(mode): return mode=='prepare'
def admit(mode,active,generating,mem,gpu,host):
    limit=LIMITS[host]
    return (active<limit['workers'] and mem>=13312 and
            (not needs_gpu(mode) or (host=='remote' and generating<limit['gpu_workers'] and gpu is not None and gpu>=5632)))

def alive(record,root):
    pid=record['pid']
    if process_start(pid)!=record['start']:return False
    try:
        state=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
        cmd=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ').decode()
    except FileNotFoundError:return False
    return state not in ('Z','X') and 'generation_controls_v1.worker' in cmd and str(root) in cmd

def discover_workers(root,host,m):
    """Recover even a child whose parent died before its live JSON was written."""
    tasks={t['id']:t for t in m['tasks']};root=Path(root).resolve()
    for p in Path('/proc').iterdir():
        if not p.name.isdigit():continue
        try:
            argv=(p/'cmdline').read_bytes().decode(errors='surrogateescape').strip('\0').split('\0')
            index=argv.index('generation_controls_v1.worker')
            if index<1 or argv[index-1]!='-m':continue
            args=argv[index+1:];mode,key=args[:2]
            if mode not in ['prepare','verify'] or key not in tasks:continue
            if Path(args[args.index('--root')+1]).resolve()!=root:continue
            if args[args.index('--host')+1]!=host:continue
            if '--scope' in args and args[args.index('--scope')+1]!='formal':continue
            if mode=='prepare':assert host=='remote'
            else:assert tasks[key]['verification_host']==host
            pid=int(p.name);start=process_start(pid)
            record=dict(pid=pid,start=start,manifest_id=m['id'],task=key,mode=mode,scope='formal',cpu=sorted(os.sched_getaffinity(pid)))
            if start is not None and alive(record,root):yield record
        except (FileNotFoundError,ProcessLookupError,PermissionError,ValueError,IndexError):continue

def adopted_returncode(record,root,host,m):
    if alive(record,root):return None
    output=output_path(root,host,record['mode'],record['task'])
    if audited(output,m):return 0
    path=output/'progress.json'
    if path.exists():
        p=read(path)
        if p.get('manifest_id')==m['id'] and p.get('pid')==record['pid'] and p.get('phase')=='resource_interruption':return 75
    return 1

def scan_ready(root,m,own,done_prepare,done_verify):
    # While rsync is renaming files, continue scheduling already audited work.
    try:
        with lock(root/'transfer.lock',shared=True):
            for t in m['tasks']:
                key=t['id']
                if key not in done_prepare and audited(root/'prepared'/key,m,deep=True):done_prepare.add(key)
            for t in own:
                key=t['id']
                if key not in done_verify and audited(root/('verified_'+t['verification_host'])/key,m,deep=True):done_verify.add(key)
    except BlockingIOError:return

def output_path(root,host,mode,key):
    return root/('prepared' if mode=='prepare' else 'verified_'+host)/key

def host_audit(root,m,host):
    paths={};count=0
    for t in m['tasks']:
        folders=[]
        if host=='remote':folders.append(root/'prepared'/t['id'])
        if t['verification_host']==host:folders.append(root/('verified_'+host)/t['id'])
        for p in folders:
            assert audited(p,m,deep=True),(host,p)
            paths[str(p.relative_to(root))+'/complete.json']=digest(p/'complete.json');count+=1
    atomic(root/f'host_audit_{host}.json',dict(manifest_id=m['id'],host=socket.gethostname(),host_role=host,all_paths_sha_pass=True,
           completed_folders=count,completion_sha256=paths,utc=utc()))
    validate_host_audit(root,m,host)

def dispatch(host,root=ROOT):
    root=Path(root);m=validate(root)
    for name in [f'preflight_{host}.json',f'smoke_pass_{host}.json']:
        p=read(root/name);assert p['manifest_id']==m['id'] and p['passed'],name
    folder=root/('dispatch_'+host);folder.mkdir(parents=True,exist_ok=True)
    cpus=[c for c in LIMITS[host]['cpus'] if c in os.sched_getaffinity(0)]
    assert cpus
    os.sched_setaffinity(0,set(cpus))
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',MPLCONFIGDIR='/tmp/generation_controls_mpl')
    own=[t for t in m['tasks'] if t['verification_host']==host]
    live={};done_prepare=set();done_verify=set();attention={};cooldown={};protections=0
    previous_status=read(folder/'status.json') if (folder/'status.json').exists() else {}
    assert not previous_status or previous_status['manifest_id']==m['id']
    attention.update(previous_status.get('attention',{}));protections=previous_status.get('protection_interruptions',0)
    with lock(folder/'dispatch.lock'):
        while True:
            # Inspect OS argv as well as the child-written record. This closes
            # the Popen-to-record gap after a dispatch-process interruption.
            for r in discover_workers(root,host,m):
                token=r['mode']+'/'+r['task'];assert set(r['cpu'])<=set(cpus)
                if token in live:
                    assert live[token]['record']['pid']==r['pid'],('Duplicate worker',token)
                    continue
                live[token]=dict(record=r,proc=None,log=None,beg=time.time())
                append(folder/'events.jsonl',dict(event='worker_adopted',**r))
            for token,item in list(live.items()):
                r=item['record'];proc=item['proc']
                rc=proc.poll() if proc is not None else adopted_returncode(r,root,host,m)
                if rc is None:continue
                if item['log'] is not None:item['log'].close()
                del live[token]
                append(folder/'events.jsonl',dict(event='worker_exit',task=r['task'],mode=r['mode'],pid=r['pid'],rc=rc,worker_wall_seconds=time.time()-item['beg']))
                if rc==75:protections+=1;cooldown[token]=time.time()+30
                elif rc==73:cooldown[token]=time.time()+5
                elif rc:attention[token]=dict(rc=rc,error_path=str(output_path(root,host,r['mode'],r['task'])/'error.json'))
            scan_ready(root,m,own,done_prepare,done_verify)
            used=set(c for x in live.values() for c in x['record']['cpu'])
            free=[c for c in cpus if c not in used]
            mem=mem_available();gpu=gpu_free() if host=='remote' else None
            resource=dict(utc=utc(),mem_available_mib=mem,gpu_free_mib=gpu)
            generating=sum(x['record']['mode']=='prepare' for x in live.values())
            pending=[('verify',t) for t in own if t['id'] in done_prepare and t['id'] not in done_verify]
            if host=='remote':pending += [('prepare',t) for t in m['tasks'] if t['id'] not in done_prepare]
            for mode,t in pending:
                token=mode+'/'+t['id']
                if not free:break
                if token in live or token in attention or time.time()<cooldown.get(token,0):continue
                if not admit(mode,len(live),generating,mem,gpu,host):continue
                cpu=free.pop(0);stream=(folder/(t['id']+'.'+mode+'.log')).open('a')
                ee=dict(env)
                if mode=='verify':ee['CUDA_VISIBLE_DEVICES']=''
                cmd=['taskset','-c',str(cpu),PYTHON,'-m','generation_controls_v1.worker',mode,t['id'],'--host',host,'--root',str(root)]
                proc=subprocess.Popen(cmd,cwd=EXTRA,env=ee,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
                record=dict(pid=proc.pid,start=process_start(proc.pid),manifest_id=m['id'],task=t['id'],mode=mode,scope='formal',cpu=[cpu])
                live[token]=dict(record=record,proc=proc,log=stream,beg=time.time())
                mem-=1024
                if mode=='prepare':generating+=1;gpu-=1536
                append(folder/'events.jsonl',dict(event='worker_start',**record))
            finished=(not live and len(done_verify)==len(own) and (host=='local' or len(done_prepare)==len(m['tasks'])))
            if finished:
                with lock(root/'transfer.lock',blocking=True,shared=True):host_audit(root,m,host)
            state='complete' if finished else 'attention_required' if not live and attention and all(mode+'/'+t['id'] in attention for mode,t in pending) else 'running'
            status=dict(manifest_id=m['id'],utc=utc(),host=socket.gethostname(),host_role=host,state=state,prepared=len(done_prepare),total_queries=len(m['tasks']),
                        assigned_verification_queries=len(own),verified=len(done_verify),active=[x['record'] for x in live.values()],attention=attention,
                        protection_interruptions=protections,resources=resource,limits=LIMITS[host])
            atomic(folder/'status.json',status);append(folder/'resource_samples.jsonl',status)
            if finished:return
            if state=='attention_required':return
            time.sleep(1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--host',choices=HOSTS,required=True);p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args()
    try:dispatch(a.host,a.root)
    except BlockingIOError:raise SystemExit(73)
    except Exception:
        error=dict(utc=utc(),traceback=traceback.format_exc())
        folder=a.root/('dispatch_'+a.host)
        atomic(folder/'error.json',error)
        previous=read(folder/'status.json') if (folder/'status.json').exists() else {}
        atomic(folder/'status.json',dict(previous,state='attention_required',fatal_error=error,utc=utc()))
        raise
if __name__=='__main__':main()
