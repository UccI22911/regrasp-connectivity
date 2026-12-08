from __future__ import annotations
import argparse, shlex, subprocess
from .common import *

def ssh(remote,args,timeout=60):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',remote,shlex.join([str(a) for a in args])],check=True,capture_output=True,text=True,timeout=timeout)
def remote_module(remote,module,args,timeout=7200):
    cmd='cd '+shlex.quote(str(EXTRA))+' && '+shlex.join([PYTHON,'-m',module,*map(str,args)])
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',remote,cmd],check=True,capture_output=True,text=True,timeout=timeout)
def rsync(remote,src,dst,receive=False,remote_lock=None):
    assert ':' not in remote and not remote.startswith('-')
    args=['rsync','-a','--delay-updates','--exclude=*.tmp*','--exclude=*.lock','--exclude=__pycache__/']
    if remote_lock:args+=['--rsync-path','flock -x '+shlex.quote(str(remote_lock))+' rsync']
    args += [f'{remote}:{src}' if receive else str(src),str(dst) if receive else f'{remote}:{dst}']
    return subprocess.run(args,check=True,capture_output=True,text=True,timeout=600)
def exists(remote,path,kind='-e'):
    try:ssh(remote,['test',kind,str(path)]);return True
    except subprocess.CalledProcessError as e:
        if e.returncode==1:return False
        raise
def sync_code(remote,root=ROOT):
    root=Path(root);m=validate(root);ssh(remote,['mkdir','-p',str(EXTRA/'verified_horizon_v1'),str(root)])
    if exists(remote,root/'manifest.json'):
        assert json.loads(ssh(remote,['cat',str(root/'manifest.json')]).stdout)['id']==m['id'],'Different remote manifest'
    rsync(remote,str(EXTRA/'verified_horizon_v1')+'/',str(EXTRA/'verified_horizon_v1')+'/')
    rsync(remote,str(root/'manifest.json'),str(root/'manifest.json'))
def sync_once(remote,root=ROOT,smoke=False):
    root=Path(root);m=validate(root)
    with lock(root/'transfer.lock',blocking=True):
        for ns in ['verified_local','queries_local','dispatch_local']:
            p=root/ns
            if p.is_dir():
                ssh(remote,['mkdir','-p',str(p)]);rsync(remote,str(p)+'/',str(p)+'/',remote_lock=root/'transfer.lock')
        if (root/'host_audit_local.json').exists():rsync(remote,str(root/'host_audit_local.json'),str(root/'host_audit_local.json'),remote_lock=root/'transfer.lock')
        for ns in ['prepared','verified_remote','queries_remote','dispatch_remote']+(['smoke/remote'] if smoke else []):
            p=root/ns
            if exists(remote,p,'-d'):p.mkdir(parents=True,exist_ok=True);rsync(remote,str(p)+'/',str(p)+'/',True)
        for name in ['preflight_remote.json','smoke_pass_remote.json','cpu_smoke_remote.json','host_audit_remote.json']:
            if exists(remote,root/name):rsync(remote,str(root/name),str(root/name),True)
    atomic(root/'sync_status.json',dict(manifest_id=m['id'],ok=True,consecutive_failures=0,utc=utc()))
def loop(remote,root=ROOT):
    host_environment('local');root=Path(root);m=validate(root);failures=0
    with lock(root/'sync.lock'):
        while True:
            try:
                sync_once(remote,root);failures=0
                from .summary import summarize
                s=summarize(root)
                if s['complete_queries']==5443 and all((root/f'host_audit_{h}.json').exists() for h in HOSTS):
                    summarize(root,final=True);return
            except Exception as e:
                failures+=1;atomic(root/'sync_status.json',dict(manifest_id=m['id'],ok=False,consecutive_failures=failures,error=repr(e),utc=utc()))
                append(root/'monitor_events.jsonl',dict(event='sync_or_aggregation_error',error=repr(e),consecutive_failures=failures))
            time.sleep(15)
def launch(remote,root=ROOT):
    root=Path(root);m=validate(root)
    for host in HOSTS:
        for kind in ['preflight','smoke_pass']:
            p=root/f'{kind}_{host}.json';v=read(p) if host=='local' else json.loads(ssh(remote,['cat',str(p)]).stdout)
            assert v['manifest_id']==m['id'] and v['passed']
    for host,module,args,suffix in [('remote','dispatch',['--host','remote'],'remote'),('local','dispatch',['--host','local'],'local'),('local','ops',['sync','--remote',remote],'sync')]:
        unit='verified-horizon-v1-'+suffix+'-20261122'
        argv=['systemd-run','--user','--unit='+unit,'--collect','--property=Restart=no','--working-directory='+str(EXTRA),
              '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',PYTHON,'-m','verified_horizon_v1.'+module,*args,'--root',str(root)]
        if host=='remote':ssh(remote,argv)
        else:subprocess.run(argv,check=True)
    atomic(root/'launch.json',dict(manifest_id=m['id'],formal_run_started=True,units=['verified-horizon-v1-'+s+'-20261122' for s in ['local','remote','sync']],utc=utc()))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['sync-code','preflight','smoke','launch','sync','sync-once','status']);p.add_argument('--remote',default='wrs-a6000')
    p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();root=a.root
    if a.action=='sync-code':sync_code(a.remote,root)
    elif a.action in ['preflight','smoke']:
        if a.action=='preflight':
            subprocess.run([PYTHON,'-m','verified_horizon_v1.control','preflight','--host','local','--root',str(root)],cwd=EXTRA,check=True)
        r=remote_module(a.remote,'verified_horizon_v1.control',[a.action,'--host','remote','--root',str(root)])
        (root/(a.action+'_remote.log')).write_text(r.stdout+r.stderr)
        sync_once(a.remote,root,smoke=a.action=='smoke')
        if a.action=='smoke':subprocess.run([PYTHON,'-m','verified_horizon_v1.control','smoke','--host','local','--root',str(root)],cwd=EXTRA,check=True)
    elif a.action=='launch':launch(a.remote,root)
    elif a.action=='sync':loop(a.remote,root)
    elif a.action=='sync-once':sync_once(a.remote,root)
    else:
        for name in ['launch.json','dispatch_local/status.json','dispatch_remote/status.json','sync_status.json','summary.json','completion.json']:
            if (root/name).exists():
                v=read(root/name)
                if name=='summary.json':v={k:x for k,x in v.items() if k not in ['rows','host_work']}
                print(name,json.dumps(v,ensure_ascii=False))
if __name__=='__main__':main()
