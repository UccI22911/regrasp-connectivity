"""Explicit operational commands. Launch never runs as an import side effect."""
from __future__ import annotations
import argparse, os, shlex, subprocess, time
from pathlib import Path
from .common import *

def ssh(remote,args,timeout=60):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',remote,shlex.join([str(x) for x in args])],check=True,text=True,timeout=timeout,capture_output=True)
def remote_module(remote,module,args,timeout=60):
    # Only a shell-quoted cd followed by a fully shell-quoted argv is sent.
    cmd='cd '+shlex.quote(str(EXTRA))+' && '+shlex.join([PYTHON,'-m',module,*map(str,args)])
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10',remote,cmd],check=True,text=True,timeout=timeout,capture_output=True)
def rsync(remote,src,dst,from_remote=False):
    assert ':' not in remote and not remote.startswith('-')
    source=f'{remote}:{src}' if from_remote else str(src)
    target=str(dst) if from_remote else f'{remote}:{dst}'
    return subprocess.run(['rsync','-a','--delay-updates','--exclude=*.tmp*','--exclude=*.lock','--exclude=__pycache__/',source,target],check=True,timeout=300,capture_output=True,text=True)

def sync_code(remote,root=ROOT):
    root=Path(root);m=validate(root)
    ssh(remote,['mkdir','-p',str(EXTRA/'truncated_horizon_v1'),str(root)])
    try:
        existing=__import__('json').loads(ssh(remote,['cat',str(root/'manifest.json')]).stdout)
        assert existing['id']==m['id'],'Refusing to replace a different remote manifest'
    except subprocess.CalledProcessError as e:
        if e.returncode!=1:raise
    rsync(remote,str(EXTRA/'truncated_horizon_v1')+'/',str(EXTRA/'truncated_horizon_v1')+'/')
    rsync(remote,str(root/'manifest.json'),str(root/'manifest.json'))
    rsync(remote,str(root/'reference_cache')+'/',str(root/'reference_cache')+'/')
    # Reference core, models and scientific dependencies must already match.
    # They are never overwritten by this command.
    return m

def pull_once(remote,root=ROOT):
    root=Path(root);m=validate(root)
    # Readers must not inspect a completion marker midway through sibling renames.
    with lock(root/'transfer.lock',blocking=True):
        _pull_files(remote,root)
    atomic(root/'pull_status.json',dict(manifest_id=m['id'],ok=True,utc=utc()))

def _pull_files(remote,root):
    for namespace in ['prepared','verified_remote','dispatch_remote','smoke/remote']:
        (root/namespace).mkdir(parents=True,exist_ok=True)
        try:ssh(remote,['test','-d',str(root/namespace)])
        except subprocess.CalledProcessError as e:
            if e.returncode==1:continue
            raise
        rsync(remote,str(root/namespace)+'/',str(root/namespace)+'/',True)
    for name in ['preflight_remote.json','smoke_pass_remote.json','cpu_smoke_remote.json','host_audit_remote.json']:
        try:ssh(remote,['test','-f',str(root/name)])
        except subprocess.CalledProcessError as e:
            if e.returncode==1:continue
            raise
        rsync(remote,str(root/name),str(root/name),True)

def pull_loop(remote,root=ROOT):
    root=Path(root);m=validate(root)
    with lock(root/'pull.lock'):
        while True:
            try:
                pull_once(remote,root)
                if (root/'host_audit_remote.json').exists() and (root/'host_audit_local.json').exists():
                    from .summary import summarize
                    if summarize(root)['complete_queries']==len(m['tasks']):
                        summarize(root,final=True);return
            except Exception as e:
                atomic(root/'pull_status.json',dict(manifest_id=m['id'],ok=False,error=repr(e),utc=utc()))
            time.sleep(15)

def launch(remote,root=ROOT):
    root=Path(root);m=validate(root)
    # Launch requires the remote passes read from the actual remote filesystem.
    for host in HOSTS:
        for kind in ['preflight','smoke_pass']:
            name=f'{kind}_{host}.json'
            value=read(root/name) if host=='local' else __import__('json').loads(ssh(remote,['cat',str(root/name)]).stdout)
            assert value['manifest_id']==m['id'] and value['passed'],name
    commands=[('remote','dispatch',['--host','remote']),('local','dispatch',['--host','local']),('local','ops',['pull','--remote',remote])]
    for host,module,args in commands:
        suffix='pull' if module=='ops' else host
        unit='truncated-horizon-v1-'+suffix+'-20261123'
        argv=['systemd-run','--user','--unit='+unit,'--collect','--property=Restart=no','--working-directory='+str(EXTRA),
              '--setenv=OMP_NUM_THREADS=1','--setenv=OPENBLAS_NUM_THREADS=1','--setenv=MKL_NUM_THREADS=1',PYTHON,'-m','truncated_horizon_v1.'+module,*args,'--root',str(root)]
        if host=='remote':ssh(remote,argv)
        else:subprocess.run(argv,check=True)
    atomic(root/'launch.json',dict(manifest_id=m['id'],formal_run_started=True,services=['truncated-horizon-v1-'+s+'-20261123' for s in ['remote','local','pull']],utc=utc()))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['sync-code','preflight','smoke','launch','pull','pull-once','status']);p.add_argument('--remote',default='wrs-a6000');p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args()
    if a.action=='sync-code':sync_code(a.remote,a.root)
    elif a.action in ['preflight','smoke']:
        env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
        if a.action=='preflight':
            subprocess.run([PYTHON,'-m','truncated_horizon_v1.control','preflight','--host','local','--root',str(a.root)],cwd=EXTRA,env=env,check=True)
        result=remote_module(a.remote,'truncated_horizon_v1.control',[a.action,'--host','remote','--root',str(a.root)],timeout=7200)
        (a.root/(a.action+'_remote.log')).write_text(result.stdout+result.stderr)
        pull_once(a.remote,a.root)
        if a.action=='smoke':
            subprocess.run([PYTHON,'-m','truncated_horizon_v1.control','smoke','--host','local','--root',str(a.root)],cwd=EXTRA,env=env,check=True)
    elif a.action=='launch':launch(a.remote,a.root)
    elif a.action=='pull':
        host_environment('local');pull_loop(a.remote,a.root)
    elif a.action=='pull-once':pull_once(a.remote,a.root)
    else:
        for name in ['dispatch_local/status.json','dispatch_remote/status.json','pull_status.json','summary.json','completion.json']:
            path=a.root/name
            if path.exists():
                value=read(path)
                if name=='summary.json':value={k:v for k,v in value.items() if k not in ['rows','host_work']}
                print(name,__import__('json').dumps(value,ensure_ascii=False))
if __name__=='__main__':main()
