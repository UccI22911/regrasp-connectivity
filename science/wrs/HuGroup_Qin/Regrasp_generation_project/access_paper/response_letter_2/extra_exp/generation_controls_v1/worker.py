from __future__ import annotations
import argparse, os, sys, traceback
from pathlib import Path
from .common import *

def run(mode,key,host,root=ROOT,scope='formal'):
    root=Path(root);m=validate(root);t=task_by_id(m,key)
    assert host in HOSTS
    if mode=='prepare':assert host=='remote'
    if mode=='verify' and scope=='formal':assert t['verification_host']==host
    base=root if scope=='formal' else root/'smoke'/host
    folder=base/('prepared' if mode=='prepare' else 'verified_'+host)/key
    prepared=base/'prepared'/key if scope!='formal' and host=='remote' else root/'prepared'/key
    folder.mkdir(parents=True,exist_ok=True)
    if audited(folder,m,deep=True):return
    live_base=root if scope=='formal' else root/'smoke'/host
    live=live_base/f'live_{host}'/(key+'.'+mode+'.json')
    try:
        with lock(folder/'worker.lock'):
            if audited(folder,m,deep=True):return
            atomic(live,dict(pid=os.getpid(),start=process_start(os.getpid()),manifest_id=m['id'],task=key,mode=mode,scope=scope,cpu=sorted(os.sched_getaffinity(0)),utc=utc()))
            from .science import prepare_task,verify_task
            if mode=='prepare':prepare_task(t,m,folder)
            else:verify_task(t,m,prepared,folder,smoke=scope!='formal')
    except ResourceStop as error:
        progress(folder,'resource_interruption',manifest_id=m['id'],reason=str(error));raise SystemExit(75)
    except BlockingIOError:
        raise SystemExit(73)
    except Exception as error:
        # CUDA OOM is a resource interruption. Other failures require attention.
        if type(error).__name__=='OutOfMemoryError':
            progress(folder,'resource_interruption',manifest_id=m['id'],reason=repr(error));raise SystemExit(75)
        atomic(folder/'error.json',dict(manifest_id=m['id'],pid=os.getpid(),utc=utc(),error=repr(error),traceback=traceback.format_exc()))
        raise
    finally:
        if live.exists() and read(live).get('pid')==os.getpid():live.unlink()
    progress(folder,'complete',manifest_id=m['id'])

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','verify']);p.add_argument('task');p.add_argument('--host',choices=HOSTS,required=True)
    p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--scope',choices=['formal','smoke'],default='formal');a=p.parse_args()
    if a.mode=='verify':assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    run(a.mode,a.task,a.host,a.root,a.scope)
if __name__=='__main__':main()
