from __future__ import annotations
import argparse, traceback
from .common import *

def run(mode,key,n,host,root=ROOT):
    root=Path(root);m=validate(root);t=lookup(m,key)
    if mode=='prepare':assert host=='remote'
    else:assert t['verification_host']==host and os.environ.get('CUDA_VISIBLE_DEVICES')==''
    folder=stage_folder(root,t,n) if mode=='prepare' else verification_folder(root,t,n)
    folder.mkdir(parents=True,exist_ok=True)
    try:
        with lock(folder/'worker.lock'):
            if audited(folder,m,True):return
            arms,previous=stage_request(root,t,n,m);assert arms,'No failed predecessor authorizes this stage'
            progress(folder,'start',manifest_id=m['id'],task=key,N=n,mode=mode,active_arms=arms)
            from .science import prepare_stage,verify_stage
            if mode=='prepare':prepare_stage(t,n,arms,previous,m,folder)
            else:verify_stage(t,n,arms,previous,m,stage_folder(root,t,n),folder)
            progress(folder,'complete',manifest_id=m['id'],task=key,N=n,mode=mode)
    except ResourceStop as e:
        progress(folder,'resource_interruption',manifest_id=m['id'],reason=str(e));raise SystemExit(75)
    except BlockingIOError:raise SystemExit(73)
    except Exception as e:
        if type(e).__name__=='OutOfMemoryError':
            progress(folder,'resource_interruption',manifest_id=m['id'],reason=repr(e));raise SystemExit(75)
        atomic(folder/'error.json',dict(manifest_id=m['id'],error=repr(e),traceback=traceback.format_exc(),utc=utc()));raise
def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['prepare','verify']);p.add_argument('task');p.add_argument('N',type=int,choices=[1,2,3])
    p.add_argument('--host',choices=HOSTS,required=True);p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args()
    host_environment(a.host);run(a.mode,a.task,a.N,a.host,a.root)
if __name__=='__main__':main()
