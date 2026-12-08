"""Isolated real-code diagnostics, never a formal cohort or launch permit."""
from __future__ import annotations
import argparse, copy, os
from pathlib import Path
from .common import *

def manifest(output):
    output=Path(output).resolve()
    assert (EXTRA/'reports').resolve() in output.parents,'Diagnostics must stay under extra_exp/reports'
    filename=output/'code_smoke_manifest.json'
    if filename.exists():
        m=read(filename);assert m['id']==identity({k:v for k,v in m.items() if k!='id'})
        for path,sha in m['sources'].items():assert digest(path)==sha,path
        return m
    old=reference_manifest();sources=dict(old['sources'])
    for path,sha in sources.items():assert digest(path)==sha,path
    for path in Path(__file__).parent.iterdir():
        if path.suffix in ['.py','.md']:sources[str(path.resolve())]=digest(path)
    tasks=[]
    for obj,n in [('bottle',1),('cracker_box',1),('bottle',2),('bottle',3)]:
        t=copy.deepcopy(next(t for t in old['tasks'] if t['object']==obj and t['N']==n));p=REF/'tasks'/t['id']
        t['verification_host']='local'
        t['reference']=files_record(p,['sum.npz','reg.npz','generated.json','result.json','artifact_hashes.json','complete.json'])
        tasks.append(t)
    m=dict(version=VERSION,scope='isolated code smoke only',formal_results_counted=False,reference_manifest_id=REF_ID,sources=sources,tasks=tasks,created_utc=utc())
    m['id']=identity(m);atomic(filename,m);return m

def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['prepare','verify']);p.add_argument('--host',choices=HOSTS,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    host_environment(a.host)
    if a.phase=='verify':os.environ['CUDA_VISIBLE_DEVICES']=''
    m=manifest(a.output)
    from .science import prepare_task,verify_task
    replays=[]
    if a.phase=='prepare':
        assert a.host=='remote'
        from .control import replay_reference
        for t in m['tasks'][:2]:
            print('REPLAY',t['id'],flush=True);replays.append(replay_reference(t,m))
    for t in m['tasks']:
        print('SMOKE',a.phase,a.host,t['id'],flush=True)
        prepared=a.output/'prepared'/t['id']
        target=prepared if a.phase=='prepare' else a.output/('verified_'+a.host)/t['id']
        if not audited(target,m,deep=True):
            if a.phase=='prepare':prepare_task(t,m,target)
            else:verify_task(t,m,prepared,target,smoke=True)
        assert audited(target,m,deep=True)
    atomic(a.output/f'code_smoke_{a.host}_{a.phase}.json',dict(manifest_id=m['id'],passed=True,queries=len(m['tasks']),reference_replays=replays,formal_results_counted=False,utc=utc()))
if __name__=='__main__':main()
