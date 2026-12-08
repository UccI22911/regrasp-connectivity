"""Freeze the exact N1 subset and both immutable reference experiments."""
from __future__ import annotations
import argparse, collections, copy, json, shutil
from pathlib import Path
from .common import *

def assignment(tasks):
    groups=collections.defaultdict(list)
    for t in tasks:groups[t['object']].append(t)
    return {t['id']:HOSTS[i%2] for rr in groups.values()
            for i,t in enumerate(sorted(rr,key=lambda t:t['query']))}

def prepare(root=ROOT,freeze=False):
    root=Path(root);old=reference_manifest();selected=[t for t in old['tasks'] if t['N']==1]
    assert len(selected)==4758
    owners=assignment(selected)
    plan=dict(queries=4758,new_generation_groups=4758,common_ranking='ordinary Jseq',top_k=50,
              N=1,reference_arms=['sum','reg','grad','noise','initial'],
              verification_queries_by_host=dict(collections.Counter(owners.values())),generation_host='remote',
              formal_run_started=False)
    if not freeze:return plan
    if (root/'manifest.json').exists():raise RuntimeError('Manifest exists, refusing overwrite')
    from generation_controls_v1.common import validate as validate_controls
    from generation_controls_v1.summary import completed_summary
    controls=validate_controls(CONTROL_REF,full=True)
    assert controls['id']==CONTROL_REF_ID
    completed_summary(CONTROL_REF,controls,deep=True)
    control_tasks={t['id']:t for t in controls['tasks']}
    sources=dict(old['sources']);sources.update(controls['sources'])
    for path,sha in sources.items():assert digest(path)==sha,path
    inputs=dict(old['inputs'])
    for path,sha in inputs.items():assert digest(path)==sha,path
    for p in sorted(Path(__file__).parent.iterdir()):
        if p.suffix in ['.py','.md']:sources[str(p.resolve())]=digest(p)
    core={}
    origins={}
    for base in [REF,CONTROL_REF]:
        for name in ['manifest.json','summary.json','analysis.json','decision.json','completion.json']:
            src=base/name;dst=root/'reference_cache'/base.name/name
            dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
            assert digest(src)==digest(dst)
            core[str(dst)]=digest(dst);origins[str(dst)]=str(src)
    tasks=[]
    for original in selected:
        t=copy.deepcopy(original);t.pop('host',None);t['verification_host']=owners[t['id']]
        t['reference_task_id']=original['id'];p=REF/'tasks'/t['id']
        artifacts=read(p/'artifact_hashes.json');c=read(p/'complete.json')
        assert c['manifest_id']==REF_ID and c['artifact_sha256']==digest(p/'artifact_hashes.json')
        names=['sum.npz','reg.npz','generated.json','result.json','complete.json','artifact_hashes.json']
        t['reference']=files_record(p,names)
        for name in names[:4]:assert t['reference'][name]==artifacts['files'][name]
        ct=control_tasks[t['id']];cp=CONTROL_REF/('verified_'+ct['verification_host'])/t['id']
        cached=root/'reference_cache'/'controls'/t['id'];cached.mkdir(parents=True,exist_ok=True)
        t['controls_reference']={}
        for name in ['result.json','checks.json','complete.json','artifact_hashes.json','prepared.json']:
            src=CONTROL_REF/'prepared'/t['id']/'prepared.json' if name=='prepared.json' else cp/name
            dst=cached/name;shutil.copy2(src,dst);assert digest(src)==digest(dst)
            t['controls_reference'][str(dst)]=digest(dst);origins[str(dst)]=str(src)
        t['controls_result_path']=str(cached/'result.json')
        t['controls_prepared_path']=str(cached/'prepared.json')
        tasks.append(t)
    m=dict(version=VERSION,created_utc=utc(),reference_manifest_id=REF_ID,
           controls_reference_manifest_id=CONTROL_REF_ID,reference_core=core,reference_copy_origins=origins,
           sources=sources,inputs=inputs,objects=old['objects'],tasks=tasks,limits=LIMITS,plan=plan,
           protocol=dict(reference=old['protocol'],N=1,B=1000,updates=10,initialization_seed=0,langevin_seed=42,
                         objective='frozen Jseq_h per-edge branch',ranking='ordinary Jseq',top_k=50,
                         threshold='same frozen object h input as reference',empty_active_set='constant zero cost and gradient',
                         batch_mean_gradient=True,yaw='native modulo 2pi',generation_host='remote'))
    m['id']=identity(m);root.mkdir(parents=True,exist_ok=True)
    for p,sha in sources.items():
        dst=root/'source_snapshots'/sha/Path(p).name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    atomic(root/'manifest.json',m)
    return dict(plan,manifest_id=m['id'])

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--plan',action='store_true');g.add_argument('--freeze',action='store_true')
    p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();print(json.dumps(prepare(a.root,a.freeze),indent=2))
if __name__=='__main__':main()
