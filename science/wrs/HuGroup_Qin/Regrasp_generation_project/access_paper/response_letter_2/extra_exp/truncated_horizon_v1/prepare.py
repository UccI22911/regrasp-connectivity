"""Freeze all original fixed-N2/N3 queries without resampling."""
from __future__ import annotations
import argparse,collections,copy,shutil
from .common import *

def assignment(tasks):
    groups=collections.defaultdict(list)
    for t in tasks:groups[t['object'],t['N']].append(t)
    owners={};offset=0
    for group in groups.values():
        for i,t in enumerate(sorted(group,key=lambda t:t['query'])):owners[t['id']]=HOSTS[(offset+i)%2]
        offset+=len(group)
    return owners

def prepare(root=ROOT,freeze=False):
    root=Path(root);old=reference_manifest();selected=[t for t in old['tasks'] if t['N'] in (2,3)]
    assert collections.Counter(t['N'] for t in selected)=={2:627,3:58}
    owners=assignment(selected)
    plan=dict(queries=685,new_generation_groups=685,horizons=[2,3],queries_by_N={'2':627,'3':58},
              common_ranking='ordinary Jseq',top_k=50,reference_arms=['sum','reg','smax'],
              verification_queries_by_host=dict(collections.Counter(owners.values())),generation_host='remote',formal_run_started=False)
    if not freeze:return plan
    if (root/'manifest.json').exists():raise RuntimeError('Manifest exists, refusing overwrite')
    sources=dict(old['sources']);inputs=dict(old['inputs'])
    for pkg in ['generation_controls_v1','truncated_horizon_v1']:
        for p in (EXTRA/pkg).iterdir():
            if p.suffix in ['.py','.md']:sources[str(p.resolve())]=digest(p)
    for p,h in {**sources,**inputs}.items():assert digest(p)==h,p
    core={};origins={}
    for name in ['manifest.json','summary.json','analysis.json','decision.json','completion.json']:
        src=REF/name;dst=root/'reference_cache'/REF.name/name
        dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        assert digest(src)==digest(dst);core[str(dst)]=digest(dst);origins[str(dst)]=str(src)
    tasks=[]
    for original in selected:
        t=copy.deepcopy(original);t.pop('host',None);t['verification_host']=owners[t['id']];t['reference_task_id']=original['id']
        p=REF/'tasks'/t['id'];artifacts=read(p/'artifact_hashes.json');c=read(p/'complete.json')
        assert c['manifest_id']==REF_ID and c['passed'] and c['artifact_sha256']==digest(p/'artifact_hashes.json')
        names=['sum.npz','reg.npz','smax.npz','generated.json','result.json','complete.json','artifact_hashes.json']
        t['reference']=files_record(p,names)
        assert artifacts['manifest_id']==REF_ID
        for name in names[:5]:assert t['reference'][name]==artifacts['files'][name]
        tasks.append(t)
    m=dict(version=VERSION,created_utc=utc(),reference_manifest_id=REF_ID,reference_core=core,reference_copy_origins=origins,
           sources=sources,inputs=inputs,objects=old['objects'],tasks=tasks,limits=LIMITS,plan=plan,
           protocol=dict(reference=old['protocol'],horizons=[2,3],B=1000,updates=10,initialization_seed=0,langevin_seed=42,
             objective='frozen Jseq_h per-edge branch',ranking='ordinary Jseq',top_k=50,
             threshold='same frozen object h input as reference',empty_active_set='constant zero cost and gradient',
             batch_mean_gradient=True,yaw='native modulo 2pi',generation_host='remote'))
    m['id']=identity(m);root.mkdir(parents=True,exist_ok=True)
    for p,h in sources.items():
        dst=root/'source_snapshots'/h/Path(p).name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
    atomic(root/'manifest.json',m);return dict(plan,manifest_id=m['id'])

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--plan',action='store_true');g.add_argument('--freeze',action='store_true')
    p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();print(json.dumps(prepare(a.root,a.freeze),indent=2))
if __name__=='__main__':main()
