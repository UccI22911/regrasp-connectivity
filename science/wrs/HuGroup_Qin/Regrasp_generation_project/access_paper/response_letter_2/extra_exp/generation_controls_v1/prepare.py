"""Freeze a new manifest without touching any reference experiment."""
from __future__ import annotations
import argparse, collections, copy, json, shutil
from pathlib import Path
from .common import *

def assignment(tasks):
    groups=collections.defaultdict(list)
    for t in tasks:groups[(t['object'],t['N'])].append(t)
    out={}
    for rows in groups.values():
        for i,t in enumerate(sorted(rows,key=lambda x:x['query'])):out[t['id']]=HOSTS[i%2]
    return out

def prepare(root=ROOT,freeze=False):
    root=Path(root);old=reference_manifest();owners=assignment(old['tasks'])
    plan=dict(queries=len(old['tasks']),control_queries=sum(t['N']==1 for t in old['tasks']),new_optimization_groups=9516,initial_reevaluations=4758,new_cross_ranking_groups=10886,
              verification_queries_by_host=dict(collections.Counter(owners.values())),generation_host='remote',formal_run_started=False)
    if not freeze:return plan
    if (root/'manifest.json').exists():raise RuntimeError('Manifest already exists; refusing overwrite')
    sources=dict(old['sources'])
    for path,sha in sources.items():assert digest(path)==sha,path
    inputs=dict(old['inputs'])
    for path,sha in inputs.items():assert digest(path)==sha,path
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.suffix in ['.py','.md']:sources[str(path.resolve())]=digest(path)
    core={str(REF/name):digest(REF/name) for name in ['manifest.json','summary.json','analysis.json','decision.json','completion.json']}
    assert read(REF/'local_receive_audit.json')['all_5443_task_paths_sha_pass']
    tasks=[]
    for original in old['tasks']:
        t=copy.deepcopy(original);t.pop('host',None)
        t['verification_host']=owners[t['id']]
        t['reference_task_id']=original['id']
        p=REF/'tasks'/t['id'];c=read(p/'complete.json');a=read(p/'artifact_hashes.json')
        assert c['manifest_id']==old['id'] and c['artifact_sha256']==digest(p/'artifact_hashes.json')
        assert c['result_sha256']==digest(p/'result.json')
        names=['sum.npz','reg.npz','generated.json','result.json']
        for name in names:assert digest(p/name)==a['files'][name],(t['id'],name)
        t['reference']={name:a['files'][name] for name in names}
        t['reference'].update(files_record(p,['complete.json','artifact_hashes.json']))
        tasks.append(t)
    assert len(tasks)==5443 and sum(t['N']==1 for t in tasks)==4758
    m=dict(version=VERSION,created_utc=utc(),reference_manifest_id=old['id'],reference_core=core,reference_receive_audit_sha256=digest(REF/'local_receive_audit.json'),sources=sources,inputs=inputs,objects=list(old['objects']),tasks=tasks,
           protocol=dict(reference=old['protocol'],controls_N1=['grad','noise','initial'],cross_generators=['sum','reg'],cross_selectors=['sum','reg'],top_k=50,
                         initialization_seed=0,langevin_seed=42,batch_mean_gradient=True,yaw='native modulo 2pi',generation_host='remote',verification_assignment='alternate sorted query IDs within object/N',reference_result_immutable=True),limits=LIMITS,plan=plan)
    m['id']=identity(m);root.mkdir(parents=True,exist_ok=True)
    for path,sha in sources.items():
        target=root/'source_snapshots'/sha/Path(path).name
        target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,target)
    atomic(root/'manifest.json',m)
    return dict(plan,manifest_id=m['id'])

def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--plan',action='store_true');g.add_argument('--freeze',action='store_true')
    p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args()
    print(json.dumps(prepare(a.root,a.freeze),indent=2))
if __name__=='__main__':main()
