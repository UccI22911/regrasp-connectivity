from __future__ import annotations
import argparse, collections, copy, json, shutil
from pathlib import Path
from .common import *

def prepare(root=ROOT,freeze=False):
    root=Path(root);old=reference_manifest();groups=collections.defaultdict(list)
    for t in old['tasks']:groups[(t['object'],t['N'])].append(t)
    owners={t['id']:HOSTS[i%2] for rows in groups.values() for i,t in enumerate(sorted(rows,key=lambda r:r['query']))}
    plan=dict(queries=5443,method_queries=16329,arms=list(ARMS),N_start=1,N_max=3,
              registered_N1=4758,registered_N2=627,registered_N3=58,
              verification_queries_by_host=dict(collections.Counter(owners.values())),
              initially_missing_N1_queries=685,initially_missing_N1_method_stages=2055,
              additional_stages='only after an actual failed previous-N analytical top50',formal_run_started=False)
    if not freeze:return plan
    assert not (root/'manifest.json').exists(),'Refuse overwrite'
    sources=dict(old['sources']);inputs=dict(old['inputs'])
    for path,sha in {**sources,**inputs}.items():assert digest(path)==sha,path
    for p in Path(__file__).parent.iterdir():
        if p.suffix in ['.py','.md']:sources[str(p.resolve())]=digest(p)
    tasks=[]
    for original in old['tasks']:
        t=copy.deepcopy(original);t.pop('host',None);t['verification_host']=owners[t['id']]
        p=REF/'tasks'/t['id'];a=read(p/'artifact_hashes.json');c=read(p/'complete.json')
        assert c['manifest_id']==REF_ID and c['artifact_sha256']==digest(p/'artifact_hashes.json')
        assert c['result_sha256']==digest(p/'result.json')
        t['reference']=dict(a['files'])
        for name,sha in t['reference'].items():assert digest(p/name)==sha,(t['id'],name)
        t['reference'].update({n:digest(p/n) for n in ['artifact_hashes.json','complete.json']})
        tasks.append(t)
    m=dict(version=VERSION,created_utc=utc(),reference_manifest_id=REF_ID,sources=sources,inputs=inputs,tasks=tasks,objects=old['objects'],
           reference_core={str(REF/n):digest(REF/n) for n in ['manifest.json','summary.json','analysis.json','decision.json','completion.json']},
           reference_receive_audit_sha256=digest(REF/'local_receive_audit.json'),
           protocol=dict(reference_science=old['protocol'],arms=list(ARMS),h_used_for_decision=False,graph_N_used_for_decision=False,
                         N_start=1,N_max=3,verify_all_top50=True,selector='common ordinary J_seq stable argsort',
                         return_policy='first ranked analytical pass in first successful horizon',budget_exhaustion_is_not_infeasibility=True,
                         initialization_seed=0,langevin_seed=42,reset_seeds_each_horizon=True,
                         batch_mean_gradient=True,yaw='native modulo 2pi',RRT=False,online_latency_evaluated=False,
                         cohort='original 5443 graph-solvable registered queries',bootstrap_draws=10000,bootstrap_seed=20261122),
           limits=LIMITS,plan=plan)
    m['id']=identity(m);root.mkdir(parents=True,exist_ok=True)
    for path,sha in sources.items():
        q=root/'source_snapshots'/sha/Path(path).name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,q)
    atomic(root/'manifest.json',m);return dict(plan,manifest_id=m['id'])
def main():
    p=argparse.ArgumentParser();g=p.add_mutually_exclusive_group(required=True);g.add_argument('--plan',action='store_true');g.add_argument('--freeze',action='store_true')
    p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();print(json.dumps(prepare(a.root,a.freeze),indent=2))
if __name__=='__main__':main()
