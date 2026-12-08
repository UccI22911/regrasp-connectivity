"""Paired post-hoc mechanism interventions and a separately frozen confirmation set.

Does not change the canonical v2 optimizer, objective, or saved results.
"""
from __future__ import annotations
import argparse, collections, copy, gc, hashlib, json, pickle, shutil, time
from pathlib import Path
import numpy as np
import torch
import run_r21_shorten_batch as B
import r21_shorten_controlled as R

HERE=Path(__file__).resolve().parent
ORIGINAL=HERE/'results/r21_bottle_gpu_v2_holdout_20261114'
BASE_POSE=R.ControlledPose
ARMS=tuple(R.ARMS)
DEVELOPMENT_IDS=(39,208,3725)
FACTORS=(('sparse',1.),('sparse',.1),('dense',1.),('dense',.1))

def differentiable_dense(q,joint_step=.01,tcp_step=.002):
    """Same binary refinement rule as final_check; detached sampling decisions.

    Interpolation itself remains differentiable with respect to original q.
    CollisionGeometry.cost subsequently also probes interval midpoints.
    """
    for _ in range(20):
        mid=(q[:-1]+q[1:])*.5
        with torch.no_grad():
            coords=torch.cat([q.detach(),mid.detach()]).double()
            p=R.S.D.tcp_pose(coords)[0]
            ends,center=p[:len(q)],p[len(q):]
            split=((q[1:].detach()-q[:-1].detach()).abs().amax(-1)>joint_step)
            split|=(center-ends[:-1]).norm(dim=-1)>tcp_step/2
            split|=(ends[1:]-center).norm(dim=-1)>tcp_step/2
            split|=(ends[1:]-ends[:-1]).norm(dim=-1)>tcp_step
            count=int(split.sum())
        if not count:return q
        if len(q)+count>100000:raise ValueError('optimization_subdivision_limit')
        keep=torch.stack([torch.ones_like(split),split],dim=1).flatten()
        q=torch.cat([torch.stack([q[:-1],mid],dim=1).flatten(0,1)[keep],q[-1:]])
    raise ValueError('optimization_subdivision_limit')

class DensePose(BASE_POSE):
    def collision_penalty(self,q,mode,obj_pos=None,obj_rot=None,rel=None):
        return super().collision_penalty(differentiable_dense(q),mode,obj_pos,obj_rot,rel)

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def freeze(folder):
    old=json.loads((ORIGINAL/'bottle_calibration.json').read_text())
    config=dict(protocol='r21_mechanism_factorial_v1',object='bottle',steps=20,
        factors=[dict(sampling=s,rho=w) for s,w in FACTORS],
        base_lambda=old['lambda_J'],weight_source=str(ORIGINAL/'bottle_calibration.json'),
        development_query_ids=list(DEVELOPMENT_IDS),confirmation_offset=30,
        confirmation_queries=8,n_starts=1,max_trials=20,max_time=3.,seed=42,
        initialization_device='cpu',optimization_device='cuda',
        final_joint_step=.01,final_tcp_step=.002,
        source_hashes={name:digest(HERE/name) for name in (
            'run_r21_mechanism.py','run_r21_shorten_batch.py','run_r21_shorten_onestep.py',
            'r21_shorten_controlled.py','r21_collision_boxes.py','nova2_diff.py')})
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/'config.json'
    if path.exists():
        if json.loads(path.read_text())!=config:raise ValueError('Frozen configuration changed')
    else:
        R.dump_json(path,config)
        (folder/'source').mkdir()
        for name in config['source_hashes']:shutil.copy2(HERE/name,folder/'source'/name)
    return config

def prepare(folder,config):
    path=folder/'bottle_starts.pickle'
    if path.exists():return pickle.loads(path.read_bytes())
    c=dict(obj=['bottle'],n_calibration=0,n_pairs=config['confirmation_queries'],
           query_offset=config['confirmation_offset'],n_starts=config['n_starts'],
           max_trials=config['max_trials'],max_time=config['max_time'],seed=42,device='cpu')
    manifest=B.make_manifest('bottle',c,folder)
    previous=json.loads((ORIGINAL/'bottle_manifest.json').read_text())
    older=json.loads((ORIGINAL.parent/'r21_bottle_gpu_20261114/bottle_manifest.json').read_text())
    old_ids={q['pair_id'] for m in (previous,older) for split in m['queries'].values() for q in split}
    new_ids={q['pair_id'] for q in manifest['queries']['test']}
    assert not new_ids&old_ids
    return B.prepare('bottle',manifest,c,folder)

def run(folder,config,split):
    if split=='development':
        records=[r for r in pickle.loads((ORIGINAL/'bottle_starts.pickle').read_bytes())
                 if r['split']=='test' and r['pair_id'] in DEVELOPMENT_IDS]
    else:
        records=pickle.loads((folder/'bottle_starts.pickle').read_bytes())
    root=folder/split;root.mkdir(exist_ok=True)
    for record in records:
        if not record['samples']:continue
        for sampling,rho in FACTORS:
            tag=f'{sampling}_rho{rho:g}'
            sub=root/tag;sub.mkdir(exist_ok=True)
            result_path=sub/f"q{record['pair_id']}.json"
            if result_path.exists():continue
            # F/C do not depend on rho: run only once per sampling, reuse explicitly.
            arms=ARMS if rho==1 else ('J0','J')
            R.ControlledPose=DensePose if sampling=='dense' else BASE_POSE
            R.ARMS=arms
            scene=R.make_scene('bottle',record['pair'],'cuda')
            traj=sub/f"q{record['pair_id']}_trajectories";traj.mkdir(exist_ok=True)
            with (sub/f"q{record['pair_id']}_steps.jsonl").open('w') as log:
                rows=R.optimize_groups(scene,record['samples'],config['base_lambda']*rho,
                    steps=config['steps'],step_log=log,trajectory_dir=traj)
            for row in rows:row.update(sampling=sampling,rho=rho,split=split)
            R.dump_json(result_path,rows)
            print(split,record['pair_id'],tag,[(r['arm'],r['exec'],r['delta_C']) for r in rows],flush=True)
            del scene;gc.collect();torch.cuda.empty_cache()
    R.ControlledPose=BASE_POSE;R.ARMS=ARMS
    summarize(folder,split)

def summarize(folder,split):
    root=folder/split
    if not root.exists():return
    rows=[]
    for sampling,rho in FACTORS:
        sub=root/f'{sampling}_rho{rho:g}'
        current=[r for path in sorted(sub.glob('q*.json')) for r in json.loads(path.read_text())]
        if rho!=1:
            baseline=[r for path in sorted((root/f'{sampling}_rho1').glob('q*.json'))
                      for r in json.loads(path.read_text()) if r['arm'] in ('F','C')]
            for r in baseline:
                r=copy.deepcopy(r);r.update(rho=rho,reused_from=f'{sampling}_rho1');current.append(r)
        if not current:continue
        rows.extend(current)
        R.dump_json(sub/'summary.json',R.summarize(current))
    R.dump_json(root/'all_results.json',rows)
    table=[]
    for sampling,rho in FACTORS:
        subset=[r for r in rows if r['sampling']==sampling and r['rho']==rho]
        for arm in ARMS:
            a=[r for r in subset if r['arm']==arm]
            if a:table.append(dict(sampling=sampling,rho=rho,arm=arm,n=len(a),
                executable=sum(r['exec'] for r in a),fallbacks=sum(r['joint_fallbacks'] for r in a),
                backtracks=sum(r['backtracks'] for r in a),seconds=sum(r['optimize_seconds'] for r in a)))
    R.dump_json(root/'table.json',table)
    print(json.dumps(table,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir',type=Path,required=True)
    p.add_argument('--stage',choices=['freeze','prepare','development','confirmation','summary'],required=True)
    a=p.parse_args();torch.set_num_threads(1)
    folder=a.run_dir.resolve();config=freeze(folder)
    if a.stage=='prepare':prepare(folder,config)
    elif a.stage in ('development','confirmation'):run(folder,config,a.stage)
    elif a.stage=='summary':
        for split in ('development','confirmation'):summarize(folder,split)

if __name__=='__main__':main()
