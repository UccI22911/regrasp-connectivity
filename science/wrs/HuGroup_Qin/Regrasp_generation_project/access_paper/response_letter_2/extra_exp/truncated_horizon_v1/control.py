"""Explicit preflight and smoke commands, separate from formal results."""
from __future__ import annotations
import argparse, inspect, os, socket, subprocess, sys, time
from pathlib import Path
from .common import *

def preflight(host,root=ROOT):
    host_environment(host)
    root=Path(root);m=validate(root,full=True)
    if host=='local':os.environ['CUDA_VISIBLE_DEVICES']=''
    from .science import dependencies
    L,C,np,torch=dependencies()
    import mid_pose_traj_optimization as native
    original=inspect.getsource(native.ParallelRegraspPlanner._optimize_N_steps)
    assert 'total_loss = losses.mean()' in original and '% (2 * math.pi)' in original
    assert inspect.signature(C.set_init_seed).parameters['langevin_seed'].default==42
    assert len(set(LIMITS[host]['cpus']) & os.sched_getaffinity(0))>0
    for obj in m['objects']:
        task=next((t for t in m['tasks'] if t['object']==obj),None)
        if task is None:continue
        assert len(C.load_plan_grasp_candidates(obj,top_n=20))==20
        check_reference(task)
    assert mem_available()>=13312
    if host=='remote':
        assert socket.gethostname()=='WRS-A6000' and torch.cuda.is_available()
        ref=read(REF/'tasks'/m['tasks'][0]['id']/'generated.json')
        assert torch.__version__==ref['torch_version'] and torch.cuda.get_device_name()==ref['gpu']
        guard(gpu=True,admission=True)
    result=dict(manifest_id=m['id'],passed=True,host_role=host,hostname=socket.gethostname(),torch_version=torch.__version__,
                frozen_native_sha256=digest(native.__file__),batch_mean_gradient=True,native_yaw_wrap=True,initialization_seed=0,langevin_seed=42,utc=utc())
    atomic(root/f'preflight_{host}.json',result);return result

def replay_reference(t,m):
    from .science import context,rng_fingerprint
    import numpy as np
    with gpu_lease():
        L,C,np,torch,obj,grasps,planners,init,goal=context(t,'cuda:0')
        C.set_init_seed(t['seed']);p=planners['sum'];beg=time.perf_counter()
        opt=p._optimize_N_steps(p._transform_to_9d(init),p._transform_to_9d(goal),t['N'],1000,10,.3,L.WORKSPACE,.1,False,update='langevin')
        torch.cuda.synchronize();h=opt['history'];source=check_reference(t)
        with np.load(source/'sum.npz') as z:
            np.testing.assert_array_equal(np.stack(h['planar_params']),z['history_planar'])
            np.testing.assert_array_equal(np.stack(h['skeleton_indices']),z['history_skeleton'])
            np.testing.assert_allclose(np.stack(h['losses']),z['history_own'],rtol=1e-6,atol=1e-5)
        assert rng_fingerprint(torch)==read(source/'generated.json')['arms']['sum']['final_rng_sha256']
        return dict(task=t['id'],all_11_planar_and_skeleton_states_exact=True,losses_close=True,matched_rng=True,seconds=time.perf_counter()-beg)

def smoke(host,root=ROOT):
    host_environment(host)
    root=Path(root);m=validate(root);assert read(root/f'preflight_{host}.json')['passed']
    from .science import context
    source_tasks=[next(t for t in m['tasks'] if t['object']==o and t['N']==n) for o,n in [('bottle',2),('bottle',3),('big_screwer',2),('big_screwer',3)]]
    report=[]
    if host=='remote':
        for t in source_tasks[:2]:report.append(replay_reference(t,m))
        # Formal-size controls/scoring are saved under smoke/remote only.
        from .worker import run
        for t in source_tasks:
            run('prepare',t['id'],'remote',root,'smoke')
    # CPU predicate smoke on both hosts, comparing saved reference counts.
    # Use a CPU-only child, so the verification precondition is explicit.
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([PYTHON,'-m','truncated_horizon_v1.control','cpu-smoke','--host',host,'--root',str(root)],cwd=EXTRA,env=env,check=True)
    cpu=read(root/f'cpu_smoke_{host}.json');assert cpu['passed']
    if host in HOSTS:
        # Both hosts validate the same full-budget new smoke batches.
        for t in source_tasks:
            subprocess.run([PYTHON,'-m','truncated_horizon_v1.worker','verify',t['id'],'--host',host,'--root',str(root),'--scope','smoke'],cwd=EXTRA,env=env,check=True)
    atomic(root/f'smoke_pass_{host}.json',dict(manifest_id=m['id'],passed=True,reference_replays=report,cpu_smoke_sha256=digest(root/f'cpu_smoke_{host}.json'),formal_results_counted=False,utc=utc()))

def cpu_smoke(host,root=ROOT):
    host_environment(host)
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    root=Path(root);m=validate(root)
    from .science import context
    checked=[]
    for obj,n in [(obj,n) for obj in m['objects'] for n in (2,3) if any(t['object']==obj and t['N']==n for t in m['tasks'])]:
        t=next(t for t in m['tasks'] if t['object']==obj and t['N']==n)
        source=check_reference(t);L,C,np,torch,o,g,ps,init,goal=context(t,'cpu')
        _,reasoner=C.setup_robot_and_reasoner(g)
        with np.load(source/'sum.npz') as z:
            record=read(source/'result.json')['rows']['sum']
            for index,expected in list(zip(record['selected_indices'],record['counts']))[:3]:
                actual=int(L.hard_seq(ps['sum'],z['history_planar'][-1,index],z['history_skeleton'][-1,index],init,goal,reasoner,o)[1])
                assert actual==expected,(obj,n,index,expected,actual)
                checked.append(dict(task=t['id'],candidate=index,Cmin=actual))
    atomic(root/f'cpu_smoke_{host}.json',dict(manifest_id=m['id'],passed=True,host=socket.gethostname(),checks=checked,utc=utc()))

def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','smoke','cpu-smoke']);p.add_argument('--host',choices=HOSTS,required=True);p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args()
    {'preflight':preflight,'smoke':smoke,'cpu-smoke':cpu_smoke}[a.action](a.host,a.root)
if __name__=='__main__':main()
