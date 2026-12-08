from __future__ import annotations
import argparse, inspect, subprocess
from .common import *

SCENARIOS=(('bottle',2,1),('cracker_box',1,2),('cracker_box',1,3))
def scenarios(m):
    for obj,graph_n,n in SCENARIOS:
        yield next(t for t in m['tasks'] if t['object']==obj and t['N']==graph_n),n
def preflight(host,root=ROOT):
    host_environment(host);root=Path(root);m=validate(root,True)
    if host=='local':os.environ['CUDA_VISIBLE_DEVICES']=''
    from .science import dependencies
    L,C,np,torch=dependencies();import mid_pose_traj_optimization as native
    code=inspect.getsource(native.ParallelRegraspPlanner._optimize_N_steps)
    assert 'total_loss = losses.mean()' in code and '% (2 * math.pi)' in code
    assert inspect.signature(C.set_init_seed).parameters['langevin_seed'].default==42
    for obj in m['objects']:
        t=next(t for t in m['tasks'] if t['object']==obj);reference_path(t,True)
        assert len(C.load_plan_grasp_candidates(obj,top_n=20))==20
    guard(admission=True)
    if host=='remote':
        assert socket.gethostname()=='WRS-A6000' and torch.cuda.is_available()
        ref=read(reference_path(m['tasks'][0])/'generated.json')
        assert torch.__version__==ref['torch_version'] and torch.cuda.get_device_name()==ref['gpu']
        guard(True,True)
    value=dict(manifest_id=m['id'],passed=True,host_role=host,host=socket.gethostname(),torch_version=torch.__version__,
               native_sha256=digest(native.__file__),batch_mean_gradient=True,yaw_wrap=True,initial_seed=0,noise_seed=42,utc=utc())
    atomic(root/f'preflight_{host}.json',value)

def cpu_smoke(host,root=ROOT):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    host_environment(host);root=Path(root);m=validate(root)
    from .science import context,verify_stage
    frozen=[]
    for obj,n in [('bottle',1),('cracker_box',1),('bottle',2),('bottle',3)]:
        t=next(t for t in m['tasks'] if t['object']==obj and t['N']==n);src=reference_path(t)
        L,C,np,torch,o,g,ps,init,goal=context(t,'cpu');_,reasoner=C.setup_robot_and_reasoner(g)
        r=read(src/'result.json')
        for arm in ARMS:
            with np.load(src/(arm+'.npz')) as z:
                for index,expected in list(zip(r['rows'][arm]['selected_indices'],r['rows'][arm]['counts']))[:2]:
                    actual=int(L.hard_seq(ps[arm],z['history_planar'][-1,index],z['history_skeleton'][-1,index],init,goal,reasoner,o)[1])
                    assert actual==expected,(host,obj,n,arm,index,actual,expected)
                    frozen.append(dict(task=t['id'],N=n,arm=arm,index=index,Cmin=actual))
    checked=[]
    for t,n in scenarios(m):
        prepared=stage_folder(root/'smoke/remote',t,n);folder=stage_folder(root/f'smoke/{host}',t,n,'verified')
        verify_stage(t,n,list(ARMS),None,m,prepared,folder,smoke=True)
        checked.append(dict(task=t['id'],N=n,result_sha256=digest(folder/'result.json')))
        if host=='local':
            remote=read(stage_folder(root/'smoke/remote',t,n,'verified')/'result.json');local=read(folder/'result.json')
            for arm in ARMS:
                assert local['rows'][arm]['counts']==remote['rows'][arm]['counts']
                assert local['rows'][arm]['selected_indices']==remote['rows'][arm]['selected_indices']
    atomic(root/f'cpu_smoke_{host}.json',dict(manifest_id=m['id'],passed=True,host_role=host,frozen_checks=frozen,
           full_top50_new_stage_checks=checked,cross_host_counts_exact=host=='local',formal_results_counted=False,utc=utc()))

def smoke(host,root=ROOT):
    host_environment(host);root=Path(root);m=validate(root)
    assert read(root/f'preflight_{host}.json')['manifest_id']==m['id']
    replays=[]
    if host=='remote':
        from .science import replay_reference,prepare_stage
        for n in [2,3]:replays.append(replay_reference(next(t for t in m['tasks'] if t['object']=='bottle' and t['N']==n),m))
        for t,n in scenarios(m):prepare_stage(t,n,list(ARMS),None,m,stage_folder(root/'smoke/remote',t,n))
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    subprocess.run([PYTHON,'-m','verified_horizon_v1.control','cpu-smoke','--host',host,'--root',str(root)],cwd=EXTRA,env=env,check=True)
    atomic(root/f'smoke_pass_{host}.json',dict(manifest_id=m['id'],passed=True,host_role=host,reference_replays=replays,
           cpu_smoke_sha256=digest(root/f'cpu_smoke_{host}.json'),formal_results_counted=False,utc=utc()))
def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=['preflight','smoke','cpu-smoke']);p.add_argument('--host',choices=HOSTS,required=True)
    p.add_argument('--root',type=Path,default=ROOT);a=p.parse_args();{'preflight':preflight,'smoke':smoke,'cpu-smoke':cpu_smoke}[a.action](a.host,a.root)
if __name__=='__main__':main()
