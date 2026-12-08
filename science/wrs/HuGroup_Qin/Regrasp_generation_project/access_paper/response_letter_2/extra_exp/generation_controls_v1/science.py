"""Thin instrumentation over the hash-validated frozen implementation."""
from __future__ import annotations
import hashlib, os, socket, time
from pathlib import Path
from .common import *

def dependencies():
    # The original worker installs the exact paper objective once per process.
    from table14_fixedN_v2.worker import dependencies as original
    return original()
def context(t,device):
    from table14_fixedN_v2.worker import context as original
    return original(t,device)
def initial_fingerprint(planar,skeleton):
    return hashlib.sha256(planar.tobytes()+skeleton.tobytes()).hexdigest()
def rng_fingerprint(torch):
    return hashlib.sha256(torch.get_rng_state().numpy().tobytes()+torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
def save_arrays(path,**arrays):
    import numpy as np
    path=Path(path);temp=path.with_name(path.stem+f'.tmp.{os.getpid()}.npz')
    np.savez_compressed(temp,**arrays);temp.replace(path)
def select(scores,k=50):
    import numpy as np
    scores=np.asarray(scores).reshape(-1)
    assert len(scores)>=k and np.isfinite(scores).all()
    return np.argsort(scores,kind='stable')[:k]

def run_control(planner,t,reference,mode,folder,m):
    L,C,np,torch=dependencies()
    assert mode in ['grad','noise'] and t['N']==1
    target=folder/(mode+'.npz');meta=folder/(mode+'_generation.json')
    if target.exists() and meta.exists():
        saved=read(meta)
        assert saved['manifest_id']==m['id'] and saved['batch_sha256']==digest(target)
        return saved
    # Native 'grad' still draws noise; native 'nograd' discards the gradient.
    init=C.make_T(np.asarray(t['init']['pos']),np.asarray(t['init']['rot']))
    goal=C.make_T(np.asarray(t['goal']['pos']),np.asarray(t['goal']['rot']))
    calls=[];model_calls=[0]
    original=planner._compute_batch_path_loss
    def observe(*args,**kw):
        guard()
        if torch.cuda.mem_get_info()[0] < 4096*1024**2:raise ResourceStop('Remote GPU free reserve during update')
        progress(folder,'generation',manifest_id=m['id'],arm=mode,loss_evaluations=len(calls))
        calls.append(dict(grad_enabled=bool(torch.is_grad_enabled()),utc=utc()))
        return original(*args,**kw)
    hook=planner.ebm_model.register_forward_hook(lambda *a:model_calls.__setitem__(0,model_calls[0]+1))
    planner._compute_batch_path_loss=observe
    C.set_init_seed(t['seed']);beg=time.perf_counter()
    try:
        opt=planner._optimize_N_steps(planner._transform_to_9d(init),planner._transform_to_9d(goal),1,1000,10,.3,L.WORKSPACE,.1,False,update='grad' if mode=='grad' else 'nograd')
        torch.cuda.synchronize();elapsed=time.perf_counter()-beg
        h=opt['history'];pp=np.stack(h['planar_params']);sk=np.stack(h['skeleton_indices']);own=np.stack([np.asarray(x).reshape(-1) for x in h['losses']])
        assert pp.shape==(11,1000,1,3) and sk.shape==(11,1000,1)
        assert np.array_equal(pp[0],reference['history_planar'][0])
        assert np.array_equal(sk[0],reference['history_skeleton'][0])
        assert np.isfinite(pp).all() and np.isfinite(own).all()
        assert len(calls)==11 and sum(x['grad_enabled'] for x in calls)==10
        saved_rng=rng_fingerprint(torch)
        assert saved_rng==read(REF/'tasks'/t['id']/'generated.json')['arms']['sum']['final_rng_sha256'],'Changed random draw consumption'
        order=select(own[-1])
        save_arrays(target,history_planar=pp,history_skeleton=sk,history_common=own,selected_indices=order)
        result=dict(manifest_id=m['id'],arm=mode,batch_sha256=digest(target),initial_sha256=initial_fingerprint(pp[0],sk[0]),final_rng_sha256=saved_rng,
                    generation_seconds=elapsed,path_loss_evaluations=len(calls),gradient_evaluations=10,ebm_forward_invocations=model_calls[0],
                    noise_draws_consumed=10,noise_used_in_update=mode=='noise',gradient_used_in_update=mode=='grad',
                    host=socket.gethostname(),backend='cuda:0',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,utc=utc())
        atomic(meta,result);return result
    finally:
        planner._compute_batch_path_loss=original;hook.remove();torch.cuda.empty_cache()

def prepare_task(t,m,folder):
    assert socket.gethostname()=='WRS-A6000','Generate/score on the frozen reference GPU host'
    source=check_reference(t);folder.mkdir(parents=True,exist_ok=True)
    L,C,np,torch=dependencies()
    assert torch.cuda.is_available()
    with gpu_lease():
        L,C,np,torch,obj,grasps,planners,init,goal=context(t,'cuda:0')
        original=read(source/'generated.json')
        assert original['torch_version']==torch.__version__,'Reference PyTorch changed'
        assert original['gpu']==torch.cuda.get_device_name(),'Reference GPU changed'
        with np.load(source/'sum.npz') as zs, np.load(source/'reg.npz') as zr:
            sums={key:zs[key].copy() for key in zs.files};regs={key:zr[key].copy() for key in zr.files}
        assert np.array_equal(sums['history_planar'][0],regs['history_planar'][0])
        assert np.array_equal(sums['history_skeleton'][0],regs['history_skeleton'][0])
        records={};names=[]
        if t['N']==1:
            for mode in ['grad','noise']:
                records[mode]=run_control(planners['sum'],t,sums,mode,folder,m)
                names.extend([mode+'.npz',mode+'_generation.json'])
            initial=folder/'initial.npz'
            save_arrays(initial,planar=sums['history_planar'][0],skeleton=sums['history_skeleton'][0],common=sums['history_own'][0],selected_indices=select(sums['history_own'][0]))
            records['initial']=dict(batch_sha256=digest(initial),generation_seconds=0.,initial_sha256=initial_fingerprint(sums['history_planar'][0],sums['history_skeleton'][0]),backend='reused_saved_initialization',host=original['host'])
            names.append('initial.npz')
        guard(gpu=True);beg=time.perf_counter()
        with torch.no_grad():
            mids=planners['reg']._assemble_poses(torch.as_tensor(sums['history_planar'][-1],dtype=torch.float32,device='cuda:0'),sums['history_skeleton'][-1])
            balanced=planners['reg']._compute_batch_path_loss(planners['reg']._transform_to_9d(init),planners['reg']._transform_to_9d(goal),mids).cpu().numpy().reshape(-1)
        torch.cuda.synchronize();scoring_seconds=time.perf_counter()-beg
        save_arrays(folder/'scoring.npz',sum_balanced=balanced,reg_balanced=regs['history_own'][-1])
        selections={'sum/sum':select(sums['final_common']).tolist(),'sum/reg':select(balanced).tolist(),
                    'reg/sum':select(regs['final_common']).tolist(),'reg/reg':select(regs['history_own'][-1]).tolist()}
        for arm,z in [('sum',sums),('reg',regs)]:assert selections[arm+'/sum']==z['selected_indices'].tolist()
        atomic(folder/'prepared.json',dict(manifest_id=m['id'],reference_manifest_id=REF_ID,task=t['id'],object=t['object'],N=t['N'],
              source_batches={a:t['reference'][a+'.npz'] for a in ['sum','reg']},controls=records,selections=selections,
              scoring=dict(seconds=scoring_seconds,path_loss_evaluations=1,host=socket.gethostname(),backend='cuda:0',reg_batch_scores='reused reference history_own[-1]'),utc=utc()))
        names+=['scoring.npz','prepared.json']
        write_completion(folder,m,names)

def verify_task(t,m,prepared,folder,smoke=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','Verification must be CPU only'
    assert audited(prepared,m,deep=True)
    source=check_reference(t);folder.mkdir(parents=True,exist_ok=True)
    L,C,np,torch,obj,grasps,planners,init,goal=context(t,'cpu')
    _,reasoner=C.setup_robot_and_reasoner(grasps)
    from paper_exact_count_cache import ExactCountCache
    cache=ExactCountCache(L.hard_seq)
    spec=read(prepared/'prepared.json')
    assert spec['manifest_id']==m['id'] and spec['reference_manifest_id']==REF_ID
    assert (spec['task'],spec['object'],spec['N'])==(t['id'],t['object'],t['N'])
    assert spec['source_batches']=={a:t['reference'][a+'.npz'] for a in ['sum','reg']}
    assert set(spec['selections'])=={'sum/sum','sum/reg','reg/sum','reg/reg'}
    originals=read(source/'result.json');assert originals['manifest_id']==REF_ID
    arrays={}
    for name in ['sum','reg']:
        with np.load(source/(name+'.npz')) as z:
            arrays['ref_'+name]=(z['history_planar'][-1].copy(),z['history_skeleton'][-1].copy())
            assert spec['selections'][name+'/sum']==select(z['final_common']).tolist()==z['selected_indices'].tolist()
            if name=='reg':assert spec['selections']['reg/reg']==select(z['history_own'][-1]).tolist()
    with np.load(prepared/'scoring.npz') as z:
        assert spec['selections']['sum/reg']==select(z['sum_balanced']).tolist()
        assert spec['selections']['reg/reg']==select(z['reg_balanced']).tolist()
    control={};cross={};timings={};checkpoint=folder/'checks.json'
    checks=read(checkpoint) if checkpoint.exists() else dict(manifest_id=m['id'],prepared_complete_sha256=digest(prepared/'complete.json'),counts={})
    assert checks['manifest_id']==m['id'] and checks['prepared_complete_sha256']==digest(prepared/'complete.json')
    assert all(type(v) is int and v>=0 for v in checks['counts'].values())
    checks.setdefault('timing_by_group',{})
    checks.setdefault('new_checks_by_group',{})
    for arm in ['sum','reg']:
        old=originals['rows'][arm]
        for index,c in zip(old['selected_indices'],old['counts']):
            key=f'ref_{arm}/{index}'
            if key in checks['counts']:assert checks['counts'][key]==c
            checks['counts'][key]=int(c)
    def evaluate(namespace,ids,planner,group):
        pp,sk=arrays[namespace];counts=[];new=0;beg=time.perf_counter()
        checks['timing_by_group'].setdefault(group,0.)
        checks['new_checks_by_group'].setdefault(group,0)
        for j,index in enumerate(ids):
            guard();key=f'{namespace}/{index}'
            if key not in checks['counts']:
                tick=time.perf_counter()
                value=int(cache(planner,pp[index],sk[index],init,goal,reasoner,obj)[1])
                assert value>=0;checks['counts'][key]=value;new+=1
                checks['timing_by_group'][group]+=time.perf_counter()-tick
                checks['new_checks_by_group'][group]+=1
                atomic(checkpoint,checks)
            value=checks['counts'][key]
            if smoke and j<3:
                assert value==L.hard_seq(planner,pp[index],sk[index],init,goal,reasoner,obj)[1],('Analytical predicate mismatch',namespace,index)
            counts.append(value)
            progress(folder,'analytical_verification',manifest_id=m['id'],group=namespace,candidate=j+1,total=len(ids))
        elapsed=time.perf_counter()-beg
        return dict(**metrics(counts),counts=counts,selected_indices=list(ids),new_analytical_checks=checks['new_checks_by_group'][group],reused_checks=50-checks['new_checks_by_group'][group],verification_seconds=checks['timing_by_group'][group],current_attempt_seconds=elapsed,
                    verification_host=socket.gethostname(),verification_backend='cpu')
    if t['N']==1:
        for arm in ['sum','reg']:
            old=originals['rows'][arm]
            control[arm]=dict(**metrics([int(c) for c in old['counts']]),counts=old['counts'],selected_indices=old['selected_indices'],
                              reference_result_sha256=t['reference']['result.json'],verification_seconds=None,new_analytical_checks=0,reused_checks=50,
                              verification_host=originals['host'],verification_backend='cpu',provenance='reference')
        for arm in ['grad','noise','initial']:
            with np.load(prepared/(arm+'.npz')) as z:
                arrays[arm]=(z['planar'].copy(),z['skeleton'].copy()) if arm=='initial' else (z['history_planar'][-1].copy(),z['history_skeleton'][-1].copy())
                ids=z['selected_indices'].tolist()
                scores=z['common'] if arm=='initial' else z['history_common'][-1]
                assert ids==select(scores).tolist(),('Control ranking mismatch',arm)
            control[arm]=evaluate(arm,ids,planners['sum'],'control/'+arm)
    for generator in ['sum','reg']:
        for selector in ['sum','reg']:
            key=generator+'/'+selector;ids=spec['selections'][key]
            cross[key]=evaluate('ref_'+generator,ids,planners[generator],'cross/'+key)
            cross[key]['reference_batch_sha256']=t['reference'][generator+'.npz']
            cross[key]['reference_verification_host']=originals['host']
    atomic(checkpoint,checks)
    result=dict(version=VERSION,manifest_id=m['id'],reference_manifest_id=REF_ID,task=t['id'],object=t['object'],query=t['query'],N=t['N'],
                verification_host=socket.gethostname(),assigned_host=t['verification_host'],controls=control,cross=cross,prepared=spec,
                analytical_pose_checks_cached_N1=cache.pose_checks,RRT_calls=0,IK_calls=None,utc=utc())
    atomic(folder/'result.json',result)
    write_completion(folder,m,['result.json','checks.json'])
