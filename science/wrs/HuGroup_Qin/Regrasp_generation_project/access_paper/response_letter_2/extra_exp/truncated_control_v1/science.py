"""Matched truncated generation over the frozen native scientific implementation."""
from __future__ import annotations
import os,socket,time
from .common import *
from generation_controls_v1.science import dependencies,context,initial_fingerprint,rng_fingerprint,save_arrays,select

def check_controls(t):
    for path,sha in t['controls_reference'].items():assert digest(path)==sha,('Changed reused control',path)
    r=read(t['controls_result_path'])
    assert r['manifest_id']==CONTROL_REF_ID and (r['task'],r['object'],r['N'])==(t['id'],t['object'],1)
    return r

def prepare_task(t,m,folder):
    assert socket.gethostname()=='WRS-A6000' and t['N']==1
    source=check_reference(t);folder.mkdir(parents=True,exist_ok=True)
    L,C,np,torch=dependencies()
    with gpu_lease():
        L,C,np,torch,obj,grasps,ps,init,goal=context(t,'cuda:0')
        ref=read(source/'generated.json')
        assert ref['torch_version']==torch.__version__ and ref['gpu']==torch.cuda.get_device_name()
        p=ps['sum'];jh=L.make_planner(p.ebm_model,p.ebm_model_shared_grasp_threshold,p.fs_reference_poses,grasps,'cuda:0',t['object'],cost_mode='Jseq_h',lambda_reg=0.,agg='sum')
        assert jh.paper_truncated
        calls=[];original=jh._compute_batch_path_loss
        def observe(*args,**kw):
            guard(gpu=True)
            calls.append(bool(torch.is_grad_enabled()))
            progress(folder,'truncated_generation',manifest_id=m['id'],loss_evaluations=len(calls))
            return original(*args,**kw)
        jh._compute_batch_path_loss=observe
        C.set_init_seed(t['seed']);beg=time.perf_counter()
        try:
            opt=jh._optimize_N_steps(jh._transform_to_9d(init),jh._transform_to_9d(goal),1,1000,10,.3,L.WORKSPACE,.1,False,update='langevin')
            torch.cuda.synchronize();elapsed=time.perf_counter()-beg
        finally:jh._compute_batch_path_loss=original
        h=opt['history'];pp=np.stack(h['planar_params']);sk=np.stack(h['skeleton_indices']);own=np.stack([np.asarray(x).reshape(-1) for x in h['losses']])
        assert pp.shape==(11,1000,1,3) and sk.shape==(11,1000,1) and own.shape==(11,1000)
        with np.load(source/'sum.npz') as z:
            assert np.array_equal(pp[0],z['history_planar'][0]) and np.array_equal(sk[0],z['history_skeleton'][0])
        assert np.isfinite(pp).all() and np.isfinite(own).all() and calls==[True]*10+[False]
        rng=rng_fingerprint(torch);assert rng==ref['arms']['sum']['final_rng_sha256'],'Random consumption changed'
        guard(gpu=True);beg=time.perf_counter()
        with torch.no_grad():
            mids=p._assemble_poses(torch.as_tensor(pp[-1],dtype=torch.float32,device='cuda:0'),sk[-1])
            common=p._compute_batch_path_loss(p._transform_to_9d(init),p._transform_to_9d(goal),mids).cpu().numpy().reshape(-1)
        torch.cuda.synchronize();scoring=time.perf_counter()-beg
        ids=select(common)
        save_arrays(folder/'jh.npz',history_planar=pp,history_skeleton=sk,history_own=own,final_common=common,selected_indices=ids)
        atomic(folder/'prepared.json',dict(manifest_id=m['id'],reference_manifest_id=REF_ID,task=t['id'],object=t['object'],N=1,
              source_batch_sha256=t['reference']['sum.npz'],threshold=float(p.ebm_model_shared_grasp_threshold),initial_sha256=initial_fingerprint(pp[0],sk[0]),
              final_rng_sha256=rng,generation_seconds=elapsed,scoring_seconds=scoring,path_loss_evaluations=11,gradient_evaluations=10,
              host=socket.gethostname(),backend='cuda:0',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,ranking='ordinary_Jseq_stable_top50',utc=utc()))
        write_completion(folder,m,['jh.npz','prepared.json'])

def verify_task(t,m,prepared,folder,smoke=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')=='' and audited(prepared,m,deep=True)
    check_reference(t);old=check_controls(t);folder.mkdir(parents=True,exist_ok=True)
    L,C,np,torch,obj,grasps,ps,init,goal=context(t,'cpu');_,reasoner=C.setup_robot_and_reasoner(grasps)
    from paper_exact_count_cache import ExactCountCache
    cache=ExactCountCache(L.hard_seq);spec=read(prepared/'prepared.json')
    assert (spec['manifest_id'],spec['task'],spec['object'],spec['N'])==(m['id'],t['id'],t['object'],1)
    with np.load(prepared/'jh.npz') as z:
        pp=z['history_planar'][-1].copy();sk=z['history_skeleton'][-1].copy();ids=z['selected_indices'].tolist()
        assert ids==select(z['final_common']).tolist()
    checkpoint=folder/'checks.json'
    checks=read(checkpoint) if checkpoint.exists() else dict(manifest_id=m['id'],prepared_complete_sha256=digest(prepared/'complete.json'),counts={},seconds=0.)
    assert checks['manifest_id']==m['id'] and checks['prepared_complete_sha256']==digest(prepared/'complete.json')
    assert all(type(v) is int and v>=0 for v in checks['counts'].values())
    counts=[]
    for j,index in enumerate(ids):
        guard();key=str(index)
        if key not in checks['counts']:
            tick=time.perf_counter();value=int(cache(ps['sum'],pp[index],sk[index],init,goal,reasoner,obj)[1]);assert value>=0
            checks['seconds']+=time.perf_counter()-tick;checks['counts'][key]=value;atomic(checkpoint,checks)
        value=checks['counts'][key]
        if smoke and j<3:assert value==L.hard_seq(ps['sum'],pp[index],sk[index],init,goal,reasoner,obj)[1]
        counts.append(value);progress(folder,'analytical_verification',manifest_id=m['id'],candidate=j+1,total=50)
    rows={}
    for arm in ['sum','reg','grad','noise','initial']:
        original=old['controls'][arm]
        rows[arm]=dict(original,provenance='reference',reference_manifest_id=CONTROL_REF_ID,reference_result_sha256=digest(t['controls_result_path']))
        assert all(abs(rows[arm][k]-v)<1e-10 for k,v in metrics(original['counts']).items())
    rows['jh']=dict(**metrics(counts),counts=counts,selected_indices=ids,new_analytical_checks=50,reused_checks=0,verification_seconds=checks['seconds'],verification_host=socket.gethostname(),verification_backend='cpu',provenance='new')
    atomic(checkpoint,checks)
    atomic(folder/'result.json',dict(version=VERSION,manifest_id=m['id'],reference_manifest_id=REF_ID,controls_manifest_id=CONTROL_REF_ID,
         task=t['id'],object=t['object'],query=t['query'],N=1,assigned_host=t['verification_host'],verification_host=socket.gethostname(),rows=rows,prepared=spec,
         analytical_pose_checks_cached_N1=cache.pose_checks,RRT_calls=None,IK_calls=None,full_motion_success=None,utc=utc()))
    write_completion(folder,m,['result.json','checks.json'])
