from __future__ import annotations
import hashlib, socket, time
from .common import *

def dependencies():
    from table14_fixedN_v2.worker import dependencies as original
    return original()
def context(t,device):
    from table14_fixedN_v2.worker import context as original
    return original(t,device)
def select(scores):
    import numpy as np
    s=np.asarray(scores).reshape(-1);assert len(s)==1000 and np.isfinite(s).all()
    return np.argsort(s,kind='stable')[:50].tolist()
def save_arrays(path,**arrays):
    import numpy as np
    path=Path(path);tmp=path.with_name(path.stem+f'.tmp.{os.getpid()}.npz')
    np.savez_compressed(tmp,**arrays);tmp.replace(path)
def fingerprint(pp,sk):return hashlib.sha256(pp.tobytes()+sk.tobytes()).hexdigest()
def rng_fingerprint(torch):return hashlib.sha256(torch.get_rng_state().numpy().tobytes()+torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()

def prepare_stage(t,n,arms,previous,m,folder):
    source=reference_path(t);folder.mkdir(parents=True,exist_ok=True)
    spec=dict(manifest_id=m['id'],reference_manifest_id=REF_ID,task=t['id'],object=t['object'],N=n,
              active_arms=list(arms),previous=previous,reuse=n==t['N'],batches={},generation={})
    assert arms and all(a in ARMS for a in arms)
    if n==t['N']:
        old=read(source/'generated.json')
        for arm in arms:
            spec['batches'][arm]=dict(path=str(source/(arm+'.npz')),sha256=t['reference'][arm+'.npz'],manifest_id=REF_ID)
            spec['generation'][arm]=dict(**old['arms'][arm],host=old['host'],backend=old['backend'],gpu=old['gpu'],provenance='reused_reference')
        spec['reference_result_sha256']=t['reference']['result.json']
        atomic(folder/'prepared.json',spec);seal(folder,m,['prepared.json']);return
    assert socket.gethostname()=='WRS-A6000'
    with gpu_lease():
        L,C,np,torch,obj,grasps,planners,init,goal=context(t,'cuda:0')
        ref=read(source/'generated.json')
        assert torch.__version__==ref['torch_version'] and torch.cuda.get_device_name()==ref['gpu']
        initial=None;random_end=None;names=[]
        for arm in arms:
            target=folder/(arm+'.npz');meta=folder/(arm+'_generation.json');p=planners[arm]
            if target.exists() and meta.exists():
                record=read(meta);assert record['manifest_id']==m['id'] and record['batch_sha256']==digest(target)
            else:
                original=p._compute_batch_path_loss;calls=[]
                def observe(*args,**kw):
                    guard()
                    if torch.cuda.mem_get_info()[0]<4096*1024**2:raise ResourceStop('GPU free reserve during update')
                    calls.append(bool(torch.is_grad_enabled()))
                    progress(folder,'generation',manifest_id=m['id'],task=t['id'],N=n,arm=arm,loss_evaluations=len(calls))
                    return original(*args,**kw)
                p._compute_batch_path_loss=observe;C.set_init_seed(t['seed']);beg=time.perf_counter()
                try:
                    opt=p._optimize_N_steps(p._transform_to_9d(init),p._transform_to_9d(goal),n,1000,10,.3,L.WORKSPACE,.1,False,update='langevin')
                    torch.cuda.synchronize();seconds=time.perf_counter()-beg;h=opt['history']
                    pp=np.stack(h['planar_params']);sk=np.stack(h['skeleton_indices']);own=np.stack([np.asarray(x).reshape(-1) for x in h['losses']])
                    assert pp.shape==(11,1000,n,3) and sk.shape==(11,1000,n)
                    assert np.isfinite(pp).all() and np.isfinite(own).all()
                    assert len(calls)==11 and sum(calls)==10
                    random_sha=rng_fingerprint(torch)
                    with torch.no_grad():
                        mid=p._assemble_poses(torch.as_tensor(pp[-1],dtype=torch.float32,device='cuda:0'),sk[-1])
                        a=p._transform_to_9d(init);b=p._transform_to_9d(goal)
                        final_own=original(a,b,mid).cpu().numpy().reshape(-1)
                        common=final_own.copy() if arm=='sum' else planners['sum']._compute_batch_path_loss(a,b,mid).cpu().numpy().reshape(-1)
                    np.testing.assert_allclose(final_own,own[-1],rtol=1e-5,atol=1e-4)
                    ids=select(common)
                    save_arrays(target,history_planar=pp,history_skeleton=sk,history_own=own,final_common=common,selected_indices=np.asarray(ids))
                    record=dict(manifest_id=m['id'],batch_sha256=digest(target),initial_sha256=fingerprint(pp[0],sk[0]),final_rng_sha256=random_sha,
                                generation_seconds=seconds,host=socket.gethostname(),backend='cuda:0',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,
                                actual_lambda=p.joint_lambda,actual_agg=p.joint_agg,loss_evaluations=11,gradient_updates=10,N=n,arm=arm,provenance='new',utc=utc())
                    atomic(meta,record)
                    del opt,h,pp,sk,own,mid
                finally:p._compute_batch_path_loss=original;torch.cuda.empty_cache()
            if initial is None:initial=record['initial_sha256'];random_end=record['final_rng_sha256']
            assert initial==record['initial_sha256'] and random_end==record['final_rng_sha256'],'Unmatched initialization/noise streams'
            spec['batches'][arm]=dict(path=str(target),sha256=digest(target),manifest_id=m['id'])
            spec['generation'][arm]=record;names.extend([arm+'.npz',arm+'_generation.json'])
        atomic(folder/'prepared.json',spec);seal(folder,m,names+['prepared.json'])

def verify_stage(t,n,arms,previous,m,prepared,folder,smoke=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
    assert audited(prepared,m,deep=True);spec=read(prepared/'prepared.json')
    assert (spec['manifest_id'],spec['task'],spec['N'],spec['active_arms'],spec['previous'])==(m['id'],t['id'],n,list(arms),previous)
    source=reference_path(t);folder.mkdir(parents=True,exist_ok=True);rows={}
    if spec['reuse']:
        assert n==t['N'] and spec['reference_result_sha256']==t['reference']['result.json']
        old=read(source/'result.json');assert old['manifest_id']==REF_ID and old['fixed_N']==n
        for arm in arms:
            row=old['rows'][arm];counts=[int(c) for c in row['counts']];ids=row['selected_indices']
            assert len(ids)==50 and len(set(ids))==50
            assert spec['batches'][arm]['sha256']==t['reference'][arm+'.npz']
            rows[arm]=dict(**metrics(counts),counts=counts,selected_indices=ids,batch=spec['batches'][arm],generation=spec['generation'][arm],
                           verification_seconds=row['verification_seconds'],verification_host=old['host'],verification_backend='cpu',
                           provenance='reused_reference',new_analytical_checks=0,reference_result_sha256=t['reference']['result.json'])
    else:
        L,C,np,torch,obj,grasps,planners,init,goal=context(t,'cpu')
        _,reasoner=C.setup_robot_and_reasoner(grasps)
        from paper_exact_count_cache import ExactCountCache
        cache=ExactCountCache(L.hard_seq)
        cp=folder/'checks.json'
        checks=read(cp) if cp.exists() else dict(manifest_id=m['id'],prepared_complete_sha256=digest(prepared/'complete.json'),counts={},seconds={})
        assert checks['manifest_id']==m['id'] and checks['prepared_complete_sha256']==digest(prepared/'complete.json')
        for arm in arms:
            batch=spec['batches'][arm];path=Path(batch['path']);assert digest(path)==batch['sha256']
            with np.load(path) as z:
                pp=z['history_planar'][-1].copy();sk=z['history_skeleton'][-1].copy();ids=z['selected_indices'].tolist()
                assert ids==select(z['final_common']) and pp.shape==(1000,n,3)
            counts=[];checks['seconds'].setdefault(arm,0.)
            for j,index in enumerate(ids):
                guard();key=f'{arm}/{index}'
                if key not in checks['counts']:
                    beg=time.perf_counter();value=int(cache(planners[arm],pp[index],sk[index],init,goal,reasoner,obj)[1])
                    checks['seconds'][arm]+=time.perf_counter()-beg;checks['counts'][key]=value;atomic(cp,checks)
                value=checks['counts'][key];assert type(value) is int and value>=0
                if smoke and j<2:assert value==L.hard_seq(planners[arm],pp[index],sk[index],init,goal,reasoner,obj)[1]
                counts.append(value)
                progress(folder,'analytical_verification',manifest_id=m['id'],task=t['id'],N=n,arm=arm,checked=j+1,total=50)
            rows[arm]=dict(**metrics(counts),counts=counts,selected_indices=ids,batch=batch,generation=spec['generation'][arm],
                           verification_seconds=checks['seconds'][arm],verification_host=socket.gethostname(),verification_backend='cpu',
                           provenance='new',new_analytical_checks=50)
        atomic(cp,checks)
    result=dict(manifest_id=m['id'],task=t['id'],object=t['object'],query=t['query'],N=n,rows=rows,previous=previous,
                prepared_complete_sha256=digest(prepared/'complete.json'),assigned_host=t['verification_host'],actual_host=socket.gethostname(),
                h_used_for_decision=False,graph_N_used_for_decision=False,RRT_calls=0,utc=utc())
    atomic(folder/'result.json',result)
    seal(folder,m,['result.json']+(['checks.json'] if not spec['reuse'] else []))

def replay_reference(t,m):
    L,C,np,torch=dependencies()
    with gpu_lease():
        L,C,np,torch,obj,grasps,ps,init,goal=context(t,'cuda:0');C.set_init_seed(t['seed']);p=ps['sum']
        opt=p._optimize_N_steps(p._transform_to_9d(init),p._transform_to_9d(goal),t['N'],1000,10,.3,L.WORKSPACE,.1,False,update='langevin')
        torch.cuda.synchronize();h=opt['history'];source=reference_path(t,True)
        with np.load(source/'sum.npz') as z:
            np.testing.assert_array_equal(np.stack(h['planar_params']),z['history_planar'])
            np.testing.assert_array_equal(np.stack(h['skeleton_indices']),z['history_skeleton'])
            np.testing.assert_allclose(np.stack(h['losses']),z['history_own'],rtol=1e-6,atol=1e-5)
        assert rng_fingerprint(torch)==read(source/'generated.json')['arms']['sum']['final_rng_sha256']
        return dict(task=t['id'],N=t['N'],all_11_pose_states_exact=True,matched_rng=True)
