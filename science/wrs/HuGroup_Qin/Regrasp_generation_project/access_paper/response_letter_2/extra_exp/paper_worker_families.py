"""Paper-defined reruns with original fixed inputs and query-atomic output."""
import time
import numpy as np
import torch

class PaperFamilies:
    def run_one_step(self):
        from run_non_r21_paper_worker import C,L,HERE,module,atomic
        M=module('paper_r323',HERE/'paper_one_step_support.py')
        T=M.T
        self.ebm=T._load_nll_ebm(T._nll_tableI_ckpt(self.obj),self.obj,self.device)
        self.h=T._nll_tableI_h(self.obj)
        self.obj_cm,self.fs=C.setup_object_env(self.obj)
        M.require_ebm_stables(self.obj,self.fs)
        known=C.load_grasp_candidates(self.obj,top_n=200,grasp_role='table_I_known')
        for rec in self.task['records']:
            self.query=rec['pair_id']
            pair=rec['pair']
            T0=C.make_T(pair['init_pos'],pair['init_rotmat'])
            T1=C.make_T(pair['goal_pos'],pair['goal_rotmat'])
            for role in ('known','unseen'):
                self.grasps=known if role=='known' else C.load_grasp_candidates(self.obj,top_n=200,grasp_role='table_I_unseen')
                if self.grasps is None: raise RuntimeError('Missing frozen unseen grasp pool')
                self.robot,self.reasoner=C.setup_robot_and_reasoner(self.grasps)
                specs=[('Jseq','Jseq',20,.1,'langevin')]
                if role=='known': specs += [('J0','Jseq_plus',20,.1,'langevin'),('Jh','Jseq_h',20,.1,'langevin'),('tau0','Jseq',20,0.,'langevin'),('k0','Jseq',0,.1,'langevin'),('nograd','Jseq',20,.1,'nograd')]
                for arm,cost,steps,noise,update in specs:
                    key=f'p{self.query}_{role}_{arm}'
                    if self.done(key): continue
                    planner=self.wrap(C.get_cost_mode_planner_class()(ebm_model=self.ebm,shared_grasp_threshold=self.h,fs_reference_poses=self.fs,grasp_list=self.grasps,device=self.device,cost_mode=cost,use_ee_value=C.use_ee_value_for_object(self.obj)))
                    # Preserve the original Table-I driver budget: random stable skeleton,
                    # 1000 particles, 20 steps. Seed each query identically across arms.
                    with generation_lock(self.root,self.task['id'],self.query,role,arm):
                        cached=load_generation(self.root,self.task['id'],self.query,role,arm,steps)
                        if cached is not None:
                            opt,elapsed=cached
                            generation_cached=True
                        else:
                            C.set_seed(42+self.query)
                            t=time.perf_counter()
                            opt=planner._optimize_N_steps(planner._transform_to_9d(T0),planner._transform_to_9d(T1),1,1000,steps,.3,L.WORKSPACE,noise,verbose=False,update=update)
                            elapsed=time.perf_counter()-t
                            store_generation(self.root,self.task['id'],self.query,role,arm,steps,opt,elapsed)
                            generation_cached=False
                    hist=opt['history']
                    pp=np.asarray(hist['planar_params'][-1]);sk=np.asarray(hist['skeleton_indices'][-1]);own=np.asarray(hist['losses'][-1]).reshape(-1)
                    scorer=C.get_cost_mode_planner_class()(ebm_model=self.ebm,shared_grasp_threshold=self.h,fs_reference_poses=self.fs,grasp_list=self.grasps,device=self.device,cost_mode='Jseq_plus',use_ee_value=C.use_ee_value_for_object(self.obj))
                    common=M.plus_scores(scorer,T0,T1,pp,sk)
                    hist_pp=np.concatenate([np.asarray(p) for p in hist['planar_params']]); hist_sk=np.concatenate([np.asarray(p) for p in hist['skeleton_indices']]);hist_scores=np.concatenate([np.asarray(p).reshape(-1) for p in hist['losses']])
                    batches=self.out/'batches';batches.mkdir(exist_ok=True)
                    tmp=batches/(key+'.tmp.npz'); final=batches/(key+'.npz')
                    np.savez_compressed(tmp,planar=pp,skeleton=sk,own=own,common=common,history_planar=hist_pp,history_skeleton=hist_sk,history_scores=hist_scores)
                    tmp.replace(final)
                    del opt,hist
                    # Analytical hard check once per final candidate, reused for both rankings.
                    self.phase='hard_check';self.progress(arm=arm,role=role)
                    counts=[]
                    for i in range(len(pp)):
                        counts.append(L.hard_seq(planner,pp[i],sk[i],T0,T1,self.reasoner,self.obj_cm)[1])
                        if i%25==0:self.progress(arm=arm,role=role,candidate=i,total=len(pp))
                    counts=np.asarray(counts)
                    metrics={}
                    for ranking,scores in [('own',own),('common',common)]:
                        order=np.argsort(scores)
                        metrics[ranking]={str(k):dict(sv=100*float(np.mean(counts[order[:k]]>0)),pass_any=int(np.any(counts[order[:k]]>0)),cmin_mean=float(np.mean(counts[order[:k]])),zero=float(np.mean(counts[order[:k]]==0))) for k in (10,50,200)}
                    # Pooled-history Top-K is distinct from final-batch and checked explicitly.
                    pool=[]
                    for i in np.argsort(hist_scores)[:200]:pool.append(L.hard_seq(planner,hist_pp[i],hist_sk[i],T0,T1,self.reasoner,self.obj_cm)[1])
                    self.save(key,dict(pair_id=self.query,arm=arm,role=role,seed=42+self.query,grasp_count=len(self.grasps),batch_size=1000,stable_mode='random',iterations=steps,noise=noise,update=update,optimization_seconds=elapsed,generation_cached=generation_cached,generation_timing='wall time including GPU queue; excludes analytical verification; scheduling dependent',full_rate=100*float(np.mean(counts>0)),metrics=metrics,history_top={str(k):dict(sv=100*float(np.mean(np.asarray(pool[:k])>0)),pass_any=int(np.any(np.asarray(pool[:k])>0))) for k in (10,50,200)},counts=counts.tolist(),batch_file=str(final)))
                    C.cleanup(planner,scorer);L.empty_cuda()
                C.cleanup(self.robot,self.reasoner)

    def run_cross_ee(self):
        from run_non_r21_paper_worker import C,L,HERE,OLD,module
        M=module('paper_cross',OLD/'e5_cross_ee/support.py')
        tr,te,model=(self.task[k] for k in ('train','test','model'))
        self.obj_cm,self.fs=C.setup_object_env(self.obj)
        hard=C.load_ee_grasp_candidates(self.obj,te,top_n=200)
        robot,reasoner=C.setup_ee_robot_and_reasoner(te,hard)
        use_w=model=='19d'
        ebm=C.load_ee_ebm(self.obj,tr,self.device,use_no_eevalue=not use_w)
        h=C.load_ee_threshold(self.obj,tr,use_no_eevalue=not use_w)
        eg=M.ebm_grasp(hard,tr,use_w)
        planner=self.wrap(C.get_cost_mode_planner_class()(ebm_model=ebm,shared_grasp_threshold=h,fs_reference_poses=self.fs,grasp_list=eg,device=self.device,cost_mode='Jseq',use_ee_value=use_w))
        for rec in self.task['records']:
            self.query=rec['pair_id'];key=f'p{self.query}'
            if self.done(key):continue
            C.set_init_seed(M.qseed(self.obj,te,self.query))
            pair={k:np.asarray(v) for k,v in rec['pair'].items()}
            row=M.run_query(planner,ebm,h,pair,hard,self.fs,reasoner,self.obj_cm,self.device,use_w,100,100)
            self.save(key,dict(pair_id=self.query,train_ee=tr,test_ee=te,model=model,family=M.family(tr,te),h=float(h),ktop=100,**row))

    def run_pose_budget(self):
        from run_non_r21_paper_worker import C,L,HERE,module,atomic
        M=module('paper_pose',HERE/'paper_pose_budget_support.py')
        budget=self.task['budget'];self.context(pose_budget=budget)
        feas=M.sets_of(self.labels[:budget]);g2n=[set() for _ in range(20)]
        for i,gs in enumerate(feas):
            for g in gs:g2n[g].add(i)
        probe=self.planner(0.)
        with self.gpu():h,f1=M.calibrate(probe,self.poses,feas,42+budget)
        atomic(self.out/'calibration.json',dict(h=h,f1=f1,seed=42+budget))
        for rec in self.task['records']:
            self.query=rec['pair_id'];T0,T1=self.endpoints(rec)
            gi,gj=M.sets_of(self.labels[[int(rec['i']),int(rec['j'])]])
            gs,gn=M.graph_n(feas,g2n,gi,gj,5)
            for name,lam in [('J0',0.),('Jseq',.5)]:
                key=f'p{self.query}_{name}'
                if self.done(key):continue
                planner=self.planner(lam);C.set_init_seed(42+self.query)
                start=time.perf_counter();returned=None
                for n in range(1,6):
                    opt=planner._optimize_N_steps(planner._transform_to_9d(T0),planner._transform_to_9d(T1),n,1000,10,.3,M.P.WORK,.1,verbose=False)
                    hist=opt['history']
                    returned=M.P.energy_sequence(planner,hist['planar_params'][-1],np.asarray(hist['skeleton_indices'][-1]),hist['losses'][-1],T0,T1,h,50)
                    del opt;L.empty_cuda()
                    if returned is not None:break
                elapsed=time.perf_counter()-start
                valid=int(returned is not None and M.P.analytical_ok(returned,gi,gj,self.grasps,self.reasoner,self.obj_cm))
                self.save(key,dict(pair_id=self.query,arm=name,lambda_reg=lam,shr=valid,r_ret=int(returned is not None),ebm_N=None if returned is None else len(returned)-2,t_e=elapsed,dh=int(gs=='path'),graph_N=gn,graph_status=gs,offgrid=int(valid and gs!='path'),rng_seed=42+self.query,h=h))

# Generation-only cache: does not contain hard-check outcomes or query commits.
import contextlib,fcntl,hashlib,json,socket
CACHE_VERSION='paper-onestep-generation-cache-v1'

def _generation_paths(root,task,query,role,arm):
    from pathlib import Path
    root=Path(root)
    directory=root/'generation_cache'/socket.gethostname()/task
    directory.mkdir(parents=True,exist_ok=True)
    stem=f'p{query}_{role}_{arm}'
    return directory/(stem+'.json'),directory/(stem+'.npz'),directory/(stem+'.lock')

@contextlib.contextmanager
def generation_lock(root,task,query,role,arm):
    _,_,p=_generation_paths(root,task,query,role,arm)
    with p.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        yield

def load_generation(root,task,query,role,arm,steps):
    from pathlib import Path
    meta,data,_=_generation_paths(root,task,query,role,arm)
    if not meta.exists():return None
    m=json.loads(meta.read_text())
    expected=dict(version=CACHE_VERSION,task=task,query=query,role=role,arm=arm,seed=42+query,batch_size=1000,iterations=steps,host=socket.gethostname(),manifest_sha256=hashlib.sha256((Path(root)/'manifest.json').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    if any(m.get(k)!=v for k,v in expected.items()):raise RuntimeError('Generation cache identity mismatch: '+str(meta))
    if hashlib.sha256(data.read_bytes()).hexdigest()!=m['data_sha256']:raise RuntimeError('Generation cache hash mismatch')
    with np.load(data) as z:
        pp=z['planar'];sk=z['skeleton'];loss=z['losses']
    if pp.shape!=(steps+1,1000,1,3) or sk.shape!=(steps+1,1000,1) or loss.shape!=(steps+1,1000):raise RuntimeError('Generation cache shape mismatch')
    return dict(history=dict(planar_params=list(pp),skeleton_indices=list(sk),losses=list(loss))),float(m['generation_wall_seconds'])

def store_generation(root,task,query,role,arm,steps,opt,elapsed):
    from pathlib import Path
    from run_non_r21_paper_worker import atomic
    meta,data,_=_generation_paths(root,task,query,role,arm)
    hist=opt['history'];pp=np.asarray(hist['planar_params']);sk=np.asarray(hist['skeleton_indices']);loss=np.asarray(hist['losses']).reshape(steps+1,1000)
    if pp.shape!=(steps+1,1000,1,3) or sk.shape!=(steps+1,1000,1):raise RuntimeError('Unexpected native history shape')
    tmp=data.with_name(data.stem+'.tmp.npz');np.savez(tmp,planar=pp,skeleton=sk,losses=loss);tmp.replace(data)
    atomic(meta,dict(version=CACHE_VERSION,task=task,query=query,role=role,arm=arm,seed=42+query,batch_size=1000,iterations=steps,host=socket.gethostname(),manifest_sha256=hashlib.sha256((Path(root)/'manifest.json').read_bytes()).hexdigest(),source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),device=torch.cuda.get_device_name(),torch_version=torch.__version__,generation_wall_seconds=elapsed,timing='generation wall time including GPU queue; excludes analytical verification; scheduling-dependent',data_sha256=hashlib.sha256(data.read_bytes()).hexdigest()))

