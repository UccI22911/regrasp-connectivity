#!/usr/bin/env python3
"""Paper-formula N=1 rerun on the frozen Table I queries. Historical code is unmodified."""
from __future__ import annotations
import argparse, copy, gc, hashlib, json, os, pickle, platform, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import paper_one_step_support as R
import run_r21_generate_rank_native as F
import r21_table1_objective as O
from trajectory_validator import _check_grasp_at_pose

HERE = Path(__file__).resolve().parent
OBJECTS = ('bottle', 'mug', 'cracker_box', 'power_drill', 'pitcher', 'chips_can', 'bunny_lowpoly', 'big_screwer')
PROTOCOL = '''# 正文公式下的大抓取池 one-step 配对实验

八物体，原 Table I 每物体100条固定查询全部保留，不按新结果替换。此为旧基准重新评估，不是全新独立泛化测试。目标严格采用正文相邻 Q_pair 的和与平衡项，alpha=1；J0=lambda_reg=0，Jseq=lambda_reg=0.5。禁止使用旧triplet_mean代替正文公式。

主实验使用原Table I known池前200抓取（不足时用实际数量，Mug195）和同一对应NLL模型。N=1，每个稳定模式精确200个连续均匀初值，总数200S；原生enumerate初始化。两组共享初值、模式与逐元素高斯噪声。20次原生Langevin更新，lr=0.3，sigma_k=0.1(1-k/20)，batch mean反传，工作区x[-.45,.45]、y[.1,.6]、yaw模2pi。离散模式固定，最终状态评价，不挑最好历史状态、不调整权重、学习率或步数。

GPU计算模型、梯度与更新。为保留大批量的原生更新和矩阵批大小，用非重入activation checkpoint重算反传激活节省显存，不减batch、不混合精度；先核对相同小批有/无checkpoint数值与梯度，再用独立正文公式核验每查询值/梯度与最终全批分数。每物体首条查询核对两步原生更新递推及噪声回放。

全部初始及两种最终池用原多解IK/碰撞规则解析验证，不用EBM门筛选。端点全抓取检查一次，中间检查两端可行抓取的并集，精确恢复两边共享数量；其余mask=-1。既有图查询筛选的标签不是新解析真值。重新核对端点各自非空、无直接共享，并在既有图witness每模式最多20个的固定预算内重新验证连接点；条件不符不替换，同时报告全部查询和合格查询。图的实际分辨率写入manifest，旧图未必是正文所写5cm，不能隐去此差异。

主指标：1）全池解析有效率的Jseq-J0差，隔离生成作用；2）共同J0排序的V200差，对齐大池one-step读数。另报告两个生成池各自用J/J0排序的2x2结果、V1/5/10/50/200、至少一个成功的S_K、Cmin和空弱边比例。V_K是候选有效率，S_K是查询命中，严格区分。先查询内统计，再物体等权；查询配对/物体分层bootstrap，不能把seed当独立重复。

密度子实验：每物体预先独立均匀选10个原查询，用相同大池模型、相同初值/模式/逐元素噪声、同总batch、同预算，仅将聚合池换为主池的前20个抓取，比较两种lambda。它是嵌套子集，不是此前10k模型的指定FPS20，二者不可混淆。主池两臂结果直接复用，不重复计样本。单列20池端点非空、无直接共享、重新验证witness的情况；不因为某池无解而重抽查询。分别报告所有固定查询与两池均有解析witness的配对层，以区别覆盖增益与平衡项收益。

原始CSV、模型、旧优化器、旧结果和论文均不修改。冻结源码、模型、查询、抓取顺序及图输入哈希；运行结果写入新目录并可断点续跑。先完成每物体首条的实现验证，不按正负结果改设计。分阶段输出是进度，不是最终确认结论。
'''

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p, x):
    p = Path(p); p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(x, indent=2, ensure_ascii=False,
                           default=lambda v: v.tolist() if hasattr(v, 'tolist') else float(v), allow_nan=False)+'\n')
    t.replace(p)

def graph_path(obj):
    name = f'{obj}_g200_target20000_theta60_stable{R.C.EXPECTED_N_STABLE[obj]}_v2.pickle'
    for d in ('discrete_graph_cache_datascale', 'discrete_graph_cache'):
        p = Path(R.EXTRA)/'results'/d/name
        if p.exists(): return p
    raise FileNotFoundError(name)

def config(root):
    import mid_pose_traj_optimization as P, trajectory_validator as V
    paths = [Path(__file__), Path(O.__file__), Path(F.__file__), Path(R.__file__),
             Path(R.C.__file__), Path(R.T.__file__), Path(P.__file__), Path(V.__file__)]
    cfg = dict(version='table1_paper_g200_v1', objects=OBJECTS, seed=2026111509,
               queries_per_object=100, density_queries_per_object=10, per_mode=200,
               steps=20, lr=.3, noise_scale=.1, alpha=1., beta=.5,
               workspace=[[-.45,.45],[.1,.6],[0.,2*np.pi]], activation_checkpoint=True,
               K=[1,5,10,50,200], bootstrap_seed=2026111519,
               source_hashes={str(p.resolve()):sha(p) for p in paths},
               protocol_sha256=hashlib.sha256(PROTOCOL.encode()).hexdigest())
    cfg = json.loads(json.dumps(cfg)); root.mkdir(parents=True,exist_ok=True)
    if (root/'config.json').exists(): assert json.loads((root/'config.json').read_text()) == cfg, 'Frozen source/config changed'
    else:
        dump(root/'config.json',cfg); (root/'PROTOCOL.md').write_text(PROTOCOL)
        (root/'source').mkdir()
        for p in paths: shutil.copy2(p,root/'source'/p.name)
    return cfg

def freeze_object(root, obj, cfg):
    out=root/obj/'manifest.json'
    if out.exists():
        m=json.loads(out.read_text())
        assert all(sha(v['path'])==v['sha256'] for v in m['inputs'].values())
        return m
    args=type('A',(),dict(tableI_pair_dir=R.PAIR_DIR))()
    pairs=R.T._load_tableI_pairs(obj,args); assert len(pairs)==100
    cm,fs=R.C.setup_object_env(obj); R.require_ebm_stables(obj,fs)
    grasps=R.C.load_grasp_candidates(obj,top_n=200,grasp_role='table_I_known')
    inp=dict(checkpoint=Path(R.T._nll_tableI_ckpt(obj)), threshold=Path(R.T._E1C)/(obj+'.json'),
             queries=Path(R.PAIR_DIR)/(obj+'_pose_pairs.pickle'), graph=graph_path(obj))
    for k in ('mesh','grasp'): inp[k]=Path(R.C.get_object_paths(obj)[k])
    fp=R.C.OBJECT_REGISTRY[obj].get('fs_poses_pickle')
    if fp: inp['stable_poses']=Path(fp)
    with inp['graph'].open('rb') as f: graph=pickle.load(f)
    density=sorted(np.random.default_rng(np.random.SeedSequence([cfg['seed'],OBJECTS.index(obj),99])).choice(100,10,replace=False).tolist())
    m=dict(object=obj,queries=[dict(pair_id=i,**q) for i,q in enumerate(pairs)],
           density_pair_ids=density,grasp_count=len(grasps._grasp_list),
           grasp_source_indices=grasps._source_indices.tolist(), stable_modes=len(fs._poses),
           batch_size=cfg['per_mode']*len(fs._poses),graph_metrics=graph['metrics'],
           stable_poses=[(np.asarray(a).tolist(),np.asarray(b).tolist()) for a,b in fs._poses],
           inputs={k:dict(path=str(p.resolve()),sha256=sha(p)) for k,p in inp.items()})
    dump(out,m); print('FROZEN',obj,'G',m['grasp_count'],'B',m['batch_size'],'density',density,flush=True)
    return m

class Context:
    def __init__(self,obj,manifest,device):
        self.obj=obj; self.device=device; self.manifest=manifest
        self.cm,self.fs=R.C.setup_object_env(obj); R.require_ebm_stables(obj,self.fs)
        self.full=R.C.load_grasp_candidates(obj,top_n=200,grasp_role='table_I_known')
        assert self.full._source_indices.tolist()==manifest['grasp_source_indices']
        assert len(self.full._grasp_list)==manifest['grasp_count']
        self.robot,self.reasoner=R.C.setup_robot_and_reasoner(self.full)
        self.model=R.T._load_nll_ebm(manifest['inputs']['checkpoint']['path'],obj,device)
        self.model.requires_grad_(False); self.dim=int(self.model.model[0].in_features)
        self.h=R.T._nll_tableI_h(obj); self.base_forward=self.model.forward
        with open(manifest['inputs']['graph']['path'],'rb') as f:self.graph=pickle.load(f)
        res=self.graph['metrics']['grid_xy_resolution']
        self.axes=(np.arange(-.45,.45+1e-8,res),np.arange(.1,.6+1e-8,res),np.arange(0,2*np.pi-1e-8,np.pi/3))
        assert np.prod([len(a) for a in self.axes])*len(self.fs._poses)==self.graph['metrics']['n_grid_nodes']
        self.set_pool(len(self.full._grasp_list));self.enable_checkpoint()
    def enable_checkpoint(self):
        base=self.base_forward
        def forward(x):
            return checkpoint(base,x,use_reentrant=False,preserve_rng_state=False) if torch.is_grad_enabled() and x.requires_grad else base(x)
        self.model.forward=forward
    def set_pool(self,g):
        self.grasps=copy.copy(self.full); self.grasps._grasp_list=self.full._grasp_list[:g]
        self.grasps._source_indices=self.full._source_indices[:g].copy()
        self.planner=R.C.get_cost_mode_planner_class()(ebm_model=self.model,shared_grasp_threshold=self.h,
          fs_reference_poses=self.fs,grasp_list=self.grasps,device=self.device,cost_mode='Jseq',
          use_ee_value=self.dim==19,path_loss_mode='pairwise_sum',skeleton_mode='enumerate')
    def pose(self,p,mode):
        import wrs.basis.robot_math as rm
        pos=np.array([p[0],p[1],self.fs._poses[int(mode)][0][2]])
        return pos,rm.rotmat_from_euler(0,0,p[2])@self.fs._poses[int(mode)][1]
    def grid_pose(self,nid):
        mode,i,j,k=np.unravel_index(int(nid),(len(self.fs._poses),*[len(a) for a in self.axes]))
        return self.pose([self.axes[0][i],self.axes[1][j],self.axes[2][k]],mode),int(mode)
    def mask(self,pos,rot,gids):
        cache={};out=np.full(len(self.full._grasp_list),-1,np.int8)
        for gid in gids:out[gid]=int(_check_grasp_at_pose(gid,pos,rot,self.full,self.reasoner,self.cm,cache)[0])
        return out
    def qualification(self,mi,mg,g,rng):
        a=set(np.flatnonzero(mi[:g]>0));b=set(np.flatnonzero(mg[:g]>0));post=self.graph['grasp_to_candidates']
        left=set().union(*(set(post.get(i,())) for i in a)) if a else set()
        right=set().union(*(set(post.get(i,())) for i in b)) if b else set()
        known=sorted(left&right);by_mode={}
        for nid in known:
            _,mode=self.grid_pose(nid);by_mode.setdefault(mode,[]).append(nid)
        witness=[];attempts=[];gids=sorted(a|b)
        for mode,ids in sorted(by_mode.items()):
            for nid in rng.permutation(ids)[:20]:
                (pos,rot),_=self.grid_pose(nid);m=self.mask(pos,rot,gids)
                passed=bool(((m[:g]>0)&(mi[:g]>0)).any() and ((m[:g]>0)&(mg[:g]>0)).any())
                attempts.append(dict(node=int(nid),mode=mode,passed=passed))
                if passed:witness.append(dict(node=int(nid),mode=mode));break
        return dict(endpoints_nonempty=bool(a and b),direct_shared=len(a&b),stored_grid_witnesses=len(known),
          verified_witnesses=witness,witness_attempts=attempts,qualified=bool(a and b and not(a&b) and witness))

def initial(ctx,pid,cfg):
    a,b=map(int,np.random.SeedSequence([cfg['seed'],OBJECTS.index(ctx.obj),pid]).generate_state(2))
    np.random.seed(a);sk,p0=ctx.planner._initialize_trajectories(1,ctx.manifest['batch_size'],cfg['workspace'])
    assert np.array_equal(np.bincount(sk[:,0]),np.full(len(ctx.fs._poses),cfg['per_mode']))
    return p0,sk,a,b

def score_history(ctx,h,sk,ti,tg):
    rows=[]
    with torch.no_grad():
        for p in h:
            cc,q=O.evaluate(ctx,torch.tensor(p,device=ctx.device),sk[:,0],ti,tg)
            rows.append(torch.cat((q,cc['Jseq'][:,None],cc['J0'][:,None]),1).cpu().numpy())
    return np.stack(rows)

def one(ctx,root,q,cfg,validate=False):
    pid=q['pair_id'];folder=root/ctx.obj/'benchmark';folder.mkdir(parents=True,exist_ok=True)
    meta=folder/f'q{pid}.json'
    if meta.exists():
        m=json.loads(meta.read_text());assert all(sha(folder/k)==v for k,v in m['artifacts'].items())
        print('RESUME',ctx.obj,pid,flush=True);return
    start=time.perf_counter();gmax=len(ctx.full._grasp_list)
    ctx.set_pool(gmax);p0,sk,init_seed,noise_seed=initial(ctx,pid,cfg)
    ti=ctx.planner._transform_to_9d(R.C.make_T(q['init_pos'],q['init_rotmat']))
    tg=ctx.planner._transform_to_9d(R.C.make_T(q['goal_pos'],q['goal_rotmat']))
    mi=ctx.mask(np.asarray(q['init_pos']),np.asarray(q['init_rotmat']),range(gmax))
    mg=ctx.mask(np.asarray(q['goal_pos']),np.asarray(q['goal_rotmat']),range(gmax))
    gids=np.flatnonzero((mi>0)|(mg>0));cache={};artifacts={};pools=[gmax]
    if pid in ctx.manifest['density_pair_ids']:pools.append(20)
    print('START',ctx.obj,pid,'B',len(p0),'G',gmax,'endpoint_union',len(gids),'pools',pools,flush=True)
    for g in pools:
        path=folder/f'q{pid}_g{g}.npz';jp=path.with_suffix('.json')
        if path.exists() and jp.exists():
            info=json.loads(jp.read_text());assert info['sha256']==sha(path)
            artifacts[path.name]=sha(path);artifacts[jp.name]=sha(jp);continue
        ctx.set_pool(g);pool_start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        qual=ctx.qualification(mi,mg,g,np.random.default_rng([cfg['seed'],OBJECTS.index(ctx.obj),pid,g,907]))
        audit=O.audit(ctx,p0[:16,0,:],sk[:16,0],ti,tg)
        if validate:
            ctx.model.forward=ctx.base_forward
            uncheckpointed=O.audit(ctx,p0[:16,0,:],sk[:16,0],ti,tg)
            ctx.enable_checkpoint();assert audit==uncheckpointed
            audit['checkpoint_reference_equal']=True
        out=dict(initial_poses=p0[:,0,:],stable=sk[:,0],endpoint_masks=np.stack((mi[:g],mg[:g])),grasp_source_indices=ctx.full._source_indices[:g])
        histories={};rng=[];times={}
        for arm,mode in [('Jseq','Jseq'),('J0','Jseq_plus')]:
            ctx.planner.cost_mode=mode
            if validate:
                trace,_,_,_=F.native(ctx.planner,ti,tg,p0,sk,cfg,noise_seed,2)
                ref=F.manual_two_steps(ctx.planner,ti,tg,p0,sk,cfg,noise_seed)[:,:,0,:]
                err=float(np.abs(trace-ref).max());assert err<=1e-7,err
                audit[arm+'_two_step_max_error']=err
            then=time.perf_counter();h,loss,before,after=F.native(ctx.planner,ti,tg,p0,sk,cfg,noise_seed)
            torch.cuda.synchronize();times[arm]=time.perf_counter()-then
            pred=score_history(ctx,h,sk,ti,tg);col=2 if arm=='Jseq' else 3
            err=float(np.abs(pred[:,:,col]-loss).max());assert np.allclose(pred[:,:,col],loss,atol=1e-3,rtol=1e-4),err
            audit[arm+'_all_history_score_max_error']=err
            out[arm+'_poses']=h;out[arm+'_losses']=loss;out[arm+'_predicted']=pred
            histories[arm]=h;rng.append((before,after))
            print('GENERATED',ctx.obj,pid,g,arm,round(times[arm],2),flush=True)
        assert all(np.array_equal(rng[0][i],rng[1][i]) for i in (0,1))
        torch.manual_seed(noise_seed)
        out['standard_noise']=np.stack([torch.randn_like(torch.tensor(p0,device=ctx.device)).cpu().numpy()[:,0,:] for _ in range(cfg['steps'])])
        assert np.array_equal(torch.cuda.get_rng_state().cpu().numpy(),rng[0][1])
        audit['shared_noise_rng_equal']=True
        out['initial_predicted']=out['Jseq_predicted'][0]
        then=time.perf_counter();checked=0
        for label,pp in [('initial',p0[:,0,:])]+[(a,histories[a][-1]) for a in ['Jseq','J0']]:
            masks=np.full((len(pp),g),-1,np.int8)
            need=[int(i) for i in gids if i<g]
            for b,p in enumerate(pp):
                key=(int(sk[b,0]),*p.tolist())
                if key not in cache:cache[key]=np.full(gmax,-1,np.int8)
                missing=[i for i in need if cache[key][i]<0]
                if missing:
                    pos,rot=ctx.pose(p,sk[b,0]);new=ctx.mask(pos,rot,missing);cache[key][missing]=new[missing];checked+=len(missing)
                masks[b]=cache[key][:g]
                if b and b%200==0:print('CHECK',ctx.obj,pid,g,label,b,'/',len(pp),flush=True)
            counts=np.stack((((masks>0)&(mi[:g]>0)).sum(1),((masks>0)&(mg[:g]>0)).sum(1)),1)
            out[label+'_masks']=masks;out[label+'_counts']=counts
            print('VERIFIED',ctx.obj,pid,g,label,int((counts>0).all(1).sum()),'/',len(pp),flush=True)
        assert all(np.isfinite(v).all() for v in out.values() if np.issubdtype(np.asarray(v).dtype,np.floating))
        tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**out);tmp.replace(path)
        info=dict(object=ctx.obj,pair_id=pid,grasp_count=g,batch_size=len(p0),init_seed=init_seed,noise_seed=noise_seed,
          **qual,math_audit=audit,generation_seconds=times,analytical_seconds=time.perf_counter()-then,
          analytical_grasp_calls=checked,peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(),
          seconds=time.perf_counter()-pool_start,sha256=sha(path))
        dump(jp,info);artifacts[path.name]=sha(path);artifacts[jp.name]=sha(jp)
    dump(meta,dict(object=ctx.obj,pair_id=pid,seconds=time.perf_counter()-start,artifacts=artifacts))
    print('DONE',ctx.obj,pid,round(time.perf_counter()-start,2),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--stage',choices=['freeze','pilot','run'],required=True);ap.add_argument('--objects',default=','.join(OBJECTS))
    ap.add_argument('--pair-start',type=int,default=0);ap.add_argument('--pair-end',type=int,default=100)
    a=ap.parse_args();torch.set_num_threads(1);cfg=config(a.root)
    manifests={o:freeze_object(a.root,o,cfg) for o in OBJECTS}
    if a.stage=='freeze':return
    assert torch.cuda.is_available(),'CUDA required'
    dump(a.root/'runtime.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),python=platform.python_version(),pid=os.getpid()))
    for obj in a.objects.split(','):
        ctx=Context(obj,manifests[obj],torch.device('cuda:0'))
        queries=manifests[obj]['queries'][a.pair_start:(a.pair_start+1 if a.stage=='pilot' else a.pair_end)]
        for q in queries:one(ctx,a.root,q,cfg,validate=q['pair_id']==0)
        del ctx;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
