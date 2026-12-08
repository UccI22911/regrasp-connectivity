#!/usr/bin/env python3
"""Frozen J0/Jseq generation x ranking experiment using native Langevin updates.
All analytical labels refer to the matching fixed 20-grasp pool.
"""
from __future__ import annotations
import argparse, gc, hashlib, json, platform, shutil, time
from pathlib import Path
import numpy as np
import torch
import run_r21_seed_fate as S
import r21_native_objective as N

HERE=Path(__file__).resolve().parent
OBJECTS=S.OBJECTS
GENERATORS=('Jseq','J0')
PROTOCOL='''# 原生更新下的 Jseq/J0 生成与排序分离：冻结方案

## 问题与目标

在统一论文公式、固定20抓取的条件下，分别检验 Jseq 的梯度生成作用和相同候选上的排序作用。J0=Q1+Q2；Jseq=J0+0.5(Q1-Q2)^2，alpha=1。每条边各自对20个抓取做 mean-normalized log-sum-exp，允许两条边使用不同抓取。旧版同一个g跨三位姿汇聚的代价不进入主对比。

## 查询与共同输入

八物体各预先抽取2条开发、10条确认查询。统一从原10k记录中有存储可行抓取的位姿均匀生成新端点对；要求存储的两端抓取集不相交，且10000节点中有同时连接两端的witness，因此N=1。排除已识别历史manifest研究及r21_same实验的无向端点对；开发与确认也不重叠。新pair_id使用独立命名空间1000000起，不与旧查询ID作同义解释。端点仍来自原10k记录，不是未见姿态泛化测试。所有查询/输入哈希在开发运行前固定，不因结果补抽。

重新解析检查两端全部20抓取。主分析要求两端均有可行抓取、无直接共享抓取，并在固定最多20个/模式的图witness重查预算内找到至少一个两边连通的中间位姿。未通过条件者保留状态，进入全查询敏感性分析（若可计算），不替换。无witness仅表示该预算未找到，不宣称不可解。

每查询一个200候选的共享初始池；直接调用原生 _initialize_trajectories，所有稳定模式随机取样，连续x/y/yaw均匀取样，不筛选初始连通性，不保证池中有解。两个生成方法共享模式、位姿和逐元素高斯噪声；两种排序使用同一生成池和同一解析标签。

## 原生更新与公式审计

调用现有 _optimize_N_steps，N=1，batch=200，20步，lr=0.3，noise_scale=0.1，update=langevin。与本地代码一致：

    p[k+1] = project(p[k] - 0.3 * grad(mean_batch J) - 0.1*(1-k/20)*z[k])

因此每个候选梯度包含1/200的平均因子，不做物理步长归一化、梯度裁剪或独立调整学习率。工作区为本地代码既定x=[-0.45,0.45]、y=[0.1,0.6]米，yaw按2pi折返。离散模式固定。beta=0.5不调参。

两组只改变cost_mode并显式固定path_loss_mode=pairwise_sum。v4完整继承v3固定的96条查询和全部参数，不重新抽样。独立公式核验和模型评分采用与原生相同的矩阵批大小，避免缓存端点的小批float32舍入放大；不放宽检查阈值，不改变原生优化器。v3记录保留并作轨迹等价核对，不重复计为独立样本。临时注入相同初始化，不编辑原优化器。保存原生21个状态、损失、全部模式以及可复现共同噪声；核对两次原生调用前后CUDA RNG状态相同。每个物体第一条开发查询用独立两步递推核对原生更新；每查询核对显式公式和原生值/梯度，并记录与旧joint聚合的差异。

这是原生更新算子在指定200候选预算下的实验，不声称复现原200-grasp基准，也不把1/200与其他batch的平均梯度直接混为等强度更新。

## 真值与读数

使用同一 trajectory_validator 多解IK/碰撞检查，无EBM预筛。两端全20池检查，中间只检查两端可行抓取并集，精确恢复两边共享数量；未检查的抓取mask=-1。初始池和两种最终池全量检查，不做排名筛选后才检验。检查全20池/并集及反序枚举的一致性。

主读数：

1. **生成效应G**：Jseq最终池相对J0最终池的全池解析有效率差，完全不依赖排序。
2. **排序效应R**：在两种生成池上，Jseq排序相对J0排序的Top-5候选有效率差，再对两种来源等权平均。两个同池差也分别报告。
3. **联合表现**：Jseq生成+Jseq排序与J0生成+J0排序的Top-5有效率差。

全部交叉单元同时报告K=1,5,10,50,200的候选有效率V_K、至少一个有效候选的查询成功S_K，以及任意有效候选的池覆盖率oracle。无有效候选的池仍在分母中；条件排名漏检率只作辅助。静止初始池同样按两种代价排序作为参考。

辅助诊断保存初始/最终解析瓶颈数量、初始断连→最终连通与相反转移；全21步只保存位姿/模型分数，未逐步解析验证，不能由此报告真实首次进入或永不退出。记录梯度范数、实际步长、确定性梯度与噪声比、预测得分差及初始梯度方向。所有分析不采用历史最佳状态，不替换失败seed，不重新规划。

主统计按查询计算配对差，再查询平均、物体等权平均；物体/查询分层配对bootstrap给探索性95%区间。两种主读数均完整报告，不只选择获胜指标。只对独立确认集解释确认结果，开发集单列。不把相关seed当作独立实验重复，不对多个K挑显著值。

## 解释范围与停止规则

检验有限候选的mid-pose连通质量，不宣称完整机器人路径冷启动或普遍优势。全模式均匀初始化会包含没有已知可行区域的模式，模式内条件读数另标为辅助。保留负例与未资格查询。开发仅用于发现实现错误，不按表现调整beta、步长、噪声、候选数、查询或主要指标；修复改变冻结源码时使用新版本目录并保留失败记录。确认完成后按全部预先读数报告。
'''

def dump(path,x):S.dump(path,x)
def sha(path):return S.sha(path)

def exclusions(root,obj):
    ids=set();pairs=set();sources=[]
    for path in sorted(root.parent.glob('r21*/*manifest.json'))+sorted(root.parent.glob('r21*/**/'+obj+'_manifest.json'))+sorted(root.parent.glob('r21*/'+obj+'/manifest.json')):
        if root in path.parents:continue
        try:m=json.loads(path.read_text())
        except (OSError,json.JSONDecodeError):continue
        if m.get('object')!=obj:continue
        lists=[]
        if isinstance(m.get('queries'),dict):lists.extend(v for v in m['queries'].values() if isinstance(v,list))
        for split in ('development','confirmation'):
            if isinstance(m.get(split),list):lists.append(m[split])
        before=len(ids)
        for values in lists:
            for q in values:
                if all(k in q for k in ('pair_id','i','j')):
                    ids.add(int(q['pair_id']));pairs.add(tuple(sorted((int(q['i']),int(q['j'])))))
        if len(ids)>before:sources.append(str(path.resolve()))
    csvpath=root.parent/'r21_same'/f'{obj}.csv'
    if csvpath.exists():
        import csv
        for q in csv.DictReader(csvpath.open()):
            ids.add(int(q['pair_id']));pairs.add(tuple(sorted((int(q['i']),int(q['j'])))))
        sources.append(str(csvpath.resolve()))
    return ids,pairs,sources

def config(root):
    import trajectory_validator as V, mid_pose_traj_optimization as P
    files=[Path(__file__),Path(N.__file__),Path(S.__file__),Path(S.Q.__file__),Path(S.Q.C.__file__),Path(S.Q.L.__file__),Path(V.__file__),Path(P.__file__)]
    cfg=dict(version='generate_rank_native_v4',objects=OBJECTS,seed=2026111407,development_queries=2,confirmation_queries=10,
      batch_size=200,steps=20,lr=.3,noise_scale=.1,alpha=1.,beta=.5,workspace=[[-.45,.45],[.1,.6],[0.,2*np.pi]],
      generators=GENERATORS,rankers=GENERATORS,ktop=[1,5,10,50,200],primary_ranking_k=5,
      source_hashes={str(p.resolve()):sha(p) for p in files},protocol_sha256=hashlib.sha256(PROTOCOL.encode()).hexdigest())
    cfg=json.loads(json.dumps(cfg));root.mkdir(parents=True,exist_ok=True);path=root/'config.json'
    if path.exists():assert json.loads(path.read_text())==cfg,'Frozen configuration/source changed'
    else:
        dump(path,cfg);(root/'PROTOCOL.md').write_text(PROTOCOL);(root/'source').mkdir()
        for p in files:shutil.copy2(p,root/'source'/p.name)
    assert sha(root/'PROTOCOL.md')==cfg['protocol_sha256']
    return cfg

def manifest(root,obj,cfg):
    path=root/obj/'manifest.json'
    if path.exists():return json.loads(path.read_text())
    banned,pairs,sources=exclusions(root,obj);rng=np.random.default_rng(np.random.SeedSequence([cfg['seed'],OBJECTS.index(obj)]))
    pack=S.Q.L.load_flat(obj);labels=np.asarray(pack['grouped_labels'])[:,:20]>0.5
    assert labels.shape==(10000,20)
    bits=(labels.astype(np.uint32)*(np.uint32(1)<<np.arange(20,dtype=np.uint32))).sum(1,dtype=np.uint32)
    endpoints=np.flatnonzero(bits);picked=[];seen=set();draws=0
    while len(picked)<cfg['development_queries']+cfg['confirmation_queries'] and draws<100000:
        draws+=1;i,j=map(int,rng.choice(endpoints,2,replace=False));pair=tuple(sorted((i,j)))
        if pair in pairs or pair in seen or bits[i]&bits[j]:continue
        witness=((bits&bits[i])>0)&((bits&bits[j])>0)
        if not witness.any():continue
        picked.append(dict(pair_id=1000000+len(picked),i=i,j=j,feas_i=np.flatnonzero(labels[i]).tolist(),
          feas_j=np.flatnonzero(labels[j]).tolist(),stored_witness_count=int(witness.sum())))
        seen.add(pair)
    assert len(picked)==cfg['development_queries']+cfg['confirmation_queries'],f'{obj}: insufficient fresh endpoint pairs'
    inputs=S.Q.L.nll_paths(obj)
    out=dict(object=obj,query_origin='new_uniform_nonempty_endpoints_from_10k',endpoint_sampling_draws=draws,eligible_endpoint_count=int(len(endpoints)),development=picked[:cfg['development_queries']],confirmation=picked[cfg['development_queries']:],
      exclusion_ids=len(banned),exclusion_pairs=len(pairs),exclusion_sources=sources,
      inputs={k:dict(path=inputs[k],sha256=sha(inputs[k])) for k in ('flat','ckpt','thr','csv','pairs_json')})
    dump(path,out);return out

def manual_two_steps(planner,ti,tg,p0,sk,cfg,noise_seed):
    torch.manual_seed(noise_seed);p=torch.tensor(p0,device=planner.device,requires_grad=True);hist=[p.detach().cpu().numpy().copy()]
    for k in range(2):
        loss=planner._compute_batch_path_loss(ti,tg,planner._assemble_poses(p,sk));g,=torch.autograd.grad(loss.mean(),p)
        with torch.no_grad():
            p-=cfg['lr']*g+torch.randn_like(p)*(cfg['noise_scale']*(1-k/2))
            p[:,:,0].clamp_(*cfg['workspace'][0]);p[:,:,1].clamp_(*cfg['workspace'][1]);p[:,:,2]%=2*np.pi
        hist.append(p.detach().cpu().numpy().copy())
    return np.stack(hist)

def native(planner,ti,tg,p0,sk,cfg,noise_seed,steps=None):
    original=planner._initialize_trajectories
    def fixed(N,B,bounds):
        assert N==1 and B==len(p0)
        return sk.copy(),p0.copy()
    planner._initialize_trajectories=fixed
    try:
        torch.manual_seed(noise_seed);before=torch.cuda.get_rng_state().cpu().numpy().copy()
        out=planner._optimize_N_steps(ti,tg,1,len(p0),cfg['steps'] if steps is None else steps,cfg['lr'],cfg['workspace'],cfg['noise_scale'],False,update='langevin')
        after=torch.cuda.get_rng_state().cpu().numpy().copy()
    finally:planner._initialize_trajectories=original
    hist=out['history']
    assert all(np.array_equal(x,sk) for x in hist['skeleton_indices'])
    assert len(hist['planar_params'])==(cfg['steps'] if steps is None else steps)+1
    return np.stack(hist['planar_params'])[:,:,0,:],np.stack(hist['losses']),before,after

def scores_and_grad(ctx,history,sk,ei,eg,cfg):
    predictions=[]
    with torch.no_grad():
        for p in history:
            cc,qq,gate,_=N.evaluate(ctx,torch.tensor(p,device=ctx.device),sk,ctx._ti,ctx._tg)
            predictions.append(torch.cat((qq,gate,cc['Jseq'][:,None],cc['J0'][:,None]),1).cpu().numpy())
    return np.stack(predictions)

def initialize(ctx,pid,cfg):
    seeds=np.random.SeedSequence([cfg['seed'],OBJECTS.index(ctx.obj),pid]).generate_state(2)
    init_seed,noise_seed=map(int,seeds);np.random.seed(init_seed)
    sk,p0=ctx.planner._initialize_trajectories(1,cfg['batch_size'],cfg['workspace'])
    return p0,sk,init_seed,noise_seed

def qualify(ctx,q,cfg):
    i,j=int(q['i']),int(q['j']);mi=ctx.mask(ctx.pos[i],ctx.rot[i]);mg=ctx.mask(ctx.pos[j],ctx.rot[j]);gids=np.flatnonzero((mi>0)|(mg>0))
    known=np.flatnonzero((ctx.labels&ctx.labels[i]).any(1)&(ctx.labels&ctx.labels[j]).any(1));rng=np.random.default_rng([cfg['seed'],OBJECTS.index(ctx.obj),int(q['pair_id']),907])
    attempts=[];witness=[]
    for mode in np.unique(ctx.stable[known]):
        pool=known[ctx.stable[known]==mode]
        for nid in rng.permutation(pool)[:20]:
            mask=ctx.mask(ctx.pos[nid],ctx.rot[nid],gids);ok=bool(((mask>0)&(mi>0)).any() and ((mask>0)&(mg>0)).any())
            attempts.append(dict(node=int(nid),mode=int(mode),passed=ok))
            if ok:witness.append(dict(node=int(nid),mode=int(mode)));break
    nonempty=bool((mi>0).any() and (mg>0).any());direct=int(((mi>0)&(mg>0)).sum())
    return mi,mg,gids,dict(endpoints_nonempty=nonempty,direct_shared=direct,verified_witnesses=witness,witness_attempts=attempts,qualified=bool(nonempty and direct==0 and witness),
      endpoint_stored_disagreement=int((ctx.labels[[i,j]]!=np.stack((mi>0,mg>0))).sum()))

def one(ctx,root,split,q,cfg,validate_update=False):
    folder=root/ctx.obj/split;folder.mkdir(parents=True,exist_ok=True);pid=int(q['pair_id']);path=folder/f'q{pid}.npz';meta_path=path.with_suffix('.json')
    if path.exists() and meta_path.exists():
        assert sha(path)==json.loads(meta_path.read_text())['sha256'];print('RESUME',ctx.obj,split,pid,flush=True);return
    started=time.perf_counter();mi,mg,gids,qualification=qualify(ctx,q,cfg)
    p0,sk,init_seed,noise_seed=initialize(ctx,pid,cfg);i,j=int(q['i']),int(q['j'])
    ti=ctx.planner._transform_to_9d(S.Q.C.make_T(ctx.pos[i],ctx.rot[i]));tg=ctx.planner._transform_to_9d(S.Q.C.make_T(ctx.pos[j],ctx.rot[j]));ctx._ti,ctx._tg=ti,tg
    ei,eg=ctx.endpoint_energy(i),ctx.endpoint_energy(j)
    math_audit=N.audit(ctx,p0[:16,0,:],sk[:16,0],ti,tg)
    pp,rr=ctx.pose(p0[0,0],sk[0,0]);full=ctx.mask(pp,rr);reverse=ctx.mask(pp,rr,list(reversed(range(20))));restricted=ctx.mask(pp,rr,gids)
    assert np.array_equal(full,reverse) and np.array_equal(full[gids],restricted[gids]);math_audit['analytical_order_union_passed']=True
    histories={};native_losses={};predicted={};gradient_diagnostics={};times={};rng=[];output={}
    for arm,mode in (('Jseq','Jseq'),('J0','Jseq_plus')):
        ctx.planner.cost_mode=mode
        if validate_update:
            trace,_,_,_=native(ctx.planner,ti,tg,p0,sk,cfg,noise_seed,2)
            reference=manual_two_steps(ctx.planner,ti,tg,p0,sk,cfg,noise_seed)[:,:,0,:]
            err=float(np.abs(trace-reference).max());assert np.allclose(trace,reference,atol=1e-7,rtol=0),err
            math_audit[arm+'_native_two_step_max_error']=err
        start=time.perf_counter();h,loss,before,after=native(ctx.planner,ti,tg,p0,sk,cfg,noise_seed);torch.cuda.synchronize();times[arm]=time.perf_counter()-start
        assert np.array_equal(h[0],p0[:,0,:]);histories[arm]=h;native_losses[arm]=loss;rng.append((before,after))
        predicted[arm]=scores_and_grad(ctx,h,sk[:,0],ei,eg,cfg);col=4 if arm=='Jseq' else 5
        err=float(np.abs(predicted[arm][:,:,col]-loss).max());assert np.allclose(predicted[arm][:,:,col],loss,atol=1e-3,rtol=1e-4),err
        math_audit[arm+'_native_vs_explicit_all_history_max_error']=err
        # Store mean-batch gradient on initial and final states, using the exact native loss.
        grads=[]
        for p in (h[0],h[-1]):
            t=torch.tensor(p[:,None,:],device=ctx.device,requires_grad=True)
            ll=ctx.planner._compute_batch_path_loss(ti,tg,ctx.planner._assemble_poses(t,sk));g,=torch.autograd.grad(ll.mean(),t);grads.append(g.detach().cpu().numpy()[:,0,:])
        output[arm+'_endpoint_gradients']=np.stack(grads)
        print('GENERATED',ctx.obj,split,pid,arm,round(times[arm],3),flush=True)
    assert all(np.array_equal(rng[0][k],rng[1][k]) for k in (0,1));math_audit['native_cuda_rng_identical']=True
    # Save the replayed native noise stream; two-step recurrence and RNG-state audits verify its use.
    torch.manual_seed(noise_seed);noise=np.stack([torch.randn_like(torch.tensor(p0,device=ctx.device)).cpu().numpy()[:,0,:] for _ in range(cfg['steps'])])
    assert np.array_equal(torch.cuda.get_rng_state().cpu().numpy(),rng[0][1])
    math_audit['saved_noise_replay_rng_identical']=True
    output['standard_noise']=noise
    output['initial_poses']=p0[:,0,:];output['initial_predicted']=predicted['Jseq'][0]
    cache={};calls=0;checked_poses=0;analytical_started=time.perf_counter()
    populations=[('initial',p0[:,0,:])]+[(arm,histories[arm][-1]) for arm in GENERATORS]
    for label,pp in populations:
        masks=np.full((len(pp),20),-1,np.int8)
        for b,p in enumerate(pp):
            key=(int(sk[b,0]),*p.tolist())
            if key not in cache:
                pos,rot=ctx.pose(p,sk[b,0]);cache[key]=ctx.mask(pos,rot,gids);calls+=len(gids);checked_poses+=1
            masks[b]=cache[key]
        counts=np.stack((((masks>0)&(mi>0)).sum(1),((masks>0)&(mg>0)).sum(1)),1)
        output[label+'_masks']=masks;output[label+'_counts']=counts
        print('VERIFIED',ctx.obj,split,pid,label,'valid',int((counts>0).all(1).sum()),'/',len(pp),flush=True)
    for arm in GENERATORS:
        output[arm+'_poses']=histories[arm];output[arm+'_native_losses']=native_losses[arm];output[arm+'_predicted']=predicted[arm]
    output['stable']=sk[:,0];output['endpoint_masks']=np.stack((mi,mg));output['gids_checked']=gids
    assert all(np.isfinite(x).all() for k,x in output.items() if np.issubdtype(np.asarray(x).dtype,np.floating))
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**output);tmp.replace(path)
    info=dict(object=ctx.obj,split=split,query=q,init_seed=init_seed,noise_seed=noise_seed,batch_size=len(p0),**qualification,math_audit=math_audit,
      generation_seconds=times,analytical_seconds=time.perf_counter()-analytical_started,analytical_main_unique_poses=checked_poses,analytical_main_grasp_calls=calls,
      seconds=time.perf_counter()-started,sha256=sha(path))
    dump(meta_path,info);print('DONE',ctx.obj,split,pid,'qualified',qualification['qualified'],'seconds',round(info['seconds'],2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);p.add_argument('--stage',choices=['freeze','development','confirmation'],required=True);p.add_argument('--objects',default=','.join(OBJECTS));a=p.parse_args()
    torch.set_num_threads(1);cfg=config(a.root)
    for obj in OBJECTS:manifest(a.root,obj,cfg)
    if a.stage=='freeze':return
    assert torch.cuda.is_available(),'CUDA required; no silent CPU fallback'
    dump(a.root/'runtime.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),python=platform.python_version()))
    for obj in a.objects.split(','):
        ctx=S.Context(obj,torch.device('cuda:0'));m=manifest(a.root,obj,cfg)
        for k,q in enumerate(m[a.stage]):one(ctx,a.root,a.stage,q,cfg,validate_update=a.stage=='development' and k==0)
        del ctx;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
