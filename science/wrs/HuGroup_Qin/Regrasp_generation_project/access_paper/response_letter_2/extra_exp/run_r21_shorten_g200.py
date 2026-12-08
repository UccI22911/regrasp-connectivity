#!/usr/bin/env python3
"""Queued R2-1 large-pool trajectory shortening; preserves existing optimizer and results."""
from __future__ import annotations
import argparse, contextlib, gc, hashlib, json, math, pickle, platform, shutil, time
from pathlib import Path
import numpy as np
import torch
import run_r21_shorten_batch as B
import run_r21_mechanism as D
import run_r21_table1_paper as E
from trajectory_validator import _check_grasp_at_pose

R=B.R; S=B.S; M=B.M; HERE=Path(__file__).resolve().parent
PROTOCOL='''# R2-1 大抓取池轨迹缩短：接续任务

仅在前置one-step八物体800条主查询及80条密度子查询全部完成、分析状态complete后启动。前置失败或只完成部分时不启动。本任务无论one-step正负结果都按已冻结规则执行，不挑有利物体。

目的：缩短已经完整验证可执行的换抓轨迹，同时保持可执行性；N=1，八物体，沿用同一Table I大池模型和known池前200抓取，Mug实际195。正文Jseq=Q1+Q2+0.5(Q1-Q2)^2，J0只将lambda_reg置0。Q使用池中全部抓取，无真实可行性门控。

四组：F固定mid、优化内部关节路径；C优化mid和内部关节路径；J0优化B+lambda_ext*J0；J优化B+lambda_ext*Jseq。B为原TCP总长/加密碰撞/限位组合。后两组使用相同独立校准的lambda_ext，区别仅为正文平衡项，不能把lambda_ext与lambda_reg混为一谈。

每物体预先冻结10条校准与10条测试查询，原Table I 100查询内固定seed42抽样，校准/测试不交叉，Bottle排除旧单例q0。这些端点会用于前置one-step，不宣称未见查询或未知姿态泛化；分割不参考前置结果。每校准查询最多一个W可执行起点；每测试查询最多W/S各一个，固定支撑模式，W按图节点编号，S按原物理尺度距离分散选取。初始抓取对仅由解析验证与原抓放规划确定，不用J分数排序。每查询初始化预算60秒，每W/S至多20节点，每次RRT至多3秒；没有完整起点时保留失败，不补抽查询。

所有四组复制相同初始完整轨迹、执行抓取对、稳定模式和直线距离。优化时执行抓取对固定，200个抓取用于代价评价；不把新shared grasp自动当作新的执行抓取。沿用DensePose加密碰撞损失、20步Adam、1mm/1deg IK校正、事务回滚与最终完整路径验证，不重规划，不按最短或最好历史状态挑结果。物体/桌面支撑按真实网格1mm容差，其余碰撞保持原规则。

lambda_ext逐物体按独立校准起点median(||grad_u B||/||grad_u J0||)确定。记录完整J的梯度尺度作诊断，不按测试结果调参。没有有效校准起点则该物体测试不启动并报告，不借用其他物体权重。模型、抓取顺序、初始长度和正文目标必须核验后才测试。几何、优化器或目标的实现校验失败停止作业。

主读数：完整可执行率、可执行且缩短超过1mm的比例；真实TCP缩短量及相对初长百分比在共同成功起点上比较。失败长度保留缺失，不填0。W/S分开，先查询内平均，再物体等权；报告J-C/J-J0救回与损失，以及所有初始化失败/校准失败物体。20与大池使用不同模型和查询，不把两个研究的差异直接归因于抓取数量。

原优化器、旧结果和正文均不修改。代码/输入/分割在前置结束前冻结，结果写入独立目录；开始后每物体保存起点、校准、逐步轨迹和完整验证结果，可断点续跑。
'''

def require_upstream(root):
    state=json.loads((root/'job_status.json').read_text())
    if state.get('state')!='complete':raise RuntimeError('Preceding one-step experiment is not complete')
    a=json.loads((root/'analysis.json').read_text())
    if not (a['status']=='complete' and a['completed_main_queries']==800 and a['completed_density_queries']==80):
        raise RuntimeError('Preceding full analysis or density controls are incomplete')
    return a

def freeze(root,upstream):
    upstream=upstream.resolve();src=json.loads((upstream/'config.json').read_text())
    names=['run_r21_shorten_g200.py','run_r21_shorten_batch.py','run_r21_shorten_onestep.py',
           'r21_shorten_controlled.py','run_r21_mechanism.py','r21_collision_boxes.py','nova2_diff.py',
           'run_r21_rank_table1.py','run_r21_table1_paper.py','r21_table1_objective.py',
           'queue_r21_shorten_g200.py','analyze_r21_shorten_g200.py','analyze_r21_generate_rank_native.py',
           'test_r21_shorten_g200.py']
    paths=[HERE/n for n in names]+[Path(E.R.C.__file__),Path(E.R.T.__file__)]
    cfg=dict(version='r21_shorten_g200_v1',upstream=str(upstream),upstream_config_sha256=E.sha(upstream/'config.json'),
       objects=list(E.OBJECTS),seed=42,n_calibration=10,n_test=10,starts_per_group=1,max_trials=20,
       rrt_seconds=3.,query_init_seconds=60.,steps=20,arms=['F','C','J0','J'],alpha=1.,lambda_reg=.5,
       weight_rule='per-object independent median(norm_grad_B/norm_grad_J0)',
       source_hashes={str(p.resolve()):E.sha(p) for p in paths},
       protocol_sha256=hashlib.sha256(PROTOCOL.encode()).hexdigest())
    root.mkdir(parents=True,exist_ok=True);cp=root/'config.json'
    if cp.exists():assert json.loads(cp.read_text())==cfg,'Frozen shortening source/config changed'
    else:
        E.dump(cp,cfg);(root/'PROTOCOL.md').write_text(PROTOCOL);(root/'source').mkdir()
        for p in paths:shutil.copy2(p,root/'source'/p.name)
    for obj in cfg['objects']:
        p=upstream/obj/'manifest.json';large=json.loads(p.read_text())
        assert all(E.sha(v['path'])==v['sha256'] for v in large['inputs'].values())
        eligible=[q for q in large['queries'] if not(obj=='bottle' and q['pair_id']==0)]
        ix=np.random.default_rng(np.random.SeedSequence([42,E.OBJECTS.index(obj),200])).permutation(len(eligible))[:20]
        selected=[eligible[int(i)] for i in ix]
        assert len({q['pair_id'] for q in selected})==20
        m=dict(object=obj,upstream_manifest=str(p),upstream_manifest_sha256=E.sha(p),grasp_count=large['grasp_count'],
          grasp_source_indices=large['grasp_source_indices'],inputs=large['inputs'],stable_modes=large['stable_modes'],
          queries=dict(calibration=selected[:10],test=selected[10:]))
        out=root/obj/'manifest.json'
        if out.exists():assert json.loads(out.read_text())==m
        else:E.dump(out,m)
    return cfg

def make_scene(obj,pair,device,man):
    cm,fs=E.R.C.setup_object_env(obj);E.R.require_ebm_stables(obj,fs)
    grasps=E.R.C.load_grasp_candidates(obj,top_n=200,grasp_role='table_I_known')
    assert len(grasps._grasp_list)==man['grasp_count'] and grasps._source_indices.tolist()==man['grasp_source_indices']
    robot,reasoner=E.R.C.setup_robot_and_reasoner(grasps)
    device=torch.device(device);model=E.R.T._load_nll_ebm(man['inputs']['checkpoint']['path'],obj,device)
    model.requires_grad_(False);dim=model.model[0].in_features
    planner=E.R.C.get_cost_mode_planner_class()(ebm_model=model,shared_grasp_threshold=0.,fs_reference_poses=fs,
      grasp_list=grasps,device=device,cost_mode='Jseq',use_ee_value=dim==19,path_loss_mode='pairwise_sum')
    pair={k:np.asarray(v) for k,v in pair.items() if k in ['init_pos','init_rotmat','goal_pos','goal_rotmat']}
    ctx=dict(pp=M.G.PickPlacePlanner(robot),robot=robot,obj_cm=cm,grasp_list=grasps,pair=pair,ik_init={},ik_goal={})
    scene=dict(pair=pair,modes=[(np.array(p).copy(),np.array(r).copy()) for p,r in fs._poses],
      grasp_list=grasps,device=device,planner=planner,feat=planner._grasp_feature_tensor(),ctx=ctx,
      data_meta=dict(num_grasps=man['grasp_count'],grasp_source_indices=grasps._source_indices,source='TableI_known'))
    scene['object_model']=R.object_model(cm);robot.r21_strict_environment=True;R.install_support_contact_policy(robot)
    expected=E.R.C.build_grasp_features(grasps,device,dim==19)
    assert torch.equal(scene['feat'],expected)
    scene['objective_audit']=audit_objective(scene)
    return scene

def audit_objective(scene):
    """Compare inherited trajectory score to an explicit full-pool pair score."""
    pose=S.PoseOpt.__new__(S.PoseOpt);pose.controlled=True
    pose.feat=scene['feat'];pose.planner=scene['planner'];dev=scene['device']
    pose.ti=S.to_9d(torch.as_tensor(scene['pair']['init_pos'],dtype=torch.float32,device=dev),torch.as_tensor(scene['pair']['init_rotmat'],dtype=torch.float32,device=dev))
    pose.tg=S.to_9d(torch.as_tensor(scene['pair']['goal_pos'],dtype=torch.float32,device=dev),torch.as_tensor(scene['pair']['goal_rotmat'],dtype=torch.float32,device=dev))
    p,r=scene['modes'][0];tm=S.to_9d(torch.as_tensor(p,dtype=torch.float32,device=dev),torch.as_tensor(r,dtype=torch.float32,device=dev)).detach().requires_grad_(True)
    g=len(pose.feat);model=pose.planner.ebm_model
    def energy(t):return model(torch.cat((t.expand(g,-1),pose.feat),1)).reshape(g)
    em=energy(tm);qa=-(torch.logsumexp(-(energy(pose.ti)+em),0)-math.log(g))
    qb=-(torch.logsumexp(-(em+energy(pose.tg)),0)-math.log(g));out={}
    for reg in [0.,.5]:
        expected=qa+qb+reg*(qa-qb).square();actual=pose.j_seq(tm,reg)
        a,=torch.autograd.grad(expected,tm,retain_graph=True);b,=torch.autograd.grad(actual,tm,retain_graph=True)
        err=dict(value_max=float((expected-actual).abs()),gradient_max=float((a-b).abs().max()))
        assert torch.allclose(expected,actual,atol=1e-4,rtol=1e-5) and torch.allclose(a,b,atol=1e-3,rtol=1e-4),err
        out[str(reg)]=err
    return dict(grasp_count=g,lambda_reg_checks=out,full_pool_verified=True)

@contextlib.contextmanager
def dense_optimizer():
    old=R.ControlledPose;R.ControlledPose=D.DensePose
    try:yield
    finally:R.ControlledPose=old

class BudgetExceeded(RuntimeError):pass

def candidate_list(scene,cache):
    robot=scene['ctx']['robot'];reasoner=type('A',(),{'_robot':robot})();cm=scene['ctx']['obj_cm'];gl=scene['grasp_list'];pair=scene['pair']
    endpoints=[]
    for prefix in ['init','goal']:
        mem={};endpoints.append({g for g in range(len(gl._grasp_list)) if _check_grasp_at_pose(g,pair[prefix+'_pos'],pair[prefix+'_rotmat'],gl,reasoner,cm,mem)[0]})
    if not all(endpoints) or endpoints[0]&endpoints[1]:return [],dict(endpoint_counts=list(map(len,endpoints)),direct_shared=len(endpoints[0]&endpoints[1]),qualified=False)
    xs,ys,th=M.grid_axes(cache['metrics']);out=[]
    for nid,fg in sorted(cache['candidate_fg'].items()):
        a=sorted(set(fg)&endpoints[0]);b=sorted(set(fg)&endpoints[1])
        if not a or not b:continue
        mode,x,y,t=M.decode([nid],xs,ys,th)
        out.append(dict(node=int(nid),stable=int(mode[0]),x=float(x[0]),y=float(y[0]),th=float(t[0]),g1_idx=a,g2_idx=b))
    return out,dict(endpoint_counts=list(map(len,endpoints)),direct_shared=0,qualified=True,candidate_count=len(out))

def prepare(obj,man,cfg,folder):
    dest=folder/'starts.pickle';partial=folder/'starts.partial.pickle'
    if dest.exists():return pickle.loads(dest.read_bytes())
    records=pickle.loads(partial.read_bytes()) if partial.exists() else [];done={(r['split'],r['pair_id']) for r in records}
    with open(man['inputs']['graph']['path'],'rb') as f:cache=pickle.load(f)
    for split,queries in man['queries'].items():
        for q in queries:
            pid=q['pair_id']
            if (split,pid) in done:continue
            scene=make_scene(obj,q,'cpu',man);robot=scene['ctx']['robot'];pp=scene['ctx']['pp']
            old_ik,old_rrt=robot.ik,pp.rrtc_planner.plan;calls=dict(ik=0,rrt=0);events=[];warm=[];spread=[];wt=st=0;exhausted=False
            start=time.perf_counter();qualification={}
            def check():
                if time.perf_counter()-start>=cfg['query_init_seconds']:raise BudgetExceeded()
            def ik(*args,**kwargs):check();calls['ik']+=1;return old_ik(*args,**kwargs)
            def rrt(*args,**kwargs):check();calls['rrt']+=1;return old_rrt(*args,**kwargs)
            robot.ik=ik;pp.rrtc_planner.plan=rrt
            try:
                cands,qualification=candidate_list(scene,cache)
                with dense_optimizer():
                    for item in cands:
                        if wt>=cfg['max_trials'] or warm:break
                        check();wt+=1;sample=B.plan_at(scene,item,obj,pid,'warm',cfg['rrt_seconds'],events)
                        if sample:warm.append(sample)
                    if split=='test' and warm:
                        pool=[c for c in cands if c['stable']==warm[0]['stable'] and c['node']!=warm[0]['node']]
                        pool.sort(key=lambda c:(-B.se2_dist(c['x'],c['y'],c['th'],warm[0]['x'],warm[0]['y'],warm[0]['th']),c['node']))
                        for item in pool:
                            if st>=cfg['max_trials'] or spread:break
                            check();st+=1;sample=B.plan_at(scene,item,obj,pid,'spread',cfg['rrt_seconds'],events)
                            if sample:spread.append(sample)
            except BudgetExceeded:exhausted=True
            finally:robot.ik=old_ik;pp.rrtc_planner.plan=old_rrt
            record=dict(object=obj,split=split,pair_id=pid,pair=scene['pair'],samples=warm+spread,warm_trials=wt,spread_trials=st,
              planner_calls=calls,seconds=time.perf_counter()-start,status='initialized' if warm else 'initialization_failed',
              budget_exhausted=exhausted,qualification=qualification,objective_audit=scene['objective_audit'])
            records.append(record);B.write_pickle(partial,records)
            E.dump(folder/f'init_{split}_q{pid}.json',{**record,'samples':[{k:v for k,v in s.items() if k!='seed'} for s in record['samples']],'attempts':events})
            print('PREPARED',obj,split,pid,len(warm),len(spread),flush=True)
            del scene,robot,pp;gc.collect()
    B.write_pickle(dest,records);partial.unlink(missing_ok=True);return records

def calibrate(obj,man,records,folder):
    path=folder/'calibration.json'
    if path.exists():return json.loads(path.read_text())
    rows=[]
    with dense_optimizer():
        for record in records:
            if record['split']!='calibration' or not record['samples']:continue
            scene=make_scene(obj,record['pair'],'cuda',man);row=R.calibrate(scene,record['samples'][0])
            pose=D.DensePose(scene,record['samples'][0],'C');_,_,_,j0,_,_=pose.loss(0.,reg=0.)
            q1,q2=pose.last_q;j=j0+.5*(q1-q2).square();gradient,=torch.autograd.grad(j,pose.u)
            assert torch.isfinite(gradient).all(),'Nonfinite full-J calibration diagnostic'
            row.update(norm_J=float(gradient.norm()),grad_J=gradient.detach().cpu().tolist());rows.append(row)
            del pose
            del scene;gc.collect();torch.cuda.empty_cache()
    good=[r['ratio'] for r in rows if r['valid']]
    out=dict(object=obj,records=rows,valid_queries=len(good),lambda_ext=float(np.median(good)) if good else None)
    E.dump(path,out);return out

def run_object(obj,root,cfg):
    folder=root/obj;man=json.loads((folder/'manifest.json').read_text());records=prepare(obj,man,cfg,folder)
    cal=calibrate(obj,man,records,folder)
    if cal['lambda_ext'] is None:
        E.dump(folder/'status.json',dict(status='calibration_failed',test_started=False));return
    rows=[]
    with dense_optimizer():
        for record in records:
            if record['split']!='test':continue
            p=folder/f"test_q{record['pair_id']}.json"
            if p.exists():rr=json.loads(p.read_text())
            elif record['samples']:
                scene=make_scene(obj,record['pair'],'cuda',man);traj=folder/f"q{record['pair_id']}_trajectories";traj.mkdir(exist_ok=True)
                step_path=folder/f"q{record['pair_id']}_steps.jsonl"
                if any(traj.iterdir()) or step_path.exists():
                    interrupted=folder/f"interrupted_q{record['pair_id']}_{time.time_ns()}";interrupted.mkdir()
                    traj.rename(interrupted/traj.name);traj.mkdir()
                    if step_path.exists():step_path.rename(interrupted/step_path.name)
                with step_path.open('w') as log:
                    rr=R.optimize_groups(scene,record['samples'],cal['lambda_ext'],cfg['steps'],log,traj)
                E.dump(p,rr);del scene;gc.collect();torch.cuda.empty_cache()
            else:rr=[];E.dump(p,rr)
            rows.extend(rr)
    E.dump(folder/'results.json',rows);E.dump(folder/'summary.json',dict(initialization=[{k:r[k] for k in ['split','pair_id','status','seconds','warm_trials','spread_trials']} for r in records],results=R.summarize(rows)))
    E.dump(folder/'status.json',dict(status='completed',test_started=True,test_starts=len(rows)//4))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--upstream',type=Path,required=True)
    ap.add_argument('--stage',choices=['freeze','run'],required=True);a=ap.parse_args();torch.set_num_threads(1)
    cfg=freeze(a.root.resolve(),a.upstream)
    if a.stage=='freeze':return
    require_upstream(a.upstream);assert torch.cuda.is_available(),'CUDA required'
    E.dump(a.root/'runtime.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),python=platform.python_version()))
    for obj in cfg['objects']:run_object(obj,a.root,cfg)
    from analyze_r21_shorten_g200 import main as analyze
    import sys
    original=sys.argv
    try:sys.argv=[str(HERE/'analyze_r21_shorten_g200.py'),str(a.root)];analyze()
    finally:sys.argv=original
    E.dump(a.root/'completion.json',dict(status='complete',objects=cfg['objects']))
if __name__=='__main__':main()
