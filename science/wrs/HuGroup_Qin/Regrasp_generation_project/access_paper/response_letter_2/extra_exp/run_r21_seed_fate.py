#!/usr/bin/env python3
"""Matched finite-pool seed fate experiment. Never modifies historical runners."""
from __future__ import annotations
import argparse, gc, hashlib, json, math, shutil, time
from pathlib import Path
import numpy as np
import torch
import run_r21_same as Q
from trajectory_validator import _check_grasp_at_pose

HERE=Path(__file__).resolve().parent
OBJECTS=('bottle','mug','cracker_box','power_drill','pitcher','chips_can','bunny_lowpoly','big_screwer')
ARMS=('Jseq','J0','Jh','random','noopt')
STEPS=20
SCALE=np.array([.01,.01,.1],np.float32)

def dump(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(value,indent=2,ensure_ascii=False,default=lambda x:x.tolist() if hasattr(x,'tolist') else float(x)));tmp.replace(path)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def freeze(root):
    paths=[Path(__file__),Path(Q.__file__),Path(Q.C.__file__),Path(Q.L.__file__)]
    import trajectory_validator, mid_pose_traj_optimization
    paths += [Path(trajectory_validator.__file__),Path(mid_pose_traj_optimization.__file__)]
    cfg=dict(version='seed_fate_direction_v2',objects=OBJECTS,arms=ARMS,steps=STEPS,scale=SCALE.tolist(),
        seed=20261114,development_queries=1,confirmation_queries=5,development_per_stratum=4,confirmation_per_stratum=8,
        update='negative gradient normalized in physical metric; step factor 1-.8*k/(K-1); no noise',
        workspace=[[-.45,.45],[.1,.6]],beta=.5,alpha=1.,grasp_count=20,
        selection='random graph nodes stratified by stored two-edge status, in modes with rechecked analytical witnesses (at most 20 stored witnesses per mode); reclassify by exact initial checks; no replacement',
        sources={str(p):sha(p) for p in paths})
    cfg=json.loads(json.dumps(cfg));root.mkdir(parents=True,exist_ok=True)
    f=root/'config.json'
    if f.exists():assert json.loads(f.read_text())==cfg,'Frozen config/source mismatch'
    else:
        dump(f,cfg);(root/'source').mkdir()
        for p in paths:shutil.copy2(p,root/'source'/p.name)
    return cfg

def manifest(root,obj,cfg):
    out=root/obj/'manifest.json'
    if out.exists():return json.loads(out.read_text())
    # Exclude all earlier trajectory-study directed or reversed endpoint pairs and IDs.
    banned_ids=set();banned_pairs=set()
    for old in root.parent.glob('r21_*20261114/**/'+obj+'_manifest.json'):
        m=json.loads(old.read_text())
        for rows in m.get('queries',{}).values():
            for q in rows:
                banned_ids.add(int(q['pair_id']));banned_pairs.add(tuple(sorted((int(q['i']),int(q['j'])))))
    queries=Q.load_queries(obj,10**9);rng=np.random.default_rng(cfg['seed']+OBJECTS.index(obj))
    picked=[];seen=set()
    for idx in rng.permutation(len(queries)):
        pid,q=queries[int(idx)];key=tuple(sorted((int(q['i']),int(q['j']))))
        if pid in banned_ids or key in banned_pairs or key in seen:continue
        picked.append(dict(pair_id=pid,**q));seen.add(key)
        if len(picked)==cfg['development_queries']+cfg['confirmation_queries']:break
    assert len(picked)==6
    paths=Q.L.nll_paths(obj)
    m=dict(object=obj,development=picked[:1],confirmation=picked[1:],excluded_old_id_count=len(banned_ids),
        inputs={k:dict(path=paths[k],sha256=sha(paths[k])) for k in ('flat','ckpt','thr','csv','pairs_json')})
    dump(out,m);return m

class Context:
    def __init__(self,obj,device):
        self.obj=obj;self.labels,self.pos,self.rot,self.stable,self.dim=Q.load_nodes(obj)
        self.cm,self.fs=Q.C.setup_object_env(obj)
        self.grasps=Q.C.load_plan_grasp_candidates(obj,top_n=20)
        self.robot,self.reasoner=Q.C.setup_robot_and_reasoner(self.grasps)
        pack=Q.L.load_flat(obj);meta=pack['meta']
        assert np.array_equal(meta['grasp_source_indices'],self.grasps._source_indices)
        assert len(self.grasps._grasp_list)==20
        assert self.labels.shape==(10000,20)
        self.model=Q.C.load_ebm_model(Q.L.nll_paths(obj)['ckpt'],device,input_dim=self.dim)
        for p in self.model.parameters():p.requires_grad_(False)
        self.planner=Q.C.get_cost_mode_planner_class()(ebm_model=self.model,shared_grasp_threshold=Q.L.load_h(obj),
            fs_reference_poses=self.fs,grasp_list=self.grasps,device=device,cost_mode='Jseq',use_ee_value=self.dim==19,
            path_loss_mode='pairwise_sum')
        self.device=device;self.feat=Q.C.build_grasp_features(self.grasps,device,self.dim==19)
        self.planar=Q.planar_of(self.pos,self.rot,self.stable,self.fs)
        self.h=Q.L.load_h(obj)
    def mask(self,pos,rot,gids=range(20)):
        cache={};out=np.full(20,-1,np.int8)
        for gid in gids:
            out[gid]=int(_check_grasp_at_pose(gid,pos,rot,self.grasps,self.reasoner,self.cm,cache)[0])
        return out
    def pose(self,pp,mode):return Q.G.row_pose(self.fs,(int(mode),*pp))
    def energies(self,pp,sk):
        f=self.planner._assemble_poses(pp[:,None,:],sk[:,None])[:,0]
        return self.model(torch.cat((f[:,None,:].expand(-1,20,-1),self.feat[None,:,:].expand(len(pp),-1,-1)),dim=-1).reshape(-1,self.dim)).reshape(-1,20)
    def endpoint_energy(self,nid):
        f=Q.C.compute_pose_feature(self.pos[nid],self.rot[nid],self.device)
        with torch.no_grad():return self.model(torch.cat((f[None,:].expand(20,-1),self.feat),-1)).reshape(20)

def costs(e,ei,eg,h):
    ea,eb=e+ei,e+eg
    qa=-torch.logsumexp(-ea,1)+math.log(20)
    qb=-torch.logsumexp(-eb,1)+math.log(20)
    j0=qa+qb;j=j0+.5*(qa-qb).square()
    # Appendix I: strict energy gate, excluded entries absent; empty edge contributes zero.
    vals=[]
    for v in (ea,eb):
        mask=v<h;nonempty=mask.any(1)
        # finite fallback prevents NaN gradients on all-minus-infinity rows.
        filtered=torch.where(mask,-v,torch.full_like(v,-torch.inf))
        safe=torch.where(nonempty[:,None],filtered,torch.zeros_like(filtered))
        vals.append(torch.where(nonempty,-torch.logsumexp(safe,1),v.sum(1)*0.))
    return dict(Jseq=j,J0=j0,Jh=vals[0]+vals[1]),torch.stack((qa,qb),1),torch.stack(((ea<h).sum(1),(eb<h).sum(1)),1)

def histories(ctx,p0,sk,ei,eg,rng):
    n=len(p0);states={a:[p0.copy()] for a in ARMS};metrics={a:[] for a in ARMS};gn={a:[] for a in ARMS}
    scaled=torch.tensor(SCALE,device=ctx.device);times={a:0. for a in ARMS}
    for t in range(STEPS+1):
        proposed={}
        for arm in ARMS[:3]:
            started=time.perf_counter();p=torch.tensor(states[arm][-1],device=ctx.device,requires_grad=True)
            cc,qq,gate=costs(ctx.energies(p,sk),ei,eg,ctx.h)
            g,=torch.autograd.grad(cc[arm].sum(),p)
            sg=g*scaled;norm=sg.norm(dim=1,keepdim=True)
            metrics[arm].append(torch.cat((qq,gate,cc['Jseq'][:,None],cc['J0'][:,None],cc['Jh'][:,None]),1).detach().cpu().numpy())
            gn[arm].append(norm.detach().cpu().numpy()[:,0])
            if t<STEPS:
                step=scaled*sg/norm.clamp_min(1e-12)*(1-.8*t/(STEPS-1))
                proposed[arm]=(p.detach()-step).cpu().numpy()
            torch.cuda.synchronize();times[arm]+=time.perf_counter()-started
        if t==STEPS:break
        # Random walk matches Jseq's proposed xy distance and absolute yaw update at each seed/step.
        d=proposed['Jseq']-states['Jseq'][-1];phi=rng.uniform(0,2*np.pi,n)
        r=np.linalg.norm(d[:,:2],axis=1)
        proposed['random']=states['random'][-1]+np.column_stack((r*np.cos(phi),r*np.sin(phi),np.abs(d[:,2])*rng.choice([-1,1],n)))
        proposed['noopt']=p0.copy()
        for arm in ARMS:
            p=proposed[arm];p[:,0]=np.clip(p[:,0],-.45,.45);p[:,1]=np.clip(p[:,1],.1,.6);p[:,2]%=2*np.pi
            states[arm].append(p.astype(np.float32))
    for arm in ('random','noopt'):
        for p in states[arm]:
            with torch.no_grad():
                cc,qq,gate=costs(ctx.energies(torch.tensor(p,device=ctx.device),sk),ei,eg,ctx.h)
                metrics[arm].append(torch.cat((qq,gate,cc['Jseq'][:,None],cc['J0'][:,None],cc['Jh'][:,None]),1).cpu().numpy())
    return {a:np.stack(states[a]) for a in ARMS},{a:np.stack(metrics[a]) for a in ARMS},gn,times

def validate_math(ctx,ei,eg,p0,sk):
    p=torch.tensor(p0,device=ctx.device,requires_grad=True);e=ctx.energies(p,sk);cc,qq,gate=costs(e,ei,eg,ctx.h)
    # Independently evaluate pairwise native optimizer for J0/Jseq, gradient included.
    mids=ctx.planner._assemble_poses(p[:,None,:],sk[:,None]);ti=ctx._ti;tg=ctx._tg
    errors={}
    for arm,mode in (('J0','Jseq_plus'),('Jseq','Jseq')):
        ctx.planner.cost_mode=mode;native=ctx.planner._compute_batch_path_loss(ti,tg,mids)
        a,=torch.autograd.grad(cc[arm].sum(),p,retain_graph=True);b,=torch.autograd.grad(native.sum(),p,retain_graph=True)
        errors[arm]=dict(value_max=float((native-cc[arm]).abs().max()),gradient_max=float((a-b).abs().max()))
        assert torch.allclose(native,cc[arm],atol=1e-4,rtol=1e-5)
        assert torch.allclose(a,b,atol=1e-3,rtol=1e-4)
    # Artificial all-gates-empty input: truncated gradient zero, untruncated nonzero.
    z=torch.full((2,20),100.,device=ctx.device,requires_grad=True)
    c,_,_=costs(z,torch.zeros(20,device=ctx.device),torch.ones(20,device=ctx.device),0.)
    g,=torch.autograd.grad(c['Jh'].sum(),z,retain_graph=True)
    jg,=torch.autograd.grad(c['Jseq'].sum(),z)
    assert torch.isfinite(c['Jh']).all() and (c['Jh']==0).all() and (g==0).all() and jg.norm()>0
    errors['empty_gate_test_passed']=True
    # Nonempty restricted logsumexp checks per-row, each edge independently.
    with torch.no_grad():
        manual=[]
        for row in e:
            val=0.
            for endpoint in (ei,eg):
                v=row+endpoint;v=v[v<ctx.h]
                if len(v):val+=float(-torch.logsumexp(-v,0))
            manual.append(val)
        assert np.allclose(manual,cc['Jh'].detach().cpu(),atol=1e-4)
    return errors

def one(ctx,root,split,q,cfg):
    folder=root/ctx.obj/split;folder.mkdir(parents=True,exist_ok=True);pid=int(q['pair_id']);path=folder/f'q{pid}.npz'
    if path.exists():print('resume',ctx.obj,split,pid,flush=True);return
    started=time.perf_counter();i,j=int(q['i']),int(q['j']);rng=np.random.default_rng(cfg['seed']+pid+100000*OBJECTS.index(ctx.obj))
    counts=np.column_stack(((ctx.labels&ctx.labels[i]).sum(1),(ctx.labels&ctx.labels[j]).sum(1)))
    valid=(counts>0).all(1);witness=np.flatnonzero(valid)
    mi=ctx.mask(ctx.pos[i],ctx.rot[i]);mg=ctx.mask(ctx.pos[j],ctx.rot[j]);gids=np.flatnonzero((mi>0)|(mg>0))
    verified_witnesses=[];witness_attempts=[]
    for mode in np.unique(ctx.stable[witness]):
        candidates=witness[ctx.stable[witness]==mode]
        for nid in rng.permutation(candidates)[:20]:
            m=ctx.mask(ctx.pos[nid],ctx.rot[nid],gids)
            ok=bool(((m>0)&(mi>0)).any() and ((m>0)&(mg>0)).any())
            witness_attempts.append(dict(node=int(nid),mode=int(mode),passed=ok))
            if ok:verified_witnesses.append(dict(node=int(nid),mode=int(mode)));break
    modes=np.array([w['mode'] for w in verified_witnesses],int)
    # Unqualified queries are recorded, not silently replaced or resampled.
    if not len(modes):
        dump(path.with_suffix('.json'),dict(object=ctx.obj,split=split,query=q,status='no_rechecked_witness',witness_attempts=witness_attempts,endpoint_masks=np.stack((mi,mg))))
        print('UNQUALIFIED',ctx.obj,split,pid,flush=True);return
    eligible=np.isin(ctx.stable,modes)&~np.isin(np.arange(10000),[i,j])
    stored_strata=(counts>0).sum(1);n=cfg['development_per_stratum'] if split=='development' else cfg['confirmation_per_stratum']
    ids=[];availability=[]
    for s in range(3):
        pool=np.flatnonzero(eligible&(stored_strata==s));availability.append(len(pool));ids.extend(rng.choice(pool,min(n,len(pool)),replace=False).tolist())
    ids=np.asarray(ids,int);sk=ctx.stable[ids];p0=ctx.planar[ids].astype(np.float32)
    mi=ctx.mask(ctx.pos[i],ctx.rot[i]);mg=ctx.mask(ctx.pos[j],ctx.rot[j]);gids=np.flatnonzero((mi>0)|(mg>0))
    ei,eg=ctx.endpoint_energy(i),ctx.endpoint_energy(j)
    ctx._ti=ctx.planner._transform_to_9d(Q.C.make_T(ctx.pos[i],ctx.rot[i]));ctx._tg=ctx.planner._transform_to_9d(Q.C.make_T(ctx.pos[j],ctx.rot[j]))
    audit=validate_math(ctx,ei,eg,p0,sk)
    pp,rr=ctx.pose(p0[0],sk[0]);full=ctx.mask(pp,rr);reverse=ctx.mask(pp,rr,list(reversed(range(20))))
    assert np.array_equal(full,reverse),'Analytical check depends on grasp order'
    restricted=ctx.mask(pp,rr,gids)
    assert np.array_equal(full[gids],restricted[gids])
    audit['full_vs_endpoint_union_exact']=True;audit['reverse_grasp_order_equal']=True
    states,metrics,gn,times=histories(ctx,p0,sk,ei,eg,rng)
    output={};cache={};checks=0
    for a in ARMS:
        masks=np.full((STEPS+1,len(ids),20),-1,np.int8)
        for t in range(STEPS+1):
            for b in range(len(ids)):
                pp=states[a][t,b];key=(int(sk[b]),*pp.tolist())
                if key not in cache:
                    pos,rot=ctx.pose(pp,sk[b]);cache[key]=ctx.mask(pos,rot,gids);checks+=1
                masks[t,b]=cache[key]
            if t in (0,10,20):print(ctx.obj,split,pid,a,t,'exact_poses',checks,flush=True)
        c1=((masks>0)&(mi>0)).sum(-1);c2=((masks>0)&(mg>0)).sum(-1)
        output[a+'_poses']=states[a];output[a+'_mask']=masks;output[a+'_counts']=np.stack((c1,c2),-1);output[a+'_predicted']=metrics[a]
        if gn[a]:output[a+'_gradient_norm']=np.stack(gn[a])
    output.update(nodes=ids,stable=sk,stored_strata=stored_strata[ids],endpoint_masks=np.stack((mi,mg)),gids_checked=gids)
    tmp=path.with_suffix('.tmp.npz');np.savez_compressed(tmp,**output);tmp.replace(path)
    info=dict(object=ctx.obj,split=split,query=q,seed_count=len(ids),stored_stratum_available=availability,modes=modes,exact_unique_poses=checks,
        exact_grasp_tests=checks*len(gids)+40,verified_witnesses=verified_witnesses,witness_attempts=witness_attempts,endpoint_stored_disagreement=int((ctx.labels[[i,j]]!=np.stack((mi>0,mg>0))).sum()),
        endpoints_nonempty=bool(mi.sum()>0 and mg.sum()>0),direct_shared=int(((mi>0)&(mg>0)).sum()),math_validation=audit,
        optimization_seconds=times,seconds=time.perf_counter()-started,sha256=sha(path))
    dump(path.with_suffix('.json'),info);print('DONE',ctx.obj,split,pid,round(info['seconds'],2),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--stage',choices=['freeze','development','confirmation'],required=True);p.add_argument('--objects',default=','.join(OBJECTS));a=p.parse_args()
    torch.set_num_threads(1);cfg=freeze(a.root)
    for obj in OBJECTS:manifest(a.root,obj,cfg)
    if a.stage=='freeze':return
    assert torch.cuda.is_available(),'GPU required; refusing silent CPU substitution'
    dump(a.root/'runtime.json',dict(torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0)))
    for obj in a.objects.split(','):
        ctx=Context(obj,torch.device('cuda:0'));man=manifest(a.root,obj,cfg)
        for q in man[a.stage]:one(ctx,a.root,a.stage,q,cfg)
        del ctx;gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':main()
