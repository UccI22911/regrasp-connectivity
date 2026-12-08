"""Explicit pairwise J0/Jseq evaluated with native-sized endpoint batches.
Avoids float32 GEMM rounding differences introduced by endpoint batch caching.
Does not implement or alter an optimizer.
"""
import math
import numpy as np
import torch

def evaluate(ctx,p,sk,ti,tg):
    assert not ctx.model.training
    feat=ctx.planner._grasp_feature_tensor()
    assert torch.equal(feat,ctx.feat)
    n=len(p);G=len(feat)
    assert G==20
    mids=ctx.planner._assemble_poses(p[:,None,:],np.asarray(sk)[:,None])
    t0=torch.as_tensor(ti,dtype=torch.float32,device=ctx.device).view(1,1,9).expand(n,1,-1)
    t1=torch.as_tensor(tg,dtype=torch.float32,device=ctx.device).view(1,1,9).expand(n,1,-1)
    full=torch.cat((t0,mids,t1),dim=1)
    def energy(f):
        x=torch.cat((f[:,None,:].expand(-1,G,-1),feat[None,:,:].expand(n,-1,-1)),dim=2).reshape(n*G,-1)
        return ctx.model(x).reshape(n,G)
    # Retain separate edge evaluations as in the native path to match backward rounding.
    ea=energy(full[:,0,:])+energy(full[:,1,:])
    eb=energy(full[:,1,:])+energy(full[:,2,:])
    qa=-(torch.logsumexp(-ea,1)-math.log(G))
    qb=-(torch.logsumexp(-eb,1)-math.log(G))
    qs=torch.stack((qa,qb),1);j0=qs.sum(1);j=j0+.5*((qs[:,1:]-qs[:,:-1])**2).mean(1)
    gates=torch.stack(((ea<ctx.h).sum(1),(eb<ctx.h).sum(1)),1)
    return {'J0':j0,'Jseq':j},qs,gates,(ea,eb)

def audit(ctx,p0,sk,ti,tg):
    p=torch.tensor(p0,dtype=torch.float32,device=ctx.device,requires_grad=True)
    cc,_,_,edges=evaluate(ctx,p,sk,ti,tg);mids=ctx.planner._assemble_poses(p[:,None,:],np.asarray(sk)[:,None]);out={}
    for arm,mode in (('J0','Jseq_plus'),('Jseq','Jseq')):
        ctx.planner.cost_mode=mode;native=ctx.planner._compute_batch_path_loss(ti,tg,mids)
        a,=torch.autograd.grad(cc[arm].sum(),p,retain_graph=True);b,=torch.autograd.grad(native.sum(),p,retain_graph=True)
        out[arm]=dict(value_max=float((native-cc[arm]).abs().max()),gradient_max=float((a-b).abs().max()),gradient_relative_norm=float((a-b).norm()/b.norm().clamp_min(1e-20)))
        assert torch.allclose(native,cc[arm],atol=1e-4,rtol=1e-5),out[arm]
        assert torch.allclose(a,b,atol=1e-3,rtol=1e-4),out[arm]
    legacy=-(torch.logsumexp(-(edges[0]+edges[1]),1)-math.log(20))
    out['legacy_vs_current_J0_max_difference']=float((legacy-cc['J0']).abs().max())
    out['endpoint_GEMM_batch_matched']=True
    return out
