from .common import *
import contextlib,copy,math,pickle,time
from unittest.mock import patch

def dependencies():
    import r21_bottle_g200_bootstrap
    r21_bottle_g200_bootstrap.install()
    import run_r21_allmode_g20_v2 as G
    import r21_direct_grasp_experiment as V
    import r21_fixed_endpoint_screen as E
    from r21_headless_motion import headless_motion_data
    return G,V,E,headless_motion_data

def vector(x):return None if x is None else x.detach().cpu().tolist()

def gradient_metrics(b,j,beta):
    import torch
    bn=float(b.norm());jn=float(j.norm());den=bn*jn
    return dict(grad_B=vector(b),grad_J=vector(j),norm_B=bn,norm_J=jn,
                cosine=None if den<=1e-20 else float(torch.dot(b.flatten(),j.flatten())/den),
                beta_gradient_ratio=None if bn<=1e-20 else beta*jn/bn,gradient_coordinates='dimensionless_u')

def score_probe(scene,planar,stable):
    import torch,numpy as np
    G,_,_,_=dependencies()
    p=torch.tensor(np.asarray(planar,dtype=np.float32),device=scene['device'],requires_grad=True)
    plain,q=G.full_scores(scene,p,stable,0.);r=(q[:,0]-q[:,1]).square();balanced=plain+.5*r
    g0,=torch.autograd.grad(plain.sum(),p,retain_graph=True);gj,=torch.autograd.grad(balanced.sum(),p)
    return dict(Q=vector(q),J_seq=vector(plain),R=vector(r),J_lambda=vector(balanced),grad_J_seq=vector(g0),grad_J_lambda=vector(gj),gradient_coordinates='physical_x_y_theta')

@contextlib.contextmanager
def context(host,progress):
    import numpy as np,torch
    G,V,E,headless=dependencies()
    with V.direct_experiment(),V.canonical_motion_data(),headless():
        old_active,old_cold,old_check=G.active_update,G.cold_update,G.checkpoint
        old_final,old_geometry,old_pair=G.R.final_check,G.geometry,G.one_pair
        def save_path(active,scene,folder,phase):
            if active is None:return
            folder.mkdir(parents=True,exist_ok=True)
            pose=active.pose
            G.B.write_pickle(folder/f'{phase}_trajectory.pickle',active.pack())
            with gpu_lease(host),torch.no_grad():
                pieces=V.F.trajectory_pieces(pose);arrays={}
                for i,q in enumerate(pieces):
                    arrays[f'joints_{i:02d}']=q.detach().cpu().numpy()
                    arrays[f'tcp_{i:02d}']=G.S.D.tcp_pose(q)[0].detach().cpu().numpy()
                arrays.update(planar=pose.xyth.detach().cpu().numpy(),stable=np.asarray(pose.stable),grasp_ids=np.asarray(pose.pair_g),physical_segments=np.asarray(V.PHYSICAL))
                tmp=folder/f'{phase}_trajectory.npz.tmp'
                with tmp.open('wb') as f:np.savez_compressed(f,**arrays)
                tmp.replace(folder/f'{phase}_trajectory.npz')
        def active_update(a,arm,weight,obj,pid,cid,k,cfg):
            guard();progress(phase='optimization',object=obj,query=pid,arm=arm,candidate=cid,step=k+1)
            with gpu_lease(host):
                if weight is None:return dict(step=k+1,status='missing_independent_calibration')
                pose=a.pose;before=pose.xyth.detach().clone()
                # Read-only autograd diagnostics on a separate loss graph.
                result=pose.loss(weight if arm in ('J0','J') else 0.,reg=0. if arm=='J0' else .5,need_j=True)
                j=result[3];base=result[0]-(weight*j if arm in ('J0','J') else 0.)
                gb,=torch.autograd.grad(base,pose.u,retain_graph=True)
                gj,=torch.autograd.grad(j,pose.u)
                diag=gradient_metrics(gb,gj,weight);diag.update(B_before=float(base.detach()),J_before=float(j.detach()),Q=vector(torch.stack(pose.last_q)))
                row=old_active(a,arm,weight,obj,pid,cid,k,cfg)
                row.update(mechanism=diag,planar_before=vector(before),actual_displacement=vector(pose.xyth.detach()-before))
                return row
        def cold(*args,**kwargs):
            guard()
            with gpu_lease(host):return old_cold(*args,**kwargs)
        def final(*args,**kwargs):
            with gpu_lease(host):return old_final(*args,**kwargs)
        def geom(scene,planar,stable,endpoints):
            guard();G.reset_robot(scene)
            pos,rot=G.S.M.world_of(np.array([stable]),*[np.array([v]) for v in planar],scene['modes'])
            audit=E.check_endpoint(scene['ctx']['obj_cm'],scene['ctx']['robot'].body.lnk_list[0].cmodel,pos[0],rot[0])
            if not audit['valid']:
                return dict(mask=[0]*20,A=[],D=[],counts=[0,0],geometry_seconds=0.,geometry_ik=0,environment_valid=False,environment_audit=audit)
            row=old_geometry(scene,planar,stable,endpoints);row.update(environment_valid=True,environment_audit=audit)
            return row
        def one_pair(scene,planar,stable,obj,pid,cid,step,g1,g2,cfg):
            guard();progress(phase='planning',object=obj,query=pid,candidate=cid,step=step,g1=g1,g2=g2)
            try:return old_pair(scene,planar,stable,obj,pid,cid,step,g1,g2,cfg)
            finally:G.S.M._trim(scene['ctx']['pp'],collect=True)
        def checkpoint(scene,state,active,stable,endpoints,obj,pid,arm,step,cfg,folder):
            guard();phase=folder/f'checkpoint_{step:02d}'
            # Capture continuous trajectory BEFORE replacing any path/IK anchors.
            for cid,a in active.items():save_path(a,scene,phase/f'mid_{cid:03d}','pre')
            old_check(scene,state,active,stable,endpoints,obj,pid,arm,step,cfg,folder)
            for cid,a in active.items():save_path(a,scene,phase/f'mid_{cid:03d}','post')
            with gpu_lease(host):scores=score_probe(scene,state['planar'],stable)
            atomic(phase/'scores.json',scores)
            progress(phase='checkpoint_committed',object=obj,query=pid,arm=arm,step=step)
        with patch.object(G,'active_update',active_update),patch.object(G,'cold_update',cold),patch.object(G,'checkpoint',checkpoint),patch.object(G.R,'final_check',final),patch.object(G,'geometry',geom),patch.object(G,'one_pair',one_pair):
            yield G,V,E
