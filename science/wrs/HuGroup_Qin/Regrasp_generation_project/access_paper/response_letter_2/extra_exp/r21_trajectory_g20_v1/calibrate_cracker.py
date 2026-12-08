"""Repair missing beta on the ORIGINAL independent calibration queries only."""
from .common import *
from .runtime import context
import numpy as np,torch,gc,json
from r21_staged_study_v2.modes import catalogue

def run():
    torch.set_num_threads(1);root=ROOT/'calibration_repair/cracker_box';root.mkdir(parents=True,exist_ok=True)
    source=EXTRA/'results/r21_jscale_eight_object_20261114/confirmation/cracker_box';man=read(source/'cracker_box_manifest.json');cfg=read(ROOT/'manifest.json')['config'];rows=[]
    def progress(**kw):atomic(root/'progress.json',dict(utc=utc(),**kw))
    with lock(root/'worker.lock',False),context('local',progress) as (G,V,E):
        _,positions,rotations,stables,_=G.Q.load_nodes('cracker_box')
        for q in man['queries']['calibration']:
            pid=q['pair_id'];folder=root/f'q{pid}';folder.mkdir(exist_ok=True)
            if (folder/'result.json').exists():rows.append(read(folder/'result.json'));continue
            old=read(source/f'cracker_box_calibration_q{pid}_initialization.json');pair={k:np.asarray(v,float) for k,v in old['pair'].items()}
            scene=G.R.make_scene('cracker_box',pair,'cuda');fixed,audit=catalogue(positions,rotations,stables,scene['modes'])
            scene['modes']=[tuple(np.asarray(v,float) for v in x) for x in fixed];scene['planner'].fs_reference_poses._poses=scene['modes'];atomic(folder/'mode_mapping.json',audit)
            gate=E.check_pair(scene['ctx']['obj_cm'],scene['ctx']['robot'].body.lnk_list[0].cmodel,pair);atomic(folder/'endpoint_gate.json',gate)
            row=dict(pair_id=pid,eligible=gate['valid'],valid_gradient=False,success=False,source_initialization_sha256=digest(source/f'cracker_box_calibration_q{pid}_initialization.json'))
            if gate['valid']:
                endpoints=[]
                for name in ('init','goal'):
                    G.reset_robot(scene);endpoints.append(G.grasp_mask(scene,pair[name+'_pos'],pair[name+'_rotmat']))
                row['endpoint_counts']=[int(x.sum()) for x in endpoints]
                ids=list(dict.fromkeys(a['node'] for a in old['attempts']));assert len(ids)==20
                for cid,nid in enumerate(ids):
                    stable=int(stables[nid]);base=scene['modes'][stable];rel=rotations[nid]@base[1].T
                    planar=np.array([*positions[nid,:2],np.arctan2(rel[1,0],rel[0,0])%(2*np.pi)])
                    pp,rr=G.S.M.world_of(np.array([stable]),*[np.array([v]) for v in planar],scene['modes']);np.testing.assert_allclose(pp[0],positions[nid],atol=1e-5,rtol=0);np.testing.assert_allclose(rr[0],rotations[nid],atol=1e-5,rtol=0)
                    sample,report=G.exhaustive(scene,planar,stable,endpoints,'cracker_box',pid,nid,0,cfg,folder/f'n{nid}')
                    if sample is not None:
                        a=G.Active(scene,sample,'C');base,length,_,j,*_=a.pose.loss(0.,reg=0.,need_j=True)
                        gb,=torch.autograd.grad(base,a.pose.u,retain_graph=True);gj,=torch.autograd.grad(j,a.pose.u)
                        bn=float(gb.norm());jn=float(gj.norm());valid=bool(np.isfinite(bn+jn) and bn>1e-8 and jn>1e-8)
                        row.update(success=True,node=nid,valid_gradient=valid,norm_B=bn,norm_J_seq=jn,ratio=bn/jn if valid else None,initial_length=float(length),grad_B=gb.detach().cpu().tolist(),grad_J_seq=gj.detach().cpu().tolist())
                        G.B.write_pickle(folder/'calibration_path.pickle',a.pack());break
            atomic(folder/'result.json',row);rows.append(row);G.reset_robot(scene);del scene;gc.collect();torch.cuda.empty_cache()
    valid=[r for r in rows if r['valid_gradient']];beta=float(np.median([r['ratio'] for r in valid])) if valid else None
    out=dict(version='cracker-physical-mode-calibration-repair-v1',queries=10,valid_queries=len(valid),beta=beta,records=rows,rule='Median norm_grad_B/norm_grad_J_seq across first executable corrected ORIGINAL20 candidate pool per ORIGINAL independent calibration query; no test queries or new query substitution.',source_manifest_sha256=digest(source/'cracker_box_manifest.json'))
    atomic(root/'calibration.json',out);print('CRACKER_CALIBRATION',beta,len(valid),flush=True)
if __name__=='__main__':run()
