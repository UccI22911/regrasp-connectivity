from .common import *
install()
import argparse,gc
import numpy as np,torch
from r21_trajectory_g20_v1.runtime import context,score_probe

def run(host):
    m=C.validate(host);torch.set_num_threads(1);checks={};screen=[]
    def progress(**kw):atomic(ROOT/f'preflight_progress_{host}.json',dict(utc=utc(),**kw))
    with context(host,progress) as (G,V,E):
        for obj in m['config']['objects']:
            tasks=[x for x in m['tasks'] if x['object']==obj]
            if not tasks:continue
            s=read(tasks[0]['spec']);pair={k:np.asarray(v,float) for k,v in s['pair'].items()}
            with C.gpu_lease(host):scene=G.R.make_scene(obj,pair,'cuda')
            stable,planar=G.initial_pool(scene,obj,s['pair_id'],m['config'])
            with C.gpu_lease(host):
                p=torch.tensor(planar,device='cuda',requires_grad=True)
                assembled=scene['planner']._assemble_poses(p[:,None],stable[:,None])[:,0].detach().cpu().numpy()
                wp,wr=G.S.M.world_of(stable,*[planar[:,i] for i in range(3)],scene['modes'])
                expected=np.c_[wp,wr[:,:,:2].reshape(len(wr),6)];np.testing.assert_allclose(assembled,expected,rtol=1e-5,atol=1e-5)
                values,q=G.full_scores(scene,p,stable,0.);balanced,_=G.full_scores(scene,p,stable,.5)
                torch.testing.assert_close(balanced,values+.5*(q[:,0]-q[:,1]).square());assert torch.isfinite(torch.autograd.grad(balanced.sum(),p)[0]).all()
                probe=score_probe(scene,planar,stable)
            for t in tasks:
                spec=read(t['spec']);pa={k:np.asarray(v,float) for k,v in spec['pair'].items()}
                audit=E.check_pair(scene['ctx']['obj_cm'],scene['ctx']['robot'].body.lnk_list[0].cmodel,pa)
                assert audit['valid'],t['id'];screen.append(dict(task=t['id'],object=obj,**audit))
            checks[obj]=dict(grasp_count=len(scene['feat']),mode_count=len(scene['modes']),pool_size=len(stable),assembly_max_error=float(abs(assembled-expected).max()),scores=probe,finite_gradient=True)
            progress(object=obj,validated=len(checks));G.reset_robot(scene);del scene;gc.collect();torch.cuda.empty_cache()
    assert len(screen)==len(m['tasks'])
    import socket
    atomic(ROOT/f'preflight_{host}.json',dict(manifest_id=m['id'],passed=True,host=socket.gethostname(),utc=utc(),objects=checks,endpoints=screen,stamps={p:[Path(p).stat().st_size,Path(p).stat().st_mtime_ns,Path(p).stat().st_ctime_ns] for p in {**m['sources'],**m['inputs']}}))
    print('PREFLIGHT',host,'passed',len(checks),'objects',len(screen),'pairs',flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host',choices=('local','remote'));run(p.parse_args().host)
