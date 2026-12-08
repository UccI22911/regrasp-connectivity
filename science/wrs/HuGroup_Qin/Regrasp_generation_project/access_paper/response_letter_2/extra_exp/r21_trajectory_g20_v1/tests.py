import tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import torch,numpy as np
from . import runtime
class Tests(unittest.TestCase):
    def test_gradient_cosine_and_weight(self):
        r=runtime.gradient_metrics(torch.tensor([2.,0,0]),torch.tensor([-1.,0,0]),.5)
        self.assertEqual(r['cosine'],-1.);self.assertEqual(r['beta_gradient_ratio'],.25)
    def test_zero_gradient_is_missing_not_infinite(self):
        r=runtime.gradient_metrics(torch.zeros(3),torch.ones(3),1.)
        self.assertIsNone(r['cosine']);self.assertIsNone(r['beta_gradient_ratio'])
    def test_current_primary_not_joint_aggregation(self):
        from .runtime import dependencies
        G,*_=dependencies();scene=dict(device='cpu',pair=dict(init_pos=[0,0,0],goal_pos=[1,0,0],init_rotmat=np.eye(3),goal_rotmat=np.eye(3)))
        class Planner:
            def _assemble_poses(self,p,s):return torch.cat([p,torch.ones((*p.shape[:-1],6))],-1)
            def ebm_model(self,x):return x[:,0]**2+x[:,-1]*x[:,1]
        scene.update(planner=Planner(),feat=torch.arange(20.).reshape(20,1))
        # Production full_scores consumes all20 and returns exact adjacent pair sum.
        p=torch.tensor([[.2,.3,.1],[.4,.5,.2]],requires_grad=True)
        a,q=G.full_scores(scene,p,np.array([0,0]),0.);b,_=G.full_scores(scene,p,np.array([0,0]),.5)
        torch.testing.assert_close(a,q.sum(1));torch.testing.assert_close(b,a+.5*(q[:,0]-q[:,1])**2)
        self.assertTrue(torch.isfinite(torch.autograd.grad(b.sum(),p)[0]).all())
    def test_prepost_and_all_pair_resume(self):
        from .runtime import dependencies
        G,V,*_=dependencies();attempts=[];geom=dict(mask=[1]*20,A=[0,1],D=[2,3],counts=[2,2])
        def pair(scene,p,st,obj,pid,cid,k,g1,g2,cfg):
            attempts.append((g1,g2));v=float(10-len(attempts));return dict(initial_check=dict(length_raw=v)),dict(success=True,length=v,seconds=.1,calls=dict(ik=1,rrt=1))
        with tempfile.TemporaryDirectory() as tmp,patch.object(G,'geometry',return_value=geom),patch.object(G,'one_pair',side_effect=pair):
            a=(G,{},np.array([0.,.3,0.]),0,[],'x',1,0,5,{},Path(tmp))
            sample,report=V.F.exhaustive_cached(*a);again,_=V.F.exhaustive_cached(*a)
            self.assertEqual(len(attempts),4);self.assertEqual(report['expected_pairs'],4);self.assertEqual(sample,again)
    def test_query_identity_lock(self):
        from .common import lock
        with tempfile.TemporaryDirectory() as tmp:
            with lock(Path(tmp)/'a',False):
                with self.assertRaises(BlockingIOError):
                    with lock(Path(tmp)/'a',False):pass
if __name__=='__main__':unittest.main()
