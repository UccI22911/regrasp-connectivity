"""Tests of coverage, all-pair continuation/resume, replanning and batch scaling."""
import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import run_r21_allmode_g20 as G


class Energy(torch.nn.Module):
    def forward(self, x):
        return x[:, :1]*x[:, 9:10]+x[:, 1:2].square()*x[:, 10:11]+x[:, 11:12]


class Planner:
    def _assemble_poses(self, p, stable):
        return torch.cat([p[:, :, :2], p[:, :, :1]*0,
                          p[:, :, 2:].sin().expand(-1, -1, 6)], -1)


def fixture():
    feat = torch.zeros(20, 10)
    feat[-1, :3] = torch.tensor([3., 2., -8.])
    planner = Planner()
    planner.ebm_model = Energy()
    return dict(device=torch.device('cpu'), feat=feat, planner=planner,
                pair=dict(init_pos=np.array([-.2, .3, 0.]), goal_pos=np.array([.4, .3, 0.]),
                          init_rotmat=np.eye(3), goal_rotmat=np.eye(3)))


class AllModeTests(unittest.TestCase):
    def test_native_initialization_covers_every_mode_equally_and_is_replayable(self):
        from mid_pose_traj_optimization import ParallelRegraspPlanner
        planner=SimpleNamespace(skeleton_mode='random',K=7)
        planner._initialize_trajectories=lambda *args: ParallelRegraspPlanner._initialize_trajectories(planner,*args)
        scene=dict(planner=planner,modes=list(range(7)))
        before=np.random.get_state()
        stable,planar=G.initial_pool(scene,'big_screwer',285,dict(seed=42,per_mode=20))
        again,poses=G.initial_pool(scene,'big_screwer',285,dict(seed=42,per_mode=20))
        np.testing.assert_array_equal(np.bincount(stable),np.full(7,20))
        for row in stable.reshape(20,7):
            np.testing.assert_array_equal(np.sort(row),np.arange(7))
        np.testing.assert_array_equal(stable,again)
        np.testing.assert_array_equal(planar,poses)
        self.assertEqual(planner.skeleton_mode,'random')
        after=np.random.get_state()
        np.testing.assert_array_equal(before[1],after[1])

    def test_all_pairs_continue_after_first_success_and_resume_exactly(self):
        geom = dict(mask=[1]*20, A=[0, 1], D=[2, 3, 4], counts=[2, 3])
        attempted = []
        def plan(scene, planar, stable, obj, pid, cid, step, g1, g2, cfg):
            attempted.append((g1, g2))
            length = 9.-len(attempted)  # The last (>4th) pair is best.
            sample = dict(initial_check=dict(exec=True, length_raw=length), seed=dict(g1=g1, g2=g2))
            return sample, dict(g1=g1, g2=g2, success=True, length=length,
                                calls=dict(ik=1, rrt=1), seconds=.1)
        with tempfile.TemporaryDirectory() as temp, patch.object(G, 'geometry', return_value=geom), \
                patch.object(G, 'one_pair', side_effect=plan) as call:
            args = ({}, np.array([0., .3, 0.]), 0, [], 'bottle', 1, 0, 5, {}, Path(temp))
            best, report = G.exhaustive(*args)
            self.assertEqual(attempted, [(0,2),(0,3),(0,4),(1,2),(1,3),(1,4)])
            self.assertEqual(report['attempted_pairs'], 6)
            self.assertEqual(best['seed'], dict(g1=1, g2=4))
            G.exhaustive(*args)
            self.assertEqual(call.call_count, 6)
            with self.assertRaises(AssertionError):
                G.exhaustive({}, np.array([.01,.3,0.]), 0, [], 'bottle',1,0,5,{},Path(temp))

    def test_interrupted_pairs_are_not_committed_as_failure(self):
        geom = dict(mask=[1]*20, A=[0], D=[1,2], counts=[1,2])
        event = dict(success=False, calls=dict(ik=1,rrt=0), seconds=.1)
        with tempfile.TemporaryDirectory() as temp, patch.object(G,'geometry',return_value=geom), \
                patch.object(G,'one_pair',side_effect=[(None,event),KeyboardInterrupt()]):
            args = ({}, np.array([0.,.3,0.]),0,[],'bottle',1,0,5,{},Path(temp))
            with self.assertRaises(KeyboardInterrupt):
                G.exhaustive(*args)
            self.assertTrue((Path(temp)/'g0_1.json').exists())
            self.assertFalse((Path(temp)/'g0_2.json').exists())
            self.assertFalse((Path(temp)/'complete.json').exists())
            with patch.object(G,'one_pair',return_value=(None,event)) as resumed:
                _, report=G.exhaustive(*args)
                self.assertEqual(resumed.call_count,1)
                self.assertEqual(report['attempted_pairs'],2)

    def test_full_pool_batch_gradient_and_native_mean_scaling(self):
        scene=fixture()
        p=torch.tensor([[0.,.3,.5],[.1,.4,.6]],requires_grad=True)
        stable=np.zeros(2,dtype=int)
        j0,q=G.full_scores(scene,p,stable,0.)
        j,_=G.full_scores(scene,p,stable,.5)
        torch.testing.assert_close(j-j0,.5*(q[:,0]-q[:,1]).square())
        grad,=torch.autograd.grad(j.mean(),p)
        one,_=G.full_scores(scene,p[:1],stable[:1],.5)
        single,=torch.autograd.grad(one.sum(),p)
        torch.testing.assert_close(grad[0]*2,single[0])
        # The 20th feature must influence the score; no shared-mask truncation.
        self.assertGreater(float(grad.norm()),.1)

    def test_noise_is_paired_and_inactive_mask_keeps_full_denominator(self):
        cfg=dict(seed=42,cold_noise=.1,cold_lr=.3,steps=20)
        p=np.array([[0.,.3,.5],[.1,.4,.6]],dtype=np.float32)
        stable=np.zeros(2,dtype=int)
        a,ra=G.cold_update(fixture(),p,stable,np.array([True,True]),'J',0,'bottle',1,cfg)
        b,rb=G.cold_update(fixture(),p,stable,np.array([True,False]),'J',0,'bottle',1,cfg)
        np.testing.assert_array_equal(a[0],b[0])
        np.testing.assert_array_equal(b[1],p[1])
        c,rc=G.cold_update(fixture(),p,stable,np.ones(2,bool),'C',0,'bottle',1,cfg)
        np.testing.assert_array_equal(c,p)
        self.assertEqual(ra['gradient'][0],rb['gradient'][0])
        self.assertNotEqual(ra['gradient'][1],[0.,0.,0.])

    def test_replan_physical_selection_retains_ties_and_accepts_new_pairs(self):
        pre=dict(exec=True,length_raw=3.)
        self.assertEqual(G.choose_replan(pre,dict(initial_check=dict(length_raw=3.))), 'retain')
        self.assertEqual(G.choose_replan(pre,dict(initial_check=dict(length_raw=2.))), 'replace')
        self.assertEqual(G.choose_replan(dict(exec=False,length_raw=9.),None),'no_valid_path')
        self.assertEqual(G.choose_replan(dict(exec=False,length_raw=None),
                                         dict(initial_check=dict(length_raw=10.))),'replace')

    def test_checkpoint_checks_every_mid_including_all_active(self):
        class Active:
            def __init__(self, scene, sample, arm):
                self.pose=SimpleNamespace(pair_g=(1,2))
        count=12  # Above both superseded 5-mid and 5-active caps.
        state=dict(planar=np.zeros((count,3)),first_step=[None]*count)
        active={i:Active(None,None,None) for i in range(count)}
        probe=dict(counts=[1,1],expected_pairs=1,attempted_pairs=1,seconds=.1,calls=dict(ik=1,rrt=1))
        fresh=dict(initial_check=dict(exec=True,length_raw=1.),seed=dict(g1=3,g2=4))
        with tempfile.TemporaryDirectory() as temp, \
                patch.object(G.R,'final_check',return_value=dict(exec=True,length_raw=2.)), \
                patch.object(G,'exhaustive',return_value=(fresh,probe)) as plans, \
                patch.object(G,'Active',Active):
            G.checkpoint({},state,active,np.arange(count),[],'bottle',1,'J',5,{},Path(temp))
            self.assertEqual(plans.call_count,count)
            self.assertEqual(len(active),count)
            self.assertEqual(state['first_step'],[5]*count)


if __name__=='__main__':
    unittest.main()
