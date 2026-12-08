import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import torch

import r21_direct_grasp_experiment as E


class DirectProtocolTests(unittest.TestCase):
    def test_old_nonzero_departure_paths_cannot_enter_new_optimizer(self):
        with self.assertRaises(AssertionError):
            E.DirectDensePose._load_seed(None,dict(d_exit=.1,d_app2=0.))

    def test_removed_motion_cannot_add_phantom_optimization_cost(self):
        pieces=[torch.tensor([[float(i),0,0,0,0,0],[float(i),0,0,0,0,0]],requires_grad=True)
                for i in range(11)]
        calls=[]
        def penalty(q,*args,**kwargs):
            calls.append(next(i for i,p in enumerate(pieces) if p is q))
            return q[0,0]+1
        pose=NS(xyth=torch.tensor([0.,.3,0.]),z=torch.tensor(0.),base_rot=torch.eye(3),
                init_pos=torch.zeros(3),init_rot=torch.eye(3),rel1=object(),rel2=object(),
                collision_penalty=penalty)
        with patch.object(E.F,'trajectory_pieces',return_value=pieces), \
             patch.object(E.S.D,'ee_length',side_effect=lambda q:q[0,0]), \
             patch.object(E.S.D,'limit_cost',side_effect=lambda q:q[0,0]*0):
            result=E.DirectDensePose.loss(pose,0.,need_j=False)
        self.assertEqual(calls,list(E.PHYSICAL))
        self.assertEqual(float(result[1]),sum(E.PHYSICAL))
        result[0].backward()
        for i in E.PLACEHOLDERS:self.assertIsNone(pieces[i].grad)

    def test_new_all_pair_cache_continues_after_success_and_resumes(self):
        runner=E.G
        geom=dict(mask=[1]*20,A=[0,1],D=[2,3,4],counts=[2,3])
        attempts=[]
        def plan(scene,xy,stable,obj,pid,cid,step,g1,g2,cfg):
            attempts.append((g1,g2))
            value=10.-len(attempts)
            return dict(initial_check=dict(length_raw=value),seed=dict(g1=g1,g2=g2)), \
                   dict(success=True,length=value,calls=dict(ik=1,rrt=1),seconds=.1)
        with tempfile.TemporaryDirectory() as temp,patch.object(runner,'geometry',return_value=geom), \
             patch.object(runner,'one_pair',side_effect=plan):
            args=(runner,{},np.array([0.,.3,0.]),0,[],'bottle',1,0,5,{},Path(temp))
            sample,report=E.F.exhaustive_cached(*args)
            self.assertEqual(attempts,[(0,2),(0,3),(0,4),(1,2),(1,3),(1,4)])
            self.assertEqual(report['attempted_pairs'],6)
            self.assertEqual(sample['seed'],dict(g1=1,g2=4))
            again,saved=E.F.exhaustive_cached(*args)
            self.assertEqual(len(attempts),6)
            self.assertEqual(saved,report)
            self.assertEqual(again,sample)

    def test_scope_restores_legacy_methods_after_error(self):
        before=(E.R.make_scene,E.S.M.arm_hits,E.G.H.grasp_mask,E.R.final_check,
                E.G.D.DensePose,E.R.ControlledPose,E.G.exhaustive)
        with self.assertRaises(RuntimeError):
            with E.direct_experiment():raise RuntimeError('test')
        after=(E.R.make_scene,E.S.M.arm_hits,E.G.H.grasp_mask,E.R.final_check,
               E.G.D.DensePose,E.R.ControlledPose,E.G.exhaustive)
        self.assertEqual(before,after)


if __name__=='__main__':unittest.main()
