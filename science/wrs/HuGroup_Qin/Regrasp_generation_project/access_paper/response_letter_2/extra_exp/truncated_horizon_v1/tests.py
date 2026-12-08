"""Scientific definition, matched cohort, resource and audit boundary checks."""
import tempfile,unittest
from pathlib import Path
import numpy as np
import torch
from .common import *
from .science import select
from .prepare import prepare,assignment
from .dispatch import admit
from .summary import paired_interval
from generation_controls_v1.tests import NativeUpdate
class Definitions(unittest.TestCase):
    def test_matched_cohort_no_side_effect(self):
        existed=(ROOT/'manifest.json').exists();plan=prepare(freeze=False)
        self.assertEqual(plan['queries'],685);self.assertEqual(plan['verification_queries_by_host'],{'local':343,'remote':342})
        self.assertEqual(existed,(ROOT/'manifest.json').exists())
        m=reference_manifest();ts=[t for t in m['tasks'] if t['N'] in (2,3)];owners=assignment(ts)
        for obj in m['objects']:
            for n in (2,3):
                rr=[t for t in ts if t['object']==obj and t['N']==n];a=sum(owners[t['id']]=='local' for t in rr)
                self.assertLessEqual(abs(2*a-len(rr)),1)
    def test_stable_ranking_and_denominators(self):
        np.testing.assert_array_equal(select(np.zeros(1000)),np.arange(50))
        with self.assertRaises(AssertionError):select([np.nan]*1000)
        row=metrics([1]+[0]*49);self.assertEqual((row['SV50'],row['S50'],row['Cmin50'],row['Zero50']),(2.,1,.02,98.))
        with self.assertRaises(AssertionError):metrics([1]*49)
    def test_audit_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);m={'id':'unit'};(p/'data').write_text('frozen');write_completion(p,m,['data']);self.assertTrue(audited(p,m,deep=True))
            (p/'data').write_text('changed')
            with self.assertRaises(AssertionError):audited(p,m,deep=True)
    def test_resource_bounds(self):
        self.assertTrue(admit('verify',21,0,13312,None,'local'));self.assertFalse(admit('verify',22,0,99999,None,'local'))
        self.assertFalse(admit('prepare',0,0,99999,99999,'local'));self.assertTrue(admit('prepare',18,2,13312,5632,'remote'))
        self.assertFalse(admit('prepare',18,3,99999,99999,'remote'));self.assertFalse(admit('prepare',0,0,99999,5631,'remote'))
    def test_query_bootstrap(self):
        self.assertIsNone(paired_interval([1.]));self.assertEqual(paired_interval([0.]*10,100),[0.,0.])
        self.assertEqual(paired_interval([1.,2.,3.],100),paired_interval([1.,2.,3.],100))
    def test_frozen_truncation_values_gradients_and_empty(self):
        from paper_sequence_objective import planner_class
        class Model(torch.nn.Module):
            def forward(self,x):return x[:,0]+x[:,-1]
        class Base:
            def __init__(self,**kw):self.ebm_model=Model();self.ebm_model_shared_grasp_threshold=kw['h']
            def _grasp_feature_tensor(self):return torch.tensor([[-1.],[0.],[1.]],dtype=torch.float64)
        cls=planner_class(Base)
        init=torch.zeros(9,dtype=torch.float64);goal=torch.zeros(9,dtype=torch.float64)
        for threshold in [-100.,0.,100.]:
            p=cls(cost_mode='Jseq_h',lambda_reg=0.,h=threshold)
            mid=torch.zeros((2,1,9),dtype=torch.float64,requires_grad=True)
            result=p._compute_batch_path_loss(init,goal,mid)
            energies=mid[:,:,0,None]+torch.tensor([-2.,0.,2.],dtype=torch.float64)
            mask=energies<threshold
            present=mask.any(-1)
            safe=torch.where(present[...,None],(-energies).masked_fill(~mask,-torch.inf),torch.zeros_like(energies))
            expected=(2*torch.where(present,-torch.logsumexp(safe,-1),torch.zeros_like(present,dtype=mid.dtype))).sum(1)
            torch.testing.assert_close(result,expected)
            a=torch.autograd.grad(result.sum(),mid,retain_graph=True)[0];b=torch.autograd.grad(expected.sum(),mid)[0]
            torch.testing.assert_close(a,b)
            if threshold==-100.:
                self.assertEqual(result.abs().sum().item(),0.);self.assertEqual(a.abs().sum().item(),0.)
            if threshold==0.:self.assertAlmostEqual(result[0].item(),-4.) # equal-zero edge is strictly excluded
class MultiEdgeTruncation(unittest.TestCase):
    def test_N2_N3_edge_costs_and_gradients(self):
        from paper_sequence_objective import planner_class
        class Model(torch.nn.Module):
            def forward(self,x):return x[:,0]+x[:,-1]
        class Base:
            def __init__(self,**kw):self.ebm_model=Model();self.ebm_model_shared_grasp_threshold=kw['h']
            def _grasp_feature_tensor(self):return torch.tensor([[-1.],[0.],[1.]],dtype=torch.float64)
        cls=planner_class(Base)
        for n in (2,3):
            for threshold in (-100.,0.,100.):
                p=cls(cost_mode='Jseq_h',lambda_reg=0.,h=threshold)
                init=torch.zeros(9,dtype=torch.float64);goal=init.clone()
                mid=torch.zeros((2,n,9),dtype=torch.float64,requires_grad=True)
                actual=p._compute_batch_path_loss(init,goal,mid)
                pose_energy=torch.cat([torch.zeros((2,1),dtype=mid.dtype),mid[:,:,0],torch.zeros((2,1),dtype=mid.dtype)],dim=1)
                edge=pose_energy[:,:-1,None]+pose_energy[:,1:,None]+torch.tensor([-2.,0.,2.],dtype=mid.dtype)
                active=edge<threshold;has=active.any(-1)
                safe=torch.where(has[...,None],(-edge).masked_fill(~active,-torch.inf),torch.zeros_like(edge))
                expected=torch.where(has,-torch.logsumexp(safe,-1),torch.zeros_like(has,dtype=mid.dtype)).sum(1)
                torch.testing.assert_close(actual,expected)
                torch.testing.assert_close(torch.autograd.grad(actual.sum(),mid,retain_graph=True)[0],torch.autograd.grad(expected.sum(),mid)[0])
                if threshold==0.:self.assertAlmostEqual(actual[0].item(),-2*(n+1))
                if threshold==-100.:self.assertEqual(actual.abs().sum().item(),0.)

if __name__=='__main__':unittest.main()
