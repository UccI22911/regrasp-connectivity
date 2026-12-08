import tempfile, unittest
from unittest.mock import patch
from types import SimpleNamespace
from pathlib import Path
from .common import *
from .dispatch import admit
from .summary import interval,group_rows

class Decisions(unittest.TestCase):
    def test_all_candidates_before_increase(self):
        c=[0,2]+[0]*48;s=metrics(c)
        self.assertEqual(s['S50'],1);self.assertEqual(s['first_valid_rank'],2)
        self.assertEqual(active_after(dict(N=1,rows={'sum':s}),2),[])
        self.assertEqual(active_after(dict(N=1,rows={'sum':metrics([0]*50)}),2),['sum'])
    def test_no_h_or_graph_decision(self):
        for graph in [1,2,3,99]:
            for h in [-1e9,1e9]:
                p=dict(N=1,graph_N=graph,h=h,predicted_success=True,rows={a:metrics([0]*50) for a in ARMS})
                self.assertEqual(active_after(p,2),list(ARMS))
    def test_no_skipped_horizon(self):
        with self.assertRaises(AssertionError):active_after(dict(N=1,rows={}),3)
    def test_finalization_success_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m={'id':'test'};t=dict(id='x',object='bottle',query=7,N=3,verification_host='local')
            self.assertFalse(finalize_query(root,t,m))
            for n,arms,pass_arm in [(1,list(ARMS),'sum'),(2,['reg','smax'],'reg'),(3,['smax'],None)]:
                rows={}
                for arm in arms:
                    counts=[0]*50
                    if arm==pass_arm:counts[4]=1
                    rows[arm]=dict(**metrics(counts),counts=counts,selected_indices=list(range(50)),batch=dict(path='saved-'+arm,sha256='bound'))
                p=verification_folder(root,t,n);atomic(p/'result.json',dict(task='x',N=n,rows=rows));seal(p,m,['result.json'])
                if n<3:self.assertFalse(finalize_query(root,t,m))
            self.assertTrue(finalize_query(root,t,m));r=read(query_folder(root,t)/'result.json')
            self.assertEqual(r['outcomes']['sum']['returned_N'],1)
            self.assertEqual(r['outcomes']['reg']['returned_N'],2)
            self.assertIsNone(r['outcomes']['smax']['returned_N'])
            self.assertEqual(r['outcomes']['smax']['stop_reason'],'N_max_budget_exhausted')
            self.assertEqual(r['outcomes']['reg']['analytical_candidates'],100)
            self.assertEqual(r['outcomes']['sum']['returned_candidate_index'],4)
    def test_stops_without_successor(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);m={'id':'t'};t=dict(id='q',object='bottle',query=0,N=3,verification_host='local')
            rows={a:dict(**metrics([1]*50),counts=[1]*50,selected_indices=list(range(50)),batch={}) for a in ARMS}
            p=verification_folder(root,t,1);atomic(p/'result.json',dict(task='q',N=1,rows=rows));seal(p,m,['result.json'])
            self.assertTrue(finalize_query(root,t,m));self.assertEqual(len(read(query_folder(root,t)/'result.json')['stages']),1)
    def test_resource_admission(self):
        self.assertTrue(admit('prepare',2,2,13312,5632,'remote'))
        self.assertFalse(admit('prepare',3,3,20000,40000,'remote'))
        self.assertFalse(admit('prepare',0,0,20000,40000,'local'))
        self.assertFalse(admit('verify',22,0,20000,None,'local'))
        self.assertFalse(admit('verify',0,0,12288,None,'local'))
    def test_hash_corruption(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m={'id':'x'};atomic(p/'result.json',{'value':1});seal(p,m,['result.json'])
            self.assertTrue(audited(p,m,True));atomic(p/'result.json',{'value':2})
            with self.assertRaises(AssertionError):audited(p,m,True)
    def test_query_weighting_and_missing_N(self):
        outcomes={a:dict(success=0,returned_N=None,visited_horizons=3,generated_candidates=3000,analytical_candidates=150,update_steps=30) for a in ARMS}
        q=dict(object='bottle',graph_N=2,outcomes=outcomes)
        rows=group_rows([q],['bottle','mug']);r=next(x for x in rows if x['object']=='bottle' and x['graph_N']==2 and x['arm']=='sum')
        self.assertIsNone(r['mean_returned_N']);self.assertEqual(r['successes'],0)
        empty=next(x for x in rows if x['object']=='mug' and x['graph_N']==2);self.assertEqual(empty['queries'],0);self.assertIsNone(empty['success_percent'])
    def test_bootstrap_query_unit(self):
        s=interval([1.,1.,1.],draws=100);self.assertEqual(s['n'],3);self.assertEqual(s['ci95'],[1.,1.])
        self.assertIsNone(interval([])['mean'])
    def test_rejects_bad_counts(self):
        with self.assertRaises(AssertionError):metrics([0]*49)
        with self.assertRaises(AssertionError):metrics([0]*49+[-1])
    def test_scheduler_runs_contiguous_prefix_and_audits(self):
        from . import dispatch as D
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);t=dict(id='q',object='bottle',query=0,N=3,verification_host='remote');m=dict(id='mock',tasks=[t])
            for kind in ['preflight','smoke_pass']:atomic(root/f'{kind}_remote.json',dict(manifest_id='mock',passed=True))
            def prep(t,n,arms,previous,m,folder):
                atomic(folder/'prepared.json',dict(active_arms=arms));seal(folder,m,['prepared.json'])
            def verify(t,n,arms,previous,m,prepared,folder,**kw):
                rows={}
                for arm in arms:
                    counts=[0]*50
                    if (arm,n) in [('sum',1),('reg',2)]:counts[1]=1
                    rows[arm]=dict(**metrics(counts),counts=counts,selected_indices=list(range(50)),batch={})
                atomic(folder/'result.json',dict(task='q',N=n,rows=rows));seal(folder,m,['result.json'])
            calls=[]
            def spawn(args,**kw):
                mode,key,ns=args[6:9];n=int(ns);calls.append((mode,n))
                arms,dep=stage_request(root,t,n,m)
                if mode=='prepare':prep(t,n,arms,dep,m,stage_folder(root,t,n))
                else:verify(t,n,arms,dep,m,stage_folder(root,t,n),verification_folder(root,t,n))
                return SimpleNamespace(pid=999999,poll=lambda:0)
            with patch.object(D,'validate',return_value=m),patch.object(D,'host_environment'),patch.object(D,'discover',return_value=[]),\
                 patch.object(D,'mem_available',return_value=60000),patch.object(D,'gpu_free',return_value=40000),\
                 patch.object(D.os,'sched_getaffinity',return_value={1,2,3}),patch.object(D.subprocess,'Popen',side_effect=spawn),\
                 patch.object(D.time,'sleep'),patch('verified_horizon_v1.science.prepare_stage',side_effect=prep),\
                 patch('verified_horizon_v1.science.verify_stage',side_effect=verify):
                D.dispatch('remote',root)
            self.assertEqual(calls,[('prepare',1),('verify',1),('prepare',2),('verify',2)])
            self.assertEqual(read(root/'dispatch_remote/status.json')['state'],'complete')
            self.assertTrue(read(root/'host_audit_remote.json')['all_paths_sha_pass'])
            r=read(query_folder(root,t)/'result.json')
            self.assertEqual(r['outcomes']['reg']['returned_N'],2)
            self.assertEqual(r['outcomes']['smax']['success'],0)

if __name__=='__main__':unittest.main(verbosity=2)
