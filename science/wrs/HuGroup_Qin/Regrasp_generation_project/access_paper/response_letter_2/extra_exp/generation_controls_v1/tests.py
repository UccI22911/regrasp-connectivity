"""Scientific pairing, exact-predicate reuse and completion-boundary tests."""
from __future__ import annotations
import contextlib, io, json, math, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from .common import ROOT,REF,REF_ID,atomic,audited,available,metrics,reference_manifest,write_completion,read,digest,lock,validate_host_audit
from .prepare import assignment,prepare
from .science import select
from .dispatch import admit,host_audit,scan_ready,discover_workers,adopted_returncode,dispatch
from .summary import paired_interval,contrast_values,summarize

class Definitions(unittest.TestCase):
    def test_denominators(self):
        for values,sv,s in [([0]*50,0,0),([2]+[0]*49,2,1),([3]*50,100,1)]:
            r=metrics(values);self.assertEqual(r['SV50'],sv);self.assertEqual(r['S50'],s)
            self.assertEqual(r['SV50']+r['Zero50'],100)
            self.assertEqual(r['Cmin50'],sum(values)/50)
        with self.assertRaises(AssertionError):metrics([1]*49)
        with self.assertRaises(AssertionError):metrics([-1]+[0]*49)
    def test_stable_rank_and_nonfinite(self):
        np.testing.assert_array_equal(select(np.zeros(1000)),np.arange(50))
        with self.assertRaises(AssertionError):select(np.r_[np.nan,np.zeros(99)])
    def test_assignment_and_no_run(self):
        existed=(ROOT/'manifest.json').exists();m=reference_manifest()
        owners=assignment(m['tasks']);self.assertEqual(len(owners),5443)
        for obj in m['objects']:
            for n in [1,2,3]:
                rr=[t for t in m['tasks'] if t['object']==obj and t['N']==n]
                a=sum(owners[t['id']]=='local' for t in rr)
                self.assertLessEqual(abs(2*a-len(rr)),1)
        plan=prepare(freeze=False)
        self.assertEqual(plan['new_optimization_groups'],9516)
        self.assertEqual(plan['new_cross_ranking_groups'],10886)
        self.assertEqual((ROOT/'manifest.json').exists(),existed)
    def test_atomic_audit_rejects_changed_data(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td);m={'id':'unit-only'};(p/'data.txt').write_text('frozen')
            write_completion(p,m,['data.txt']);self.assertTrue(audited(p,m,deep=True))
            (p/'data.txt').write_text('changed')
            with self.assertRaises(AssertionError):audited(p,m,deep=True)
            self.assertFalse(available(p,m))
    def test_resource_admission(self):
        self.assertTrue(admit('verify',21,0,13312,None,'local'))
        self.assertFalse(admit('verify',22,0,99999,None,'local'))
        self.assertFalse(admit('prepare',0,0,99999,99999,'local'))
        self.assertTrue(admit('prepare',18,2,13312,5632,'remote'))
        self.assertFalse(admit('prepare',18,3,13312,99999,'remote'))
        self.assertFalse(admit('prepare',0,0,99999,5631,'remote'))
    def test_query_interaction_and_bootstrap(self):
        rr=[]
        for values in [(10,15,20,35),(30,25,40,45)]:
            rr.append({'cross':{a:{'SV50':v} for a,v in zip(['sum/sum','sum/reg','reg/sum','reg/reg'],values)}})
        self.assertEqual(contrast_values(rr,'cross','interaction',None,'SV50'),[10.,10.])
        self.assertEqual(paired_interval([0.]*4,samples=100),[0.,0.])
        self.assertIsNone(paired_interval([1.]))
        self.assertEqual(paired_interval([1,2,3],samples=100),paired_interval([1,2,3],samples=100))
    def test_objective_value_and_gradient(self):
        from paper_sequence_objective import energy_loss
        generator=torch.Generator().manual_seed(20261121)
        for n in [1,2,3]:
            e=torch.randn((2,n+2,20),dtype=torch.float64,generator=generator,requires_grad=True)
            q=-torch.log(torch.exp(-(e[:,:-1]+e[:,1:])).mean(dim=-1))
            for lam in [0.,.5]:
                actual=energy_loss(e,lam);expected=q.sum(dim=1)+lam*((q[:,:-1]-q[:,1:])**2).mean(dim=1)
                torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-12)
                torch.testing.assert_close(torch.autograd.grad(actual.sum(),e,retain_graph=True)[0],torch.autograd.grad(expected.sum(),e,retain_graph=True)[0],rtol=1e-12,atol=1e-12)

class NativeUpdate(unittest.TestCase):
    def test_exact_frozen_update_modes_and_rng(self):
        from .science import dependencies
        with contextlib.redirect_stdout(io.StringIO()):L,C,np,torch=dependencies()
        import mid_pose_traj_optimization as native
        class Harness(native.ParallelRegraspPlanner):
            def __init__(self):self.device='cpu';self.calls=0
            def _initialize_trajectories(self,n,b,w):
                p=np.tile(np.array([.2,.3,6.26],np.float32),(b,n,1));return np.zeros((b,n),dtype=int),p
            def _assemble_poses(self,p,s):return p
            def _compute_batch_path_loss(self,a,b,p,**kwargs):
                self.calls+=1
                return (p.square()*torch.tensor([1.,2.,3.])).sum(dim=(1,2))
            def _build_trajectory_from_params(self,p,s):return p
        workspace=[[-.45,.45],[.1,.6],[0.,2*math.pi]];states=[]
        for mode in ['langevin','grad','nograd']:
            torch.manual_seed(42);planner=Harness()
            out=planner._optimize_N_steps(None,None,1,8,3,.3,workspace,.1,False,mode)
            self.assertEqual(planner.calls,4);states.append(torch.get_rng_state().clone())
            actual=np.stack(out['history']['planar_params'])
            torch.manual_seed(42);p=torch.tensor(actual[0]).clone();expected=[p.numpy().copy()]
            for k in range(3):
                gradient=2*p*torch.tensor([1.,2.,3.])/8
                noise=torch.randn_like(p)*(.1*(1-k/3))
                p-=noise if mode=='nograd' else .3*gradient if mode=='grad' else .3*gradient+noise
                p[:,:,0].clamp_(-.45,.45);p[:,:,1].clamp_(.1,.6);p[:,:,2]=p[:,:,2]%(2*math.pi)
                expected.append(p.numpy().copy())
            np.testing.assert_allclose(actual,np.stack(expected),rtol=1e-6,atol=1e-6)
            self.assertTrue(np.all((actual[1:,:,:,2]>=0)&(actual[1:,:,:,2]<2*math.pi)))
        torch.testing.assert_close(states[0],states[1]);torch.testing.assert_close(states[1],states[2])

class PartialPipeline(unittest.TestCase):
    def fixture(self,root):
        m=dict(id='unit-only',objects=['bottle','mug'],tasks=[dict(id='q1',object='bottle',query=1,N=1,verification_host='local'),dict(id='q2',object='bottle',query=2,N=2,verification_host='remote')])
        for t in m['tasks']:
            def row():return dict(**metrics([1]*50),counts=[1]*50,selected_indices=list(range(50)),verification_host='unit-cpu',new_analytical_checks=0,verification_seconds=0.)
            prepared=root/'prepared'/t['id'];prepared.mkdir(parents=True)
            spec={'scoring':{'host':'unit-gpu','seconds':0.},'controls':{}}
            atomic(prepared/'prepared.json',spec);write_completion(prepared,m,['prepared.json'])
            p=root/('verified_'+t['verification_host'])/t['id'];p.mkdir(parents=True)
            r=dict(manifest_id=m['id'],task=t['id'],object=t['object'],query=t['query'],N=t['N'],assigned_host=t['verification_host'],
                   controls={a:row() for a in ['sum','reg','grad','noise','initial']} if t['N']==1 else {},
                   cross={a:row() for a in ['sum/sum','sum/reg','reg/sum','reg/reg']},prepared=spec)
            atomic(p/'result.json',r)
            atomic(p/'checks.json',{'prepared_complete_sha256':digest(prepared/'complete.json')})
            write_completion(p,m,['result.json','checks.json'])
        host_audit(root,m,'local');host_audit(root,m,'remote')
        return m
    def test_saved_result_aggregation_and_no_false_completion(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);m=self.fixture(root)
            with patch('generation_controls_v1.summary.validate',return_value=m), patch('generation_controls_v1.summary.check_reference',return_value=None):
                result=summarize(root)
                self.assertEqual(result['complete_queries'],2);self.assertFalse(result['final_audit_pass'])
                empty=next(r for r in result['rows'] if r['object']=='mug')
                self.assertEqual(empty['n'],0);self.assertIsNone(empty['SV50'])
                with self.assertRaises(AssertionError):summarize(root,final=True)
                self.assertFalse((root/'completion.json').exists())

    def test_final_files_cannot_be_overwritten_by_partial_monitor(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);m=self.fixture(root)
            with patch('generation_controls_v1.summary.validate',return_value=m):
                s=summarize(root)
                s.update(final_audit_pass=True,complete_queries=5443,control_queries=4758,cross_groups=21772)
                atomic(root/'summary.json',s)
                atomic(root/'analysis.json',dict(manifest_id=m['id'],summary_sha256=digest(root/'summary.json'),query_result_sha256={t['id']:digest(root/('verified_'+t['verification_host'])/t['id']/'result.json') for t in m['tasks']}))
                atomic(root/'decision.json',dict(manifest_id=m['id'],state='complete',summary_sha256=digest(root/'summary.json'),analysis_sha256=digest(root/'analysis.json')))
                atomic(root/'completion.json',dict(manifest_id=m['id'],final_audit_pass=True,queries=5443,control_queries=4758,cross_groups=21772,
                       **{name+'_sha256':digest(root/(name+'.json')) for name in ['summary','analysis','decision']},
                       host_audits={h:digest(root/f'host_audit_{h}.json') for h in ['local','remote']}))
                before={name:digest(root/(name+'.json')) for name in ['summary','analysis','decision','completion']}
                self.assertTrue(summarize(root)['final_audit_pass'])
                self.assertEqual(before,{name:digest(root/(name+'.json')) for name in before})
                atomic(root/'analysis.json',{'changed':True})
                with self.assertRaises(AssertionError):summarize(root)
                self.assertEqual(before['summary'],digest(root/'summary.json'))

    def test_host_audit_cannot_omit_a_completed_folder(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);m=self.fixture(root);path=root/'host_audit_remote.json'
            a=read(path);a['completion_sha256'].pop(next(iter(a['completion_sha256'])))
            a['completed_folders']=len(a['completion_sha256']);atomic(path,a)
            with self.assertRaises(AssertionError):validate_host_audit(root,m,'remote')

    def test_repeated_candidate_ids_are_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);m=self.fixture(root);p=root/'verified_local/q1'
            r=read(p/'result.json');r['controls']['grad']['selected_indices']=[0]*50
            atomic(p/'result.json',r);write_completion(p,m,['result.json','checks.json'])
            with patch('generation_controls_v1.summary.validate',return_value=m):
                with self.assertRaises(AssertionError):summarize(root)

class Recovery(unittest.TestCase):
    def test_local_dispatch_lifecycle_and_cpu_reservation(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);m={'id':'unit-only','tasks':[dict(id=f'q{i}',verification_host='local') for i in [1,2]]}
            for kind in ['preflight','smoke_pass']:atomic(root/f'{kind}_local.json',{'manifest_id':m['id'],'passed':True})
            for t in m['tasks']:
                p=root/'prepared'/t['id'];atomic(p/'data.json',{});write_completion(p,m,['data.json'])
            launches=[]
            def spawn(cmd,**kwargs):
                launches.append(cmd);self.assertIn(int(cmd[2]),[2,3])
                self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'],'')
                task=cmd[7];p=root/'verified_local'/task;atomic(p/'data.json',{});write_completion(p,m,['data.json'])
                class Finished:
                    pid=100000+len(launches)
                    def poll(self):return 0
                return Finished()
            with patch('generation_controls_v1.dispatch.validate',return_value=m),patch('generation_controls_v1.dispatch.discover_workers',return_value=[]),patch('generation_controls_v1.dispatch.os.sched_getaffinity',return_value={0,1,2,3}),patch('generation_controls_v1.dispatch.os.sched_setaffinity') as affinity,patch('generation_controls_v1.dispatch.mem_available',return_value=99999),patch('generation_controls_v1.dispatch.process_start',return_value='birth'),patch('generation_controls_v1.dispatch.subprocess.Popen',side_effect=spawn),patch('generation_controls_v1.dispatch.time.sleep'):
                dispatch('local',root)
            affinity.assert_called_once_with(0,{2,3})
            self.assertEqual(len(launches),2)
            self.assertEqual(read(root/'dispatch_local/status.json')['state'],'complete')
            self.assertEqual(read(root/'host_audit_local.json')['completed_folders'],2)

    def test_transfer_is_waited_for_but_corruption_is_not_hidden(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);t=dict(id='q',verification_host='local');m=dict(id='unit-only',tasks=[t]);p=root/'prepared/q'
            p.mkdir(parents=True);atomic(p/'data.json',{'value':1});write_completion(p,m,['data.json'])
            done=set()
            with lock(root/'transfer.lock'):
                scan_ready(root,m,[t],done,set());self.assertFalse(done)
            scan_ready(root,m,[t],done,set());self.assertEqual(done,{'q'})
            atomic(p/'data.json',{'value':2})
            with self.assertRaises(AssertionError):scan_ready(root,m,[t],set(),set())

    def test_orphan_discovery_before_live_record_exists(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'12345';p.mkdir()
            argv=['python','-m','generation_controls_v1.worker','verify','q','--host','local','--root',str(root)]
            (p/'cmdline').write_bytes(('\0'.join(argv)+'\0').encode())
            m={'id':'unit-only','tasks':[dict(id='q',verification_host='local')]}
            with patch('generation_controls_v1.dispatch.Path.iterdir',return_value=iter([p])),patch('generation_controls_v1.dispatch.process_start',return_value='birth'),patch('generation_controls_v1.dispatch.alive',return_value=True),patch('generation_controls_v1.dispatch.os.sched_getaffinity',return_value={2}):
                found=list(discover_workers(root,'local',m))
            self.assertEqual(len(found),1);self.assertEqual(found[0]['pid'],12345)
            self.assertFalse((root/'live_local').exists())

    def test_old_interruption_is_not_the_new_workers_exit_reason(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);p=root/'verified_local/q';p.mkdir(parents=True)
            m={'id':'unit-only'};record={'pid':222,'mode':'verify','task':'q'}
            atomic(p/'progress.json',dict(manifest_id=m['id'],pid=111,phase='resource_interruption'))
            with patch('generation_controls_v1.dispatch.alive',return_value=False):
                self.assertEqual(adopted_returncode(record,root,'local',m),1)
                atomic(p/'progress.json',dict(manifest_id=m['id'],pid=222,phase='resource_interruption'))
                self.assertEqual(adopted_returncode(record,root,'local',m),75)

    def test_smoke_live_record_does_not_replace_formal_worker(self):
        from .worker import run
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);m={'id':'unit-only'};t={'id':'q','verification_host':'local'}
            live=root/'live_local/q.verify.json';original={'pid':os.getpid(),'scope':'formal'};atomic(live,original)
            def verify(*args,**kwargs):self.assertEqual(read(live),original)
            with patch('generation_controls_v1.worker.validate',return_value=m),patch('generation_controls_v1.worker.task_by_id',return_value=t),patch('generation_controls_v1.science.verify_task',side_effect=verify):
                run('verify','q','local',root,scope='smoke')
            self.assertEqual(read(live),original)

def main():
    torch.set_num_threads(1)
    unittest.main(module=__name__,verbosity=2)
if __name__=='__main__':main()
