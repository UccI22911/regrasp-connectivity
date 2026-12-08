import argparse
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import watchdog_r21_memory_resume as W
from r21_headless_motion import without_render_mesh,headless_motion_data


class WatchdogTests(unittest.TestCase):
    def test_custom_worker_has_its_own_service_prefix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            W.dump(root/'config.json',dict(sources={}))
            W.dump(root/'headless_equivalence_validation.json',dict(passed=True))
            state=dict(t=0.,started=False)
            commands=[]
            def command(args,**kwargs):
                commands.append(args)
                if args[0]=='systemd-run':
                    state['started']=True
                    W.dump(root/'job_status.json',dict(state='complete'))
                return SimpleNamespace(returncode=0)
            def sleep(_):state['t']+=6
            script=W.HERE/'run_r21_allmode_g20_direct_v3.py'
            args=argparse.Namespace(root=root,low_gib=8.,resume_gib=12.,interval=2.,
                                   worker_script=script,worker_prefix='r21-direct-v3-test')
            with patch.object(W,'available_bytes',return_value=20*W.GIB), \
                 patch.object(W,'unit_state',return_value=dict(ActiveState='inactive',Result='success')), \
                 patch.object(W.subprocess,'run',side_effect=command), \
                 patch.object(W.time,'monotonic',side_effect=lambda:state['t']), \
                 patch.object(W.time,'sleep',side_effect=sleep),patch.object(W,'shared_counts'):
                W.main(args)
            launch=next(c for c in commands if c[0]=='systemd-run')
            self.assertIn('--unit=r21-direct-v3-test-0001.service',launch)
            self.assertIn(str(script),launch)
            self.assertNotIn(str(W.HERE/'resume_r21_resource_guarded.py'),launch)

    def test_only_system_available_memory_controls_hysteresis(self):
        g=W.GIB
        decide=lambda available,running:W.memory_decision(available*g,running,8*g,12*g)
        self.assertEqual(decide(7,True),'kill')
        self.assertEqual(decide(40,True),'continue')
        self.assertEqual(decide(9,True),'continue')
        self.assertEqual(decide(9,False),'wait')
        self.assertEqual(decide(12,False),'resume')

    def test_watchdog_kills_only_worker_waits_and_resumes_without_deleting_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            W.dump(root/'config.json',dict(sources={}))
            W.dump(root/'headless_equivalence_validation.json',dict(passed=True))
            W.dump(root/'job_status.json',dict(state='interrupted',current=dict(object='drill',stage='cell',condition='Cold',arm='J')))
            W.dump(root/'resource_worker_progress.json',dict(phase='planning',object='drill',pair_id=1,candidate=2,step=5,g1=3,g2=4))
            W.dump(root/'memory_watchdog_status.json',dict(state='needs_attention',pending_resource_retry=True,
                memory_interruptions={'drill/1/2/5/3/4':3}))
            checkpoint=root/'saved_pair.json';checkpoint.write_text('unchanged')
            system=dict(t=0.,active=False,starts=0,killed=False,commands=[])
            def available():
                if system['starts']==1 and not system['killed']:return 7*W.GIB
                if system['killed'] and system['t']<30:return 9*W.GIB
                return 13*W.GIB
            def unit(_):return dict(ActiveState='active' if system['active'] else 'inactive',Result='success',MemoryCurrent='1000')
            def command(args,**kwargs):
                system['commands'].append(args)
                if args[0]=='systemd-run':system.update(active=True,starts=system['starts']+1)
                if 'kill' in args:system.update(active=False,killed=True)
                return SimpleNamespace(returncode=0)
            def sleep(_):
                system['t']+=6
                if system['starts']==2:
                    system['active']=False
                    W.dump(root/'job_status.json',dict(state='complete'))
                self.assertLess(system['t'],100,'Watchdog did not converge')
            args=argparse.Namespace(root=root,low_gib=8.,resume_gib=12.,interval=2.)
            with patch.object(W,'available_bytes',side_effect=available),patch.object(W,'unit_state',side_effect=unit), \
                 patch.object(W.subprocess,'run',side_effect=command),patch.object(W.time,'monotonic',side_effect=lambda:system['t']), \
                 patch.object(W.time,'sleep',side_effect=sleep),patch.object(W,'shared_counts'):
                W.main(args)
            status=json.loads((root/'memory_watchdog_status.json').read_text())
            self.assertEqual(status['state'],'complete')
            self.assertEqual(status['starts'],2)
            starts=[a for a in system['commands'] if a[0]=='systemd-run']
            self.assertFalse(any('MemoryMax=' in value or 'MemorySwapMax=' in value for a in starts for value in a))
            self.assertEqual(checkpoint.read_text(),'unchanged')
            kills=[a for a in system['commands'] if 'kill' in a]
            self.assertEqual(len(kills),1)
            self.assertEqual(kills[0][-1],'r21-g20-v2-worker-20261115-0001.service')
            self.assertEqual(status['memory_interruptions']['drill/1/cell/Cold/J/2/5/3/4'],1)
            self.assertEqual(status['legacy_memory_interruptions']['drill/1/2/5/3/4'],3)
            self.assertEqual(status['checkpoint_key_schema'],2)

    def test_retry_keys_separate_methods_and_cold_warm_at_identical_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            W.dump(root/'resource_worker_progress.json',dict(phase='planning',object='drill',pair_id=1,
                candidate=58,step=10,g1=12,g2=17,pid=20))
            keys=[]
            for condition,arm in [('Cold','J0'),('Cold','J'),('Warm','R')]:
                W.dump(root/'job_status.json',dict(pid=20,current=dict(object='drill',stage='cell',condition=condition,arm=arm)))
                keys.append(W.progress_key(root,expected_pid=20))
            self.assertEqual(len(set(keys)),3)
            self.assertEqual(keys[-1],'drill/1/cell/Warm/R/58/10/12/17')

    def test_startup_does_not_reuse_previous_worker_pair_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            W.dump(root/'resource_worker_progress.json',dict(phase='planning',object='drill',pair_id=1,
                candidate=58,step=10,g1=12,g2=17,pid=19))
            W.dump(root/'job_status.json',dict(pid=19,current=dict(object='drill',stage='cell',condition='Cold',arm='J0')))
            key=json.loads(W.progress_key(root,expected_pid=20))
            self.assertEqual(key['phase'],'worker_startup')
            self.assertNotIn('candidate',key)

    def test_render_override_restores_existing_method_on_exception(self):
        robot=SimpleNamespace(gen_meshmodel=lambda:'original')
        original=robot.gen_meshmodel
        with self.assertRaises(RuntimeError):
            with without_render_mesh(robot):
                self.assertIsNone(robot.gen_meshmodel())
                raise RuntimeError()
        self.assertIs(robot.gen_meshmodel,original)

    def test_motion_data_preserves_joints_metadata_and_state_without_rendering(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[6]))
        from wrs.motion.motion_data import MotionData
        class Robot:
            def __init__(self):self.q=9;self.oiee_list=[];self.saved=[];self.renders=0
            def get_ee_values(self):return .04
            def backup_state(self):self.saved.append(self.q)
            def restore_state(self):self.q=self.saved.pop()
            def goto_given_conf(self,jnt_values):self.q=jnt_values
            def gen_meshmodel(self):self.renders+=1;return 'mesh'
        from r21_direct_grasp_experiment import canonical_motion_data
        a,b=Robot(),Robot();old,new=MotionData(a),MotionData(b)
        with canonical_motion_data():
            old.extend([1,2,3])
            with headless_motion_data():new.extend([1,2,3])
        self.assertEqual(new.jv_list,old.jv_list)
        self.assertEqual(new.ev_list,old.ev_list)
        self.assertEqual(new.oiee_gl_pose_list,old.oiee_gl_pose_list)
        self.assertEqual(new.mesh_list,[None]*3)
        self.assertEqual((a.q,b.q),(9,9))
        self.assertEqual((a.renders,b.renders),(3,0))
        self.assertNotIn('gen_meshmodel',vars(b))


if __name__=='__main__':unittest.main()
