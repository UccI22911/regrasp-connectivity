#!/usr/bin/env python3
"""Multi-object CUDA preflight of the new eight-segment planning/optimizer path."""
import argparse
import copy
import gc
import json
from pathlib import Path
import pickle
from unittest.mock import patch

import numpy as np
import torch

import run_r21_allmode_g20_direct_v3 as V3
from r21_direct_grasp_experiment import G, F, DirectDensePose, direct_experiment, canonical_motion_data, PHYSICAL, PLACEHOLDERS
from r21_headless_motion import headless_motion_data
from validate_r21_runtime_fastpath import saved_fixtures, physical_state


def compatible_fixture(sample):
    """Validation-only path conversion; NEVER used as a formal Warm input."""
    sample = copy.deepcopy(sample)
    s = sample['seed']
    s['go1'] = np.concatenate([s['go1'], s['line_go1'][1:]])
    s['go2'] = np.concatenate([s['exit1'], s['go2'][1:], s['line_go2'][1:]])
    for name, q in [('line_go1', s['go1'][-1]), ('exit1', s['go2'][0]), ('line_go2', s['go2'][-1])]:
        s[name] = np.repeat(np.asarray(q)[None], 2, axis=0)
    s['d_exit'] = s['d_app2'] = 0.
    return sample


def assert_anchors(pose):
    pieces = F.trajectory_pieces(pose)
    for i in PLACEHOLDERS:
        torch.testing.assert_close(pieces[i],pieces[i][:1].expand_as(pieces[i]),atol=0,rtol=0)
    for a,b in zip(pieces,pieces[1:]):
        assert float((a[-1]-b[0]).abs().max()) <= 1e-6, 'Discontinuous moving anchor'
    return pieces


def trajectory_probe(scene, sample):
    pose = DirectDensePose(scene,compatible_fixture(sample),'J')
    arrays = assert_anchors(pose)
    result = pose.loss(.1,reg=.5,need_j=True)
    assert all(torch.equal(a,b) for a,b in zip(result[-1],arrays))
    expected = sum(G.S.D.ee_length(arrays[i]) for i in PHYSICAL)
    torch.testing.assert_close(result[1],expected,atol=0,rtol=0)
    result[0].backward()
    assert pose.u.grad is not None and torch.isfinite(pose.u.grad).all()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in pose.deltas)
    # Compare full-cost and trajectory-only validation, including physical state.
    G.reset_robot(scene)
    original = G.R.final_check.__closure__
    # direct_experiment has patched module final_check; get the captured original.
    original_check = next(c.cell_contents for c in original
                          if callable(c.cell_contents) and getattr(c.cell_contents,'__name__','')=='final_check')
    before = original_check(pose,scene)
    state = physical_state(scene)
    after = G.R.final_check(pose,scene)
    assert before == after
    assert state == physical_state(scene), 'Verifier state differs'
    opt = pose.optimizer()
    snap = pose.snapshot(opt)
    with torch.no_grad():pose.u[0] += .002
    corrected = pose.correct()
    if corrected:assert_anchors(pose)
    pose.restore(snap,opt)
    restored = assert_anchors(pose)
    assert all(torch.equal(a,b) for a,b in zip(arrays,restored))
    # A moved task endpoint must be rejected even for an already invalid fixture.
    with torch.no_grad():pose.init_pos[0] += .04
    invalid = G.R.final_check(pose,scene)
    assert not invalid['exec']
    return dict(eight_physical_segments=True,zero_placeholders_exact=True,
                finite_gpu_gradients=True,verify_fastpath_exact=True,physical_state_exact=True,
                correction_attempt_passed=bool(corrected),snapshot_restore_exact=True,
                invalid_endpoint_rejected=True,fixture_validation=after)


def motiondata_probe(scene):
    from wrs.motion.motion_data import MotionData
    robot=scene['ctx']['robot']
    out={}
    for held in (False,True):
        G.reset_robot(scene)
        if held:
            robot.hold(scene['ctx']['obj_cm'],jaw_width=.04)
        q=np.asarray(robot.get_jnt_values()).copy()
        values=[q,q+np.array([.001,0,0,0,0,0])]
        original=MotionData(robot)
        original.extend(values)
        old_state=physical_state(scene)
        with headless_motion_data():
            new=MotionData(robot)
            new.extend(values)
        assert old_state==physical_state(scene)
        np.testing.assert_array_equal(original.jv_list,new.jv_list)
        np.testing.assert_array_equal(original.ev_list,new.ev_list)
        assert pickle.dumps(original.oiee_gl_pose_list)==pickle.dumps(new.oiee_gl_pose_list)
        assert new.mesh_list==[None]*len(values)
        out['held' if held else 'empty']=True
        del original,new
    G.reset_robot(scene)
    return out


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True)
    a=ap.parse_args()
    root=a.root.resolve()
    cfg=V3.freeze(root)
    G.manifests(root)
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), 'CUDA preflight required'
    result=dict(passed=False,version=V3.VERSION,device='cuda',
                config_sha256=G.B.sha256(root/'config.json'),objects={})
    headless={}
    with direct_experiment(), canonical_motion_data():
        for obj in G.OBJECTS:
            pair,sample,source,synthetic=saved_fixtures(obj)
            scene=G.R.make_scene(obj,pair,'cuda')
            man=json.loads((root/obj/'manifest.json').read_text())
            pid=man['queries']['test'][0]['pair_id']
            # Objective/geometry validation uses the actual registered query.
            _,ps,rs,_,_=G.Q.load_nodes(obj)
            q=man['queries']['test'][0]
            pair2=dict(init_pos=ps[q['i']],init_rotmat=rs[q['i']],goal_pos=ps[q['j']],goal_rotmat=rs[q['j']])
            row=dict(trajectory=trajectory_probe(scene,sample),fixture_source=str(source),
                     synthetic_rejection_fixture=synthetic)
            headless[obj]=motiondata_probe(scene)
            del scene
            gc.collect();torch.cuda.empty_cache()
            scene=G.R.make_scene(obj,pair2,'cuda')
            row['registered_query']=G.validate_scene(scene,obj,pid,cfg)
            result['objects'][obj]=row
            G.dump(root/'direct_v3_validation_progress.json',result)
            print('DIRECT_V3_VALIDATED',obj,flush=True)
            del scene
            gc.collect();torch.cuda.empty_cache()
    result['passed']=True
    G.dump(root/'direct_v3_validation.json',result)
    G.dump(root/'preflight_validation.json',dict(passed=True,objects=result['objects'],protocol=V3.VERSION))
    G.dump(root/'headless_equivalence_validation.json',dict(passed=True,objects=headless,
           protocol=V3.VERSION,config_sha256=result['config_sha256']))
    print('DIRECT_V3_PREFLIGHT_PASSED',flush=True)


if __name__=='__main__':main()
