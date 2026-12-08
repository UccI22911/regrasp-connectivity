"""Formal direct-grasp overlay: eight physical segments, exact mixed verifier.

Three duplicated anchors remain only for compatibility with durable legacy path
readers. They have zero motion and contribute no length, soft cost or limits cost.
The differentiable SAT penalty remains a soft proxy; physical acceptance uses
the mesh-pair checker at every dense validation configuration.
"""
import ast
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import run_r21_allmode_g20_v2 as G
import r21_runtime_fastpath as F
from r21_direct_grasp_rrt import MeshObjectPairs

S, R = G.S, G.R
PHYSICAL = (0, 2, 3, 4, 6, 8, 9, 10)
PLACEHOLDERS = (1, 5, 7)
BASE_DENSE_POSE = G.D.DensePose


@contextmanager
def canonical_motion_data():
    """Undo the historical import-time metadata shortcut in this new run only.

    The old rank script replaces MotionData.extend with a joint-list shortcut
    which repeats one held-object pose. Start from the library implementation
    before disabling mesh rendering, so held poses are recorded per waypoint.
    """
    import wrs.motion.motion_data as md
    tree = ast.parse(Path(md.__file__).read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='MotionData')
    method = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='extend')
    namespace = {}
    exec(compile(ast.Module(body=[method],type_ignores=[]),md.__file__,'exec'),vars(md),namespace)
    with patch.object(md.MotionData,'extend',namespace['extend']):
        yield


class DirectDensePose(BASE_DENSE_POSE):
    def _load_seed(self, seed):
        assert seed['d_exit'] == seed['d_app2'] == 0., 'Old approach/departure seed rejected'
        for name in ('line_go1', 'exit1', 'line_go2'):
            qs = np.asarray(seed[name])
            assert len(qs) >= 2 and np.array_equal(qs, np.repeat(qs[:1], len(qs), axis=0)), name
        super()._load_seed(seed)

    def loss(self, weight_j, reg=.5, need_j=True):
        pos, rot = S.object_pose(self.xyth, self.z, self.base_rot)
        jv = self.j_seq(S.to_9d(pos, rot), reg) if need_j else None
        pieces = F.trajectory_pieces(self)
        length = sum(S.D.ee_length(pieces[i]) for i in PHYSICAL)
        pen = (self.collision_penalty(pieces[0], 'approach', self.init_pos, self.init_rot)
               + self.collision_penalty(pieces[2], 'hold_line', rel=self.rel1)
               + self.collision_penalty(pieces[3], 'carry', rel=self.rel1)
               + self.collision_penalty(pieces[4], 'hold_line', rel=self.rel1)
               + self.collision_penalty(pieces[6], 'approach', pos, rot)
               + self.collision_penalty(pieces[8], 'hold_line', rel=self.rel2)
               + self.collision_penalty(pieces[9], 'carry', rel=self.rel2)
               + self.collision_penalty(pieces[10], 'hold_line', rel=self.rel2))
        lim = sum(S.D.limit_cost(pieces[i]) for i in PHYSICAL)
        loss = length + S.W_PEN * pen + lim + (weight_j * jv if need_j else 0.)
        self.last_components = dict(C=length, pen=pen, lim=lim)
        return loss, length, pen, jv, (), pieces


def direct_approach(pp, obj, pose, start, goal, open_jaw, seed, max_time=100):
    S.M.C.set_seed(seed)
    target = S.M.at_pose(obj, pose)
    pp.robot.change_ee_values(ee_values=open_jaw)
    pp.robot.cc.enable_extcd_by_id_list(list(pp.robot.cc.dynamic_ext_list), type='from')
    result = pp.rrtc_planner.plan(start_conf=start, goal_conf=goal,
                 obstacle_list=[target], ext_dist=.1, max_time=max_time, smoothing_n_iter=20)
    S.M._trim(pp, collect=False)
    if result is None:
        return None
    return S.joints(result), np.repeat(np.asarray(goal)[None], 2, axis=0), 0.


def no_departure(pp, joint, open_jaw, obj):
    return np.repeat(np.asarray(joint)[None], 2, axis=0), 0.


@contextmanager
def direct_experiment():
    original_make, original_hits = R.make_scene, S.M.arm_hits
    original_mask, original_check = G.H.grasp_mask, R.final_check
    original_names = S._hit_names

    def make_scene(*args, **kwargs):
        scene = original_make(*args, **kwargs)
        robot = scene['ctx']['robot']
        robot.r21_mesh_policy = MeshObjectPairs(robot, scene['ctx']['obj_cm'])
        robot.is_collided = robot.r21_mesh_policy.check
        return scene

    def arm_hits(robot, obj):
        policy = robot.r21_mesh_policy
        previous = policy.allow_grasp_contact
        policy.allow_grasp_contact = float(robot.get_ee_values()) < float(robot.end_effector.jaw_range[1]) - 1e-8
        try:
            return original_hits(robot, obj)
        finally:
            policy.allow_grasp_contact = previous

    def grasp_mask(scene, *args, **kwargs):
        policy = scene['ctx']['robot'].r21_mesh_policy
        previous = policy.allow_grasp_contact
        policy.allow_grasp_contact = True
        try:
            return original_mask(scene, *args, **kwargs)
        finally:
            policy.allow_grasp_contact = previous

    def final_check(pose, scene, collision=True):
        # Skip unused soft losses. The original dense physical verifier runs.
        return original_check(F._VerificationView(pose), scene, collision=collision)

    def exhaustive(*args, **kwargs):
        return F.exhaustive_cached(G, *args, **kwargs)

    def hit_names(robot):
        policy = getattr(robot, 'r21_mesh_policy', None)
        return list(policy.last_collisions) if policy else original_names(robot)

    with patch.object(R, 'make_scene', make_scene), \
         patch.object(S.M, 'arm_hits', arm_hits), \
         patch.object(G.H, 'grasp_mask', grasp_mask), \
         patch.object(S, 'approach_parts', direct_approach), \
         patch.object(S, 'leave_place', no_departure), \
         patch.object(S, '_hit_names', hit_names), \
         patch.object(G.D, 'DensePose', DirectDensePose), \
         patch.object(R, 'ControlledPose', DirectDensePose), \
         patch.object(R, 'final_check', final_check), \
         patch.object(G, 'exhaustive', exhaustive):
        yield
