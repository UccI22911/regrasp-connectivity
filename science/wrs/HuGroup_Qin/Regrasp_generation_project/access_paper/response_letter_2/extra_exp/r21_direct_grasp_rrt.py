"""Opt-in direct empty-hand RRT with pair-specific mesh collision checks.

The frozen experiment is untouched. Holding still uses the original 7 cm
lift/place lines. Jaw changes are instantaneous; intended closed-grasp contact
uses the existing contact exemption, not an opening/closing sweep.
"""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np

import run_r21_shorten_onestep as S


class MeshObjectPairs:
    def __init__(self, robot, obj):
        self.robot, self.obj = robot, obj
        self.ee_ids = {lnk.uuid for lnk in robot.end_effector.cdelements}
        self.wrist_id = robot.manipulator.jlc.jnts[-1].lnk.uuid
        self.ids = self.ee_ids | {self.wrist_id}
        self.allow_grasp_contact = False
        self.last_collisions = []
        self.stats = dict(queries=0, mesh_checks=0, replaced_primitive_entries=0,
                          mesh_hits={}, primitive_hits={})

    def support_contact(self, entry):
        # Identical held-object/table exception to install_support_contact_policy.
        from panda3d.core import CollisionBox
        robot = self.robot
        body = robot.cc.cce_dict[robot.body.lnk_list[0].uuid].tfd_cdprim
        for held in robot.oiee_list:
            root = robot.cc.cce_dict[held.uuid].tfd_cdprim
            if not (root.isAncestorOf(entry.getFromNodePath())
                    and body.isAncestorOf(entry.getIntoNodePath())):
                continue
            solid = entry.getInto()
            if not isinstance(solid, CollisionBox) or solid.getCenter().getZ() >= -.1:
                continue
            if not entry.hasSurfacePoint():
                continue
            z = entry.getSurfacePoint(robot.cc.cd_pdndp).getZ()
            xyz = (np.asarray(held.cmodel.trm_mesh.vertices)
                   @ np.asarray(held.gl_rotmat).T + held.gl_pos)
            if abs(z) <= .001 and xyz[:, 2].min() >= -.001:
                return True
        return False

    def check(self, obstacle_list=None, other_robot_list=None,
              toggle_contacts=False, toggle_dbg=False):
        robot = self.robot
        self.stats['queries'] += 1
        # Use the unchanged primitive checker, then replace only named pairs.
        robot.cc.is_collided(obstacle_list=obstacle_list,
                             other_robot_list=other_robot_list)
        entries = list(robot.cc.cd_handler.getEntries())
        targets = []
        if obstacle_list and any(x is self.obj for x in obstacle_list):
            targets.append((self.obj, self.obj.cdprim, False))
        for held in robot.oiee_list:
            targets.append((held.cmodel, robot.cc.cce_dict[held.uuid].tfd_cdprim, True))
        names, points = [], []
        for entry in entries:
            a, b = entry.getFromNodePath(), entry.getIntoNodePath()
            replaced = any(
                (robot.cc.cce_dict[uid].tfd_cdprim.isAncestorOf(a) and root.isAncestorOf(b))
                or (root.isAncestorOf(a) and robot.cc.cce_dict[uid].tfd_cdprim.isAncestorOf(b))
                for _, root, _ in targets for uid in self.ids)
            if replaced:
                self.stats['replaced_primitive_entries'] += 1
                continue
            if self.support_contact(entry):
                continue
            names.append(a.getName() + ' -> ' + b.getName())
            key = names[-1]
            self.stats['primitive_hits'][key] = self.stats['primitive_hits'].get(key, 0) + 1
            if entry.hasSurfacePoint():
                points.append(np.asarray(entry.getSurfacePoint(robot.cc.cd_pdndp)).copy())
        for target, _, held in targets:
            for uid in sorted(self.ids):
                # Preserve the original intended hand/object contact policy.
                # This exemption is never active during an open-hand RRT.
                if uid in self.ee_ids and (held or self.allow_grasp_contact):
                    continue
                model = robot.cc.cce_dict[uid].lnk.cmodel
                self.stats['mesh_checks'] += 1
                hit, contacts = model.is_mcdwith(target, toggle_contacts=True)
                if hit:
                    names.append(model.name + ' -> object [mesh]')
                    key = names[-1]
                    self.stats['mesh_hits'][key] = self.stats['mesh_hits'].get(key, 0) + 1
                    points.extend(np.asarray(contacts))
        self.last_collisions = sorted(set(names))
        hit = bool(names)
        return (hit, points) if toggle_contacts else hit


@contextmanager
def direct_grasp_rrt(robot, obj):
    """Apply locally; always restore methods and collision state on exit."""
    policy = MeshObjectPairs(robot, obj)
    original_arm_hits = S.M.arm_hits

    def arm_hits(r, target):
        previous = policy.allow_grasp_contact
        # The stored closed grasp is a contact mode, not a free-space pose.
        policy.allow_grasp_contact = float(r.get_ee_values()) < float(r.end_effector.jaw_range[1]) - 1e-8
        try:
            return original_arm_hits(r, target)
        finally:
            policy.allow_grasp_contact = previous

    def approach(pp, obj_cm, pose, start, goal, open_jaw, seed, max_time=100):
        S.M.C.set_seed(seed)
        target = S.M.at_pose(obj_cm, pose)
        pp.robot.change_ee_values(ee_values=open_jaw)
        pp.robot.cc.enable_extcd_by_id_list(list(pp.robot.cc.dynamic_ext_list), type='from')
        result = pp.rrtc_planner.plan(start_conf=start, goal_conf=goal,
                    obstacle_list=[target], ext_dist=.1, max_time=max_time, smoothing_n_iter=20)
        S.M._trim(pp, collect=False)
        if result is None:
            return None
        # Two identical endpoint samples keep legacy data readers compatible;
        # these placeholders contain no approach motion or added path length.
        return S.joints(result), np.repeat(np.asarray(goal)[None], 2, axis=0), 0.

    def leave(pp, j_place, open_jaw, target):
        return np.repeat(np.asarray(j_place)[None], 2, axis=0), 0.

    try:
        with patch.object(robot, 'is_collided', policy.check), \
             patch.object(S.M, 'arm_hits', arm_hits), \
             patch.object(S, 'approach_parts', approach), \
             patch.object(S, 'leave_place', leave):
            yield policy
    finally:
        robot.cc.enable_extcd_by_id_list(list(robot.cc.dynamic_ext_list), type='from')
