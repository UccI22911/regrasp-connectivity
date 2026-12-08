"""Controlled R2-1 shortening: four paired arms, transactional IK, query-level statistics.

Only this module and run_r21_shorten_batch implement the revised protocol.
The older visualization/single-example runners remain available independently.
"""
from __future__ import annotations

import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import run_r21_shorten_onestep as S
from r21_collision_boxes import CollisionGeometry

ARMS = ("F", "C", "J0", "J")
SCALE = np.array([0.025, 0.025, np.pi / 6])
POSITION_TOL = 0.001
ROTATION_TOL = np.pi / 180
SEGMENTS = ("go1", "line_go1", "dep1", "carry1", "place1", "exit1",
            "go2", "line_go2", "dep2", "carry2", "place2")
TRACK_NAMES = ("place_line", "exit_line", "re_line", "dep_line")
BASE_NAMES = ("go1_mid", "carry1_mid", "go2_mid", "carry2_mid")


def dump_json(path, value):
    def convert(x):
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()
        raise TypeError(type(x).__name__)
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=convert, allow_nan=False))
    tmp.replace(path)


def angular_error(actual, target):
    cosine = np.clip((np.trace(actual @ target.T) - 1) / 2, -1, 1)
    return float(np.arccos(cosine))


def geometric_jacobian(q):
    """Batched world-frame TCP Jacobian for the six revolute joints."""
    pos, rot, frames = S.D.tcp_pose(q)
    axes = frames[..., :3, 2]
    offsets = pos[..., None, :] - frames[..., :3, 3]
    jac = torch.cat([torch.linalg.cross(axes, offsets, dim=-1), axes], dim=-1).transpose(-1, -2)
    return pos, rot, jac


def project_tracks(tracks, positions, rotations, n=16):
    """Same damped IK updates as Track.project, batched over all moving anchors."""
    q = torch.stack([tr.q0 for tr in tracks]).detach().clone()
    eye = torch.eye(6, device=q.device, dtype=q.dtype)
    with torch.no_grad():
        for iteration in range(n + 1):
            pf, rf, jac = geometric_jacobian(q)
            damp = 1e-2 if iteration == n else 1e-4
            matrix = jac.transpose(-1, -2) @ torch.linalg.inv(jac @ jac.transpose(-1, -2) + damp*eye)
            if iteration == n:
                break
            relative = rotations @ rf.transpose(-1, -2)
            angular = .5*torch.stack([relative[:,2,1]-relative[:,1,2],
                                      relative[:,0,2]-relative[:,2,0],
                                      relative[:,1,0]-relative[:,0,1]], dim=-1)
            error = torch.cat([positions-pf, angular], dim=-1)
            q = q + (matrix @ error[..., None]).squeeze(-1)
        for i, tr in enumerate(tracks):
            tr.q0, tr.M = q[i].clone(), matrix[i].clone()
            tr.p0, tr.r0 = positions[i].clone(), rotations[i].clone()
            tr.pf, tr.rf = pf[i].clone(), rf[i].clone()
    return q


def synchronize(scene):
    if scene["device"].type == "cuda":
        torch.cuda.synchronize(scene["device"])


def object_model(obj_cm, spacing=0.03):
    """Conservative sphere cover of this object's local mesh AABB, not bottle geometry."""
    bounds = np.asarray(obj_cm.trm_mesh.bounds, dtype=float)
    size = bounds[1] - bounds[0]
    if not np.isfinite(bounds).all() or np.any(size <= 0):
        raise ValueError("Invalid object mesh bounds")
    counts = np.maximum(1, np.ceil(size / spacing).astype(int))
    if np.prod(counts) > 4096:
        raise ValueError("Object proxy too large; check mesh units before running")
    cell = size / counts
    axes = [bounds[0, i] + (np.arange(counts[i]) + 0.5) * cell[i] for i in range(3)]
    centers = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return np.column_stack([centers, np.full(len(centers), np.linalg.norm(cell) / 2)])


def install_support_contact_policy(robot, tolerance=0.001):
    """Judge held-object/table support using the actual mesh, never move the table.

    All robot/table, object/wall and deep object/table collisions remain failures.
    Missing contact geometry is handled conservatively as a collision.
    """
    from panda3d.core import CollisionBox
    original = robot.is_collided

    def allowed(entry):
        try:
            body = robot.cc.cce_dict[robot.body.lnk_list[0].uuid].tfd_cdprim
            for held in robot.oiee_list:
                root = robot.cc.cce_dict[held.uuid].tfd_cdprim
                if not (root.isAncestorOf(entry.getFromNodePath())
                        and body.isAncestorOf(entry.getIntoNodePath())):
                    continue
                solid = entry.getInto()
                # getInto() is the actual CollisionSolid, not its node.
                if not isinstance(solid, CollisionBox) or solid.getCenter().getZ() >= -0.1:
                    continue
                if not entry.hasSurfacePoint():
                    continue
                surface = entry.getSurfacePoint(robot.cc.cd_pdndp)
                vertices = np.asarray(held.cmodel.trm_mesh.vertices)
                lowest = float((vertices @ np.asarray(held.gl_rotmat).T + held.gl_pos)[:, 2].min())
                # A conservative collision primitive may extend below the real
                # mesh (default AABB padding is 2 mm). Only the mesh determines
                # support penetration; every other collision remains active.
                if abs(surface.getZ()) <= tolerance and lowest >= -tolerance:
                    return True
        except (AttributeError, KeyError, TypeError):
            pass
        return False

    def checked(*args, **kwargs):
        result = original(*args, **kwargs)
        if not S._collision_hit(result) or not robot.oiee_list:
            return result
        entries = list(robot.cc.cd_handler.getEntries())
        if entries and all(allowed(entry) for entry in entries):
            return (False, []) if isinstance(result, tuple) else False
        return result

    robot.is_collided = checked


def make_scene(obj, pair, device=None):
    scene = S.load_scene_t3(obj, pair, device=device)
    if len(scene["feat"]) != 20:
        raise ValueError("Controlled experiment requires the full 20-grasp feature pool")
    meta = scene["data_meta"]
    if meta["num_grasps"] != 20 or meta["n_poses"] != 10000:
        raise ValueError("Expected Table 3 10k/20 model data")
    expected = scene["training_grasp_features"]
    actual = scene["feat"].detach().cpu().numpy()
    if expected.shape != actual.shape or not np.allclose(expected, actual, rtol=1e-5, atol=1e-6):
        raise ValueError("Training-label grasp features differ from the planning pool/order")
    if not np.array_equal(meta["grasp_source_indices"], scene["grasp_list"]._source_indices):
        raise ValueError("Training and planning grasp source IDs differ")
    scene["object_model"] = object_model(scene["ctx"]["obj_cm"])
    scene["ctx"]["robot"].r21_strict_environment = True
    install_support_contact_policy(scene["ctx"]["robot"])
    return scene


class ControlledPose(S.PoseOpt):
    """A fixed seed path, local dimensionless pose, and independent interior offsets."""
    controlled = True

    @property
    def xyth(self):
        if not hasattr(self, "u"):
            return self._origin
        pose = self._origin + self.u.new_tensor(SCALE) * self.u
        return torch.stack([pose[0], pose[1], torch.remainder(pose[2], 2 * math.pi)])

    @xyth.setter
    def xyth(self, value):
        self._origin = value.detach().clone()

    def __init__(self, scene, sample, arm="C"):
        if sample["seed"] is None:
            raise ValueError("No Cold or missing-trajectory starts in this experiment")
        self.object_model = scene["object_model"]
        self.arm = arm
        super().__init__(scene, copy.deepcopy(sample["seed"]), sample["x"], sample["y"],
                         sample["th"], sample["stable"], sample["g1_idx"], sample["g2_idx"])
        self.u = torch.zeros(3, device=scene["device"], requires_grad=arm != "F")
        # Use exactly the same torch targets as loss(), avoiding a numpy/torch
        # roundoff displacement of the shared anchors at u=0.
        with torch.no_grad():
            pos, rot = S.object_pose(self.xyth, self.z, self.base_rot)
            p1, r1, up1, out1, p2, r2, app2, dep2 = self.targets(pos, rot)
            for name, (start, end, rotation) in zip(TRACK_NAMES, (
                    (up1, p1, r1), (p1, out1, r1), (app2, p2, r2), (p2, dep2, r2))):
                for tr in getattr(self, name):
                    tr.p0 = ((1-tr.fraction)*start + tr.fraction*end).clone()
                    tr.r0 = rotation.clone()
        self.ik_calls = 0
        self.max_position_error = 0.0
        self.max_rotation_error = 0.0
        robot=scene['ctx']['robot']
        grasps=scene['grasp_list']._grasp_list
        self.jaws=(S.M.jaw_width(grasps[self.pair_g[0]],robot,False),
                   S.M.jaw_width(grasps[self.pair_g[0]],robot,True),
                   S.M.jaw_width(grasps[self.pair_g[1]],robot,True))
        cache=scene.setdefault('collision_box_cache',{})
        self.box_models=[]
        for jaw in self.jaws:
            if jaw not in cache:cache[jaw]=CollisionGeometry(scene,jaw)
            self.box_models.append(cache[jaw])

    def collision_penalty(self,q,mode,obj_pos=None,obj_rot=None,rel=None):
        which=0 if rel is None else (1 if rel is self.rel1 else 2)
        return self.box_models[which].cost(q,mode,obj_pos,obj_rot,rel)

    def optimizer(self):
        groups = [{"params": self.deltas, "lr": 0.005}]
        if self.arm != "F":
            groups.append({"params": [self.u], "lr": 0.02})
        return torch.optim.Adam(groups, betas=(0.9, 0.999), eps=1e-8)

    def snapshot(self, optimizer):
        return {
            "u": self.u.detach().clone(),
            "deltas": [x.detach().clone() for x in self.deltas],
            "bases": {n: getattr(self, n).detach().clone() for n in BASE_NAMES},
            "tracks": [[{k: v.detach().clone() if torch.is_tensor(v) else copy.deepcopy(v)
                         for k, v in vars(tr).items()} for tr in getattr(self, name)]
                       for name in TRACK_NAMES],
            "optimizer": copy.deepcopy(optimizer.state_dict()),
        }

    def restore(self, snapshot, optimizer):
        with torch.no_grad():
            self.u.copy_(snapshot["u"])
            for param, value in zip(self.deltas, snapshot["deltas"]):
                param.copy_(value)
            for name, value in snapshot["bases"].items():
                getattr(self, name).copy_(value)
            for name, tracks in zip(TRACK_NAMES, snapshot["tracks"]):
                for tr, state in zip(getattr(self, name), tracks):
                    tr.__dict__.clear()
                    tr.__dict__.update(state)
        optimizer.load_state_dict(snapshot["optimizer"])

    def correct(self):
        if self.arm == "F":
            return True
        with torch.no_grad():
            scale = self.u.new_tensor(SCALE)
            lower = torch.maximum(self.u.new_full((3,), -1),
                                  (self.u.new_tensor([-0.5, 0.1, -float("inf")]) - self._origin) / scale)
            upper = torch.minimum(self.u.new_full((3,), 1),
                                  (self.u.new_tensor([0.5, 0.6, float("inf")]) - self._origin) / scale)
            self.u.copy_(torch.maximum(lower, torch.minimum(upper, self.u)))
            pos, rot = S.object_pose(self.xyth, self.z, self.base_rot)
            p1, r1, up1, out1, p2, r2, app2, dep2 = self.targets(pos, rot)
            targets = ((up1, p1, r1), (p1, out1, r1), (app2, p2, r2), (p2, dep2, r2))
            old = (self.place_line[0].q0.clone(), self.exit_line[-1].q0.clone(),
                   self.re_line[0].q0.clone(), self.dep_line[-1].q0.clone())
            self.max_position_error = self.max_rotation_error = 0.0
            tracks, positions, rotations = [], [], []
            for name, (start, end, rotation) in zip(TRACK_NAMES, targets):
                for tr in getattr(self, name):
                    tracks.append(tr)
                    positions.append((1 - tr.fraction) * start + tr.fraction * end)
                    rotations.append(rotation)
            corrected = project_tracks(tracks, torch.stack(positions), torch.stack(rotations), n=16)
            for q, target, rotation in zip(corrected, positions, rotations):
                self.ik_calls += 1
                actual_p, actual_r, _ = S.D.tcp_pose(q.view(1, 6))
                pe = float(torch.linalg.norm(actual_p[0] - target))
                re = angular_error(actual_r[0].cpu().numpy(), rotation.cpu().numpy())
                self.max_position_error = max(self.max_position_error, pe)
                self.max_rotation_error = max(self.max_rotation_error, re)
                if not torch.isfinite(q).all() or not math.isfinite(pe + re):
                    return False
                if pe > POSITION_TOL or re > ROTATION_TOL or not S._in_limits(q.cpu().numpy()[None]):
                    return False
            S.absorb(self.carry1_mid, self.carry1_a, self.place_line[0].q0, self.carry1_a, old[0])
            S.absorb(self.go2_mid, self.exit_line[-1].q0, self.re_line[0].q0, old[1], old[2])
            S.absorb(self.carry2_mid, self.dep_line[-1].q0, self.carry2_b, old[3], self.carry2_b)
        return True


def dense_path(q, joint_step=0.01, tcp_step=0.002, max_rounds=20, max_points=100000):
    """Refine every joint-linear interval; midpoint probes also detect curved TCP motion."""
    q = np.asarray(q, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or len(q) < 2 or not np.isfinite(q).all():
        raise ValueError("invalid_path")
    for _ in range(max_rounds):
        mids = (q[:-1] + q[1:]) / 2
        tensor = torch.tensor(np.concatenate([q, mids]), dtype=torch.float64)
        with torch.no_grad():
            p = S.D.tcp_pose(tensor)[0].cpu().numpy()
        ends, center = p[:len(q)], p[len(q):]
        split = ((np.abs(np.diff(q, axis=0)).max(axis=1) > joint_step)
                 | (np.linalg.norm(center - ends[:-1], axis=1) > tcp_step / 2)
                 | (np.linalg.norm(ends[1:] - center, axis=1) > tcp_step / 2)
                 | (np.linalg.norm(np.diff(ends, axis=0), axis=1) > tcp_step))
        if not split.any():
            return q, float(np.linalg.norm(np.diff(ends, axis=0), axis=1).sum())
        if len(q) + int(split.sum()) > max_points:
            raise ValueError("verification_subdivision_limit")
        expanded = []
        for i, value in enumerate(q[:-1]):
            expanded.append(value)
            if split[i]:
                expanded.append(mids[i])
        q = np.asarray(expanded + [q[-1]])
    raise ValueError("verification_subdivision_limit")


def final_check(pose, scene, collision=True):
    """No repair or best-iterate substitution. Always restore robot/attachment state."""
    ctx = scene["ctx"]
    robot, obj = ctx["robot"], ctx["obj_cm"]
    old_pos, old_rot = np.array(obj.pos), np.array(obj.rotmat)
    old_q, old_jaw = np.array(robot.get_jnt_values()), robot.get_ee_values()
    report = {"exec": False, "reason": "", "length_raw": None}
    try:
        with torch.no_grad():
            pieces = pose.loss(0.0, need_j=False)[-1]
        arrays = [p.detach().cpu().numpy() for p in pieces]
        if len(arrays) != 11:
            raise ValueError("segment_count")
        if not all(np.isfinite(q).all() for q in arrays):
            raise ValueError("nonfinite")
        for left, right in zip(arrays, arrays[1:]):
            if np.max(np.abs(left[-1] - right[0])) > 1e-6:
                raise ValueError("discontinuity")
        mid_p, mid_r = S.object_pose(pose.xyth, pose.z, pose.base_rot)
        mid_p, mid_r = mid_p.detach().cpu().numpy(), mid_r.detach().cpu().numpy()
        grasps = scene["grasp_list"]._grasp_list
        endpoints = [(arrays[1][-1], pose.init_pos.cpu().numpy(), pose.init_rot.cpu().numpy(), pose.pair_g[0]),
                     (arrays[4][-1], mid_p, mid_r, pose.pair_g[0]),
                     (arrays[7][-1], mid_p, mid_r, pose.pair_g[1]),
                     (arrays[10][-1], pose.tg[:3].cpu().numpy(),
                      np.asarray(scene["pair"]["goal_rotmat"]), pose.pair_g[1])]
        for q, pos, rot, gid in endpoints:
            target_p, target_r = S.grasp_np(pos, rot, grasps[gid])
            actual_p, actual_r = S.tcp_of(q)
            if np.linalg.norm(actual_p - target_p) > POSITION_TOL or angular_error(actual_r, target_r) > ROTATION_TOL:
                raise ValueError("task_residual")
        # A small TCP orientation residual can still move an offset object's
        # origin appreciably. Check the resulting placed object as well.
        for q, pos, rot, rel in ((arrays[4][-1], mid_p, mid_r, pose.rel1),
                                (arrays[10][-1], np.asarray(scene["pair"]["goal_pos"]),
                                 np.asarray(scene["pair"]["goal_rotmat"]), pose.rel2)):
            with torch.no_grad():
                held_p, held_r = S.held_of(torch.as_tensor(q, device=scene["device"]), *rel)
            if (np.linalg.norm(held_p.cpu().numpy()-pos) > POSITION_TOL
                    or angular_error(held_r.cpu().numpy(), rot) > ROTATION_TOL):
                raise ValueError("placed_object_residual")
        dense, lengths = zip(*(dense_path(q) for q in arrays))
        report["length_raw"] = sum(lengths)
        if not all(S._in_limits(q) for q in dense):
            raise ValueError("joint_limit")
        if collision:
            ok, reason = S.path_ok(pose, ctx, scene["modes"], pieces_override=dense, return_reason=True)
            if not ok:
                raise ValueError("collision:" + reason)
        report["exec"] = True
    except (ValueError, RuntimeError, FloatingPointError) as exc:
        report["reason"] = str(exc)
    finally:
        S.M.drop(robot, old_jaw)
        robot.cc.enable_extcd_by_id_list(id_list=list(robot.cc.dynamic_ext_list), type="from")
        obj.pos, obj.rotmat = old_pos, old_rot
        robot.goto_given_conf(jnt_values=old_q, ee_values=old_jaw)
    return report


def adaptive_step(pose, optimizer):
    """One outer Adam attempt; shrink only pose motion on IK rejection.

    A fixed-pose joint update remains available to C/J0/J, as in F. Collision
    feasibility is deliberately reserved for the original final verification.
    """
    snapshot=pose.snapshot(optimizer)
    optimizer.step()
    proposed_u=pose.u.detach().clone()
    proposed_delta=[p.detach().clone() for p in pose.deltas]
    proposed_state=copy.deepcopy(optimizer.state_dict())
    if not all(torch.isfinite(p).all() for p in [proposed_u,*proposed_delta]):
        pose.restore(snapshot,optimizer)
        return dict(accepted=False,reason='nonfinite_proposal',mode='rejected',backtracks=0,pose_accepted=False)
    trials=1 if pose.arm=='F' else 8
    scale=getattr(pose,'step_scale',1.)
    for attempt in range(trials):
        pose.restore(snapshot,optimizer)
        with torch.no_grad():
            pose.u.copy_(snapshot['u']+scale*(proposed_u-snapshot['u']))
            for p,value in zip(pose.deltas,proposed_delta):p.copy_(value)
        try:ok=pose.correct()
        except (ValueError,RuntimeError,np.linalg.LinAlgError):ok=False
        if ok:
            optimizer.load_state_dict(proposed_state)
            pose.step_scale=min(1.,scale*1.25)
            return dict(accepted=True,reason='',mode='joint' if pose.arm=='F' else 'pose_joint',
                        backtracks=attempt,pose_accepted=pose.arm!='F',pose_scale=scale)
        scale*=.5
    # Preserve the original fixed-pose subproblem instead of undoing its update.
    pose.restore(snapshot,optimizer)
    with torch.no_grad():
        for p,value in zip(pose.deltas,proposed_delta):p.copy_(value)
    optimizer.load_state_dict(proposed_state)
    pose.step_scale=max(1/1024,scale)
    return dict(accepted=True,reason='pose_ik_failed_joint_update_retained',mode='joint_fallback',
                backtracks=trials,pose_accepted=False,pose_scale=0.)


def calibrate(scene, sample):
    pose = ControlledPose(scene, sample, "C")
    base, length, _, j0, _, _ = pose.loss(0.0, reg=0.0)
    gc = torch.autograd.grad(length, pose.u, retain_graph=True)[0]
    gb = torch.autograd.grad(base, pose.u, retain_graph=True)[0]
    gj = torch.autograd.grad(j0, pose.u)[0]
    cn, bn, jn = float(gc.norm()), float(gb.norm()), float(gj.norm())
    valid = math.isfinite(cn + bn + jn) and bn > 1e-8 and jn > 1e-8
    finite_list = lambda x: [float(v) if math.isfinite(float(v)) else None for v in x]
    return {"start_id": sample["start_id"], "grad_C": finite_list(gc), "grad_J0": finite_list(gj),
            "norm_C": cn if math.isfinite(cn) else None, "norm_J0": jn if math.isfinite(jn) else None,
            "grad_B":finite_list(gb),"norm_B":bn if math.isfinite(bn) else None,"gradient_fraction":1.,
            "valid": valid, "ratio": bn / jn if valid else None}


def optimize_groups(scene, samples, weight, steps=20, step_log=None, trajectory_dir=None):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Invalid frozen connectivity weight")
    rows = []
    for sample in samples:
        common_initial = None
        for arm in ARMS:
            pose = ControlledPose(scene, sample, arm)
            initial = final_check(pose, scene)
            if not initial["exec"]:
                raise ValueError(f"Initial path failed validation: {sample['start_id']} {initial['reason']}")
            if common_initial is None:
                common_initial = initial["length_raw"]
            if not math.isclose(common_initial, initial["length_raw"], rel_tol=0, abs_tol=1e-8):
                raise AssertionError("Initial path lengths differ across arms")
            optimizer = pose.optimizer()
            rejected = 0
            pose_rejections = backtrack_total = joint_fallbacks = 0
            synchronize(scene)
            started = time.perf_counter()
            terminal_error = ""
            for k in range(steps):
                optimizer.zero_grad(set_to_none=True)
                use_j = arm in ("J0", "J")
                result = pose.loss(weight if use_j else 0.0, reg=0.0 if arm == "J0" else 0.5, need_j=use_j)
                loss = result[0]
                if not torch.isfinite(loss):
                    terminal_error = "nonfinite_loss"
                    break
                loss.backward()
                params = pose.deltas + ([pose.u] if arm != "F" else [])
                if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in params):
                    terminal_error = "nonfinite_gradient"
                    break
                update = adaptive_step(pose,optimizer)
                accepted,reason=update['accepted'],update['reason']
                rejected += int(not accepted)
                pose_rejections += int(update['backtracks']>0)
                backtrack_total += update['backtracks']
                joint_fallbacks += int(update['mode']=='joint_fallback')
                if step_log:
                    with torch.no_grad():
                        current = pose.loss(weight if use_j else 0.0, reg=0.0 if arm == "J0" else 0.5, need_j=use_j)
                    record = {"start_id": sample["start_id"], "arm": arm, "step": k + 1,
                              **update, "u": pose.u.detach().cpu().tolist(),
                              "xi": pose.xyth.detach().cpu().tolist(),
                              **{n: float(v) for n, v in pose.last_components.items()},
                              "J": float(current[3]) if current[3] is not None else None,
                              "Q": [float(v) for v in pose.last_q] if use_j else None,
                              "position_error": pose.max_position_error if math.isfinite(pose.max_position_error) else None,
                              "rotation_error": pose.max_rotation_error if math.isfinite(pose.max_rotation_error) else None,
                              "ik_calls": pose.ik_calls,
                              "seconds": time.perf_counter() - started}
                    step_log.write(json.dumps(record, allow_nan=False) + "\n")
                    step_log.flush()
            synchronize(scene)
            optimize_seconds = time.perf_counter() - started
            started = time.perf_counter()
            final = final_check(pose, scene)
            if terminal_error:
                final.update(exec=False, reason=terminal_error)
            c_final = final["length_raw"] if final["exec"] else None
            delta = common_initial - c_final if c_final is not None else None
            row = {"object": sample["object"], "pair_id": sample["pair_id"], "group": sample["group"],
                   "cond": sample["tag"], "start_id": sample["start_id"], "arm": arm,
                   "exec": final["exec"], "failure_reason": final["reason"],
                   "C_total_0": common_initial, "C_total_K": c_final, "length_raw": final["length_raw"],
                   "delta_C": delta, "shortening_percent": 100 * delta / common_initial if delta is not None else None,
                   "success_shorter": bool(final["exec"] and delta > 0.001),
                   "lambda_J": weight, "steps_requested": steps, "steps_attempted": k + 1 if steps else 0,
                   "rejected": rejected, "pose_rejections":pose_rejections,"backtracks":backtrack_total,
                   "joint_fallbacks":joint_fallbacks,"ik_calls": pose.ik_calls, "optimize_seconds": optimize_seconds,
                   "verify_seconds": time.perf_counter() - started}
            if trajectory_dir:
                with torch.no_grad():
                    arrays = [q.cpu().numpy() for q in pose.loss(0.0, need_j=False)[-1]]
                np.savez_compressed(Path(trajectory_dir) / f"{sample['start_id']}_{arm}.npz",
                                    xi=pose.xyth.detach().cpu().numpy(), u=pose.u.detach().cpu().numpy(),
                                    segments=np.array(SEGMENTS), **dict(zip(SEGMENTS, arrays)))
            rows.append(row)
    return rows


def summarize(rows, bootstrap=2000, seed=42):
    """Macro-average per query. Failed lengths never participate in any length subset."""
    summaries = []
    for obj, group in sorted({(r["object"], r["group"]) for r in rows}):
        subset = [r for r in rows if (r["object"], r["group"]) == (obj, group)]
        starts = {}
        for r in subset:
            key = (r["pair_id"], r["start_id"])
            members = starts.setdefault(key, {})
            if r["arm"] in members:
                raise ValueError("Duplicate start/arm result")
            members[r["arm"]] = r
        if any(set(x) != set(ARMS) for x in starts.values()):
            raise ValueError("Incomplete paired results; do not silently change denominators")
        query_ids = sorted({key[0] for key in starts})
        common = {key for key, m in starts.items() if all(m[a]["exec"] for a in ARMS)}
        def reduce(values):
            if not values:
                return {"mean": None, "ci95": None, "n_queries": 0}
            x = np.asarray(values, dtype=float)
            rng = np.random.default_rng(seed)
            means = x[rng.integers(0, len(x), size=(bootstrap, len(x)))].mean(axis=1)
            return {"mean": float(x.mean()), "ci95": np.quantile(means, [.025, .975]).tolist(), "n_queries": len(x)}
        result = {"object": obj, "group": group, "n0": len(starts), "n_cap": len(common),
                  "q_cap": len({k[0] for k in common}), "arms": {}, "paired": {}}
        for arm in ARMS:
            p, h, dc, rate = [], [], [], []
            for q in query_ids:
                rr = [m[arm] for key, m in starts.items() if key[0] == q]
                p.append(100 * np.mean([r["exec"] for r in rr]))
                h.append(100 * np.mean([r["success_shorter"] for r in rr]))
                cc = [starts[k][arm] for k in common if k[0] == q]
                if cc:
                    dc.append(np.mean([r["delta_C"] for r in cc]))
                    rate.append(np.mean([r["shortening_percent"] for r in cc]))
            result["arms"][arm] = {"exec_percent": reduce(p), "success_shorter_percent": reduce(h),
                                     "delta_C_common": reduce(dc), "shortening_percent_common": reduce(rate)}
        for before, after in (("F", "C"), ("C", "J"), ("J0", "J")):
            eligible = {k for k, m in starts.items() if m[before]["exec"] and m[after]["exec"]}
            values = [np.mean([starts[k][after]["delta_C"] - starts[k][before]["delta_C"]
                               for k in eligible if k[0] == q])
                      for q in query_ids if any(k[0] == q for k in eligible)]
            result["paired"][f"{after}_minus_{before}"] = {**reduce(values), "n_starts": len(eligible)}
        summaries.append(result)
    return summaries
