#!/usr/bin/env python3
"""One-step shortening for one planned pair.

The seed is the one-step pick-and-place plan. Each free-space segment is a
row of joint waypoints. Interior offsets and the mid pose (x, y, theta) are
the variables. Endpoints on the mid pose follow it through a linear IK map.
C_total = sum of TCP segment lengths over all 11 segments (4 curved + 7 linear).
"""
from __future__ import annotations

import os
from functools import partial
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, "/home/lqin/Desktop/wrs")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "response_letter", "extra_exp"))
import lib as L

import nova2_diff as D
import run_r21_rank_table1 as M

PAIR_ID = 0
NODE = 10535
T = 8
N_LINE = 4
STEPS = 20
W_PEN = 50.0
W_J = float(os.environ.get("R21_WJ", "0.1"))
W_LIM = 50.0
LR_POSE = 0.02
LR_Q = 0.005
ARM_LINKS = (1, 2, 3, 4, 5, 6)
CARRY_BOXES = (
    (0.0, 0.5, -0.27, 1.0, 1.0, 0.22),
    (-0.79, 0.5, 0.0, 0.5, 1.0, 1.0),
)
OUT = os.path.join(os.path.dirname(__file__), "results", "r21_shorten_onestep")
_TAG = os.environ.get("R21_TAG", "")
_SUFFIX = f"_{_TAG}" if _TAG else ""
LOG = os.path.join(OUT, f"bottle_pair0_waypoints{_SUFFIX}.log")
CSV = os.path.join(OUT, f"bottle_pair0_waypoints{_SUFFIX}.csv")
TRAJ = os.path.join(OUT, f"bottle_pair0_traj{_SUFFIX}.npz")


def joints(mot):
    return np.stack([np.asarray(q, np.float64).reshape(-1) for q in mot.jv_list])


def tcp_of(q):
    qq = torch.tensor(np.asarray(q, np.float64), dtype=torch.float32).view(1, 6)
    pos, rot, _ = D.tcp_pose(qq)
    return pos[0].detach().numpy(), rot[0].detach().numpy()


def tcp_len(qs):
    if len(qs) < 2:
        return 0.0
    pts = np.stack([tcp_of(q)[0] for q in qs])
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def resample(qs, n):
    qs = np.asarray(qs, np.float64)
    step = np.linalg.norm(np.diff(qs, axis=0), axis=1)
    cum = np.concatenate([[0.0], np.cumsum(step)])
    total = float(cum[-1])
    if total < 1e-9:
        return np.repeat(qs[:1], n, axis=0)
    want = np.linspace(0.0, total, n)
    out = np.empty((n, qs.shape[1]), np.float64)
    j = 0
    for i, t in enumerate(want):
        while j < len(cum) - 2 and cum[j + 1] < t:
            j += 1
        span = cum[j + 1] - cum[j]
        a = 0.0 if span < 1e-12 else (t - cum[j]) / span
        out[i] = (1.0 - a) * qs[j] + a * qs[j + 1]
    return out


# Empty-hand approach / retreat: gripper z, longest length in 7–12 cm whose
# gripper box has left the object box. Holding lines stay at 7 cm world z.
HAND_DISTS = [i / 100 for i in range(12, 6, -1)]
WORLD_UP = np.array([0.0, 0.0, 1.0])


def _gen_line(pp, kind, jnt, ee, dist):
    if getattr(pp.robot, "r21_strict_environment", False):
        return _controlled_line(pp.robot, kind, jnt, ee, dist)
    if kind == "lift":
        return pp.gen_linear_depart_from_given_conf(
            start_jnt_values=jnt, direction=WORLD_UP, distance=dist,
            ee_values=ee, obstacle_list=[])
    if kind == "depart":
        return pp.gen_linear_depart_from_given_conf(
            start_jnt_values=jnt, direction=None, distance=dist,
            ee_values=ee, obstacle_list=[])
    return pp.gen_linear_approach_to_given_conf(
        goal_jnt_values=jnt, direction=M.DOWN if kind == "place" else None,
        distance=dist, ee_values=ee, obstacle_list=[])


def _controlled_line(robot, kind, anchor, ee, distance):
    """Solve outward from the exact grasp anchor; never skip a Cartesian sample.

    The legacy interpolator breaks on the first unsuitable IK branch and can
    return an incomplete line. Keep this correction local to the new pilot.
    """
    from types import SimpleNamespace
    old_q, old_ee = np.array(robot.get_jnt_values()), robot.get_ee_values()
    anchor = np.asarray(anchor, dtype=float)
    try:
        position, rotation = robot.fk(jnt_values=anchor)
        direction = WORLD_UP if kind in ("lift", "place") else -rotation[:, 2]
        points = [anchor.copy()]
        previous = anchor
        for fraction in np.linspace(0, 1, max(1, int(np.ceil(distance/.01)))+1)[1:]:
            target = position + fraction * distance * direction
            solutions = robot.ik(target, rotation, seed_jnt_values=previous, option="multiple")
            if solutions is None:
                return None
            solutions = np.asarray(solutions).reshape(-1, len(anchor))
            chosen = None
            for candidate in sorted(solutions, key=lambda q: np.linalg.norm(q-previous)):
                if not np.isfinite(candidate).all() or np.max(np.abs(candidate-previous)) > np.pi/4:
                    continue
                _goto(robot, candidate, ee)
                if not _collision_hit(robot.is_collided(obstacle_list=[])):
                    chosen = candidate.copy()
                    break
            if chosen is None:
                return None
            points.append(chosen)
            previous = chosen
        if kind in ("approach", "place"):
            points.reverse()
        return SimpleNamespace(jv_list=points)
    finally:
        _goto(robot, old_q, None if getattr(robot, "oiee_list", []) else old_ee)


def _rrt_end(kind, mot):
    return mot.jv_list[-1] if kind in ("depart", "lift") else mot.jv_list[0]


def _goto(robot, jnt, ee):
    if ee is None:
        robot.goto_given_conf(jnt_values=jnt)
    else:
        robot.goto_given_conf(jnt_values=jnt, ee_values=ee)


def _clear_for_rrt(robot, jnt, ee, obstacles):
    _goto(robot, jnt, ee)
    robot.cc.enable_extcd_by_id_list(id_list=list(robot.cc.dynamic_ext_list), type="from")
    hit = robot.is_collided(obstacle_list=list(obstacles))
    return not (hit[0] if isinstance(hit, tuple) else bool(hit))


def probe_linear(pp, kind, jnt, ee, obstacles, dist):
    """IK of this straight segment, and whether its RRT-side joint is free."""
    robot = pp.robot
    gripper = list(robot.cc.dynamic_ext_list)
    robot.cc.disable_extcd_by_id_list(id_list=gripper, type="from")
    mot = _gen_line(pp, kind, jnt, ee, float(dist))
    robot.cc.enable_extcd_by_id_list(id_list=gripper, type="from")
    if mot is None:
        return False, False
    return True, _clear_for_rrt(robot, _rrt_end(kind, mot), ee, obstacles)


def _hold_line(pp, kind, jnt, ee):
    """7 cm along world z while the object is in the hand."""
    robot = pp.robot
    gripper = list(robot.cc.dynamic_ext_list)
    robot.cc.disable_extcd_by_id_list(id_list=gripper, type="from")
    mot = _gen_line(pp, kind, jnt, ee, M.LINE)
    robot.cc.enable_extcd_by_id_list(id_list=gripper, type="from")
    if mot is None:
        return None
    if not _clear_for_rrt(robot, _rrt_end(kind, mot), ee, []):
        return None
    return joints(mot)


def fit_hand_line(pp, kind, jnt, ee, obj):
    """Longest 7–12 cm gripper-z segment whose collision boxes have left the object."""
    robot = pp.robot
    gripper = list(robot.cc.dynamic_ext_list)
    for dist in HAND_DISTS:
        robot.cc.disable_extcd_by_id_list(id_list=gripper, type="from")
        mot = _gen_line(pp, kind, jnt, ee, dist)
        robot.cc.enable_extcd_by_id_list(id_list=gripper, type="from")
        if mot is None:
            continue
        if _clear_for_rrt(robot, _rrt_end(kind, mot), ee, [obj]):
            return joints(mot), dist
    return None, None


def approach_parts(pp, obj_cm, pose, start, goal, open_jaw, seed, max_time=100):
    M.C.set_seed(seed)
    obj = M.at_pose(obj_cm, pose)
    robot = pp.robot
    line, dist = fit_hand_line(pp, "approach", goal, open_jaw, obj)
    if line is None:
        return None
    robot.change_ee_values(ee_values=open_jaw)
    rrt = pp.rrtc_planner.plan(
        start_conf=start, goal_conf=line[0], obstacle_list=[obj],
        ext_dist=0.1, max_time=max_time, smoothing_n_iter=20)
    robot.cc.enable_extcd_by_id_list(id_list=list(robot.cc.dynamic_ext_list), type="from")
    M._trim(pp, collect=False)
    if rrt is None:
        return None
    return joints(rrt), line, dist


def leave_place(pp, j_place, open_jaw, obj):
    """After the object is down, retreat along -gripper z until the boxes separate."""
    return fit_hand_line(pp, "depart", j_place, open_jaw, obj)


def carry_parts(pp, obj_cm, pose, j_from, j_to, jaw, open_jaw, seed, max_time=100):
    M.C.set_seed(seed)
    robot = pp.robot
    M.drop(robot, open_jaw)
    held = M.at_pose(obj_cm, pose)
    robot.goto_given_conf(jnt_values=j_from, ee_values=jaw)
    robot.hold(held, jaw_width=jaw)
    if not getattr(robot, "r21_strict_environment", False):
        M.shift_table(robot, -0.05)
    dep = _hold_line(pp, "lift", j_from, None)
    place = None if dep is None else _hold_line(pp, "place", j_to, None)
    rrt = None
    if place is not None:
        rrt = pp.rrtc_planner.plan(
            start_conf=dep[-1], goal_conf=place[0],
            obstacle_list=[], ext_dist=0.1, max_time=max_time, smoothing_n_iter=20)
    if not getattr(robot, "r21_strict_environment", False):
        M.shift_table(robot, 0.05)
    if rrt is None:
        M.drop(robot, open_jaw)
    M._trim(pp, collect=False)
    if rrt is None:
        return None
    return dep, joints(rrt), place, M.LINE, M.LINE


def plan_seed(ctx, s1, s2, pos, rot, max_time=100):
    pp, robot, obj = ctx["pp"], ctx["robot"], ctx["obj_cm"]
    grasps = ctx["grasp_list"]
    pair = ctx["pair"]
    init = (pair["init_pos"], pair["init_rotmat"])
    mid = (pos, rot)
    seed = 42 + PAIR_ID
    open_jaw = M.jaw_width(grasps._grasp_list[s1[0]], robot, False)
    leg1, carried = {}, {}
    for g1 in s1:
        print("g1", g1, flush=True)
        ik_init = M.init_iks(ctx, g1)
        if not ik_init:
            print("  no init ik", flush=True)
            continue
        ga = grasps._grasp_list[g1]
        jaw_a = M.jaw_width(ga, robot, True)
        ik_mid_a = [j for j in M.free_iks(robot, ga, pos, rot, obj, jaw_a)
                    if M.conf_free(robot, j, pos, rot, obj, open_jaw)]
        if not ik_mid_a:
            print("  no mid ik for g1", flush=True)
            continue
        for g2 in s2:
            print("  g2", g2, flush=True)
            gb = grasps._grasp_list[g2]
            jaw_b = M.jaw_width(gb, robot, True)
            ik_goal = M.goal_iks(ctx, g2)
            ik_mid_b = [j for j in M.free_iks(robot, gb, pos, rot, obj, jaw_b)
                        if M.conf_free(robot, j, pos, rot, obj, open_jaw)]
            if not (ik_mid_b and ik_goal):
                print("    skip ik", flush=True)
                continue
            for ja in ik_init:
                key = (g1, ja.tobytes())
                if key not in leg1:
                    M.drop(robot, open_jaw)
                    leg1[key] = approach_parts(
                        pp, obj, init, np.asarray(robot.home_conf, np.float64), ja, open_jaw, seed, max_time)
                if leg1[key] is None:
                    continue
                for jb in ik_mid_a:
                    ckey = (ja.tobytes(), jb.tobytes())
                    if ckey not in carried:
                        carried[ckey] = carry_parts(
                            pp, obj, init, ja, jb, jaw_a, open_jaw, seed, max_time)
                    if carried[ckey] is None:
                        continue
                    M.drop(robot, open_jaw)
                    M.at_pose(obj, mid)
                    left, d_exit = leave_place(pp, jb, open_jaw, obj)
                    if left is None:
                        continue
                    for jc in ik_mid_b:
                        app2 = approach_parts(pp, obj, mid, left[-1], jc, open_jaw, seed, max_time)
                        if app2 is None:
                            continue
                        for jd in ik_goal:
                            carry2 = carry_parts(
                                pp, obj, mid, jc, jd, jaw_b, open_jaw, seed, max_time)
                            if carry2 is None:
                                continue
                            print("seed success", g1, g2,
                                  "cm", int(carried[ckey][4] * 100), int(d_exit * 100),
                                  int(app2[2] * 100), int(carry2[3] * 100), flush=True)
                            return {
                                "g1": g1, "g2": g2,
                                "go1": leg1[key][0], "line_go1": leg1[key][1],
                                "dep1": carried[ckey][0], "carry1": carried[ckey][1],
                                "place1": carried[ckey][2], "d_place": carried[ckey][4],
                                "exit1": left, "d_exit": d_exit, "d_app2": app2[2],
                                "go2": app2[0], "line_go2": app2[1],
                                "d_dep2": carry2[3],
                                "dep2": carry2[0], "carry2": carry2[1], "place2": carry2[2],
                            }
    return None


def grasp_np(pos, rot, grasp):
    gpos = pos + rot @ np.asarray(grasp.ac_pos, np.float64).reshape(3)
    grot = rot @ np.asarray(grasp.ac_rotmat, np.float64).reshape(3, 3)
    return gpos, grot


def link_index(links):
    idx = []
    for link in links:
        a0, a1 = D._SPAN[link]
        idx.extend(range(a0, a1))
    return idx


ARM_IDX = link_index(ARM_LINKS)
OPEN_IDX = ARM_IDX + link_index((7,))


def as_t(x, device):
    return torch.tensor(np.asarray(x, np.float32), device=device)


def object_pose(xyth, z, base_rot):
    x, y, th = xyth[0], xyth[1], xyth[2]
    c, s = torch.cos(th), torch.sin(th)
    z0 = torch.zeros((), device=xyth.device, dtype=xyth.dtype)
    o = torch.ones((), device=xyth.device, dtype=xyth.dtype)
    rz = torch.stack([
        torch.stack([c, -s, z0]),
        torch.stack([s, c, z0]),
        torch.stack([z0, z0, o]),
    ])
    return torch.stack([x, y, z]), rz @ base_rot


def grasp_tcp(pos, rot, ac_pos, ac_rot):
    return pos + rot @ ac_pos, rot @ ac_rot


def to_9d(pos, rot):
    return torch.cat([pos, rot[:, :2].reshape(6)])


def twist(q, tgt_pos, tgt_rot):
    pos, rot, _ = D.tcp_pose(q.reshape(1, 6))
    e_pos = tgt_pos - pos[0]
    R = tgt_rot @ rot[0].transpose(0, 1)
    e_rot = 0.5 * torch.stack([
        R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return torch.cat([e_pos, e_rot])


class Track:
    """q = q_seed + J+ * twist. The seed is the last accepted joint."""

    def __init__(self, q_np, pos, rot, device):
        self.relinearize(as_t(q_np, device), as_t(pos, device), as_t(rot, device))

    def relinearize(self, q_new, pos, rot, damp=1e-2):
        q0 = q_new.detach().clone()
        with torch.enable_grad():
            pf, rf, _ = D.tcp_pose(q0.view(1, 6))
            pf, rf = pf[0].detach(), rf[0].detach()
            jac = torch.autograd.functional.jacobian(lambda q: twist(q, pf, rf), q0)
        J = (-jac).detach()
        A = J @ J.T + damp * torch.eye(6, device=q0.device, dtype=q0.dtype)
        self.q0 = q0
        self.M = (J.T @ torch.linalg.inv(A)).detach()
        self.p0 = pos.detach()
        self.r0 = rot.detach()
        self.pf = pf
        self.rf = rf

    def at(self, pos, rot):
        reference_p = self.p0 if getattr(self, "relative_reference", False) else self.pf
        reference_r = self.r0 if getattr(self, "relative_reference", False) else self.rf
        e_pos = pos - reference_p
        R = rot @ reference_r.transpose(0, 1)
        e_rot = 0.5 * torch.stack([
            R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        return self.q0 + self.M @ torch.cat([e_pos, e_rot])

    def project(self, pos, rot, n=8):
        """Walk the hand onto this grasp before the next linear step."""
        q = self.q0.clone()
        for _ in range(n):
            self.relinearize(q, pos, rot, damp=1e-4)
            q = (self.q0 + self.M @ twist(self.q0, pos, rot)).detach()
        self.relinearize(q, pos, rot)
        return q


def line_tracks(qs, p0, p1, rot, device, preserve=False):
    samples = np.asarray(qs) if preserve else resample(qs, N_LINE)
    t = np.linspace(0.0, 1.0, len(samples))
    if preserve:
        positions = D.tcp_pose(as_t(samples, device))[0].detach().cpu().numpy()
        direction = np.asarray(p1) - np.asarray(p0)
        denom = float(direction @ direction)
        if denom > 1e-12:
            t = np.clip((positions - p0) @ direction / denom, 0.0, 1.0)
        # The shared anchors must be exactly the first/last target, even when
        # the saved IK has a small Cartesian residual. Otherwise the line end
        # and the free-space segment start use two different joint values.
        t[0], t[-1] = 0.0, 1.0
    tracks = []
    for i, fraction in enumerate(t):
        tr = Track(samples[i], (1.0-fraction)*p0 + fraction*p1, rot, device)
        tr.fraction = float(fraction)
        tr.relative_reference = preserve
        tracks.append(tr)
    return tracks


def stitch(q0, mid, q1):
    return torch.cat([q0.reshape(1, 6), mid, q1.reshape(1, 6)], 0)


def blend_t(n, device):
    return torch.linspace(0.0, 1.0, n + 2, device=device)[1:-1].unsqueeze(1)


def blend(mid0, delta, q0, q1, q0_seed, q1_seed):
    t = blend_t(mid0.shape[0], delta.device)
    return mid0 + delta + (1.0 - t) * (q0 - q0_seed) + t * (q1 - q1_seed)


def absorb(mid, q0, q1, q0_seed, q1_seed):
    t = blend_t(mid.shape[0], mid.device)
    mid.add_((1.0 - t) * (q0 - q0_seed) + t * (q1 - q1_seed))


def spheres(q):
    _, _, frames = D.tcp_pose(q)
    centers, radii, _ = D.world_spheres(frames)
    order = torch.as_tensor(D._grouped_order(), device=q.device)
    return centers, radii[order]


def sphere_box(centers, radii, center, half):
    if center.ndim == centers.ndim - 1:
        center = center.unsqueeze(-2)
        half = half.unsqueeze(-2)
    delta = (centers - center).abs() - half
    outside = delta.clamp(min=0).norm(dim=-1)
    inside = (delta < 0).all(dim=-1)
    gap = (half - (centers - center).abs()).amin(dim=-1)
    hit = torch.where(inside, radii + gap, (radii - outside).clamp(min=0))
    return hit.sum(dim=-1)


def held_of(q, rel_pos, rel_rot):
    tp, tr, _ = D.tcp_pose(q)
    pos = tp + torch.einsum("...ij,j->...i", tr, rel_pos)
    rot = torch.einsum("...ij,jk->...ik", tr, rel_rot)
    return pos, rot


def sphere_pair(a, ar, b, br):
    dist = torch.linalg.norm(a.unsqueeze(-2) - b.unsqueeze(-3), dim=-1)
    return torch.relu(ar[:, None] + br[None, :] - dist).sum(dim=(-2, -1))


def batch_pose(pos, rot, n):
    if pos.ndim == 1:
        pos = pos.reshape(1, 3).expand(n, 3)
        rot = rot.reshape(1, 3, 3).expand(n, 3, 3)
    return pos, rot


def object_pen(arm, arm_r, pos, rot, object_model=None):
    """Object spheres against the given robot spheres, and against the table."""
    pos, rot = batch_pose(pos, rot, arm.shape[0])
    if object_model is None:
        centers, radii = D.bottle_spheres(pos, rot)
    else:
        model = pos.new_tensor(object_model)
        centers = torch.einsum("...ij,sj->...si", rot, model[:, :3]) + pos.unsqueeze(-2)
        radii = model[:, 3]
    pen = sphere_pair(arm, arm_r, centers, radii)
    for box in D.ENV_BOXES:
        pen = pen + sphere_box(centers, radii, centers.new_tensor(box[:3]), centers.new_tensor(box[3:]))
    return pen


def pen_q(q, mode, obj_pos=None, obj_rot=None, rel=None, object_model=None, strict=False):
    if q.ndim == 1:
        q = q.view(1, 6)
    centers, radii = spheres(q)
    boxes = D.ENV_BOXES if strict else (CARRY_BOXES if mode in ("carry", "hold_line") else D.ENV_BOXES)
    pen = D.self_penetration(q)
    for box in boxes:
        pen = pen + sphere_box(centers, radii, centers.new_tensor(box[:3]), centers.new_tensor(box[3:]))
    if mode == "approach":
        pen = pen + object_pen(centers[..., OPEN_IDX, :], radii[OPEN_IDX], obj_pos, obj_rot, object_model)
    elif mode in ("carry", "hold_line") and rel is not None:
        pen = pen + object_pen(centers[..., ARM_IDX, :], radii[ARM_IDX], *held_of(q, rel[0], rel[1]), object_model)
    return pen.sum()


class Trace:
    def __init__(self, path, csv_path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "w")
        self.c = open(csv_path, "w")
        self.c.write("step,x,y,theta,L,pen,J,end_err,cost,gx,gy,gth\n")

    def write(self, text):
        print(text, flush=True)
        self.f.write(text + "\n")
        self.f.flush()

    def row(self, step, rec, grad):
        self.c.write(
            f"{step},{rec['x']:.6f},{rec['y']:.6f},{rec['theta']:.6f},"
            f"{rec['L']:.6f},{rec['pen']:.6f},{rec['J']:.6f},{rec['end_err']:.6f},"
            f"{rec['cost']:.6f},{grad[0]:.6f},{grad[1]:.6f},{grad[2]:.6f}\n")
        self.c.flush()
        self.write(
            f"{step} x={rec['x']:.4f} y={rec['y']:.4f} th={rec['theta']:.3f} "
            f"L={rec['L']:.4f} pen={rec['pen']:.4f} J={rec['J']:.4f} "
            f"end={rec['end_err']:.4f} cost={rec['cost']:.4f} "
            f"g=({grad[0]:.4f},{grad[1]:.4f},{grad[2]:.4f})")


def load_scene(pair_id):
    with open(M.graph_file("bottle"), "rb") as f:
        cache = pickle.load(f)
    with open(os.path.join(M.PAIR_DIR, "bottle_pose_pairs.pickle"), "rb") as f:
        pair = pickle.load(f)[pair_id]
    xs, ys, th = M.grid_axes(cache["metrics"])
    obj_cm, fs_ref = M.C.setup_object_env("bottle")
    modes = [(np.array(p, np.float64).copy(), np.array(r, np.float64).copy()) for p, r in fs_ref._poses]
    grasp_list = M.C.load_grasp_candidates("bottle", top_n=200, grasp_role="table_I_known")
    _robot, reasoner = M.C.setup_robot_and_reasoner(grasp_list)
    robot = reasoner._robot
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    ebm = M.T._load_nll_ebm(M.T._nll_tableI_ckpt("bottle"), "bottle", device)
    ebm.eval()
    for p in ebm.parameters():
        p.requires_grad_(False)
    planner = M.C.get_cost_mode_planner_class()(
        ebm_model=ebm, shared_grasp_threshold=0.0, fs_reference_poses=fs_ref,
        grasp_list=grasp_list, device=device, cost_mode="Jseq",
        use_ee_value=M.C.use_ee_value_for_object("bottle"),
        path_loss_mode="pairwise_sum", skeleton_mode="random",
    )
    ctx = {
        "pp": M.G.PickPlacePlanner(robot), "robot": robot, "obj_cm": obj_cm,
        "grasp_list": grasp_list, "pair": pair, "ik_init": {}, "ik_goal": {},
    }
    return {
        "cache": cache, "pair": pair, "modes": modes, "grid": (xs, ys, th),
        "grasp_list": grasp_list, "device": device, "planner": planner,
        "feat": planner._grasp_feature_tensor(), "ctx": ctx,
    }


def load_scene_t3(obj, pair, device=None):
    """Scene for a Table 3 pair: 20-grasp list and the 10k-pose NLL model."""
    obj_cm, fs_ref = M.C.setup_object_env(obj)
    modes = [(np.array(p, np.float64).copy(), np.array(r, np.float64).copy()) for p, r in fs_ref._poses]
    grasp_list = M.C.load_plan_grasp_candidates(obj, top_n=20)
    _robot, reasoner = M.C.setup_robot_and_reasoner(grasp_list)
    robot = reasoner._robot
    device = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    ebm, dim, _pack = L.load_nll_ebm(obj, device)
    ebm.eval()
    for p in ebm.parameters():
        p.requires_grad_(False)
    planner = M.C.get_cost_mode_planner_class()(
        ebm_model=ebm, shared_grasp_threshold=0.0, fs_reference_poses=fs_ref,
        grasp_list=grasp_list, device=device, cost_mode="Jseq",
        use_ee_value=(dim == 19),
        path_loss_mode="pairwise_sum", skeleton_mode="random",
    )
    ctx = {
        "pp": M.G.PickPlacePlanner(robot), "robot": robot, "obj_cm": obj_cm,
        "grasp_list": grasp_list, "pair": pair, "ik_init": {}, "ik_goal": {},
    }
    return {
        "pair": pair, "modes": modes, "grasp_list": grasp_list, "device": device,
        "planner": planner, "feat": planner._grasp_feature_tensor(), "ctx": ctx,
        "data_meta": _pack["meta"],
        "training_grasp_features": np.asarray(_pack["features"][:20, 9:]),
    }


class PoseOpt:
    """One mid pose and its waypoint offsets. Several of these share one Adam step."""

    def __init__(self, scene, seed, x0, y0, th0, stable, g1_idx, g2_idx, pair_g=None, xyth=None):
        device = scene["device"]
        modes = scene["modes"]
        pair = scene["pair"]
        self.planner = scene["planner"]
        self.feat = scene["feat"]
        self.stable = int(stable)
        self.g1_idx = list(g1_idx)
        self.g2_idx = list(g2_idx)
        self.z = as_t(modes[self.stable][0][2], device)
        self.base_rot = as_t(modes[self.stable][1], device)
        init_pos, init_rot = as_t(pair["init_pos"], device), as_t(pair["init_rotmat"], device)
        self.init_pos, self.init_rot = init_pos, init_rot
        self.ti = to_9d(init_pos, init_rot).detach()
        goal_pos, goal_rot = as_t(pair["goal_pos"], device), as_t(pair["goal_rotmat"], device)
        self.tg = to_9d(goal_pos, goal_rot).detach()
        if xyth is None:
            self.xyth = torch.tensor([x0, y0, th0], dtype=torch.float32, device=device, requires_grad=True)
        else:
            self.xyth = xyth
        self._device = device
        self._modes = modes
        self._grasp_list = scene["grasp_list"]
        self.traj_ok = seed is not None
        self.deltas = []
        self.pair_g = (int(seed["g1"]), int(seed["g2"])) if seed is not None else (int(pair_g[0]), int(pair_g[1]))
        # A failed init plan is already recorded, so the same pose is not planned again.
        self.last_plan = None if self.traj_ok else (float(x0), float(y0), float(th0))
        if self.traj_ok:
            self._load_seed(seed)

    def _load_seed(self, seed):
        """Build waypoint variables from a planned 7-line + 4-RRT trajectory."""
        device = self._device
        grasp_list = self._grasp_list
        x0, y0, th0 = (float(self.xyth[i].detach()) for i in range(3))
        ga = grasp_list._grasp_list[seed["g1"]]
        gb = grasp_list._grasp_list[seed["g2"]]
        pos, rot = M.world_of(
            np.array([self.stable]), np.array([x0]), np.array([y0]), np.array([th0]), self._modes)
        pos, rot = pos[0], rot[0]
        p1, r1 = grasp_np(pos, rot, ga)
        p2, r2 = grasp_np(pos, rot, gb)
        self.d_place = float(seed["d_place"])
        self.d_exit = float(seed["d_exit"])
        self.d_app2 = float(seed["d_app2"])
        self.d_dep2 = float(seed["d_dep2"])
        p1_up = p1 + np.array([0.0, 0.0, M.LINE])
        p1_out = p1 - r1[:, 2] * self.d_exit
        p2_app = p2 - r2[:, 2] * self.d_app2
        p2_dep = p2 + np.array([0.0, 0.0, M.LINE])
        self.place_line = line_tracks(seed["place1"], p1_up, p1, r1, device, preserve=getattr(self, "controlled", False))
        self.exit_line = line_tracks(seed["exit1"], p1, p1_out, r1, device, preserve=getattr(self, "controlled", False))
        self.re_line = line_tracks(seed["line_go2"], p2_app, p2, r2, device, preserve=getattr(self, "controlled", False))
        self.dep_line = line_tracks(seed["dep2"], p2, p2_dep, r2, device, preserve=getattr(self, "controlled", False))

        def free_mid(qs):
            samples = np.asarray(qs) if getattr(self, "controlled", False) else resample(qs, T + 2)
            return as_t(samples[1:-1], device), as_t(samples[0], device), as_t(samples[-1], device)

        self.go1_mid, self.go1_a, self.go1_b = free_mid(seed["go1"])
        self.carry1_mid, self.carry1_a, self.carry1_b = free_mid(seed["carry1"])
        self.go2_mid, self.go2_a, self.go2_b = free_mid(seed["go2"])
        self.carry2_mid, self.carry2_a, self.carry2_b = free_mid(seed["carry2"])
        self.deltas = [torch.zeros_like(m, requires_grad=True) for m in (
            self.go1_mid, self.carry1_mid, self.go2_mid, self.carry2_mid)]
        ac1_pos, ac1_rot = as_t(ga.ac_pos, device), as_t(ga.ac_rotmat, device)
        ac2_pos, ac2_rot = as_t(gb.ac_pos, device), as_t(gb.ac_rotmat, device)
        self.ac1_pos, self.ac1_rot = ac1_pos, ac1_rot
        self.ac2_pos, self.ac2_rot = ac2_pos, ac2_rot
        self.rel1 = (-ac1_rot.T @ ac1_pos, ac1_rot.T)
        self.rel2 = (-ac2_rot.T @ ac2_pos, ac2_rot.T)
        self.line_go1 = as_t(seed["line_go1"] if getattr(self, "controlled", False) else resample(seed["line_go1"], N_LINE), device)
        self.dep1 = as_t(seed["dep1"] if getattr(self, "controlled", False) else resample(seed["dep1"], N_LINE), device)
        self.place2 = as_t(seed["place2"] if getattr(self, "controlled", False) else resample(seed["place2"], N_LINE), device)
        self.seed = seed
        self.pair_g = (int(seed["g1"]), int(seed["g2"]))
        self.traj_ok = True

    def j_seq(self, tm, reg=0.5):
        def one(ta, tb, gids):
            g = self.feat[gids]
            n = g.shape[0]
            fa = torch.cat([ta.expand(n, -1), g], -1)
            fb = torch.cat([tb.expand(n, -1), g], -1)
            ea = self.planner.ebm_model(fa).reshape(n)
            eb = self.planner.ebm_model(fb).reshape(n)
            return -(torch.logsumexp(-(ea + eb), dim=0) - np.log(n))
        gids = list(range(len(self.feat)))
        q1 = one(self.ti, tm, gids if getattr(self, "controlled", False) else self.g1_idx)
        q2 = one(tm, self.tg, gids if getattr(self, "controlled", False) else self.g2_idx)
        self.last_q = (q1, q2)
        return q1 + q2 + reg * (q1 - q2) ** 2

    def targets(self, pos_m, rot_m):
        p_g1, r_g1 = grasp_tcp(pos_m, rot_m, self.ac1_pos, self.ac1_rot)
        p_g2, r_g2 = grasp_tcp(pos_m, rot_m, self.ac2_pos, self.ac2_rot)
        up = pos_m.new_tensor([0.0, 0.0, M.LINE])
        return (p_g1, r_g1, p_g1 + up, p_g1 - r_g1[:, 2] * self.d_exit,
                p_g2, r_g2, p_g2 - r_g2[:, 2] * self.d_app2, p_g2 + up)

    def line_q(self, tracks, p0, p1, rot):
        ts = torch.linspace(0.0, 1.0, len(tracks), device=p0.device)
        qs = []
        for i, tr in enumerate(tracks):
            fraction = getattr(tr, "fraction", ts[i])
            pi = (1.0 - fraction) * p0 + fraction * p1
            qs.append(tr.at(pi, rot))
        return torch.stack(qs, 0)

    def loss(self, weight_j, reg=0.5, need_j=True):
        pos_m, rot_m = object_pose(self.xyth, self.z, self.base_rot)
        if not self.traj_ok:
            if not need_j:
                z = self.xyth.sum() * 0
                return z, z.detach(), z.detach(), None, (), ()
            jv = self.j_seq(to_9d(pos_m, rot_m), reg)
            z = jv.detach() * 0
            return weight_j * jv, z, z, jv, (), ()
        jv = self.j_seq(to_9d(pos_m, rot_m), reg) if need_j else None
        p_g1, r_g1, p_up, p_out, p_g2, r_g2, p_app, p_dep = self.targets(pos_m, rot_m)
        q_up1 = self.place_line[0].at(p_up, r_g1)
        q_jb = self.place_line[-1].at(p_g1, r_g1)
        q_exit = self.exit_line[-1].at(p_out, r_g1)
        q_up2 = self.re_line[0].at(p_app, r_g2)
        q_dep = self.dep_line[-1].at(p_dep, r_g2)
        go1 = stitch(self.go1_a, self.go1_mid + self.deltas[0], self.go1_b)
        carry1 = stitch(self.carry1_a, blend(
            self.carry1_mid, self.deltas[1], self.carry1_a, q_up1, self.carry1_a, self.place_line[0].q0), q_up1)
        go2 = stitch(q_exit, blend(
            self.go2_mid, self.deltas[2], q_exit, q_up2, self.exit_line[-1].q0, self.re_line[0].q0), q_up2)
        carry2 = stitch(q_dep, blend(
            self.carry2_mid, self.deltas[3], q_dep, self.carry2_b, self.dep_line[-1].q0, self.carry2_b), self.carry2_b)
        place_q = self.line_q(self.place_line, p_up, p_g1, r_g1)
        exit_q = self.line_q(self.exit_line, p_g1, p_out, r_g1)
        re_q = self.line_q(self.re_line, p_app, p_g2, r_g2)
        dep_q = self.line_q(self.dep_line, p_g2, p_dep, r_g2)
        length = (D.ee_length(go1) + D.ee_length(carry1)
                  + D.ee_length(go2) + D.ee_length(carry2)
                  + D.ee_length(place_q) + D.ee_length(exit_q) + D.ee_length(re_q) + D.ee_length(dep_q)
                  + D.ee_length(self.line_go1) + D.ee_length(self.dep1) + D.ee_length(self.place2))
        penalty = getattr(self, 'collision_penalty', None) or partial(
            pen_q, object_model=getattr(self, "object_model", None), strict=getattr(self, "controlled", False))
        pen = (
            penalty(go1, "approach", self.init_pos, self.init_rot)
            + penalty(carry1, "carry", rel=self.rel1)
            + penalty(go2, "approach", pos_m, rot_m)
            + penalty(carry2, "carry", rel=self.rel2)
            + penalty(self.line_go1, "open_line", self.init_pos, self.init_rot)
            + penalty(self.dep1, "hold_line", rel=self.rel1 if getattr(self, "controlled", False) else None)
            + penalty(place_q, "hold_line", rel=self.rel1 if getattr(self, "controlled", False) else None)
            + penalty(exit_q, "open_line", pos_m, rot_m)
            + penalty(re_q, "open_line", pos_m, rot_m)
            + penalty(dep_q, "hold_line", rel=self.rel2 if getattr(self, "controlled", False) else None)
            + penalty(self.place2, "hold_line", rel=self.rel2 if getattr(self, "controlled", False) else None)
        )
        lim = D.limit_cost(go1) + D.limit_cost(carry1) + D.limit_cost(go2) + D.limit_cost(carry2)
        jterm = weight_j * jv if need_j else 0.0
        if getattr(self, "controlled", False):
            lim = sum(D.limit_cost(p) for p in (go1, self.line_go1, self.dep1, carry1,
                       place_q, exit_q, go2, re_q, dep_q, carry2, self.place2))
        self.last_components = {"C": length, "pen": pen, "lim": lim}
        loss = length + W_PEN * pen + jterm + (1.0 if getattr(self, "controlled", False) else W_LIM) * lim
        ends = ((q_up1, p_up), (q_jb, p_g1), (q_exit, p_out), (q_up2, p_app),
                (self.re_line[-1].at(p_g2, r_g2), p_g2), (q_dep, p_dep))
        pieces = (go1, self.line_go1, self.dep1, carry1, place_q, exit_q, go2, re_q, dep_q, carry2, self.place2)
        return loss, length, pen, jv, ends, pieces

    def clamp_and_relinearize(self):
        with torch.no_grad():
            self.xyth[0].clamp_(-0.45, 0.45)
            self.xyth[1].clamp_(0.10, 0.60)
            if not self.traj_ok:
                return
            pos_m, rot_m = object_pose(self.xyth, self.z, self.base_rot)
            p_g1, r_g1, p_up, p_out, p_g2, r_g2, p_app, p_dep = self.targets(pos_m, rot_m)
            old_up1 = self.place_line[0].q0.clone()
            old_exit = self.exit_line[-1].q0.clone()
            old_up2 = self.re_line[0].q0.clone()
            old_dep = self.dep_line[-1].q0.clone()

            def moved(tracks, p0, p1, rot):
                ts = torch.linspace(0.0, 1.0, len(tracks), device=p0.device)
                out = []
                for i, tr in enumerate(tracks):
                    pi = (1.0 - ts[i]) * p0 + ts[i] * p1
                    out.append((tr, tr.project(pi, rot), pi.detach(), rot.detach()))
                return out

            place_now = moved(self.place_line, p_up, p_g1, r_g1)
            exit_now = moved(self.exit_line, p_g1, p_out, r_g1)
            re_now = moved(self.re_line, p_app, p_g2, r_g2)
            dep_now = moved(self.dep_line, p_g2, p_dep, r_g2)
            absorb(self.carry1_mid, self.carry1_a, place_now[0][1], self.carry1_a, old_up1)
            absorb(self.go2_mid, exit_now[-1][1], re_now[0][1], old_exit, old_up2)
            absorb(self.carry2_mid, dep_now[-1][1], self.carry2_b, old_dep, self.carry2_b)
            for group in (place_now, exit_now, re_now, dep_now):
                for tr, q, pi, rr in group:
                    tr.relinearize(q, pi, rr)


def mid_ik_ready(ctx, gid, pos, rot):
    """Cheap signal: this grasp has a collision-free IK at the pose. No RRT."""
    robot, obj, grasps = ctx["robot"], ctx["obj_cm"], ctx["grasp_list"]
    g = grasps._grasp_list[int(gid)]
    jaw = M.jaw_width(g, robot, True)
    open_jaw = M.jaw_width(g, robot, False)
    return any(
        M.conf_free(robot, j, pos, rot, obj, open_jaw)
        for j in M.free_iks(robot, g, pos, rot, obj, jaw))


def _moved(prev, xy):
    if prev is None:
        return True
    dth = abs(prev[2] - xy[2]) % (2 * np.pi)
    dth = min(dth, 2 * np.pi - dth)
    return (prev[0] - xy[0]) ** 2 + (prev[1] - xy[1]) ** 2 + (0.05 * dth) ** 2 > 0.02 ** 2


def acquire_traj(pose, ctx, modes, opt, max_time):
    """If the selected grasp pair has IK, plan it. A planned trajectory turns traj_ok on."""
    if pose.traj_ok:
        return
    xy = tuple(float(v) for v in pose.xyth.detach().cpu().numpy())
    if not _moved(pose.last_plan, xy):
        return
    fp, fr = M.world_of(
        np.array([pose.stable]), np.array([xy[0]]), np.array([xy[1]]), np.array([xy[2]]), modes)
    g1, g2 = pose.pair_g
    if not (mid_ik_ready(ctx, g1, fp[0], fr[0]) and mid_ik_ready(ctx, g2, fp[0], fr[0])):
        return
    pose.last_plan = xy
    seed = plan_seed(ctx, [g1], [g2], fp[0], fr[0], max_time)
    ee = ctx["robot"].end_effector
    while ee.oiee_list:
        ctx["robot"].release(ee.oiee_list[-1].cmodel)
    if seed is None:
        return
    pose._load_seed(seed)
    opt.add_param_group({"params": pose.deltas, "lr": LR_Q})
    print(f"  traj on g1={g1} g2={g2} x={xy[0]:.3f} y={xy[1]:.3f}", flush=True)


def _qs(piece):
    arr = piece.detach().cpu().numpy()
    return arr.reshape(1, -1) if arr.ndim == 1 else arr


def _in_limits(qs):
    lim = np.asarray(D.JOINT_LIMITS, np.float64)
    return bool(np.all(qs >= lim[:, 0] - 1e-4) and np.all(qs <= lim[:, 1] + 1e-4))


def _hit_names(robot):
    return [e.getFromNodePath().name + "->" + e.getIntoNodePath().name
            for e in list(robot.cc.cd_handler.getEntries())[:3]]


def _collision_hit(result):
    return bool(result[0]) if isinstance(result, tuple) else bool(result)


def _sit_ok(robot, obj, qs, pos, rot, jaw, gripper_ok):
    """Object stays on the table. gripper_ok allows the fingers to meet it."""
    obj.pos = np.asarray(pos, np.float64)
    obj.rotmat = np.asarray(rot, np.float64)
    gripper = list(robot.cc.dynamic_ext_list)
    if gripper_ok:
        robot.cc.disable_extcd_by_id_list(id_list=gripper, type="from")
    reason = "" if _in_limits(qs) else "limits"
    if not reason:
        for q in qs:
            robot.goto_given_conf(jnt_values=q, ee_values=jaw)
            if _collision_hit(robot.is_collided(obstacle_list=[obj])):
                reason = " ".join(_hit_names(robot)) or "hit"
                break
    if gripper_ok:
        robot.cc.enable_extcd_by_id_list(id_list=gripper, type="from")
    return reason


def _carry_ok(robot, obj, segments, pos, rot, jaw, open_jaw):
    """Hold once at the grasp joint, then replay the whole carry. The jaw stays closed."""
    M.drop(robot, open_jaw)
    obj.pos = np.asarray(pos, np.float64)
    obj.rotmat = np.asarray(rot, np.float64)
    qs = np.concatenate(segments, 0)
    reason = "" if _in_limits(qs) else "limits"
    if not reason:
        robot.goto_given_conf(jnt_values=qs[0], ee_values=jaw)
        robot.hold(obj, jaw_width=jaw)
        if not getattr(robot, "r21_strict_environment", False):
            M.shift_table(robot, -0.05)
        for q in qs:
            robot.goto_given_conf(jnt_values=q)
            if _collision_hit(robot.is_collided(obstacle_list=[])):
                reason = " ".join(_hit_names(robot)) or "hit"
                break
        if not getattr(robot, "r21_strict_environment", False):
            M.shift_table(robot, 0.05)
    M.drop(robot, open_jaw)
    return reason


def path_ok(pose, ctx, modes, pieces_override=None, return_reason=False):
    """Replay the optimized path in grasp order. One hold per leg, no new RRT."""
    if not pose.traj_ok:
        return (False, "no_initial_path") if return_reason else False
    if pieces_override is None:
        with torch.no_grad():
            _, _, _, _, _, pieces = pose.loss(0.0, need_j=False)
    else:
        pieces = pieces_override
    robot, obj = ctx["robot"], ctx["obj_cm"]
    grasps = ctx["grasp_list"]._grasp_list
    g1, g2 = grasps[pose.pair_g[0]], grasps[pose.pair_g[1]]
    open_jaw = M.jaw_width(g1, robot, False)
    jaw1, jaw2 = M.jaw_width(g1, robot, True), M.jaw_width(g2, robot, True)
    M.drop(robot, open_jaw)
    obj.detach_cdprim()
    robot.cc.enable_extcd_by_id_list(id_list=list(robot.cc.dynamic_ext_list), type="from")
    init = (pose.init_pos.detach().cpu().numpy(), pose.init_rot.detach().cpu().numpy())
    xy = pose.xyth.detach().cpu().numpy()
    mid_p, mid_r = M.world_of(
        np.array([pose.stable]), np.array([float(xy[0])]), np.array([float(xy[1])]),
        np.array([float(xy[2])]), modes)
    mid = (mid_p[0], mid_r[0])
    go1, line1, dep1, carry1, place1, exit1, go2, re2, dep2, carry2, place2 = (_qs(p) if torch.is_tensor(p) else np.asarray(p) for p in pieces)
    steps = (
        ("go1", lambda: _sit_ok(robot, obj, go1, init[0], init[1], open_jaw, False)),
        ("line1", lambda: _sit_ok(robot, obj, line1, init[0], init[1], open_jaw, True)),
        ("carry1", lambda: _carry_ok(robot, obj, (dep1, carry1, place1), init[0], init[1], jaw1, open_jaw)),
        ("exit1", lambda: _sit_ok(robot, obj, exit1, mid[0], mid[1], open_jaw, True)),
        ("go2", lambda: _sit_ok(robot, obj, go2, mid[0], mid[1], open_jaw, False)),
        ("re2", lambda: _sit_ok(robot, obj, re2, mid[0], mid[1], open_jaw, True)),
        ("carry2", lambda: _carry_ok(robot, obj, (dep2, carry2, place2), mid[0], mid[1], jaw2, open_jaw)),
    )
    for name, fn in steps:
        reason = fn()
        if reason:
            print(f"  fail {name}: {reason}", flush=True)
            M.drop(robot, open_jaw)
            obj.detach_cdprim()
            return (False, name + ":" + reason) if return_reason else False
    return (True, "") if return_reason else True


def optimize_groups(obj, pair_id, pair, samples, steps=None, max_time=100):
    """Update warm, spread and cold in one Adam step.

    Each sample is one mid-pose with one trajectory (one g1,g2 pair).
    C, J_seq (λ_reg=0.5) and J_seq (λ_reg=0) are three copies with disjoint (ξ, Δ).
    samples fields: tag, x, y, th, stable, seed, pair_g, g1_idx, g2_idx.
      seed=None means no trajectory yet (cold start that failed init plan).
      pair_g=(g1,g2) used when seed is None.
    """
    global PAIR_ID
    PAIR_ID = pair_id
    scene = load_scene_t3(obj, pair)
    members = []
    for s in samples:
        pair_g = s.get("pair_g")
        for arm in ("C", "J0", "J"):
            members.append({
                "tag": s["tag"], "arm": arm,
                "pose": PoseOpt(
                    scene, s["seed"], s["x"], s["y"], s["th"], s["stable"],
                    s["g1_idx"], s["g2_idx"], pair_g=pair_g),
                "c0": None, "curve": [],
            })
    warm = next(m for m in members if m["tag"] == "warm0" and m["arm"] == "C")
    with torch.no_grad():
        _, length0, _, j_full, _, _ = warm["pose"].loss(0.0, reg=0.5)
        _, _, _, j_zero, _, _ = warm["pose"].loss(0.0, reg=0.0)
    wj = float(length0) / max(abs(float(j_full)), 1e-8)
    w0 = float(length0) / max(abs(float(j_zero)), 1e-8)
    print(f"wJ={wj:.4f} w0={w0:.4f}  warm C={float(length0):.4f}", flush=True)
    deltas0 = [d for m in members if m["pose"].traj_ok for d in m["pose"].deltas]
    opt = torch.optim.Adam([
        {"params": [m["pose"].xyth for m in members], "lr": LR_POSE},
        {"params": deltas0, "lr": LR_Q},
    ])
    nstep = STEPS if steps is None else int(steps)
    ctx = scene["ctx"]
    for step in range(nstep + 1):
        opt.zero_grad()
        for m in members:
            reg = 0.0 if m["arm"] == "J0" else 0.5
            w_j = w0 if m["arm"] == "J0" else (wj if m["arm"] == "J" else 0.0)
            loss, length, pen, jv, _, _ = m["pose"].loss(w_j, reg=reg)
            if step == 0:
                m["j0"] = float(jv.detach()) if jv is not None else 0.0
                m["pen0"] = float(pen.detach()) if m["pose"].traj_ok else None
            if m["pose"].traj_ok:
                val = float(length.detach())
                if m["c0"] is None:
                    m["c0"] = val
                m["curve"].append(val)
            loss.backward()
        if step == nstep:
            break
        opt.step()
        for m in members:
            m["pose"].clamp_and_relinearize()
            acquire_traj(m["pose"], ctx, scene["modes"], opt, max_time)
    rows = []
    for m in members:
        pose = m["pose"]
        ok = path_ok(pose, ctx, scene["modes"])
        c0, cK = m["c0"], m["curve"][-1] if m["curve"] else None
        _, _, pen, _, _, _ = pose.loss(0.0, need_j=False)
        xy = pose.xyth.detach().cpu().numpy()
        row = {
            "cond": m["tag"], "arm": m["arm"],
            "C_total_0": c0, "C_total_K": cK,
            "delta_C": None if c0 is None else c0 - cK,
            "exec": ok, "j_seq_0": m["j0"],
        }
        rows.append(row)
        print(f"{m['tag']}/{m['arm']} dC={row['delta_C']} exec={row['exec']} "
              f"pen {m.get('pen0')}->{float(pen):.3f} xy=({xy[0]:.3f},{xy[1]:.3f})", flush=True)
    return rows


def main(x0=None, y0=None, th0=None, weight=None, log=None, save=True, max_time=100, steps=None, grasps=None, check=False, seed_external=None):
    scene = load_scene(PAIR_ID)
    cache, pair, modes = scene["cache"], scene["pair"], scene["modes"]
    xs, ys, th = scene["grid"]
    ctx = scene["ctx"]
    robot = ctx["robot"]
    stable, xd, yd, td = M.decode([NODE], xs, ys, th)
    stable = int(stable[0])
    if x0 is None:
        x0, y0, th0 = float(xd[0]), float(yd[0]), float(td[0])
    pos, rot = M.world_of(np.array([stable]), np.array([x0]), np.array([y0]), np.array([th0]), modes)
    pos, rot = pos[0], rot[0]
    fg = {int(g) for g in cache["candidate_fg"][NODE]}
    g1_all = sorted(fg & {int(g) for g in pair["init_available_gids"]})
    g2_all = sorted(fg & {int(g) for g in pair["goal_available_gids"]})
    g1s, g2s = g1_all, g2_all
    if grasps is not None:
        g1s, g2s = [int(grasps[0])], [int(grasps[1])]
    weight_j = W_J if weight is None else float(weight)
    if log is None:
        log = Trace(LOG, CSV)
    log.write(f"pair {PAIR_ID} node {NODE} stable {stable} x={x0:.4f} y={y0:.4f} th={th0:.4f}")
    log.write(f"G1 {g1s}")
    log.write(f"G2 {g2s}")
    log.write(
        "waypoints: 4 free-space paths, 8 interior offsets. "
        "Mid-pose endpoints follow (x, y, theta) by a linear IK map. "
        f"cost = C_total + {W_PEN}*pen + {weight_j}*J_seq + {W_LIM}*lim. "
        "C_total = all 11 TCP segment lengths (4 curved + 7 linear).")
    if seed_external is not None:
        seed = seed_external
        robot.end_effector.release_all()
        g1s = [seed["g1"]]
        g2s = [seed["g2"]]
        log.write(f"using external seed g1={seed['g1']} g2={seed['g2']}")
    else:
        seed = plan_seed(ctx, g1s, g2s, pos, rot, max_time)
    if seed is None:
        log.write("plan fail")
        return {"plan": False, "x": x0, "y": y0, "theta": th0}
    robot.end_effector.release_all()
    log.write(
        f"planner seed g1={seed['g1']} g2={seed['g2']} "
        f"L {tcp_len(seed['go1']):.4f} {tcp_len(seed['carry1']):.4f} "
        f"{tcp_len(seed['go2']):.4f} {tcp_len(seed['carry2']):.4f}")

    pose = PoseOpt(scene, seed, x0, y0, th0, stable, g1_all, g2_all)
    xyth = pose.xyth
    opt = torch.optim.Adam([
        {"params": [xyth], "lr": LR_POSE},
        {"params": pose.deltas, "lr": LR_Q},
    ])

    nstep = STEPS if steps is None else int(steps)
    stored = []
    cuts = None
    c_total_curve = []  # C_total at each step
    c_total_0 = None
    j_seq_0 = None
    for step in range(nstep + 1):
        opt.zero_grad()
        loss, length, pen, jv, ends, pieces = pose.loss(weight_j)
        if step == 0:
            c_total_0 = float(length.detach())
            j_seq_0 = float(jv.detach())
            for name, term in (("L", length), ("pen", pen), ("J", jv)):
                g = torch.autograd.grad(term, xyth, retain_graph=True)[0].detach().cpu().numpy()
                log.write(f"d{name}/dpose x={g[0]:.4f} y={g[1]:.4f} th={g[2]:.4f}")
        c_total_curve.append(float(length.detach()))
        loss.backward()
        grad = xyth.grad.detach().cpu().numpy().copy()
        with torch.no_grad():
            err = 0.0
            for q, p in ends:
                fp, _, _ = D.tcp_pose(q.detach().view(1, 6))
                err += float((fp[0] - p.detach()).norm())
            rec = {
                "x": float(xyth[0]), "y": float(xyth[1]), "theta": float(xyth[2]),
                "L": float(length), "pen": float(pen), "J": float(jv),
                "end_err": err / len(ends), "cost": float(loss),
            }
        log.row(step, rec, grad)
        chunks = [p.detach().cpu().numpy().astype(np.float32) for p in pieces]
        if cuts is None:
            cuts = np.cumsum([0] + [len(c) for c in chunks])
        stored.append(np.concatenate(chunks, 0))
        if step == nstep:
            break
        opt.step()
        pose.clamp_and_relinearize()
    if save:
        np.savez(
            TRAJ,
            q=np.stack(stored),
            cuts=cuts,
            piece=np.array(["init", "init", "hold1", "hold1", "hold1", "mid", "mid", "mid", "hold2", "hold2", "hold2"]),
            rel1_pos=pose.rel1[0].detach().cpu().numpy(),
            rel1_rot=pose.rel1[1].detach().cpu().numpy(),
            rel2_pos=pose.rel2[0].detach().cpu().numpy(),
            rel2_rot=pose.rel2[1].detach().cpu().numpy(),
            init_pos=np.asarray(pair["init_pos"], np.float32),
            init_rot=np.asarray(pair["init_rotmat"], np.float32),
            goal_pos=np.asarray(pair["goal_pos"], np.float32),
            goal_rot=np.asarray(pair["goal_rotmat"], np.float32),
            stable=np.int32(stable),
        )
        log.write(f"traj {TRAJ}")
    log.write(f"done x={float(xyth[0]):.4f} y={float(xyth[1]):.4f} th={float(xyth[2]):.4f}")
    log.write(f"log {LOG}")
    rec["plan"] = True
    rec["g1"] = int(seed["g1"])
    rec["g2"] = int(seed["g2"])
    rec["c_total_0"] = c_total_0
    rec["c_total_K"] = c_total_curve[-1] if c_total_curve else None
    rec["c_total_curve"] = c_total_curve
    rec["j_seq_0"] = j_seq_0
    rec["seed"] = seed  # propagate for cold-start reuse
    rec["exec"] = None
    if check:
        rec["exec"] = path_ok(pose, ctx, modes)
        log.write(f"exec {'ok' if rec['exec'] else 'fail'}")
    return rec


if __name__ == "__main__":
    main()
