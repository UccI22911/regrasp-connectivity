#!/usr/bin/env python3
"""One-step ranking on the Table I setup.

100 start-goal pairs, the 20k-pose / 200-grasp / 60 deg graph that accepted
those pairs, and the Table I EBM. Every graph-feasible mid is ordered by
J^+, J_seq (lambda_reg=0.5), shared-grasp count, and random. Each order is
planned until the first success, at most 20 calls. A grasp pair is two
pick-and-place motions and one regrasp. After release the gripper retreats
along -z before the next collision check.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import fcntl
import gc
import os
import pickle
import sys
import tempfile

# Each object is a separate CPU planning process. Do not multiply that
# concurrency by the BLAS/OpenMP defaults inherited from the desktop session.
for _thread_variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_thread_variable] = "1"

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "response_letter", "extra_exp"))
import run_r21_rank_all as A
import run_r21_same as S
import run_r21_refine as F
import wrs.motion.motion_data as motd


def _extend_no_mesh(self, jv_list, toggle_mesh=True):
    """This run only tests whether a path exists. Skip the per-waypoint meshes.

    The library path with toggle_mesh=False reads an undefined ev_list while
    an object is held, so record the joints here.
    """
    jv_list = list(jv_list)
    self._jv_list += jv_list
    self._ev_list += [self.robot.get_ee_values()] * len(jv_list)
    self._mesh_list += [None] * len(jv_list)
    if self.robot.oiee_list:
        pose = [self.robot.oiee_list[-1].gl_pos, self.robot.oiee_list[-1].gl_rotmat]
        self._oiee_gl_pose_list += [pose] * len(jv_list)
    else:
        self._oiee_gl_pose_list += [None] * len(jv_list)


motd.MotionData.extend = _extend_no_mesh

G, C, T = F.G, F.C, F.T
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
GRAPH_DIR = os.path.join(PROJ, "extra_experimenets", "results", "discrete_graph_cache_datascale")
PAIR_DIR = os.path.join(PROJ, "extra_experimenets", "results", "tableI_one_step_pairs_n100")
OUT = os.path.join(HERE, "results", "r21_rank_table1_g200")
MAX_CALLS = 20
MAX_GRASP_PAIRS = 100
BATCH = 32
ORDERS = ("j", "jseq", "rand", "share")
X0, X1, Y0, Y1 = -0.45, 0.45, 0.10, 0.60
FIELDS = [
    "object", "pair_id", "n_cand",
    "j_ok1", "j_hit", "j_calls", "j_node", "j_share",
    "jseq_ok1", "jseq_hit", "jseq_calls", "jseq_node", "jseq_share",
    "rand_ok1", "rand_hit", "rand_calls", "rand_node", "rand_share",
    "share_ok1", "share_hit", "share_calls", "share_node", "share_sum",
]


def graph_file(obj):
    n = C.EXPECTED_N_STABLE[obj]
    return os.path.join(GRAPH_DIR, f"{obj}_g200_target20000_theta60_stable{n}_v2.pickle")


def grid_axes(metrics):
    res = float(metrics["grid_xy_resolution"])
    xs = np.arange(X0, X1 + 1e-8, res)
    ys = np.arange(Y0, Y1 + 1e-8, res)
    th = np.arange(0.0, 2 * np.pi - 1e-8, np.radians(float(metrics["grid_theta_resolution_deg"])))
    n = int(metrics["n_stable_poses"]) * len(xs) * len(ys) * len(th)
    if n != int(metrics["n_grid_nodes"]):
        raise RuntimeError(f"grid {n} != stored {metrics['n_grid_nodes']}")
    return xs, ys, th


def decode(idx, xs, ys, th):
    idx = np.asarray(idx, np.int64).copy()
    nt, ny, nx = len(th), len(ys), len(xs)
    it = idx % nt
    idx //= nt
    iy = idx % ny
    idx //= ny
    ix = idx % nx
    stable = idx // nx
    return stable, xs[ix], ys[iy], th[it]


def world_of(stable, x, y, theta, modes):
    pos = np.empty((len(stable), 3), np.float64)
    rot = np.empty((len(stable), 3, 3), np.float64)
    for k, s in enumerate(stable):
        base_pos, base_rot = modes[int(s)]
        c, sn = np.cos(theta[k]), np.sin(theta[k])
        rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
        rot[k] = rz @ np.asarray(base_rot, np.float64)
        pos[k] = (x[k], y[k], np.asarray(base_pos, np.float64)[2])
    return pos, rot


def mid_ids(pair, g2c):
    left, right = set(), set()
    for g in pair["init_available_gids"]:
        left.update(g2c.get(int(g), ()))
    for g in pair["goal_available_gids"]:
        right.update(g2c.get(int(g), ()))
    return np.array(sorted(left & right), np.int64)


def load_known(path):
    known = {}
    with open(str(path) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH)
        if os.path.isfile(path):
            with open(path, newline="") as f:
                for row in csv.DictReader(f):
                    known[(int(row["pair_id"]), int(row["node"]))] = int(row["ok"])
    return known


def remember(path, pid, node, ok):
    with open(str(path) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        new = not os.path.isfile(path) or os.path.getsize(path) == 0
        with open(path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["pair_id", "node", "ok"])
            if new:
                w.writeheader()
            w.writerow({"pair_id": pid, "node": int(node), "ok": int(ok)})
            f.flush()
            os.fsync(f.fileno())


def score_loss(planner, t_init, t_goal, planar, stables, balance=False):
    """J^+ when balance=False; J_seq = J^+ + 0.5 mean (Q_i-Q_{i+1})^2 when True."""
    out = np.empty(len(planar), np.float64)
    sk = np.asarray(stables, np.int64).reshape(-1, 1)
    init_9 = planner._transform_to_9d(t_init)
    goal_9 = planner._transform_to_9d(t_goal)
    for s in range(0, len(planar), BATCH):
        sl = slice(s, s + BATCH)
        pp = torch.from_numpy(np.asarray(planar[sl], np.float32).reshape(-1, 1, 3)).to(planner.device)
        with torch.no_grad():
            mid = planner._assemble_poses(pp, sk[sl])
            loss = planner._compute_batch_path_loss(
                init_9, goal_9, mid, balance_loss_flag=balance)
        out[sl] = loss.detach().cpu().numpy().reshape(-1)
    return out


def jaw_width(grasp, robot, closed):
    if not closed:
        return float(robot.end_effector.jaw_range[1])
    raw = grasp.ee_values
    if raw is None:
        return 0.0
    if isinstance(raw, (list, np.ndarray)):
        return float(raw[0]) if len(raw) else 0.0
    return float(raw)


def free_iks(robot, grasp, pos, rot, obj, jaw):
    pos = np.asarray(pos, np.float64).reshape(3)
    rot = np.asarray(rot, np.float64).reshape(3, 3)
    gpos = pos + rot @ np.asarray(grasp.ac_pos, np.float64).reshape(3)
    grot = rot @ np.asarray(grasp.ac_rotmat, np.float64).reshape(3, 3)
    obj.pos = pos
    obj.rotmat = rot
    robot.end_effector.grip_at_by_pose(
        jaw_center_pos=gpos, jaw_center_rotmat=grot, jaw_width=jaw)
    sols = robot.ik(gpos, grot, option="multiple")
    if sols is None:
        return []
    out = []
    for jnt in sols:
        robot.goto_given_conf(jnt_values=jnt, ee_values=jaw)
        if not arm_hits(robot, obj):
            out.append(np.asarray(jnt, np.float64).copy())
    return out


def arm_hits(robot, obj):
    """Object against the arm only. The gripper is allowed to touch it."""
    gripper = list(robot.cc.dynamic_ext_list)
    robot.cc.disable_extcd_by_id_list(id_list=gripper, type="from")
    hit = robot.is_collided(obstacle_list=[obj])
    robot.cc.enable_extcd_by_id_list(id_list=gripper, type="from")
    return hit


# Arm straight up and behind the table. The old ready pose sits inside the
# placement area, so it collides with the object before RRT starts.
READY = np.zeros(6)
DOWN = np.array([0.0, 0.0, -1.0])
UP = np.array([0.0, 0.0, 1.0])
LINE = 0.07
RETREATS = (0.07, 0.08, 0.09, 0.10, 0.11, 0.12)
_libc = ctypes.CDLL("libc.so.6")


def _trim(pp, collect=True):
    planner = pp.rrtc_planner
    planner.roadmap.clear()
    planner.roadmap_start.clear()
    planner.roadmap_goal.clear()
    if collect:
        gc.collect()
    _libc.malloc_trim(0)
    from r21_native_memory import checkpoint_memory
    checkpoint_memory()


def plan_rrt(pp, start, goal, obstacles, seed, jaw=None):
    C.set_seed(seed)
    if jaw is not None:
        pp.robot.change_ee_values(jaw)
    mot = pp.rrtc_planner.plan(
        start_conf=start,
        goal_conf=goal,
        obstacle_list=obstacles,
        ext_dist=0.1,
        max_time=15.0,
        smoothing_n_iter=20,
    )
    return mot is not None


def shift_table(robot, dz):
    """Move the table collision box. Its top is z=0; dz=-0.05 puts the top at z=-0.05."""
    from panda3d.core import Point3
    body = robot.cc.cce_dict[robot.body.lnk_list[0].uuid]
    for child in body.tfd_cdprim.getChildren():
        node = child.node()
        if not node.isCollisionNode():
            continue
        for i in range(node.getNumSolids()):
            solid = node.modifySolid(i)
            center = solid.getCenter()
            if center.getZ() < -0.1:
                solid.setCenter(Point3(center.getX(), center.getY(), center.getZ() + dz))


def drop(robot, open_jaw):
    ee = robot.end_effector
    if ee.oiee_list:
        robot.release(ee.oiee_list[-1].cmodel, jaw_width=open_jaw)


def at_pose(obj_cm, pose):
    obj_cm.pos = np.asarray(pose[0], np.float64)
    obj_cm.rotmat = np.asarray(pose[1], np.float64)
    return obj_cm


def gripper_on_obj(robot, obj):
    robot.is_collided(obstacle_list=[obj])
    handler = robot.cc.cd_handler
    for i in range(handler.getNumEntries()):
        e = handler.getEntry(i)
        text = e.getFromNodePath().getName() + e.getIntoNodePath().getName()
        if "wg_v3" in text and "collision_model" in text:
            return True
    return False


def retreat_distance(pp, obj, goal, open_jaw):
    """Shortest gripper-z backup in 7–12 cm whose gripper collision primitive clears the object."""
    robot = pp.robot
    for dist in RETREATS:
        linear = pp.gen_linear_approach_to_given_conf(
            goal_jnt_values=goal, direction=None, distance=dist,
            ee_values=open_jaw, obstacle_list=[])
        if linear is None:
            continue
        robot.goto_given_conf(
            jnt_values=np.asarray(linear.jv_list[0], np.float64), ee_values=open_jaw)
        if not gripper_on_obj(robot, obj):
            return dist
    return None


def plan_approach(pp, obj_cm, pose, start, goal, open_jaw, seed):
    """RRT to a gripper-z line, then straight in with the jaw open.

    The line is the shortest of 7–12 cm that clears the gripper collision
    primitive from the object. The object is ignored on the line and checked,
    gripper included, on the RRT.
    """
    C.set_seed(seed)
    obj = at_pose(obj_cm, pose)
    robot = pp.robot
    gripper = list(robot.cc.dynamic_ext_list)
    dist = retreat_distance(pp, obj, goal, open_jaw)
    if dist is None:
        _trim(pp, collect=False)
        return None
    robot.cc.disable_extcd_by_id_list(id_list=gripper, type="from")
    mot = pp.gen_approach_to_given_conf(
        goal_jnt_values=goal,
        start_jnt_values=start,
        linear_direction=None,
        linear_distance=dist,
        ee_values=open_jaw,
        obstacle_list=[],
        object_list=[obj],
        use_rrt=True,
    )
    robot.cc.enable_extcd_by_id_list(id_list=gripper, type="from")
    _trim(pp, collect=False)
    return mot


def plan_carry(pp, obj_cm, pose, j_from, j_to, jaw, open_jaw, seed):
    """Close, lift 7 cm in world z, RRT, and lower 7 cm in world z while holding.

    The table box is lowered by 5 cm so resting contact is not a collision.
    The jaw stays closed; ee values are not changed while the object is held.
    """
    C.set_seed(seed)
    robot = pp.robot
    drop(robot, open_jaw)
    held = at_pose(obj_cm, pose)
    robot.goto_given_conf(jnt_values=j_from, ee_values=jaw)
    robot.hold(held, jaw_width=jaw)
    shift_table(robot, -0.05)
    mot = pp.gen_depart_approach_with_given_conf(
        start_jnt_values=j_from,
        end_jnt_values=j_to,
        depart_direction=UP,
        depart_distance=LINE,
        depart_ee_values=None,
        approach_direction=DOWN,
        approach_distance=LINE,
        approach_ee_values=None,
        obstacle_list=[],
        use_rrt=True,
    )
    shift_table(robot, 0.05)
    if mot is None:
        drop(robot, open_jaw)
    _trim(pp, collect=False)
    return mot is not None


def plan_release(pp, jnt, open_jaw):
    """Open the jaw. The leg ends at the place pose."""
    drop(pp.robot, open_jaw)
    return jnt


def depart_after_release(pp, obj_cm, pose, jnt, open_jaw):
    """After release, back off along gripper -z before the next RRT.

    The line does not check the gripper against the object. The shortest
    distance in 7-12 cm whose gripper collision primitive is clear is kept.
    """
    obj = at_pose(obj_cm, pose)
    robot = pp.robot
    for dist in RETREATS:
        mot = pp.gen_linear_depart_from_given_conf(
            start_jnt_values=jnt, direction=None, distance=dist,
            ee_values=open_jaw, obstacle_list=[])
        if mot is None:
            continue
        end = np.asarray(mot.jv_list[-1], np.float64)
        robot.goto_given_conf(jnt_values=end, ee_values=open_jaw)
        if not gripper_on_obj(robot, obj):
            return end
    return None


def _jkey(jnt):
    return np.asarray(jnt, np.float64).tobytes()


def init_iks(ctx, g1):
    """IKs for grasp g1 at the pair's init pose. Shared by every mid."""
    bag = ctx["ik_init"]
    if g1 not in bag:
        robot, obj = ctx["robot"], ctx["obj_cm"]
        pair = ctx["pair"]
        ga = ctx["grasp_list"]._grasp_list[g1]
        jaw = jaw_width(ga, robot, True)
        open_jaw = jaw_width(ga, robot, False)
        sols = free_iks(robot, ga, pair["init_pos"], pair["init_rotmat"], obj, jaw)
        bag[g1] = [j for j in sols if conf_free(
            robot, j, pair["init_pos"], pair["init_rotmat"], obj, open_jaw)]
    return bag[g1]


def goal_iks(ctx, g2):
    """IKs for grasp g2 at the pair's goal pose. Shared by every mid."""
    bag = ctx["ik_goal"]
    if g2 not in bag:
        robot, obj = ctx["robot"], ctx["obj_cm"]
        pair = ctx["pair"]
        gb = ctx["grasp_list"]._grasp_list[g2]
        jaw = jaw_width(gb, robot, True)
        bag[g2] = free_iks(robot, gb, pair["goal_pos"], pair["goal_rotmat"], obj, jaw)
    return bag[g2]


def leg1_ok(ctx, g1, ja, open_jaw, seed):
    """Approach from home to this init IK. Failed grasps are not retried."""
    key = (g1, _jkey(ja))
    bag = ctx["leg1"]
    if key not in bag:
        pair = ctx["pair"]
        drop(ctx["robot"], open_jaw)
        bag[key] = plan_approach(
            ctx["pp"], ctx["obj_cm"],
            (pair["init_pos"], pair["init_rotmat"]),
            READY, ja, open_jaw, seed) is not None
    return bag[key]


def plan_mid(ctx, s1, s2, pos, rot, seed):
    """Pick at init, place at mid, regrasp, then place at the goal.

    The init approach depends only on the start pose and g1, so it is planned
    once per pair and reused for every goal grasp and every mid.
    At most MAX_GRASP_PAIRS (g1,g2) pairs are tried, in index order.
    """
    pp, robot, obj = ctx["pp"], ctx["robot"], ctx["obj_cm"]
    grasps = ctx["grasp_list"]
    init = (ctx["pair"]["init_pos"], ctx["pair"]["init_rotmat"])
    mid = (pos, rot)
    open_jaw = jaw_width(grasps._grasp_list[s1[0]], robot, False)
    tried = 0
    for g1 in s1:
        ik_init = init_iks(ctx, g1)
        if not ik_init:
            continue
        ga = grasps._grasp_list[g1]
        jaw_a = jaw_width(ga, robot, True)
        ik_mid_a = free_iks(robot, ga, pos, rot, obj, jaw_a)
        ik_mid_a = [j for j in ik_mid_a if conf_free(robot, j, pos, rot, obj, open_jaw)]
        if not ik_mid_a:
            continue
        # Carry from the init grasp to this mid does not depend on g2.
        carried = {}
        for g2 in s2:
            tried += 1
            if tried > MAX_GRASP_PAIRS:
                drop(robot, open_jaw)
                return False
            gb = grasps._grasp_list[g2]
            jaw_b = jaw_width(gb, robot, True)
            ik_goal = goal_iks(ctx, g2)
            ik_mid_b = free_iks(robot, gb, pos, rot, obj, jaw_b)
            ik_mid_b = [j for j in ik_mid_b if conf_free(robot, j, pos, rot, obj, open_jaw)]
            if not (ik_mid_b and ik_goal):
                continue
            for ja in ik_init:
                if not leg1_ok(ctx, g1, ja, open_jaw, seed):
                    continue
                for jb in ik_mid_a:
                    key = (_jkey(ja), _jkey(jb))
                    if key not in carried:
                        carried[key] = plan_carry(
                            pp, obj, init, ja, jb, jaw_a, open_jaw, seed)
                    if not carried[key]:
                        continue
                    left = plan_release(pp, jb, open_jaw)
                    left = depart_after_release(pp, obj, mid, left, open_jaw)
                    if left is None:
                        continue
                    for jc in ik_mid_b:
                        if plan_approach(pp, obj, mid, left, jc, open_jaw, seed) is None:
                            continue
                        for jd in ik_goal:
                            if not plan_carry(pp, obj, mid, jc, jd, jaw_b, open_jaw, seed):
                                continue
                            if plan_release(pp, jd, open_jaw) is not None:
                                return True
    drop(robot, open_jaw)
    return False


def obj_at(obj_cm, pose):
    return at_pose(obj_cm, pose)


def conf_free(robot, jnt, pos, rot, obj, jaw):
    obj.pos = np.asarray(pos, np.float64)
    obj.rotmat = np.asarray(rot, np.float64)
    robot.goto_given_conf(jnt_values=jnt, ee_values=jaw)
    return not arm_hits(robot, obj)


def plan_node(ctx, pid, node, pos, rot, init_g, goal_g):
    key = (pid, int(node))
    known = ctx["known"]
    if key in known:
        return known[key]
    fg = {int(g) for g in ctx["candidate_fg"][int(node)]}
    s1, s2 = sorted(fg & init_g), sorted(fg & goal_g)
    ok = 0
    if s1 and s2:
        ok = int(plan_mid(ctx, s1, s2, pos, rot, ctx["seed"] + pid))
    known[key] = ok
    remember(ctx["cache"], pid, node, ok)
    _trim(ctx["pp"])
    return ok


def walk(order, share_of, poses, pid, ctx, init_g, goal_g):
    calls, hit, chosen = 0, 0, int(order[0])
    for node in order[:MAX_CALLS]:
        calls += 1
        chosen = int(node)
        pos, rot = poses[int(node)]
        if plan_node(ctx, pid, node, pos, rot, init_g, goal_g):
            hit = 1
            break
    first = int(order[0])
    pos, rot = poses[first]
    ok1 = plan_node(ctx, pid, first, pos, rot, init_g, goal_g)
    return ok1, hit, calls, chosen, int(share_of[first])


def load_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_row(row, path):
    # Atomic replacement protects readers, and a separate short-lived lock
    # protects concurrent query workers' whole read/merge/replace transaction.
    with open(str(path) + ".lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        rows = [r for r in load_rows(path) if int(r["pair_id"]) != int(row["pair_id"])]
        rows.append({k: row.get(k, "") for k in FIELDS})
        rows.sort(key=lambda r: int(r["pair_id"]))
        parent = os.path.dirname(os.path.abspath(path))
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", newline="", dir=parent,
                                             prefix=os.path.basename(path) + ".",
                                             suffix=".tmp", delete=False) as f:
                temporary = f.name
                w = csv.DictWriter(f, fieldnames=FIELDS)
                w.writeheader()
                w.writerows(rows)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temporary, path)
            temporary = None
            directory = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if temporary is not None:
                os.unlink(temporary)


def done_ids(path):
    done = set()
    for r in load_rows(path):
        if all(r.get(name + "_calls") for name in ORDERS):
            done.add(int(r["pair_id"]))
    return done


def run_object(obj, args, device):
    """Legacy writers exclude query workers until their current run finishes."""
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"{obj}.worker.lock"), "a") as lock:
        try:
            mode = fcntl.LOCK_SH if getattr(args, "query_worker", False) else fcntl.LOCK_EX
            fcntl.flock(lock, mode | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"[table1 {obj}] another worker holds the object lock; exiting", flush=True)
            return False
        _run_object_locked(obj, args, device)
    return True


def iter_queries(obj, args, pairs, csv_path):
    """Dynamically claim queries, holding the query lock across planning/save.

    A shared object lock is already held by query-mode callers. Legacy callers
    keep their original ordered enumeration and exclusive object ownership.
    """
    if not getattr(args, "query_worker", False):
        yield from enumerate(pairs)
        return
    for pid, pair in enumerate(pairs):
        if pid in done_ids(csv_path):
            continue
        with open(os.path.join(args.out, f"{obj}.query_{pid}.lock"), "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            # Another worker may have completed it since our unlocked scan.
            if pid not in done_ids(csv_path):
                yield pid, pair


def _run_object_locked(obj, args, device):
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"{obj}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path + ".lock", "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not os.path.isfile(csv_path):
                with open(csv_path, "w", newline="") as f:
                    csv.DictWriter(f, fieldnames=FIELDS).writeheader()
                    f.flush()
                    os.fsync(f.fileno())
    with open(os.path.join(PAIR_DIR, f"{obj}_pose_pairs.pickle"), "rb") as f:
        pairs = pickle.load(f)[:args.n_pairs]
    with open(graph_file(obj), "rb") as f:
        cache = pickle.load(f)
    xs, ys, th = grid_axes(cache["metrics"])
    obj_cm, fs_ref = C.setup_object_env(obj)
    if len(fs_ref._poses) != int(cache["metrics"]["n_stable_poses"]):
        raise RuntimeError(f"{obj}: fs {len(fs_ref._poses)} != graph {cache['metrics']['n_stable_poses']}")
    graph_modes = [(np.array(p, np.float64).copy(), np.array(r, np.float64).copy()) for p, r in fs_ref._poses]
    if obj == "cracker_box":
        pos, rot, stable = S.load_nodes(obj)[1:4]
        fs_ref._poses = A.train_modes(pos, rot, stable)
    grasp_list = C.load_grasp_candidates(obj, top_n=200, grasp_role="table_I_known")
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm = T._load_nll_ebm(T._nll_tableI_ckpt(obj), obj, device)
    planner = C.get_cost_mode_planner_class()(
        ebm_model=ebm, shared_grasp_threshold=0.0, fs_reference_poses=fs_ref,
        grasp_list=grasp_list, device=device, cost_mode="Jseq",
        use_ee_value=C.use_ee_value_for_object(obj),
        path_loss_mode="pairwise_sum", skeleton_mode="random",
    )
    ctx = {
        "planner": planner, "pp": G.PickPlacePlanner(reasoner._robot),
        "robot": reasoner._robot, "obj_cm": obj_cm, "grasp_list": grasp_list,
        "candidate_fg": cache["candidate_fg"], "known": load_known(os.path.join(args.out, f"{obj}_plans.csv")),
        "cache": os.path.join(args.out, f"{obj}_plans.csv"), "seed": args.seed, "pair": None,
        "ik_init": {}, "ik_goal": {}, "leg1": {},
    }
    finished = done_ids(csv_path)
    g2c = cache["grasp_to_candidates"]
    n_new = 0
    for pid, pair in iter_queries(obj, args, pairs, csv_path):
        if pid in finished:
            continue
        ctx["pair"] = pair
        ctx["ik_init"] = {}
        ctx["ik_goal"] = {}
        ctx["leg1"] = {}
        ids = mid_ids(pair, g2c)
        if len(ids) == 0:
            raise RuntimeError(f"{obj} pair {pid}: no graph mid")
        stable, x, y, theta = decode(ids, xs, ys, th)
        pos, rot = world_of(stable, x, y, theta, graph_modes)
        planar = S.planar_of(pos, rot, stable, fs_ref)
        t_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        t_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
        j_energy = score_loss(planner, t_init, t_goal, planar, stable, balance=False)
        jseq_energy = score_loss(planner, t_init, t_goal, planar, stable, balance=True)
        init_g = {int(g) for g in pair["init_available_gids"]}
        goal_g = {int(g) for g in pair["goal_available_gids"]}
        share = np.empty(len(ids), np.int64)
        poses = {}
        share_of = {}
        for k, node in enumerate(ids):
            fg = {int(g) for g in cache["candidate_fg"][int(node)]}
            share[k] = len(fg & init_g) + len(fg & goal_g)
            poses[int(node)] = (pos[k], rot[k])
            share_of[int(node)] = int(share[k])
        orders = {
            "j": ids[np.lexsort((ids, j_energy))],
            "jseq": ids[np.lexsort((ids, jseq_energy))],
            "share": ids[np.lexsort((ids, -share))],
            "rand": ids[np.random.RandomState(args.seed + pid).permutation(len(ids))],
        }
        row = {"object": obj, "pair_id": pid, "n_cand": int(len(ids))}
        for name in ORDERS:
            ok1, hit, calls, node, sh = walk(
                orders[name], share_of, poses, pid, ctx, init_g, goal_g)
            row[f"{name}_ok1"] = ok1
            row[f"{name}_hit"] = hit
            row[f"{name}_calls"] = calls
            row[f"{name}_node"] = node
            if name == "share":
                row["share_sum"] = sh
            else:
                row[f"{name}_share"] = sh
            save_row(row, csv_path)
            print(f"[table1 {obj}] pair {pid} {name} {ok1}/{calls}", flush=True)
        finished.add(pid)
        n_new += 1
        if getattr(args, "query_worker", False):
            finished = done_ids(csv_path)
        if args.max_new and n_new >= args.max_new and any(k not in finished for k in range(len(pairs))):
            print(f"[table1 {obj}] recycle after {n_new} pairs", flush=True)
            C.cleanup(planner, robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list, cache)
            return
    # Exhausting the claimable queries can mean other workers still own them.
    # Only the complete object's result is allowed to set the shared marker.
    if not getattr(args, "query_worker", False) or all(
            k in done_ids(csv_path) for k in range(len(pairs))):
        open(os.path.join(args.out, f"{obj}.done"), "w").close()
    C.cleanup(planner, robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list, cache)


def main():
    from r21_native_memory import configure_headless_memory, record_runtime
    configure_headless_memory()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    p = argparse.ArgumentParser()
    p.add_argument("--objects", default="bottle,mug,bunny_lowpoly,big_screwer,cracker_box,pitcher,chips_can,power_drill")
    p.add_argument("--n_pairs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=OUT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max_new", type=int, default=8)
    p.add_argument("--query-worker", action="store_true",
                   help="Claim independent queries; wait for legacy object writers to finish")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    record_runtime(args.out)
    sys.path.insert(0, G.PLANNER)
    sys.modules.pop("mid_pose_traj_optimization", None)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for obj in [s for s in args.objects.split(",") if s]:
        if not os.path.isfile(os.path.join(args.out, f"{obj}.done")):
            run_object(obj, args, device)
            return


if __name__ == "__main__":
    main()
