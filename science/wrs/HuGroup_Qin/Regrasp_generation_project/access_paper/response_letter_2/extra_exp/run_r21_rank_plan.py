#!/usr/bin/env python3
"""R2-1: does the J_seq ranking help a costly downstream planner?

Candidates are Table I grid mid poses (0.05 m / 60 deg, all stable modes) whose
two edges both have an analytical shared grasp. The graph gives no order among
them. Each candidate is planned once with the real pick-and-place planner
(approach/depart + RRT), one fixed grasp per leg (lowest EBM energy among the
analytical shared grasps). Path length is the end-effector polyline length of
the planned motion. The budget curves are computed offline from the csv.
"""
from __future__ import annotations

import argparse
import copy
import csv
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXTRA = os.path.join(PROJ, "extra_experimenets")
PLANNER = os.path.join(PROJ, "experiments", "exp2_transfer_pose", "mid_pose_traj_opt")
for _p in ("/home/lqin/Desktop/wrs", EXTRA, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _common as C
import run_extended_8object_tables as T
import run_pool_sweep as P
import paper_one_step_support as R

from wrs.manipulation.pick_place import PickPlacePlanner

import builtins
from panda3d.core import NodePath


class _Base:
    render = NodePath("render")

    def destroy(self):
        pass


builtins.base = _Base()

OUT = os.path.join(HERE, "results", "r21")
XS = np.arange(-0.45, 0.45 + 1e-8, 0.05)
YS = np.arange(0.10, 0.60 + 1e-8, 0.05)
THS = np.radians(np.arange(0, 360, 60))
FIELDS = [
    "object", "pair_id", "cand", "stable", "x", "y", "theta", "j05", "j0",
    "gid1", "gid2", "ok", "l_ee", "l_jnt", "t_plan",
]


def grid_rows(n_stable):
    return np.array(
        [(s, x, y, t) for s in range(n_stable) for x in XS for y in YS for t in THS]
    )


def row_pose(fs_ref, row):
    base_pos, base_rot = fs_ref._poses[int(row[0])]
    pos = np.array([row[1], row[2], base_pos[2]])
    rot = P.rm.rotmat_from_euler(0.0, 0.0, float(row[3])) @ base_rot
    return pos, rot


def _dump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(obj, f)
    os.replace(tmp, path)


def grid_feasible(obj, rows, fs_ref, grasp_list, reasoner, obj_cm, gids, path):
    partial = path + ".partial"
    if os.path.isfile(path):
        with open(path, "rb") as f:
            return pickle.load(f)
    feas = []
    if os.path.isfile(partial):
        with open(partial, "rb") as f:
            feas = pickle.load(f)
        print(f"  [{obj} grid] resume {len(feas)}/{len(rows)}", flush=True)
    t0 = time.time()
    for i, row in enumerate(rows[len(feas):], len(feas)):
        pos, rot = row_pose(fs_ref, row)
        feas.append(P.pose_feas(pos, rot, grasp_list, reasoner, obj_cm, gids))
        if (i + 1) % 500 == 0:
            _dump(partial, feas)
            print(f"  [{obj} grid] {i+1}/{len(rows)} {time.time()-t0:.0f}s", flush=True)
    _dump(path, feas)
    if os.path.isfile(partial):
        os.remove(partial)
    return feas


def pair_energy(planner, a, b):
    e = planner._compute_segment_energies(a[:3, 3], a[:3, :3], b[:3, 3], b[:3, :3])
    return np.asarray(e, dtype=np.float64).reshape(-1)


def pick_gid(energy, shared):
    shared = sorted(shared)
    return shared[int(np.argmin(energy[shared]))]


def lengths(robot, jvs):
    q = np.asarray(jvs, dtype=np.float64)
    pos = np.array([robot.fk(jnt_values=v)[0] for v in q])
    return (
        float(np.linalg.norm(np.diff(pos, axis=0), axis=1).sum()),
        float(np.linalg.norm(np.diff(q, axis=0), axis=1).sum()),
    )


def exec_time(jvs):
    """TOPPRA duration (s) of one pick-and-place joint path."""
    import math
    import toppra as ta
    import toppra.constraint as constraint
    import toppra.algorithm as algo

    path = []
    for q in jvs:
        q = np.asarray(q, float)
        if not path or not np.allclose(q, path[-1]):
            path.append(q)
    if len(path) < 2:
        return 0.0
    n = path[0].size
    vmax = np.full(n, math.pi * 2 / 3)
    amax = np.full(n, math.pi)
    step = [float(np.max(np.abs(path[i + 1] - path[i]) / vmax)) for i in range(len(path) - 1)]
    grid = np.cumsum([0.0] + step)
    traj = algo.TOPPRA(
        [constraint.JointVelocityConstraint(vmax), constraint.JointAccelerationConstraint(amax)],
        ta.SplineInterpolator(grid, np.asarray(path)),
    ).compute_trajectory()
    return float(traj.duration)


def plan_leg(pp, robot, obj_cm, grasp_list, gid, pa, pb):
    obj = obj_cm.copy()
    obj.pos, obj.rotmat = pa
    mot = pp.gen_pick_and_place(
        obj_cmodel=obj,
        grasp_collection=P.subset_grasps(grasp_list, [gid]),
        goal_pose_list=[[pb[0], pb[1]]],
        reason_grasps=False, use_rrt=True, linear_granularity=0.02,
        obstacle_list=[],
    )
    if mot is None:
        return None
    ee, jq = lengths(robot, mot.jv_list)
    return ee, jq, exec_time(mot.jv_list)


def done_keys(path):
    if not os.path.isfile(path):
        return set()
    with open(path, newline="") as f:
        return {(int(r["pair_id"]), int(r["cand"])) for r in csv.DictReader(f)}


def run_object(obj, args, device):
    os.makedirs(OUT, exist_ok=True)
    csv_path = os.path.join(OUT, f"{obj}.csv")
    pairs = T._load_tableI_pairs(obj, args)[:args.n_pairs]
    use_ee = C.use_ee_value_for_object(obj)
    obj_cm, fs_ref = C.setup_object_env(obj)
    grasp_list = C.load_grasp_candidates(obj, top_n=200, grasp_role="table_I_known")
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm = T._load_nll_ebm(T._nll_tableI_ckpt(obj), obj, device)
    h = T._nll_tableI_h(obj)
    Planner = C.get_cost_mode_planner_class()
    planners = {
        m: Planner(
            ebm_model=ebm, shared_grasp_threshold=h, fs_reference_poses=fs_ref,
            grasp_list=grasp_list, device=device, cost_mode=m, use_ee_value=use_ee,
        )
        for m in ("Jseq", "Jseq_plus")
    }
    rows = grid_rows(len(fs_ref._poses))
    gids = sorted({g for p in pairs for g in p["init_available_gids"] + p["goal_available_gids"]})
    feas = grid_feasible(
        obj, rows, fs_ref, grasp_list, reasoner, obj_cm, gids,
        os.path.join(OUT, f"{obj}_grid_n{args.n_pairs}.pickle"),
    )
    done = done_keys(csv_path)
    if not os.path.isfile(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    pp = PickPlacePlanner(reasoner._robot)
    for pid, pair in enumerate(pairs):
        ia, ga = set(pair["init_available_gids"]), set(pair["goal_available_gids"])
        cands = [i for i in range(len(rows)) if feas[i] & ia and feas[i] & ga]
        rng = np.random.RandomState(args.seed + pid)
        if len(cands) > args.max_cands:
            cands = sorted(rng.choice(cands, args.max_cands, replace=False).tolist())
        if not cands:
            print(f"  [{obj}] pair {pid}: no grid candidate", flush=True)
            continue
        T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
        planar = rows[cands][:, 1:4].astype(np.float32).reshape(-1, 1, 3)
        skel = rows[cands][:, 0].astype(int).reshape(-1, 1)
        j05 = R.plus_scores(planners["Jseq"], T_init, T_goal, planar, skel)
        j0 = R.plus_scores(planners["Jseq_plus"], T_init, T_goal, planar, skel)
        for k, ci in enumerate(cands):
            if (pid, ci) in done:
                continue
            pos, rot = row_pose(fs_ref, rows[ci])
            T_mid = C.make_T(pos, rot)
            g1 = pick_gid(pair_energy(planners["Jseq"], T_init, T_mid), feas[ci] & ia)
            g2 = pick_gid(pair_energy(planners["Jseq"], T_mid, T_goal), feas[ci] & ga)
            C.set_seed(args.seed + pid)
            t0 = time.perf_counter()
            leg1 = plan_leg(pp, reasoner._robot, obj_cm, grasp_list, g1,
                            (pair["init_pos"], pair["init_rotmat"]), (pos, rot))
            leg2 = None
            if leg1 is not None:
                leg2 = plan_leg(pp, reasoner._robot, obj_cm, grasp_list, g2,
                                (pos, rot), (pair["goal_pos"], pair["goal_rotmat"]))
            dt = time.perf_counter() - t0
            ok = leg1 is not None and leg2 is not None
            row = {
                "object": obj, "pair_id": pid, "cand": ci,
                "stable": int(rows[ci][0]), "x": rows[ci][1], "y": rows[ci][2],
                "theta": rows[ci][3], "j05": float(j05[k]), "j0": float(j0[k]),
                "gid1": g1, "gid2": g2, "ok": int(ok),
                "l_ee": round(leg1[0] + leg2[0], 5) if ok else "",
                "l_jnt": round(leg1[1] + leg2[1], 5) if ok else "",
                "t_plan": round(dt, 3),
            }
            C.append_csv_row(row, FIELDS, csv_path)
            print(f"  [R2-1 {obj}] pair {pid} cand {k+1}/{len(cands)} ok={int(ok)} t={dt:.1f}s", flush=True)
    C.cleanup(planners, robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", default=",".join(R.OBJS))
    p.add_argument("--n_pairs", type=int, default=30)
    p.add_argument("--max_cands", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tableI_pair_dir", default=R.PAIR_DIR)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    sys.path.insert(0, PLANNER)
    sys.modules.pop("mid_pose_traj_optimization", None)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for obj in [s for s in args.objects.split(",") if s]:
        run_object(obj, args, device)


if __name__ == "__main__":
    main()
