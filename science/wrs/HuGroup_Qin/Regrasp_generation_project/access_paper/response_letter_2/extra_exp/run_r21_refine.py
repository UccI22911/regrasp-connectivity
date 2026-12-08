#!/usr/bin/env python3
"""R2-1 / R2-5: refine graph-feasible grid nodes with the J_seq gradient, then plan.

The nodes and their planning results come from results/r21 (run_r21_rank_plan.py).
Three arms per node, all planned with the same PickPlacePlanner:
  refine : 10 normalized J_seq gradient steps (no noise), stable mode fixed,
           displacement clipped to half a grid cell; the lowest-J_seq iterate is kept.
  rand   : the same xy distance and |dtheta| as refine, random direction.
  reseed : the node itself, planned with another seed (RRT noise floor).
After a move the shared grasps are recomputed analytically; none means failure.
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_r21_rank_plan as G

C, T, P, R = G.C, G.T, G.P, G.R

OUT = os.path.join(HERE, "results", "r21_refine")
STEP = np.array([0.0025, 0.0025, 0.05], np.float32)
LIM = np.array([0.025, 0.025, np.radians(30.0)], np.float32)
X_LIM = (-0.45, 0.45)
Y_LIM = (0.10, 0.60)
RESEED = 10007
FIELDS = [
    "object", "pair_id", "cand", "arm", "ok0", "stable", "x", "y", "theta",
    "dx", "dy", "dth", "j0", "j1", "n1", "n2", "gid1", "gid2", "ok", "l_ee", "t_plan",
]


def refine(planner, init_9, goal_9, planar0, skel, steps):
    p0 = torch.tensor(planar0, dtype=torch.float32, device=planner.device).view(-1, 1, 3)
    step = p0.new_tensor(STEP)
    lim = p0.new_tensor(LIM)
    p = p0.clone()
    best = p0.clone()
    best_j = torch.full((p0.shape[0],), float("inf"), device=p0.device)
    for k in range(steps + 1):
        p.requires_grad_(True)
        j = planner._compute_batch_path_loss(init_9, goal_9, planner._assemble_poses(p, skel)).view(-1)
        with torch.no_grad():
            better = j < best_j
            best[better] = p[better].detach()
            best_j[better] = j[better]
        if k == steps:
            break
        g, = torch.autograd.grad(j.sum(), p)
        with torch.no_grad():
            gs = g * step
            p = p.detach() - step * gs / gs.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            p = p0 + torch.maximum(torch.minimum(p - p0, lim), -lim)
            p[..., 0].clamp_(*X_LIM)
            p[..., 1].clamp_(*Y_LIM)
    return best.view(-1, 3).cpu().numpy().astype(np.float64)


def rand_move(planar0, refined, rng):
    d = refined - planar0
    r = np.linalg.norm(d[:, :2], axis=1)
    phi = rng.uniform(0.0, 2 * np.pi, len(d))
    out = planar0.copy()
    out[:, 0] = np.clip(planar0[:, 0] + r * np.cos(phi), *X_LIM)
    out[:, 1] = np.clip(planar0[:, 1] + r * np.sin(phi), *Y_LIM)
    out[:, 2] = planar0[:, 2] + rng.choice([-1.0, 1.0], len(d)) * np.abs(d[:, 2])
    return out


def done_keys(path):
    if not os.path.isfile(path):
        return set()
    with open(path, "rb") as f:
        data = f.read()
    cut = data.rfind(b"\n") + 1
    if cut != len(data):
        with open(path, "wb") as f:
            f.write(data[:cut])
    with open(path, newline="") as f:
        return {(int(r["pair_id"]), int(r["cand"]), r["arm"]) for r in csv.DictReader(f)}


def plan_pair(pp, robot, obj_cm, grasp_list, pair, g1, g2, pos, rot):
    t0 = time.perf_counter()
    leg1 = G.plan_leg(pp, robot, obj_cm, grasp_list, g1,
                      (pair["init_pos"], pair["init_rotmat"]), (pos, rot))
    leg2 = None
    if leg1 is not None:
        leg2 = G.plan_leg(pp, robot, obj_cm, grasp_list, g2,
                          (pos, rot), (pair["goal_pos"], pair["goal_rotmat"]))
    ok = leg1 is not None and leg2 is not None
    return ok, (round(leg1[0] + leg2[0], 5) if ok else ""), round(time.perf_counter() - t0, 3)


def run_object(obj, args, device):
    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, f"{obj}.csv")
    with open(os.path.join(G.OUT, f"{obj}.csv"), newline="") as f:
        nodes = list(csv.DictReader(f))
    pairs = T._load_tableI_pairs(obj, args)[:args.n_pairs]
    use_ee = C.use_ee_value_for_object(obj)
    obj_cm, fs_ref = C.setup_object_env(obj)
    with open(os.path.join(G.OUT, f"{obj}_grid_n30.pickle"), "rb") as f:
        n_grid = len(pickle.load(f))
    if n_grid != len(G.grid_rows(len(fs_ref._poses))):
        raise RuntimeError(f"{obj}: r21 grid has {n_grid} rows, current stable modes give "
                           f"{len(G.grid_rows(len(fs_ref._poses)))}")
    grasp_list = C.load_grasp_candidates(obj, top_n=200, grasp_role="table_I_known")
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm = T._load_nll_ebm(T._nll_tableI_ckpt(obj), obj, device)
    planner = C.get_cost_mode_planner_class()(
        ebm_model=ebm, shared_grasp_threshold=T._nll_tableI_h(obj), fs_reference_poses=fs_ref,
        grasp_list=grasp_list, device=device, cost_mode="Jseq", use_ee_value=use_ee,
    )
    done = done_keys(csv_path)
    if not os.path.isfile(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    pp = G.PickPlacePlanner(reasoner._robot)
    robot = reasoner._robot
    for pid, pair in enumerate(pairs):
        rows = [r for r in nodes if int(r["pair_id"]) == pid]
        if not rows:
            continue
        ia, ga = set(pair["init_available_gids"]), set(pair["goal_available_gids"])
        gids = sorted(ia | ga)
        T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
        init_9 = planner._transform_to_9d(T_init)
        goal_9 = planner._transform_to_9d(T_goal)
        skel = np.array([[int(r["stable"])] for r in rows])
        planar0 = np.array([[float(r["x"]), float(r["y"]), float(r["theta"])] for r in rows])
        moved = {"refine": refine(planner, init_9, goal_9, planar0, skel, args.steps)}
        moved["rand"] = rand_move(planar0, moved["refine"], np.random.RandomState(args.seed + pid))
        moved["reseed"] = planar0
        j1 = {a: R.plus_scores(planner, T_init, T_goal, v.reshape(-1, 1, 3), skel) for a, v in moved.items()}
        for k, r in enumerate(rows):
            ci = int(r["cand"])
            for arm in args.arms:
                if (pid, ci, arm) in done:
                    continue
                x, y, th = moved[arm][k]
                pos, rot = G.row_pose(fs_ref, (int(r["stable"]), x, y, th))
                if arm == "reseed":
                    n1 = n2 = ""
                    g1, g2 = int(r["gid1"]), int(r["gid2"])
                else:
                    feas = P.pose_feas(pos, rot, grasp_list, reasoner, obj_cm, gids)
                    s1, s2 = feas & ia, feas & ga
                    n1, n2 = len(s1), len(s2)
                    T_mid = C.make_T(pos, rot)
                    g1 = G.pick_gid(G.pair_energy(planner, T_init, T_mid), s1) if s1 else ""
                    g2 = G.pick_gid(G.pair_energy(planner, T_mid, T_goal), s2) if s2 else ""
                ok, l_ee, dt = 0, "", 0.0
                if g1 != "" and g2 != "":
                    C.set_seed(args.seed + pid + (RESEED if arm == "reseed" else 0))
                    ok, l_ee, dt = plan_pair(pp, robot, obj_cm, grasp_list, pair, g1, g2, pos, rot)
                C.append_csv_row({
                    "object": obj, "pair_id": pid, "cand": ci, "arm": arm, "ok0": int(r["ok"]),
                    "stable": int(r["stable"]), "x": x, "y": y, "theta": th % (2 * np.pi),
                    "dx": round(x - planar0[k, 0], 5), "dy": round(y - planar0[k, 1], 5),
                    "dth": round(th - planar0[k, 2], 5), "j0": float(r["j05"]),
                    "j1": float(j1[arm][k]), "n1": n1, "n2": n2, "gid1": g1, "gid2": g2,
                    "ok": int(ok), "l_ee": l_ee, "t_plan": dt,
                }, FIELDS, csv_path)
                print(f"  [refine {obj}] pair {pid} cand {k+1}/{len(rows)} {arm} ok0={r['ok']} ok={int(ok)} t={dt:.1f}s", flush=True)
    C.cleanup(planner, robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", default="bottle")
    p.add_argument("--n_pairs", type=int, default=30)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--arms", default="refine,rand,reseed")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tableI_pair_dir", default=R.PAIR_DIR)
    p.add_argument("--out", default=OUT)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.arms = [a for a in args.arms.split(",") if a]
    sys.path.insert(0, G.PLANNER)
    sys.modules.pop("mid_pose_traj_optimization", None)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for obj in [s for s in args.objects.split(",") if s]:
        run_object(obj, args, device)


if __name__ == "__main__":
    main()
