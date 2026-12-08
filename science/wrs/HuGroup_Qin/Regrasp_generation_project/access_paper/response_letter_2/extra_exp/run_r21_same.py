#!/usr/bin/env python3
"""R2-1 / R2-5 in the Table 3 setting: graph nodes = EBM training data.

Graph nodes are the 10k labelled poses (20 grasps) that train the Table 3 EBM.
Queries are Table 3 pairs whose graph answer is one intermediate placement.
Candidates are graph nodes sharing a grasp with both endpoints (<= 20 per query).
Arms per candidate:
  node    plan at the graph node
  refine  10 normalized J_seq gradient steps (stable fixed, <= 2.5 cm / 30 deg), lowest-J iterate
  rand    same |dxy| and |dtheta| as refine, random direction
  reseed  plan at the node again with another seed
Each leg uses the lowest-energy analytically shared grasp; none = failure.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "response_letter", "extra_exp"))
import run_r21_refine as F
import paper_pose_budget_support as B
import lib as L

G, C, P, R = F.G, F.C, F.P, F.R
OUT = os.path.join(HERE, "results", "r21_same")
K = 20
FIELDS = ["object", "pair_id", "i", "j", "cand", "node", "arm", "stable", "x", "y", "theta",
          "dx", "dy", "dth", "j0", "j1", "n1", "n2", "gid1", "gid2", "ok", "l_ee", "t_plan"]


def load_nodes(obj):
    with open(L.nll_paths(obj)["flat"], "rb") as f:
        pack = pickle.load(f)
    labels = np.asarray(pack["grouped_labels"])[:, :K] > 0.5
    raw = B.E.load_raw_data(pack["meta"]["data_path"], ratio=None, data_range=labels.shape[0])
    pos = np.array([np.asarray(it[0][0], float).reshape(3) for it in raw])
    rot = np.array([np.asarray(it[0][1], float).reshape(3, 3) for it in raw])
    stable = np.array([int(it[2]) for it in raw])
    return labels, pos, rot, stable, int(pack["meta"]["feat_dim"])


def load_queries(obj, n):
    p = L.nll_paths(obj)
    with open(p["pairs_json"]) as f:
        pairs = json.load(f)
    with open(p["csv"], newline="") as f:
        rows = list(csv.DictReader(f))
    return [(int(r["pair_id"]), pairs[int(r["pair_id"])]) for r in rows if r["graph_N"] == "1"][:n]


def planar_of(pos, rot, stable, fs_ref):
    out = np.zeros((len(pos), 3))
    for k in range(len(pos)):
        Rz = rot[k] @ np.asarray(fs_ref._poses[stable[k]][1]).T
        out[k] = pos[k, 0], pos[k, 1], np.arctan2(Rz[1, 0], Rz[0, 0]) % (2 * np.pi)
    return out


def run_object(obj, args, device):
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"{obj}.csv")
    done = F.done_keys(csv_path)
    if not os.path.isfile(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    labels, pos, rot, stable, dim = load_nodes(obj)
    queries = load_queries(obj, args.n_pairs)
    F.X_LIM = (float(pos[:, 0].min()), float(pos[:, 0].max()))
    F.Y_LIM = (float(pos[:, 1].min()), float(pos[:, 1].max()))
    obj_cm, fs_ref = C.setup_object_env(obj)
    if stable.max() >= len(fs_ref._poses):
        raise RuntimeError(f"{obj}: data stable index {stable.max()} >= {len(fs_ref._poses)} modes")
    grasp_list = C.load_plan_grasp_candidates(obj, top_n=K)
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm = C.load_ebm_model(L.nll_paths(obj)["ckpt"], device, input_dim=dim)
    planner = C.get_cost_mode_planner_class()(
        ebm_model=ebm, shared_grasp_threshold=0.0, fs_reference_poses=fs_ref,
        grasp_list=grasp_list, device=device, cost_mode="Jseq", use_ee_value=dim == 19,
        path_loss_mode="pairwise_sum", skeleton_mode="random",
    )
    pp = G.PickPlacePlanner(reasoner._robot)
    robot = reasoner._robot
    n_new = 0
    for pid, q in queries:
        i, j = int(q["i"]), int(q["j"])
        ia, ga = set(np.flatnonzero(labels[i])), set(np.flatnonzero(labels[j]))
        cand = np.flatnonzero((labels & labels[i]).any(1) & (labels & labels[j]).any(1))
        cand = cand[(cand != i) & (cand != j)]
        rng = np.random.RandomState(args.seed + pid)
        cand = np.sort(rng.choice(cand, min(20, len(cand)), replace=False))
        if all((pid, c, a) in done for c in range(len(cand)) for a in args.arms):
            continue
        pair = {"init_pos": pos[i], "init_rotmat": rot[i], "goal_pos": pos[j], "goal_rotmat": rot[j]}
        T_init, T_goal = C.make_T(pos[i], rot[i]), C.make_T(pos[j], rot[j])
        init_9, goal_9 = planner._transform_to_9d(T_init), planner._transform_to_9d(T_goal)
        skel = stable[cand].reshape(-1, 1)
        planar0 = planar_of(pos[cand], rot[cand], stable[cand], fs_ref)
        moved = {"node": planar0, "reseed": planar0,
                 "refine": F.refine(planner, init_9, goal_9, planar0, skel, args.steps)}
        moved["rand"] = F.rand_move(planar0, moved["refine"], rng)
        j0 = R.plus_scores(planner, T_init, T_goal, planar0.reshape(-1, 1, 3), skel)
        gids = sorted(ia | ga)
        for k, node in enumerate(cand):
            for arm in args.arms:
                if (pid, k, arm) in done:
                    continue
                x, y, th = moved[arm][k]
                if arm in ("node", "reseed"):
                    p_, r_ = pos[node], rot[node]
                else:
                    p_, r_ = G.row_pose(fs_ref, (int(stable[node]), x, y, th))
                feas = P.pose_feas(p_, r_, grasp_list, reasoner, obj_cm, gids)
                s1, s2 = feas & ia, feas & ga
                T_mid = C.make_T(p_, r_)
                g1 = G.pick_gid(G.pair_energy(planner, T_init, T_mid), s1) if s1 else ""
                g2 = G.pick_gid(G.pair_energy(planner, T_mid, T_goal), s2) if s2 else ""
                ok, l_ee, dt = 0, "", 0.0
                if g1 != "" and g2 != "":
                    C.set_seed(args.seed + pid + (F.RESEED if arm == "reseed" else 0))
                    ok, l_ee, dt = F.plan_pair(pp, robot, obj_cm, grasp_list, pair, g1, g2, p_, r_)
                j1 = R.plus_scores(planner, T_init, T_goal, np.array([[[x, y, th]]]), skel[k:k + 1])
                C.append_csv_row({
                    "object": obj, "pair_id": pid, "i": i, "j": j, "cand": k, "node": int(node),
                    "arm": arm, "stable": int(stable[node]), "x": x, "y": y,
                    "theta": th % (2 * np.pi), "dx": round(x - planar0[k, 0], 5),
                    "dy": round(y - planar0[k, 1], 5), "dth": round(th - planar0[k, 2], 5),
                    "j0": float(j0[k]), "j1": float(j1[0]), "n1": len(s1), "n2": len(s2),
                    "gid1": g1, "gid2": g2, "ok": int(ok), "l_ee": l_ee, "t_plan": dt,
                }, FIELDS, csv_path)
                print(f"  [same {obj}] pair {pid} cand {k+1}/{len(cand)} {arm} ok={int(ok)} t={dt:.1f}s",
                      flush=True)
        n_new += 1
        if n_new >= args.chunk:
            return
    open(os.path.join(args.out, f"{obj}.done"), "w").close()
    C.cleanup(planner, robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", default="bottle")
    p.add_argument("--n_pairs", type=int, default=30)
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--arms", default="node,refine,rand,reseed")
    p.add_argument("--chunk", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=OUT)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    args.arms = [a for a in args.arms.split(",") if a]
    sys.path.insert(0, G.PLANNER)
    sys.modules.pop("mid_pose_traj_optimization", None)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for obj in [s for s in args.objects.split(",") if s]:
        if not os.path.isfile(os.path.join(args.out, f"{obj}.done")):
            run_object(obj, args, device)
            return


if __name__ == "__main__":
    main()
