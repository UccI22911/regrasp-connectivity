#!/usr/bin/env python3
"""Rank every graph-feasible mid pose, then plan down that order.

For each of 30 start-goal pairs, the pool is all poses that share a grasp
with both ends. Three orders are planned until the first success, at most
MAX_CALLS times:
  j      increasing J_seq
  rand   one frozen random permutation
  share  decreasing (shared init-mid + shared mid-goal)
Plans already stored for the same node are reused.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
from collections import defaultdict

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "response_letter", "extra_exp"))
import run_r21_same as S
import run_r21_refine as F

G, C, P, R = F.G, F.C, F.P, F.R
OUT = os.path.join(HERE, "results", "r21_rank_all")
SAME = os.path.join(HERE, "results", "r21_same")
MAX_CALLS = 20
BATCH = 256
ORDERS = ("j", "rand", "share")
FIELDS = [
    "object", "pair_id", "n_cand",
    "j_ok1", "j_hit", "j_calls", "j_node", "j_share",
    "rand_ok1", "rand_hit", "rand_calls", "rand_node", "rand_share",
    "share_ok1", "share_hit", "share_calls", "share_node", "share_sum",
]


def train_modes(pos, rot, stable):
    """Stable bases used when the training poses were sampled.

    Cracker Box's registered gravity ray does not match that sampling, so
    J_seq must be scored from these bases rather than the live reference.
    """
    modes = [None] * (int(stable.max()) + 1)
    for s in range(len(modes)):
        k = int(np.flatnonzero(stable == s)[0])
        modes[s] = (np.array([0.0, 0.0, pos[k, 2]]), rot[k].copy())
    return modes


def load_known(obj):
    known = {}
    path = os.path.join(SAME, f"{obj}.csv")
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["arm"] == "node":
                known[(int(row["pair_id"]), int(row["node"]))] = int(row["ok"])
    cache = os.path.join(OUT, f"{obj}_plans.csv")
    if os.path.isfile(cache):
        with open(cache, newline="") as f:
            for row in csv.DictReader(f):
                known[(int(row["pair_id"]), int(row["node"]))] = int(row["ok"])
    return known


def remember(obj, pid, node, ok):
    path = os.path.join(OUT, f"{obj}_plans.csv")
    new = not os.path.isfile(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "node", "ok"])
        if new:
            w.writeheader()
        w.writerow({"pair_id": pid, "node": int(node), "ok": int(ok)})


def score_j(planner, T_init, T_goal, planar, stables):
    out = np.empty(len(planar), np.float64)
    sk = np.asarray(stables, np.int64).reshape(-1, 1)
    for s in range(0, len(planar), BATCH):
        sl = slice(s, s + BATCH)
        out[sl] = R.plus_scores(
            planner, T_init, T_goal, planar[sl].reshape(-1, 1, 3), sk[sl])
    return out


def plan_node(planner, pp, robot, obj_cm, grasp_list, reasoner, labels, pos, rot,
              pid, i, j, node, known, obj, seed):
    key = (pid, int(node))
    if key in known:
        return known[key]
    ia = set(np.flatnonzero(labels[i]))
    ga = set(np.flatnonzero(labels[j]))
    T_init, T_goal = C.make_T(pos[i], rot[i]), C.make_T(pos[j], rot[j])
    T_mid = C.make_T(pos[node], rot[node])
    feas = P.pose_feas(pos[node], rot[node], grasp_list, reasoner, obj_cm, sorted(ia | ga))
    s1, s2 = feas & ia, feas & ga
    g1 = G.pick_gid(G.pair_energy(planner, T_init, T_mid), s1) if len(s1) else ""
    g2 = G.pick_gid(G.pair_energy(planner, T_mid, T_goal), s2) if len(s2) else ""
    ok = 0
    if g1 != "" and g2 != "":
        C.set_seed(seed + pid)
        pair = {"init_pos": pos[i], "init_rotmat": rot[i], "goal_pos": pos[j], "goal_rotmat": rot[j]}
        ok, _, _ = F.plan_pair(pp, robot, obj_cm, grasp_list, pair, g1, g2, pos[node], rot[node])
        ok = int(ok)
    known[key] = ok
    remember(obj, pid, node, ok)
    return ok


def walk_order(order, share_of, pid, i, j, ctx):
    calls = 0
    hit = 0
    chosen = int(order[0])
    for node in order[:MAX_CALLS]:
        calls += 1
        chosen = int(node)
        ok = plan_node(ctx["planner"], ctx["pp"], ctx["robot"], ctx["obj_cm"], ctx["grasp_list"],
                       ctx["reasoner"], ctx["labels"], ctx["pos"], ctx["rot"],
                       pid, i, j, node, ctx["known"], ctx["obj"], ctx["seed"])
        if ok:
            hit = 1
            break
    first = int(order[0])
    ok1 = plan_node(ctx["planner"], ctx["pp"], ctx["robot"], ctx["obj_cm"], ctx["grasp_list"],
                    ctx["reasoner"], ctx["labels"], ctx["pos"], ctx["rot"],
                    pid, i, j, first, ctx["known"], ctx["obj"], ctx["seed"])
    return ok1, hit, calls, chosen, int(share_of[first])


def done_ids(path):
    if not os.path.isfile(path):
        return set()
    with open(path, newline="") as f:
        return {int(r["pair_id"]) for r in csv.DictReader(f)}


def run_object(obj, args, device):
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"{obj}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    labels, pos, rot, stable, dim = S.load_nodes(obj)
    queries = S.load_queries(obj, args.n_pairs)
    obj_cm, fs_ref = C.setup_object_env(obj)
    if obj == "cracker_box":
        fs_ref._poses = train_modes(pos, rot, stable)
    grasp_list = C.load_plan_grasp_candidates(obj, top_n=S.K)
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm = C.load_ebm_model(S.L.nll_paths(obj)["ckpt"], device, input_dim=dim)
    planner = C.get_cost_mode_planner_class()(
        ebm_model=ebm, shared_grasp_threshold=0.0, fs_reference_poses=fs_ref,
        grasp_list=grasp_list, device=device, cost_mode="Jseq", use_ee_value=dim == 19,
        path_loss_mode="pairwise_sum", skeleton_mode="random",
    )
    ctx = {
        "planner": planner, "pp": G.PickPlacePlanner(reasoner._robot),
        "robot": reasoner._robot, "obj_cm": obj_cm, "grasp_list": grasp_list,
        "reasoner": reasoner, "labels": labels, "pos": pos, "rot": rot,
        "known": load_known(obj), "obj": obj, "seed": args.seed,
    }
    finished = done_ids(csv_path)
    for pid, q in queries:
        if pid in finished:
            continue
        i, j = int(q["i"]), int(q["j"])
        cand = np.flatnonzero((labels & labels[i]).any(1) & (labels & labels[j]).any(1))
        cand = cand[(cand != i) & (cand != j)]
        planar = S.planar_of(pos[cand], rot[cand], stable[cand], fs_ref)
        T_init, T_goal = C.make_T(pos[i], rot[i]), C.make_T(pos[j], rot[j])
        energy = score_j(planner, T_init, T_goal, planar, stable[cand])
        share = (labels[cand] & labels[i]).sum(1) + (labels[cand] & labels[j]).sum(1)
        share_of = {int(n): int(s) for n, s in zip(cand, share)}
        j_order = cand[np.lexsort((cand, energy))]
        s_order = cand[np.lexsort((cand, -share.astype(np.int64)))]
        rnd = np.random.RandomState(args.seed + pid)
        r_order = cand[rnd.permutation(len(cand))]
        row = {"object": obj, "pair_id": pid, "n_cand": int(len(cand))}
        for name, order in (("j", j_order), ("rand", r_order), ("share", s_order)):
            ok1, hit, calls, node, sh = walk_order(order, share_of, pid, i, j, ctx)
            row[f"{name}_ok1"] = ok1
            row[f"{name}_hit"] = hit
            row[f"{name}_calls"] = calls
            row[f"{name}_node"] = node
            if name == "share":
                row["share_sum"] = sh
            else:
                row[f"{name}_share"] = sh
        C.append_csv_row(row, FIELDS, csv_path)
        print(f"[rank {obj}] pair {pid} n={len(cand)} "
              f"j {row['j_ok1']}/{row['j_calls']} rand {row['rand_ok1']}/{row['rand_calls']} "
              f"share {row['share_ok1']}/{row['share_calls']}", flush=True)
    open(os.path.join(args.out, f"{obj}.done"), "w").close()
    C.cleanup(planner, robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", default="bottle,mug,bunny_lowpoly,big_screwer,cracker_box,pitcher,chips_can,power_drill")
    p.add_argument("--n_pairs", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=OUT)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    sys.path.insert(0, G.PLANNER)
    sys.modules.pop("mid_pose_traj_optimization", None)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for obj in [s for s in args.objects.split(",") if s]:
        if not os.path.isfile(os.path.join(args.out, f"{obj}.done")):
            run_object(obj, args, device)
            return


if __name__ == "__main__":
    main()
