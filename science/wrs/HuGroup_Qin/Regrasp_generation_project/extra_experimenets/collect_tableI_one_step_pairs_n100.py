"""Collect 100 one-step Table I pose pairs per object.

Keep a pair only if:
  1. init and goal each have a feasible grasp (first 200 known grasps)
  2. init and goal share no grasp
  3. the 20k / 60deg / g200 discrete graph has a one-step mid

Existing 10-pair files are not overwritten.
"""
import argparse
import os
import pickle
import sys

os.environ.setdefault("OMP_NUM_THREADS", "8")
os.environ.setdefault("MKL_NUM_THREADS", "8")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "8")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "8")

import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _common as C
import wrs.basis.robot_math as rm
from wrs.grasping.reasoner import GraspReasoner

OBJECTS = [
    "bottle", "bunny_lowpoly", "mug", "big_screwer",
    "cracker_box", "pitcher", "chips_can", "power_drill",
]
X_RANGE = (-0.45, 0.45)
Y_RANGE = (0.1, 0.6)
GRAPH_DIRS = [
    os.path.join(C.BASE_DIR, "extra_experimenets/results/discrete_graph_cache_datascale"),
    os.path.join(C.BASE_DIR, "extra_experimenets/results/discrete_graph_cache"),
]
OUT_DIR = os.path.join(C.BASE_DIR, "extra_experimenets/results/tableI_one_step_pairs_n100")


def graph_path(obj):
    n = C.EXPECTED_N_STABLE[obj]
    name = f"{obj}_g200_target20000_theta60_stable{n}_v2.pickle"
    for d in GRAPH_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(name)


def feasible_gids(reasoner, obj_cmodel, pos, rotmat):
    obj_cmodel.pos = pos
    obj_cmodel.rotmat = rotmat
    gids, _, _ = reasoner.find_feasible_gids(
        goal_pose=[pos, rotmat], obstacle_list=[obj_cmodel])
    if gids is None:
        return set()
    return set(gids)


def one_step(fg_init, fg_goal, g2c):
    if not fg_init or not fg_goal or (fg_init & fg_goal):
        return False
    init_adj, goal_adj = set(), set()
    for gid in fg_init:
        init_adj.update(g2c.get(gid, ()))
    for gid in fg_goal:
        goal_adj.update(g2c.get(gid, ()))
    return bool(init_adj & goal_adj)


def pack(pos_i, rot_i, pos_g, rot_g, fg_i, fg_g):
    gi, gg = sorted(fg_i), sorted(fg_g)
    return {
        "init_pos": np.asarray(pos_i).copy(),
        "init_rotmat": np.asarray(rot_i).copy(),
        "goal_pos": np.asarray(pos_g).copy(),
        "goal_rotmat": np.asarray(rot_g).copy(),
        "init_available_gids": gi,
        "goal_available_gids": gg,
        "init_count": len(gi),
        "goal_count": len(gg),
    }


def save_pairs(path, pairs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(pairs, f)


def sample_pose(rng, fs_ref):
    idx = int(rng.randint(0, len(fs_ref._poses)))
    base_pos, base_rot = fs_ref._poses[idx]
    pos = base_pos.copy()
    pos[0] = rng.uniform(*X_RANGE)
    pos[1] = rng.uniform(*Y_RANGE)
    rot = rm.rotmat_from_euler(0, 0, rng.uniform(0, 2 * np.pi)) @ base_rot
    return pos, rot


def collect_object(obj, n, max_trials, seed, robot):
    out = os.path.join(OUT_DIR, f"{obj}_pose_pairs.pickle")
    if os.path.isfile(out):
        with open(out, "rb") as f:
            pairs = pickle.load(f)
        if len(pairs) >= n:
            print(f"[{obj}] already {len(pairs)} pairs, skip", flush=True)
            return
        print(f"[{obj}] resume {len(pairs)}/{n}", flush=True)
    else:
        pairs = []

    gpath = graph_path(obj)
    with open(gpath, "rb") as f:
        cache = pickle.load(f)
    g2c = cache["grasp_to_candidates"]
    print(f"[{obj}] graph {gpath} nodes={len(cache['candidate_fg'])}", flush=True)

    obj_cmodel, fs_ref = C.setup_object_env(obj)
    n_stable = len(fs_ref._poses)
    if n_stable != C.EXPECTED_N_STABLE[obj]:
        raise RuntimeError(f"{obj}: n_stable={n_stable} != {C.EXPECTED_N_STABLE[obj]}")
    grasps = C.load_grasp_candidates(obj, top_n=200, grasp_role="table_I_known")
    reasoner = GraspReasoner(robot, grasps)

    if not pairs:
        old = C.load_pose_pairs(obj, pose_pair_type="one_step")
        kept = 0
        for p in old:
            fg_i = feasible_gids(reasoner, obj_cmodel, p["init_pos"], p["init_rotmat"])
            fg_g = feasible_gids(reasoner, obj_cmodel, p["goal_pos"], p["goal_rotmat"])
            if one_step(fg_i, fg_g, g2c):
                pairs.append(pack(p["init_pos"], p["init_rotmat"],
                                  p["goal_pos"], p["goal_rotmat"], fg_i, fg_g))
                kept += 1
        print(f"[{obj}] kept {kept}/{len(old)} old pairs", flush=True)
        save_pairs(out, pairs)

    rng = np.random.RandomState(seed + 1009 * len(pairs))
    pbar = tqdm(total=n, initial=len(pairs), desc=obj, leave=True)
    trials = 0
    while len(pairs) < n and trials < max_trials:
        trials += 1
        pos_i, rot_i = sample_pose(rng, fs_ref)
        fg_i = feasible_gids(reasoner, obj_cmodel, pos_i, rot_i)
        if not fg_i:
            continue
        pos_g, rot_g = sample_pose(rng, fs_ref)
        fg_g = feasible_gids(reasoner, obj_cmodel, pos_g, rot_g)
        if not one_step(fg_i, fg_g, g2c):
            continue
        pairs.append(pack(pos_i, rot_i, pos_g, rot_g, fg_i, fg_g))
        save_pairs(out, pairs)
        pbar.update(1)
        print(f"[{obj}] {len(pairs)}/{n} after {trials} trials", flush=True)
    pbar.close()
    if len(pairs) < n:
        raise RuntimeError(f"{obj}: only {len(pairs)}/{n} after {trials} trials")
    print(f"[{obj}] done {len(pairs)} -> {out}", flush=True)
    C.cleanup(obj_cmodel, fs_ref, grasps, reasoner, cache, g2c)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--max_trials", type=int, default=100000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--objects", default=",".join(OBJECTS))
    args = p.parse_args()
    objs = [x.strip() for x in args.objects.split(",") if x.strip()]
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"out={OUT_DIR} n={args.n}", flush=True)
    robot, _ = C.setup_robot_and_reasoner(
        C.load_grasp_candidates(objs[0], top_n=1, grasp_role="table_I_known"))
    for obj in objs:
        collect_object(obj, args.n, args.max_trials, args.seed, robot)
    print("all done", flush=True)


if __name__ == "__main__":
    main()
