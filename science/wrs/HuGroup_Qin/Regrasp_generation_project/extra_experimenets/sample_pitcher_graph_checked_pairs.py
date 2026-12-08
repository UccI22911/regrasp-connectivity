"""
Sample pitcher one-step pose pairs verified by the prebuilt discrete graph.

Conditions per accepted pair:
  1. init/goal both have feasible EE grasps (IK + collision-free).
  2. No direct shared EE grasp between init and goal.
  3. At least one grid node c exists such that wrs3gripper can reach
     init→c AND c→goal (one-step bridge exists in the prebuilt graph).
     Used as a proxy for all EEs – guarantees a physically reachable
     intermediate pose.

Usage
-----
  cd extra_experimenets/
  python sample_pitcher_graph_checked_pairs.py \
      --object pitcher \
      --n 10 \
      --output_pair_dir results/pitcher_resampled_pairs \
      --graph_cache results/discrete_graph_cache/pitcher_g200_target20000_theta60_stable4_v2.pickle
"""

import argparse
import gc
import importlib
import os
import pickle
import sys

import numpy as np
from tqdm import tqdm

os.environ.setdefault("OMP_NUM_THREADS", "20")
os.environ.setdefault("MKL_NUM_THREADS", "20")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "20")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "20")

sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
from wrs.manipulation.placement.flatsurface import FSReferencePoses

_EXTRA_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "extra_object_related",
)
_GRASP_DIR = os.path.join(_EXTRA_DIR, "grasp", "data")
_MESH_DIR  = os.path.join(_EXTRA_DIR, "mesh")

X_RANGE = (-0.45, 0.45)
Y_RANGE = (0.1,   0.6)

GRIPPER_CONFIG = {
    "wrs3gripper":  "wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env",
    "robotiq140":   "wrs.HuGroup_Qin.robot_sim.nova2_roboti140_regrasp_env",
    "robotiq85":    "wrs.HuGroup_Qin.robot_sim.nova2_roboti85_regrasp_env",
    "suction_005":  "wrs.HuGroup_Qin.robot_sim.nova2_suction_005_regrasp_env",
    "suction_big":  "wrs.HuGroup_Qin.robot_sim.nova2_suction_big_regrasp_env",
    "suction_small":"wrs.HuGroup_Qin.robot_sim.nova2_suction_small_regrasp_env",
}
GRASP_SUFFIXES = {
    "wrs3gripper":  ["_wrs3gripper_grasp", "_grasp_wrs3gripper"],
    "robotiq140":   ["_robotiq140_grasps"],
    "robotiq85":    ["_robotiq85_grasps"],
    "suction_005":  ["_suction_005_grasps"],
    "suction_big":  ["_suction_big_grasps"],
    "suction_small":["_suction_small_grasps"],
}
EE_VALUE_RANGES = {
    "wrs3gripper":  (0.0, 0.104),
    "robotiq140":   (0.0, 0.140),
    "robotiq85":    (0.0, 0.085),
    "suction_005":  None,
    "suction_big":  None,
    "suction_small":None,
}


def _load_robot(gripper_name):
    mod = importlib.import_module(GRIPPER_CONFIG[gripper_name])
    return mod.nova2_gripper_v3(enable_cc=True)


def _load_grasps(obj_name, gripper_name, top_n=200):
    import glob, re
    matches = []
    for suf in GRASP_SUFFIXES[gripper_name]:
        pat = os.path.join(_GRASP_DIR, f"{obj_name}{suf}_[0-9]*.pickle")
        matches.extend(glob.glob(pat))
    matches = [m for m in matches if "unseen" not in os.path.basename(m)]
    matches.sort(key=lambda p: int(re.search(r"_(\d+)\.pickle$", p).group(1)))
    with open(matches[-1], "rb") as f:
        gl = pickle.load(f)
    gl._grasp_list = gl._grasp_list[:top_n]
    rng = EE_VALUE_RANGES.get(gripper_name)
    for g in gl._grasp_list:
        if isinstance(g.ee_values, (list, np.ndarray)):
            ev = float(g.ee_values[0]) if len(g.ee_values) > 0 else 0.0
        elif isinstance(g.ee_values, (int, float, np.number)):
            ev = float(g.ee_values)
        else:
            ev = 0.0
        g.ee_values = float(np.clip(ev, *rng)) if rng else ev
    return gl


def _feasible_gids(pos, rotmat, obj_cmodel, grasp_list, robot):
    """Return frozenset of grasp IDs feasible at (pos, rotmat). Same logic as
    run_planning_time_comparison._compute_feasible_grasps."""
    obj_cmodel.pos    = pos
    obj_cmodel.rotmat = rotmat
    _ = obj_cmodel.cdprim
    result = []
    for gid, grasp in enumerate(grasp_list._grasp_list):
        gpos_w    = rotmat @ grasp.ac_pos + pos
        grotmat_w = rotmat @ grasp.ac_rotmat
        ev = float(grasp.ee_values) if grasp.ee_values is not None else None
        jvs = robot.ik(gpos_w, grotmat_w, option="multiple")
        if jvs is None or len(jvs) == 0:
            continue
        for jv in jvs:
            robot.goto_given_conf(jnt_values=jv, ee_values=ev)
            robot.cc.cd_handler.clearEntries()
            if not robot.is_collided():
                robot.cc.cd_handler.clearEntries()
                result.append(gid)
                break
    return frozenset(result)


def _has_one_step_bridge(init_pos, init_rotmat, goal_pos, goal_rotmat,
                         obj_cmodel, w_grasps, w_robot,
                         candidate_fg, grasp_to_candidates):
    """Check via prebuilt wrs3gripper graph whether a one-step mid pose exists."""
    fg_init = _feasible_gids(init_pos, init_rotmat, obj_cmodel, w_grasps, w_robot)
    if not fg_init:
        return False
    fg_goal = _feasible_gids(goal_pos, goal_rotmat, obj_cmodel, w_grasps, w_robot)
    if not fg_goal:
        return False
    init_adj = set()
    for gid in fg_init:
        init_adj.update(grasp_to_candidates.get(gid, ()))
    if not init_adj:
        return False
    goal_adj = set()
    for gid in fg_goal:
        goal_adj.update(grasp_to_candidates.get(gid, ()))
    return not init_adj.isdisjoint(goal_adj)


def sample_for_ee(obj_name, gripper_name, obj_cmodel, fs_ref,
                  w_grasps, w_robot, candidate_fg, grasp_to_candidates,
                  n=10, max_trials=50000, seed=42):
    np.random.seed(seed)
    ee_robot   = _load_robot(gripper_name)
    ee_grasps  = _load_grasps(obj_name, gripper_name)

    pairs = []
    pbar  = tqdm(total=n, desc=f"{obj_name} {gripper_name}", leave=True)

    for _ in range(max_trials):
        if len(pairs) >= n:
            break

        stable_idx = np.random.randint(0, len(fs_ref._poses))
        base_pos, base_rotmat = fs_ref._poses[stable_idx]

        init_pos = base_pos.copy()
        init_pos[0] = np.random.uniform(*X_RANGE)
        init_pos[1] = np.random.uniform(*Y_RANGE)
        init_rotmat = rm.rotmat_from_euler(0, 0, np.random.uniform(0, 2 * np.pi)) @ base_rotmat

        goal_pos = base_pos.copy()
        goal_pos[0] = np.random.uniform(*X_RANGE)
        goal_pos[1] = np.random.uniform(*Y_RANGE)
        goal_rotmat = rm.rotmat_from_euler(0, 0, np.random.uniform(0, 2 * np.pi)) @ base_rotmat

        # --- EE-specific feasibility + no-shared-grasp ---
        fg_init_ee = _feasible_gids(init_pos, init_rotmat, obj_cmodel, ee_grasps, ee_robot)
        if not fg_init_ee:
            continue
        fg_goal_ee = _feasible_gids(goal_pos, goal_rotmat, obj_cmodel, ee_grasps, ee_robot)
        if not fg_goal_ee:
            continue
        if fg_init_ee & fg_goal_ee:
            continue

        # --- Graph-based one-step bridge (wrs3gripper proxy) ---
        if not _has_one_step_bridge(init_pos, init_rotmat, goal_pos, goal_rotmat,
                                    obj_cmodel, w_grasps, w_robot,
                                    candidate_fg, grasp_to_candidates):
            continue

        pairs.append({
            "init_pos":    init_pos.copy(),
            "init_rotmat": init_rotmat.copy(),
            "goal_pos":    goal_pos.copy(),
            "goal_rotmat": goal_rotmat.copy(),
            "init_count":  len(fg_init_ee),
            "goal_count":  len(fg_goal_ee),
        })
        pbar.update(1)

    pbar.close()
    del ee_robot, ee_grasps
    gc.collect()

    if len(pairs) < n:
        print(f"  WARNING: only collected {len(pairs)}/{n} pairs for {gripper_name}")
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--object",         default="pitcher")
    parser.add_argument("--n",              type=int, default=10)
    parser.add_argument("--max_trials",     type=int, default=50000)
    parser.add_argument("--output_pair_dir",
                        default="results/pitcher_resampled_pairs")
    parser.add_argument("--graph_cache",
                        default="results/discrete_graph_cache/"
                                "pitcher_g200_target20000_theta60_stable4_v2.pickle")
    parser.add_argument("--grippers",
                        default="wrs3gripper,robotiq140,robotiq85,"
                                "suction_005,suction_big,suction_small")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    obj_name   = args.object
    grippers   = [g.strip() for g in args.grippers.split(",")]
    script_dir = os.path.dirname(os.path.abspath(__file__))

    out_dir = args.output_pair_dir
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(script_dir, out_dir)
    os.makedirs(out_dir, exist_ok=True)

    graph_path = args.graph_cache
    if not os.path.isabs(graph_path):
        graph_path = os.path.join(script_dir, graph_path)

    # --- Load graph cache ---
    print(f"Loading graph cache: {graph_path}")
    with open(graph_path, "rb") as f:
        cache = pickle.load(f)
    candidate_fg        = cache["candidate_fg"]
    grasp_to_candidates = cache["grasp_to_candidates"]
    metrics = cache.get("metrics", {})
    print(f"  {metrics.get('n_feasible_nodes', len(candidate_fg)):,} feasible nodes, "
          f"{sum(len(v) for v in grasp_to_candidates.values()):,} postings")

    # --- Shared env: mesh + stable poses ---
    mesh_path  = os.path.join(_MESH_DIR, f"{obj_name}.stl")
    obj_cmodel = mcm.CollisionModel(initor=mesh_path)
    fs_ref     = FSReferencePoses(obj_cmodel=obj_cmodel)
    print(f"Stable placements: {len(fs_ref._poses)}")

    # --- wrs3gripper grasps + robot (used as bridge proxy) ---
    w_grasps = _load_grasps(obj_name, "wrs3gripper")
    w_robot  = _load_robot("wrs3gripper")

    # --- Sample for each gripper ---
    for gripper in grippers:
        out_path = os.path.join(out_dir, f"{obj_name}_{gripper}_pose_pairs.pickle")
        print(f"\n[{gripper}] Sampling {args.n} pairs -> {out_path}")
        pairs = sample_for_ee(
            obj_name, gripper, obj_cmodel, fs_ref,
            w_grasps, w_robot, candidate_fg, grasp_to_candidates,
            n=args.n, max_trials=args.max_trials, seed=args.seed,
        )
        with open(out_path, "wb") as f:
            pickle.dump(pairs, f)
        print(f"  Saved {len(pairs)} pairs to {out_path}")

    del w_robot, w_grasps, obj_cmodel, fs_ref
    gc.collect()
    print("\nDone.")


if __name__ == "__main__":
    main()
