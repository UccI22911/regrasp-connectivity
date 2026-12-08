#!/usr/bin/env python3
"""Shared one-step scoring and verification helpers; no legacy experiment entry point."""
from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXTRA = os.path.join(PROJ, "extra_experimenets")
PLANNER = os.path.join(PROJ, "experiments", "exp2_transfer_pose", "mid_pose_traj_opt")
for _p in ("/home/lqin/Desktop/wrs", EXTRA, PLANNER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _common as C
import run_extended_8object_tables as T

_spec = importlib.util.spec_from_file_location(
    "trajectory_validator_qinl",
    os.path.join(PLANNER, "trajectory_validator.py"),
)
_tv = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_tv)
validate_trajectory_candidates = _tv.validate_trajectory_candidates

OBJS = [
    "bottle", "bunny_lowpoly", "mug", "big_screwer",
    "cracker_box", "pitcher", "chips_can", "power_drill",
]
COSTS = ("Jseq", "Jseq_plus", "Jseq_h")
ARMS = (
    ("langevin", 20, 0.1, "langevin"),
    ("kopt0", 0, 0.1, "langevin"),
    ("tau0", 20, 0.0, "langevin"),
    ("nograd", 20, 0.1, "nograd"),
    ("randsel", 0, 0.1, "langevin"),  # 21x batch, no optimization: same score evaluations
)
KTOP = (200, 50, 10)
PAIR_DIR = os.path.join(EXTRA, "results", "tableI_one_step_pairs_n100")


def last_batch(result):
    hist = result["optimization_history"]
    planar = np.asarray(hist["planar_params"][-1])
    scores = np.asarray(hist["losses"][-1]).reshape(-1)
    skeleton = np.asarray(hist["skeleton_indices"][-1])
    hist.clear()
    return planar, scores, skeleton


def plus_scores(plus, T_init, T_goal, planar, skeleton):
    init_9 = plus._transform_to_9d(T_init)
    goal_9 = plus._transform_to_9d(T_goal)
    pp = torch.from_numpy(np.asarray(planar, np.float32)).to(plus.device)
    with torch.no_grad():
        mid = plus._assemble_poses(pp, np.asarray(skeleton))
        loss = plus._compute_batch_path_loss(init_9, goal_9, mid)
    return loss.detach().cpu().numpy().reshape(-1)


def hard_check(planar, skeleton, scores, k, pair, grasp_list, fs_ref,
               reasoner, obj_cm, ebm, device, h, use_ee):
    order = np.argsort(scores)
    take = order[:min(k, len(order))]
    val = validate_trajectory_candidates(
        trajectories=[planar[take]],
        stable_indices=skeleton[take],
        grasp_list=grasp_list, fs_reference_poses=fs_ref,
        grasp_reasoner=reasoner, obj_cmodel=obj_cm,
        energy_model=ebm, device=device, threshold=h,
        top_k=len(take),
        init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
        goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
        use_ee_value=use_ee, verbose=False, energy_prefilter=False,
        ranking_scores=scores[take],
    )
    return [{"feasible": bool(r["feasible"])} for r in val]


def require_ebm_stables(obj, fs_ref):
    n_stable = len(fs_ref._poses)
    expected = C.EXPECTED_N_STABLE[obj]
    if n_stable != expected:
        raise RuntimeError(f"{obj}: n_stable={n_stable} != EBM {expected}")


def load_done(path, keys):
    rows = C.load_partial_csv(path)
    return {tuple(r[k] for k in keys) for r in rows}


def batch_file(args, obj, mode, pair_id):
    os.makedirs(args.batch_dir, exist_ok=True)
    return os.path.join(args.batch_dir, f"{obj}_{mode}_{pair_id}.npz")


def save_batch(path, planar, skeleton, common):
    np.savez(
        path, planar=np.asarray(planar), skeleton=np.asarray(skeleton),
        common=np.asarray(common),
    )


def load_batch(path):
    last = -1
    for _ in range(50):
        size = os.path.getsize(path)
        if size > 0 and size == last:
            break
        last = size
        time.sleep(0.2)
    z = np.load(path)
    return z["planar"], z["skeleton"], z["common"]


def write_checked(obj, mode, pair_id, checked, common, dt, fields, out, done):
    full = round(100.0 * np.mean([r["feasible"] for r in checked]), 2)
    for k in KTOP:
        n_valid = sum(1 for r in checked[:k] if r["feasible"])
        row = {
            "object": obj, "method": mode, "pair_id": pair_id,
            "ktop": k, "sv_common": round(C.compute_sv(checked, k), 2),
            "n_valid": n_valid, "n_checked": min(k, len(checked)),
            "full_rate": full, "n_batch": len(common),
            "planning_time": round(dt, 4),
        }
        C.append_csv_row(row, fields, out)
        done.add((obj, mode, str(pair_id), str(k)))


def pair_done(done, obj, mode, pair_id):
    return all((obj, mode, str(pair_id), str(k)) in done for k in KTOP)








