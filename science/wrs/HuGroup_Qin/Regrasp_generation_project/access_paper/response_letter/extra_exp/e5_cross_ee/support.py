#!/usr/bin/env python3
"""Shared cross-end-effector evaluation helpers; the corrected paper worker constructs the objective."""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib as L
import _common as C

from trajectory_validator import _feasible_gids_at_pose, validate_trajectory_candidates

SUCTION = {"S1", "S2", "S3"}
GRIP = {"W", "R1", "R2"}
DEEP_CELLS = [
    ("bottle", "W", "S1"),
    ("chips_can", "W", "S1"),
    ("bunny_lowpoly", "R1", "R2"),
    ("cracker_box", "S2", "W"),
]
PLAN = dict(batch_size=1000, iterations=20, lr=0.3, noise_scale=0.1)
WS = [[-0.45, 0.45], [0.1, 0.6], [0.0, 2 * np.pi]]
TAG = "e5_cross_ee"


def qseed(obj, test_ee, pid):
    s = f"{obj}|{test_ee}|{pid}".encode()
    return int(hashlib.md5(s).hexdigest()[:8], 16) % (2**31)


def family(tr, te):
    if tr == te:
        return "same"
    if tr in GRIP and te in GRIP:
        return "g2g"
    if tr in SUCTION and te in SUCTION:
        return "s2s"
    return "g2s" if tr in GRIP else "s2g"


def qpath(obj, tr, te, model, pid):
    return os.path.join(L.RESULTS, TAG, "q", obj, f"{tr}_{te}_{model}_p{pid}.json")


def wpath(obj, te, pid):
    return os.path.join(L.RESULTS, TAG, "witness", obj, f"{te}_p{pid}.json")


def ebm_grasp(hard, train_ee, use_w):
    if not use_w or train_ee not in SUCTION:
        return hard
    g = copy.deepcopy(hard)
    for x in g._grasp_list:
        x.ee_values = 0.0
    return g


def last_hist(result):
    hist = result.get("optimization_history") if result else None
    if not hist or not hist.get("planar_params") or not hist.get("losses"):
        return None, None, None
    return [hist["planar_params"][-1]], np.asarray(hist["losses"][-1]).reshape(-1), np.asarray(
        hist["skeleton_indices"][-1]
    )


def pack_val(val, k):
    top = val[:k]
    n = sum(1 for r in top if r["feasible"])
    ranks = [i + 1 for i, r in enumerate(val) if r["feasible"]]
    return {
        "sv": round(100.0 * n / k, 2) if k else 0.0,
        "n_valid": int(n),
        "top1": int(bool(top) and top[0]["feasible"]),
        "first_valid_rank": int(ranks[0]) if ranks else -1,
        "n_valid_eval": int(sum(1 for r in val if r["feasible"])),
        "n_eval": int(len(val)),
    }


def jseq_pair(ebm, pa, ra, pb, rb, gfeat, device):
    ea = C.compute_energies_for_pose(ebm, C.compute_pose_feature(pa, ra, device), gfeat, device)
    eb = C.compute_energies_for_pose(ebm, C.compute_pose_feature(pb, rb, device), gfeat, device)
    return float(np.min(ea + eb))


def mid_pose(fs, x, y, th, si):
    import wrs.basis.robot_math as rm
    bp, br = fs._poses[int(si)]
    return np.array([x, y, bp[2]]), rm.rotmat_from_euler(0, 0, th) @ br


def find_witness(pair, fs, hard, reasoner, obj_cm, dx=0.15, n_th=4):
    ic, gc = {}, {}
    init_f = set(_feasible_gids_at_pose(
        pair["init_pos"], pair["init_rotmat"], hard, reasoner, obj_cm, ic))
    goal_f = set(_feasible_gids_at_pose(
        pair["goal_pos"], pair["goal_rotmat"], hard, reasoner, obj_cm, gc))
    if not init_f or not goal_f:
        return {"has_witness": 0, "note": "endpoint_empty"}
    xs = np.arange(WS[0][0], WS[0][1] + 1e-9, dx)
    ys = np.arange(WS[1][0], WS[1][1] + 1e-9, dx)
    ths = np.linspace(0, 2 * np.pi, n_th, endpoint=False)
    for si in range(len(fs._poses)):
        for x in xs:
            for y in ys:
                for th in ths:
                    pos, rot = mid_pose(fs, x, y, th, si)
                    mid_f = set(_feasible_gids_at_pose(pos, rot, hard, reasoner, obj_cm, {}))
                    if (init_f & mid_f) and (mid_f & goal_f):
                        return {
                            "has_witness": 1,
                            "x": float(x), "y": float(y), "th": float(th),
                            "stable": int(si), "src": "grid",
                        }
    return {"has_witness": 0, "note": "grid_miss", "dx": dx, "n_th": n_th}


def cause(row, wit):
    nv = row["n_valid_eval"]
    ret = row["predicted_return"]
    if wit and not wit.get("has_witness", 0) and nv == 0:
        return "no_target_witness"
    if nv > 0 and not ret:
        return "threshold"
    if nv > 0 and row["first_valid_rank"] > row["ktop"]:
        return "ranking"
    if nv > 0:
        return "ok"
    if not wit:
        return "unresolved"
    wj, bj = wit.get("witness_jseq"), row.get("batch_best_jseq")
    if wj is not None and bj is not None and wj <= bj + 1e-6:
        return "optimizer"
    if wj is not None:
        return "landscape"
    return "unresolved"


def run_query(planner, ebm, h, pair, hard, fs, reasoner, obj_cm, device,
              use_w, ktop, eval_k):
    T0 = C.make_T(pair["init_pos"], pair["init_rotmat"])
    T1 = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
    t0 = __import__("time").time()
    result = planner.plan(
        T_init=T0, T_goal=T1, user_threshold=h, max_steps=1,
        batch_size=PLAN["batch_size"], iterations=PLAN["iterations"],
        lr=PLAN["lr"], noise_scale=PLAN["noise_scale"], verbose=False,
    )
    elapsed = __import__("time").time() - t0
    ret = int(bool(result.get("success")))
    last, scores, sk = last_hist(result)
    del result
    L.empty_cuda()
    out = {
        "predicted_return": ret, "plan_time": round(elapsed, 3),
        "sv": 0.0, "n_valid": 0, "top1": 0, "first_valid_rank": -1,
        "n_valid_eval": 0, "n_eval": 0, "batch_best_jseq": None,
        "ok_mid": None,
    }
    if last is None:
        return out
    out["batch_best_jseq"] = float(np.min(scores))
    val = validate_trajectory_candidates(
        trajectories=last, stable_indices=sk, grasp_list=hard,
        fs_reference_poses=fs, grasp_reasoner=reasoner, obj_cmodel=obj_cm,
        energy_model=ebm, device=device, threshold=h, top_k=eval_k,
        init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
        goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
        use_ee_value=use_w, energy_prefilter=False, ranking_scores=scores,
    )
    out.update(pack_val(val, ktop))
    for r in val:
        if r["feasible"]:
            pidx = int(r["particle_idx"])
            x, y, th = last[0][pidx, 0]
            si = int(np.asarray(sk)[pidx, 0] if np.asarray(sk).ndim == 2 else sk[0])
            out["ok_mid"] = {"x": float(x), "y": float(y), "th": float(th), "stable": si}
            break
    return out


def fill_witness_jseq(wit, pair, fs, ebm, ebm_g, device, use_w):
    if not wit or not wit.get("has_witness"):
        return wit
    gfeat = C.build_grasp_features(ebm_g, device, use_w)
    pos, rot = mid_pose(fs, wit["x"], wit["y"], wit["th"], wit["stable"])
    a = jseq_pair(ebm, pair["init_pos"], pair["init_rotmat"], pos, rot, gfeat, device)
    b = jseq_pair(ebm, pos, rot, pair["goal_pos"], pair["goal_rotmat"], gfeat, device)
    wit = dict(wit)
    wit["witness_jseq"] = a + b
    return wit










