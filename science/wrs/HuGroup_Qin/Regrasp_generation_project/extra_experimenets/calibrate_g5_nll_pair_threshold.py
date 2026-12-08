#!/usr/bin/env python3
"""Build a shared-grasp pair dataset and calibrate pair-level energy threshold h.

Why
---
Multi-step soft success uses:
    min_g [ E(Ta,g) + E(Tb,g) ] < h
so h must be calibrated at the *pair* level, not on single-point E(T,g).

Protocol
--------
1) Load SharedGraspNetwork bottle pairs, skip the first `skip_poses` items
   (same prefix used for NLL training poses; default follows flat meta).
2) Keep up to `n_pairs` held-out pairs (positives AND empty-share negatives).
3) Remap labels to the FPS-GK grasp pool from flat meta:
       y_pair = 1 iff shared_gids ∩ GK nonempty
4) Score every pair with the NLL EBM:
       s_g = E(Ta,g) + E(Tb,g),   s_pair = min_g s_g
5) Calibrate:
   - pair max-F1  (primary for this pilot)
   - balanced: recall>=0.20 then max precision (same as ranking deepen)
6) Save the constructed pair dataset + threshold pickle/json.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAIN_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "train")
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _TRAIN_DIR)
import _common as C
import energy_model_train as E
from run_calibrate_ranking_thresholds import (
    evaluate_shared_energies,
    find_balanced_pair_threshold,
    find_best_f1_threshold,
)

DEFAULT_FLAT = os.path.join(
    _SCRIPT_DIR, "results", "hardneg_data",
    "bottle_flat_n5000_g5_fps0_se2ik_nll.pickle",
)
DEFAULT_CKPT = os.path.join(
    os.path.dirname(_SCRIPT_DIR), "model_checkpoint",
    "best_energy_base_model_bottle_nll_g5_fps0_se2ik_5000.pth",
)


def _load_ebm(ckpt_path, device, input_dim: int = 19):
    model = E.GraspEnergyNetwork(
        input_dim=int(input_dim), hidden_dims=[512, 512, 512], num_layers=3,
        dropout_rate=0.1,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _load_grasp_tensor(flat_path: str):
    with open(flat_path, "rb") as f:
        pack = pickle.load(f)
    src = np.asarray(pack["meta"]["grasp_source_indices"], dtype=int)
    k = int(pack["meta"]["num_grasps"])
    # grouped base slots 0..K-1 share the same grasp features across poses
    gf = pack["grouped_features"]  # (N, K+n_hard, 18|19)
    feat_dim = int(gf.shape[-1])
    grasp_np = gf[0, :k, 9:].astype(np.float32)
    grasp_dim = feat_dim - 9
    assert grasp_np.shape == (len(src), grasp_dim), grasp_np.shape
    assert len(src) == k, (len(src), k)
    assert feat_dim in (18, 19), feat_dim
    return torch.from_numpy(grasp_np), src, pack["meta"]


def find_pair_max_f1_threshold(scores, labels):
    """Pair-level max-F1: pred = 1 iff min_g E_sum <= h."""
    pair_scores = np.asarray(
        [float(np.min(np.asarray(s).reshape(-1))) for s in scores], dtype=np.float64
    )
    pair_labels = np.asarray(
        [1 if np.any(np.asarray(l).reshape(-1) > 0) else 0 for l in labels],
        dtype=int,
    )
    n_pos = int(pair_labels.sum())
    n_neg = int(len(pair_labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(f"need both classes; got pos={n_pos} neg={n_neg}")

    thresholds = np.unique(np.percentile(pair_scores, np.linspace(0, 100, 401)))
    best = None
    history = []
    for thr in thresholds:
        thr = float(thr)
        pred = (pair_scores <= thr).astype(int)
        acc = float(accuracy_score(pair_labels, pred))
        prec = float(precision_score(pair_labels, pred, zero_division=0))
        rec = float(recall_score(pair_labels, pred, zero_division=0))
        f1 = float(f1_score(pair_labels, pred, zero_division=0))
        history.append(
            {
                "threshold": thr,
                "accuracy": acc,
                "precision": prec,
                "recall": rec,
                "f1": f1,
                "level": "pair",
            }
        )
        cand = (f1, prec, rec, -thr, thr, acc)
        if best is None or cand > best:
            best = cand
    f1, prec, rec, _neg_thr, thr, acc = best
    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "n_pairs": int(len(pair_labels)),
        "n_pos_pairs": n_pos,
        "n_neg_pairs": n_neg,
        "selection_mode": "pair_max_f1",
        "pair_score_pos_mean": float(pair_scores[pair_labels == 1].mean()),
        "pair_score_neg_mean": float(pair_scores[pair_labels == 0].mean()),
        "pair_score_gap": float(
            pair_scores[pair_labels == 0].mean() - pair_scores[pair_labels == 1].mean()
        ),
    }
    return float(thr), history, metrics, pair_scores, pair_labels


def build_heldout_pairs(shared_path: str, skip: int, n_pairs: int, seed: int):
    with open(shared_path, "rb") as f:
        data = pickle.load(f)
    pool = data[skip:]
    if n_pairs > 0 and len(pool) > n_pairs:
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(pool), size=n_pairs, replace=False)
        idx.sort()
        pool = [pool[i] for i in idx]
    return pool, len(data)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--obj_name", default="",
                   help="Default: from flat meta")
    p.add_argument("--shared_path", default="",
                   help="Default: shared pose data for obj_name")
    p.add_argument("--flat_path", default=DEFAULT_FLAT)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--out_dir", default="",
                   help="Default: results/{obj}_g{K}_nll_pair_threshold")
    p.add_argument("--skip_poses", type=int, default=-1,
                   help="Skip SharedGraspNetwork prefix; -1 = flat meta data_range")
    p.add_argument("--n_pairs", type=int, default=20000,
                   help="Held-out pairs to keep (0 = all after skip)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--min_recall", type=float, default=0.20)
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    print("[1] load FPS-GK grasps + EBM")
    grasp_poses, source_ids, flat_meta = _load_grasp_tensor(args.flat_path)
    k = int(flat_meta["num_grasps"])
    obj_name = args.obj_name or str(
        flat_meta.get("obj_name") or flat_meta.get("object") or "bottle"
    )
    input_dim = int(flat_meta.get("feat_dim", 9 + grasp_poses.shape[1]))
    if args.skip_poses < 0:
        args.skip_poses = int(flat_meta.get("data_range", flat_meta.get("n_poses", 0)))
    if not args.shared_path:
        args.shared_path = C.get_shared_pose_data_path(obj_name)
    if not args.out_dir:
        args.out_dir = os.path.join(
            _SCRIPT_DIR, "results", f"{obj_name}_g{k}_nll_pair_threshold"
        )
    os.makedirs(args.out_dir, exist_ok=True)
    print(f"  obj={obj_name} G{k} input_dim={input_dim} source ids: {source_ids.tolist()}")
    model = _load_ebm(args.ckpt, device, input_dim=input_dim)

    print("[2] construct held-out shared-grasp pair dataset")
    pairs, n_raw = build_heldout_pairs(
        args.shared_path, args.skip_poses, args.n_pairs, args.seed
    )
    print(
        f"  shared raw={n_raw}  skip={args.skip_poses}  "
        f"kept={len(pairs)}  seed={args.seed}"
    )

    print(f"[3] score E(Ta,g)+E(Tb,g) on G{k} pool")
    t0 = time.time()
    scores, labels = evaluate_shared_energies(
        model, pairs, grasp_poses, source_ids, device
    )
    eval_t = time.time() - t0
    n_pos_pair = int(sum(1 for l in labels if np.any(np.asarray(l) > 0)))
    n_pos_cell = int(sum(int(np.asarray(l).sum()) for l in labels))
    print(
        f"  scored in {eval_t:.1f}s  pos_pairs={n_pos_pair}/{len(labels)}  "
        f"pos_cells={n_pos_cell}/{len(labels) * len(source_ids)}"
    )
    if n_pos_pair == 0 or n_pos_pair == len(labels):
        raise RuntimeError("need both positive and negative pairs for calibration")

    print("[4] calibrate pair-level h")
    h_f1, hist_f1, m_f1, pair_scores, pair_labels = find_pair_max_f1_threshold(
        scores, labels
    )
    h_bal, hist_bal, m_bal = find_balanced_pair_threshold(
        scores, labels, min_recall=args.min_recall
    )
    h_grasp, grasp_f1, _, m_grasp = find_best_f1_threshold(scores, labels)

    print(
        f"  pair max-F1 : h={h_f1:.6f}  "
        f"P/R/F1={m_f1['precision']:.3f}/{m_f1['recall']:.3f}/{m_f1['f1']:.3f}  "
        f"gap={m_f1['pair_score_gap']:.3f}"
    )
    print(
        f"  pair balanced: h={h_bal:.6f}  "
        f"P/R/F1={m_bal['precision']:.3f}/{m_bal['recall']:.3f}/{m_bal['f1']:.3f}  "
        f"mode={m_bal['selection_mode']}"
    )
    print(
        f"  ref grasp-F1 : h={h_grasp:.6f}  F1={grasp_f1:.3f}  "
        f"(NOT for multi-step; old pilot used single-point ~ -3.26)"
    )

    protocol = f"{obj_name}_g{k}_heldout_shared_pair_v1"
    dataset = {
        "protocol": protocol,
        "obj_name": obj_name,
        "shared_path": os.path.abspath(args.shared_path),
        "flat_path": os.path.abspath(args.flat_path),
        "ckpt": os.path.abspath(args.ckpt),
        "skip_poses": int(args.skip_poses),
        "n_pairs": int(len(pairs)),
        "seed": int(args.seed),
        "num_grasps": int(k),
        "input_dim": int(input_dim),
        "grasp_source_indices": np.asarray(source_ids, dtype=int),
        "pair_scores_min": pair_scores.astype(np.float32),
        "pair_labels": pair_labels.astype(np.int8),
        "per_grasp_e_sum": [np.asarray(s, dtype=np.float32) for s in scores],
        "per_grasp_labels": [np.asarray(l, dtype=np.float32) for l in labels],
        "flat_meta": flat_meta,
    }
    data_path = os.path.join(args.out_dir, f"{obj_name}_g{k}_shared_pairs_heldout.pickle")
    with open(data_path, "wb") as f:
        pickle.dump(dataset, f)

    result = {
        "best_threshold": float(h_f1),
        "selection": "pair_max_f1",
        "obj_name": obj_name,
        "pair_max_f1": {"threshold": float(h_f1), **m_f1},
        "pair_balanced": {"threshold": float(h_bal), **m_bal},
        "grasp_f1_for_ref": {
            "threshold": float(h_grasp),
            "f1": float(grasp_f1),
            "metrics": m_grasp,
        },
        "old_single_point_h_ref": -3.2558250427246094,
        "model_path": os.path.abspath(args.ckpt),
        "data_path": os.path.abspath(data_path),
        "shared_path": os.path.abspath(args.shared_path),
        "n_grasps": int(len(source_ids)),
        "num_grasps": int(k),
        "input_dim": int(input_dim),
        "source_indices": np.asarray(source_ids, dtype=int),
        "eval_time": float(eval_t),
        "protocol": protocol,
        "metrics_history_pair_max_f1": hist_f1,
        "metrics_history_pair_balanced": hist_bal,
    }
    thr_path = os.path.join(
        args.out_dir, f"best_threshold_{obj_name}_g{k}_nll_pair.pickle"
    )
    with open(thr_path, "wb") as f:
        pickle.dump(result, f)

    summary = {
        "obj_name": obj_name,
        "num_grasps": int(k),
        "input_dim": int(input_dim),
        "h_pair_max_f1": float(h_f1),
        "pair_max_f1_metrics": {
            key: m_f1[key] for key in m_f1 if key != "selection_mode"
        },
        "h_pair_balanced": float(h_bal),
        "pair_balanced_metrics": {
            key: m_bal[key]
            for key in m_bal if not isinstance(m_bal[key], (list, dict))
        },
        "h_grasp_f1_ref": float(h_grasp),
        "old_single_point_h_ref": -3.2558250427246094,
        "n_pairs": int(len(pairs)),
        "n_pos_pairs": n_pos_pair,
        "data_path": data_path,
        "threshold_path": thr_path,
        "ckpt": args.ckpt,
    }
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"[OK] dataset → {data_path}")
    print(f"[OK] threshold → {thr_path}")
    print(
        f"[compare] old single-point h={-3.2558:.4f}  →  "
        f"new pair max-F1 h={h_f1:.4f}  (delta={h_f1 + 3.2558:.4f})"
    )


if __name__ == "__main__":
    main()
