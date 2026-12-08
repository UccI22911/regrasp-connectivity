#!/usr/bin/env python3
"""Calibrate balanced shared-grasp thresholds for ranking EBM deepen.

For every (object, budget) ranking model:
  1) score E(Ta,g)+E(Tb,g) on shared-grasp data (positives AND negatives)
  2) pair-level: s=min_g E_sum, y=1 iff any shared grasp in the grasp pool
  3) pick h among recall>=0.20 maximizing precision (else closest-to-floor)
  4) save best_threshold_{obj}_ranking_{budget}_{plan_grasp_tag}.pickle

Aligned with deepen: segment soft-pass iff any(E_sum < h).
Grasp pool = plan FPS seed0 (same as graph build / Multi-Step).
"""

from __future__ import annotations

import argparse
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
from tqdm import tqdm

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import _common as C
from run_data_efficiency_multistep import resolve_ebm_path

OUT_DIR = os.path.join(_SCRIPT_DIR, "results", "ranking_thresholds")
EXTRA_SHARED_DIR = os.path.join(
    _SCRIPT_DIR, "extra_object_related", "shared_grasp_related", "shared_grasp_data"
)

MIN_RECALL = 0.20
SELECTION = C.BALANCED_SELECTION
PROTOCOL = C.BALANCED_PROTOCOL_PREFIX


def rotmat_to_6d(rotmat):
    if isinstance(rotmat, np.ndarray):
        rotmat = torch.from_numpy(rotmat.astype(np.float32))
    return rotmat[..., :, :2].reshape(*rotmat.shape[:-2], 6)


def prepare_pose_features(pos, rotmat):
    pos = np.array(pos, dtype=np.float32).flatten()
    rot_6d = rotmat_to_6d(rotmat).numpy()
    return np.concatenate([pos, rot_6d])


def shared_data_path(obj_name: str) -> str:
    if C.is_extra_object(obj_name):
        return os.path.join(EXTRA_SHARED_DIR, f"shared_{obj_name}_wrs3gripper.pickle")
    return C.get_object_paths(obj_name)["shared_val"]


def load_grasp_tensor(obj_name: str, top_n: int = 30):
    """Return (N, Dg) grasp feature tensor + original source ids."""
    grasps = C.load_plan_grasp_candidates(obj_name, top_n=top_n)
    src = np.asarray(grasps._source_indices, dtype=int)
    use_ee = C.use_ee_value_for_object(obj_name)
    rows = []
    for g in grasps:
        pos = np.array(g.ac_pos, dtype=np.float32).flatten()
        rot_6d = rotmat_to_6d(g.ac_rotmat).numpy()
        if use_ee:
            ev = g.ee_values
            if isinstance(ev, (list, np.ndarray)) and len(ev) > 0:
                ee = float(ev[0])
            else:
                ee = float(ev) if ev is not None else 0.0
            rows.append(np.concatenate([pos, rot_6d, np.array([ee], dtype=np.float32)]))
        else:
            rows.append(np.concatenate([pos, rot_6d]))
    return torch.from_numpy(np.asarray(rows, dtype=np.float32)), src


def extract_shared_gids(item):
    if len(item) >= 6:
        return item[5]
    if len(item) >= 5:
        return item[4]
    return None


def filter_shared_pairs(data):
    out = []
    for item in data:
        shared = extract_shared_gids(item)
        if shared is not None and len(shared) > 0:
            out.append(item)
    return out


def evaluate_shared_energies(model, data, grasp_poses, source_ids, device):
    """Score grasps; labels use original full-list grasp ids (source_ids)."""
    model.eval()
    scores, labels = [], []
    n_grasps = len(grasp_poses)
    grasp_np = grasp_poses.numpy()
    src = np.asarray(source_ids, dtype=int).reshape(-1)
    assert src.shape[0] == n_grasps
    src_to_local = {int(g): j for j, g in enumerate(src)}
    with torch.no_grad():
        for item in tqdm(data, desc="score shared pairs", leave=False):
            init_pos, init_rotmat = item[0]
            goal_pos, goal_rotmat = item[3]
            shared_gids = extract_shared_gids(item)
            init_pose = prepare_pose_features(init_pos, init_rotmat)
            goal_pose = prepare_pose_features(goal_pos, goal_rotmat)
            init_feat = np.tile(init_pose, (n_grasps, 1))
            goal_feat = np.tile(goal_pose, (n_grasps, 1))
            init_in = torch.from_numpy(
                np.concatenate([init_feat, grasp_np], axis=1)
            ).to(device).float()
            goal_in = torch.from_numpy(
                np.concatenate([goal_feat, grasp_np], axis=1)
            ).to(device).float()
            e_sum = (
                model(init_in).cpu().numpy().flatten()
                + model(goal_in).cpu().numpy().flatten()
            )
            label = np.zeros(n_grasps, dtype=np.float32)
            if shared_gids is not None:
                for g in shared_gids:
                    j = src_to_local.get(int(g))
                    if j is not None:
                        label[j] = 1.0
            scores.append(e_sum)
            labels.append(label)
    return scores, labels


def find_best_f1_threshold(scores, labels):
    """Legacy grasp-level max-F1 (kept only as a reference metric)."""
    all_scores = np.concatenate([s.reshape(-1) for s in scores])
    all_labels = np.concatenate([l.reshape(-1) for l in labels])
    thresholds = np.unique(np.percentile(all_scores, np.linspace(0, 100, 101)))
    best_f1, best_thr = -1.0, float(thresholds[0]) if len(thresholds) else 0.0
    history = []
    for thr in thresholds:
        pred = (all_scores <= thr).astype(int)
        acc = accuracy_score(all_labels, pred)
        prec = precision_score(all_labels, pred, zero_division=0)
        rec = recall_score(all_labels, pred, zero_division=0)
        f1 = f1_score(all_labels, pred, zero_division=0)
        history.append(
            {"threshold": float(thr), "accuracy": acc, "precision": prec,
             "recall": rec, "f1": f1}
        )
        if f1 > best_f1:
            best_f1, best_thr = float(f1), float(thr)
    metrics = {
        "accuracy": accuracy_score(all_labels, (all_scores <= best_thr).astype(int)),
        "precision": precision_score(
            all_labels, (all_scores <= best_thr).astype(int), zero_division=0
        ),
        "recall": recall_score(
            all_labels, (all_scores <= best_thr).astype(int), zero_division=0
        ),
        "f1": best_f1,
    }
    return best_thr, best_f1, history, metrics


def find_balanced_pair_threshold(scores, labels, min_recall=MIN_RECALL):
    """Pair-level threshold aligned with deepen: any(E_sum <= h) <=> min(E) <= h.

    Prefer recall >= min_recall, then maximize precision.
    Ties → higher recall, then lower (stricter) h.
    If none meet the recall floor, pick closest recall to the floor, then max P.
    """
    if not scores:
        raise ValueError("empty scores for balanced pair threshold")
    pair_scores = np.asarray([float(np.min(np.asarray(s).reshape(-1))) for s in scores])
    pair_labels = np.asarray(
        [1 if np.any(np.asarray(l).reshape(-1) > 0) else 0 for l in labels],
        dtype=int,
    )
    n_pos = int(pair_labels.sum())
    n_neg = int(len(pair_labels) - n_pos)
    if n_pos == 0:
        raise ValueError("no positive pairs (shared grasp in grasp pool)")
    if n_neg == 0:
        raise ValueError(
            "no negative pairs for pair-level precision; "
            "load unfiltered shared-grasp data (include empty-share pairs)"
        )

    thresholds = np.unique(np.percentile(pair_scores, np.linspace(0, 100, 201)))
    history = []
    # qualified: (prec, rec, -thr, thr, acc, f1)
    qualified = []
    # fallback: (-|rec-min_recall|, prec, rec, -thr, thr, acc, f1)
    fallback = None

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
        cand_fb = (-abs(rec - float(min_recall)), prec, rec, -thr, thr, acc, f1)
        if fallback is None or cand_fb > fallback:
            fallback = cand_fb
        if rec + 1e-12 >= float(min_recall):
            qualified.append((prec, rec, -thr, thr, acc, f1))

    if qualified:
        qualified.sort(reverse=True)
        prec, rec, _neg_thr, thr, acc, f1 = qualified[0]
        mode = f"rec>={min_recall:g}_max_precision"
    else:
        _gap, prec, rec, _neg_thr, thr, acc, f1 = fallback
        mode = "fallback_closest_recall_max_precision"

    metrics = {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "n_pairs": int(len(pair_labels)),
        "n_pos_pairs": n_pos,
        "n_neg_pairs": n_neg,
        "selection_mode": mode,
        "min_recall_target": float(min_recall),
    }
    return float(thr), history, metrics


def threshold_path(obj_name: str, budget: int, num_grasps: int) -> str:
    return C.ranking_threshold_path(obj_name, budget, num_grasps=num_grasps)


def calibrate_one(obj_name: str, budget: int, device, data_range: int,
                  force: bool, num_grasps: int):
    out = threshold_path(obj_name, budget, num_grasps)
    model_path = resolve_ebm_path(obj_name, budget)
    tag = C.plan_grasp_cache_tag(num_grasps)
    protocol = f"{PROTOCOL}_{tag}"
    grasp_sel = f"{C.PLAN_GRASP_SAMPLE}:{C.PLAN_GRASP_SEED}"
    if os.path.isfile(out) and not force:
        with open(out, "rb") as f:
            old = pickle.load(f)
        same_model = (
            os.path.abspath(old.get("model_path", "")) == os.path.abspath(model_path)
        )
        same_g = int(old.get("n_grasps", -1)) == int(num_grasps)
        same_sel = old.get("selection") == SELECTION
        same_proto = str(old.get("protocol", "")).startswith(PROTOCOL)
        same_grasp = str(old.get("grasp_selection", "")) == grasp_sel
        if same_model and same_g and same_sel and same_proto and same_grasp:
            print(
                f"[SKIP] {obj_name}@{budget} {tag} already balanced-calibrated "
                f"for {model_path}"
            )
            return out
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Missing EBM: {model_path}")
    data_path = shared_data_path(obj_name)
    if not os.path.isfile(data_path):
        raise FileNotFoundError(f"Missing shared data: {data_path}")

    print(f"\n=== CALIBRATE {obj_name}@{budget} {tag} (balanced pair) ===")
    print(f"  model:  {model_path}")
    print(f"  shared: {data_path}")
    print(f"  grasps: {grasp_sel} top_n={num_grasps} (same as graph / planning)")
    print(f"  rule:   pair min-energy, rec>={MIN_RECALL:g} then max precision")

    with open(data_path, "rb") as f:
        data = pickle.load(f)
    if data_range > 0:
        data = data[:data_range]
    n_raw = len(data)
    n_share_any = len(filter_shared_pairs(data))
    print(f"  pairs loaded: {n_raw} (any-shared annotation: {n_share_any})")
    if not data:
        raise RuntimeError(f"No pairs for {obj_name}")

    grasp_poses, source_ids = load_grasp_tensor(obj_name, top_n=num_grasps)
    input_dim = 18 if C.is_extra_object(obj_name) else 19
    assert grasp_poses.shape[1] + 9 == input_dim, (
        grasp_poses.shape, input_dim
    )
    model = C.load_ebm_model(model_path, device, input_dim=input_dim)

    t0 = time.time()
    scores, labels = evaluate_shared_energies(
        model, data, grasp_poses, source_ids, device
    )
    eval_t = time.time() - t0
    all_labels = np.concatenate([np.asarray(l).reshape(-1) for l in labels])
    n_pos_grasp = int(all_labels.sum())
    n_pos_pair = int(sum(1 for l in labels if np.any(np.asarray(l) > 0)))
    print(
        f"  grasp cells: {all_labels.size}  grasp-pos(in pool): {n_pos_grasp}  "
        f"pos-pairs: {n_pos_pair}/{len(labels)}"
    )
    if n_pos_grasp == 0 or n_pos_pair == 0:
        raise RuntimeError(
            f"No shared-grasp positives inside plan grasp pool "
            f"({tag}) for {obj_name}"
        )

    t1 = time.time()
    best_thr, pair_history, pair_metrics = find_balanced_pair_threshold(
        scores, labels, min_recall=MIN_RECALL
    )
    grasp_thr, grasp_f1, _grasp_hist, grasp_metrics = find_best_f1_threshold(
        scores, labels
    )
    search_t = time.time() - t1

    result = {
        "best_threshold": best_thr,
        "best_f1": float(pair_metrics["f1"]),
        "test_metrics": pair_metrics,
        "pair_metrics": pair_metrics,
        "metrics_history": pair_history,
        "grasp_f1_for_ref": {
            "threshold": float(grasp_thr),
            "f1": float(grasp_f1),
            "metrics": grasp_metrics,
        },
        "selection": SELECTION,
        "model_path": os.path.abspath(model_path),
        "data_path": os.path.abspath(data_path),
        "object": obj_name,
        "budget": int(budget),
        "input_dim": input_dim,
        "n_shared_pairs": int(n_pos_pair),
        "n_pairs_used": int(len(labels)),
        "n_grasps": int(grasp_poses.shape[0]),
        "num_grasps_requested": int(num_grasps),
        "grasp_selection": grasp_sel,
        "source_indices": np.asarray(source_ids, dtype=int),
        "eval_time": eval_t,
        "search_time": search_t,
        "protocol": protocol,
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(result, f)
    print(
        f"  [OK] h={best_thr:.6f} mode={pair_metrics['selection_mode']} "
        f"pair P/R={pair_metrics['precision']:.3f}/{pair_metrics['recall']:.3f} "
        f"(ref grasp-F1 h={grasp_thr:.6f} F1={grasp_f1:.3f}) → {out}"
    )
    del model
    C.release_memory()
    return out


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--object_list", default="configs/object_lists/objects_8.txt")
    p.add_argument("--only_objects", default="")
    p.add_argument("--budgets", default="10000,1000,5000,20000",
                   help="Prefer 10k first so paper-table eval can start sooner.")
    p.add_argument("--num_grasps", type=int, default=30,
                   help="Must match graph-build / planning grasp pool size.")
    p.add_argument("--data_range", type=int, default=20000,
                   help="Max shared-grasp pairs to load before filtering.")
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    obj_list = args.object_list
    if not os.path.isabs(obj_list):
        obj_list = os.path.join(_SCRIPT_DIR, obj_list)
    objects = C.load_object_list(obj_list)
    if args.only_objects.strip():
        objects = [o.strip() for o in args.only_objects.split(",") if o.strip()]
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = C.plan_grasp_cache_tag(args.num_grasps)
    print(f"[PROTO] calibrate BALANCED pair ranking thresholds on {device}")
    print(f"  objects={objects}")
    print(f"  budgets={budgets}")
    print(f"  grasp_pool={tag} ({C.PLAN_GRASP_SAMPLE}:{C.PLAN_GRASP_SEED})")
    print(f"  selection={SELECTION} min_recall={MIN_RECALL}")
    print(f"  out={OUT_DIR}")

    ok, fail = [], []
    for budget in budgets:
        for obj in objects:
            try:
                calibrate_one(
                    obj, budget, device, args.data_range, args.force, args.num_grasps
                )
                ok.append((obj, budget))
            except Exception as e:
                print(f"[FAIL] {obj}@{budget}: {e}")
                fail.append((obj, budget, str(e)))

    summary = os.path.join(
        OUT_DIR, f"calibration_summary_{tag}_balanced.csv"
    )
    with open(summary, "w") as f:
        f.write(
            "object,budget,num_grasps,best_threshold,selection_mode,"
            "pair_precision,pair_recall,pair_f1,n_pos_pairs,n_neg_pairs,"
            "ref_grasp_f1_thr,ref_grasp_f1,model_path,protocol,grasp_selection,status\n"
        )
        for obj, budget in ok:
            path = threshold_path(obj, budget, args.num_grasps)
            with open(path, "rb") as pf:
                r = pickle.load(pf)
            m = r.get("pair_metrics") or r.get("test_metrics") or {}
            gref = r.get("grasp_f1_for_ref") or {}
            f.write(
                f"{obj},{budget},{r.get('n_grasps', args.num_grasps)},"
                f"{r['best_threshold']},{m.get('selection_mode','')},"
                f"{m.get('precision','')},{m.get('recall','')},{m.get('f1','')},"
                f"{m.get('n_pos_pairs','')},{m.get('n_neg_pairs','')},"
                f"{gref.get('threshold','')},{gref.get('f1','')},"
                f"{r['model_path']},{r.get('protocol','')},"
                f"{r.get('grasp_selection','')},ok\n"
            )
        for obj, budget, err in fail:
            f.write(
                f"{obj},{budget},{args.num_grasps},,,,,,,,,,,,,,"
                f"{err.replace(',', ';')},fail\n"
            )
    print(f"[DONE] ok={len(ok)} fail={len(fail)} summary={summary}")
    if fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
