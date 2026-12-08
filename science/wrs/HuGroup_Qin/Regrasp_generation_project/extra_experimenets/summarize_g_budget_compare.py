#!/usr/bin/env python3
"""Summarize G5/G10/G15/G20 soft multi-step compare results into one CSV."""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_DIR = os.path.dirname(_SCRIPT_DIR)


def _load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def _load_pickle(path):
    if not os.path.isfile(path):
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def row_for(k: int, n_pose: int, num_pairs: int, note: str = ""):
    flat = os.path.join(
        _SCRIPT_DIR, "results", "hardneg_data",
        f"bottle_flat_n{n_pose}_g{k}_fps0_se2ik_nll.pickle",
    )
    thr_sum = _load_json(
        os.path.join(
            _SCRIPT_DIR, "results", f"g{k}_nll_pair_threshold", "summary.json",
        )
    )
    cmp_sum = _load_json(
        os.path.join(
            _SCRIPT_DIR, "results",
            f"g{k}_nll_soft_multistep_pairh_n{num_pairs}", "summary.json",
        )
    )
    # G5 pilot used a different compare folder name for 5000 pairs
    if cmp_sum is None and k == 5 and num_pairs == 5000:
        cmp_sum = _load_json(
            os.path.join(
                _SCRIPT_DIR, "results",
                "g5_nll_soft_multistep_pairh_n5000", "summary.json",
            )
        )

    meta = None
    if os.path.isfile(flat):
        with open(flat, "rb") as f:
            meta = pickle.load(f).get("meta", {})

    # train val F1 from checkpoint if present
    ckpt = os.path.join(
        _PROJ_DIR, "model_checkpoint",
        f"best_energy_base_model_bottle_nll_g{k}_fps0_se2ik_{n_pose}.pth",
    )
    val_f1 = None
    if os.path.isfile(ckpt):
        try:
            pack = _load_pickle(ckpt)
            # various possible keys
            for key in ("best_val_f1", "val_f1", "best_f1"):
                if isinstance(pack, dict) and key in pack:
                    val_f1 = float(pack[key])
                    break
            if val_f1 is None and isinstance(pack, dict):
                hist = pack.get("history") or pack.get("metrics_history")
                if isinstance(hist, list) and hist:
                    last = hist[-1]
                    if isinstance(last, dict) and "f1" in last:
                        val_f1 = float(last["f1"])
        except Exception:
            pass

    h = None
    h_f1 = None
    if thr_sum:
        h = thr_sum.get("h_pair_max_f1")
        h_f1 = (thr_sum.get("pair_max_f1_metrics") or {}).get("f1")
    if cmp_sum and h is None:
        h = cmp_sum.get("h")
        h_f1 = cmp_sum.get("val_f1")

    return {
        "num_grasps": k,
        "n_poses": n_pose,
        "note": note,
        "pos_rate": None if meta is None else meta.get("pos_rate"),
        "n_verified_hard": None if meta is None else meta.get("n_verified_hard"),
        "train_val_f1": val_f1,
        "h_pair_max_f1": h,
        "pair_calib_f1": h_f1,
        "nonempty_poses": None if cmp_sum is None else cmp_sum.get("nonempty_poses"),
        "n_types": None if cmp_sum is None else cmp_sum.get("n_types"),
        "n_eval_pairs": None if cmp_sum is None else cmp_sum.get("n_pairs"),
        "SH_pct": None if cmp_sum is None else cmp_sum.get("SH_pct"),
        "DH_pct": None if cmp_sum is None else cmp_sum.get("DH_pct"),
        "both_pct": None if cmp_sum is None else cmp_sum.get("both_pct"),
        "SH_only_pct": None if cmp_sum is None else cmp_sum.get("SH_only_pct"),
        "DH_only_pct": None if cmp_sum is None else cmp_sum.get("DH_only_pct"),
        "EL_ebm_success": None if cmp_sum is None else cmp_sum.get("EL_ebm_success"),
        "ET_ebm_success": None if cmp_sum is None else cmp_sum.get("ET_ebm_success"),
        "flat_exists": os.path.isfile(flat),
        "ckpt_exists": os.path.isfile(ckpt),
        "cmp_summary_exists": cmp_sum is not None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_pose_pairs", type=int, default=5000)
    p.add_argument(
        "--out_dir",
        default=os.path.join(_SCRIPT_DIR, "results", "g_budget_compare_n10k"),
    )
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = [
        row_for(5, 5000, args.num_pose_pairs, note="pilot_g5_n5k"),
        row_for(10, 10000, args.num_pose_pairs),
        row_for(15, 10000, args.num_pose_pairs),
        row_for(20, 10000, args.num_pose_pairs),
    ]
    out_csv = os.path.join(args.out_dir, "summary_table.csv")
    fields = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    out_json = os.path.join(args.out_dir, "summary_table.json")
    with open(out_json, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[OK] {out_csv}")
    for r in rows:
        print(
            f"  G{r['num_grasps']} N{r['n_poses']}: "
            f"SH={r['SH_pct']} DH={r['DH_pct']} h={r['h_pair_max_f1']} "
            f"cmp={r['cmp_summary_exists']}"
        )


if __name__ == "__main__":
    main()
