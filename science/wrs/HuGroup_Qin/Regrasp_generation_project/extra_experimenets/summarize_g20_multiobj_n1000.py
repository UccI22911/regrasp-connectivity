#!/usr/bin/env python3
"""Summarize multi-object G20 × 1000-pair pairwise SH vs DH results."""

from __future__ import annotations

import argparse
import csv
import json
import os

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

DEFAULT_OBJS = [
    "bunny_lowpoly",
    "big_screwer",
    "mug",
    "power_drill",
    "pitcher",
    "cracker_box",
    "chips_can",
]


def _load_json(path):
    if not os.path.isfile(path):
        return None
    with open(path) as f:
        return json.load(f)


def row_for(obj: str, k: int = 20, n_pairs: int = 1000, tag: str = "_pairwise"):
    cmp_sum = _load_json(
        os.path.join(
            _SCRIPT_DIR, "results",
            f"{obj}_g{k}_nll_soft_multistep_pairh_n{n_pairs}{tag}",
            "summary.json",
        )
    )
    thr_sum = _load_json(
        os.path.join(
            _SCRIPT_DIR, "results", f"{obj}_g{k}_nll_pair_threshold", "summary.json",
        )
    )
    sh = None if cmp_sum is None else cmp_sum.get("SH_pct")
    dh = None if cmp_sum is None else cmp_sum.get("DH_pct")
    gap = None if (sh is None or dh is None) else float(dh) - float(sh)
    return {
        "obj_name": obj,
        "num_grasps": k,
        "n_pairs": None if cmp_sum is None else cmp_sum.get("n_pairs"),
        "n_poses": None if cmp_sum is None else cmp_sum.get("n_poses"),
        "n_stable": None if cmp_sum is None else cmp_sum.get("n_stable"),
        "expected_n_stable": None if cmp_sum is None else cmp_sum.get("expected_n_stable"),
        "input_dim": None if cmp_sum is None else cmp_sum.get("input_dim"),
        "path_loss_mode": None if cmp_sum is None else cmp_sum.get("path_loss_mode"),
        "h_pair_max_f1": None if cmp_sum is None else cmp_sum.get("h"),
        "pair_calib_f1": None if cmp_sum is None else cmp_sum.get("val_f1"),
        "SH_pct": sh,
        "DH_pct": dh,
        "gap_DH_minus_SH_pp": gap,
        "both_pct": None if cmp_sum is None else cmp_sum.get("both_pct"),
        "SH_only_pct": None if cmp_sum is None else cmp_sum.get("SH_only_pct"),
        "DH_only_pct": None if cmp_sum is None else cmp_sum.get("DH_only_pct"),
        "EL_ebm_success": None if cmp_sum is None else cmp_sum.get("EL_ebm_success"),
        "ET_ebm_success": None if cmp_sum is None else cmp_sum.get("ET_ebm_success"),
        "cmp_summary_exists": cmp_sum is not None,
        "thr_summary_exists": thr_sum is not None,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--num_grasps", type=int, default=20)
    p.add_argument("--num_pose_pairs", type=int, default=1000)
    p.add_argument("--compare_tag", default="_pairwise")
    p.add_argument(
        "--out_dir",
        default=os.path.join(_SCRIPT_DIR, "results", "g20_multiobj_n1000_pairwise"),
    )
    p.add_argument(
        "--include_bottle_ref", action="store_true",
        help="Append bottle G20 pairwise 5000 row as reference if present",
    )
    args = p.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    rows = [
        row_for(o, args.num_grasps, args.num_pose_pairs, args.compare_tag)
        for o in DEFAULT_OBJS
    ]
    if args.include_bottle_ref:
        bottle = _load_json(
            os.path.join(
                _SCRIPT_DIR, "results",
                "g20_nll_soft_multistep_pairh_n5000_pairwise", "summary.json",
            )
        )
        if bottle is not None:
            rows.append({
                "obj_name": "bottle_ref_n5000",
                "num_grasps": bottle.get("num_grasps"),
                "n_pairs": bottle.get("n_pairs"),
                "n_poses": bottle.get("n_poses"),
                "n_stable": 5,
                "expected_n_stable": 5,
                "input_dim": 19,
                "path_loss_mode": bottle.get("path_loss_mode"),
                "h_pair_max_f1": bottle.get("h"),
                "pair_calib_f1": bottle.get("val_f1"),
                "SH_pct": bottle.get("SH_pct"),
                "DH_pct": bottle.get("DH_pct"),
                "gap_DH_minus_SH_pp": (
                    None if bottle.get("SH_pct") is None or bottle.get("DH_pct") is None
                    else float(bottle["DH_pct"]) - float(bottle["SH_pct"])
                ),
                "both_pct": bottle.get("both_pct"),
                "SH_only_pct": bottle.get("SH_only_pct"),
                "DH_only_pct": bottle.get("DH_only_pct"),
                "EL_ebm_success": bottle.get("EL_ebm_success"),
                "ET_ebm_success": bottle.get("ET_ebm_success"),
                "cmp_summary_exists": True,
                "thr_summary_exists": True,
            })

    out_csv = os.path.join(args.out_dir, "summary_table.csv")
    fields = list(rows[0].keys())
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    with open(os.path.join(args.out_dir, "summary_table.json"), "w") as f:
        json.dump(rows, f, indent=2)

    print(f"[OK] {out_csv}")
    for r in rows:
        print(
            f"  {r['obj_name']}: SH={r['SH_pct']} DH={r['DH_pct']} "
            f"gap={r['gap_DH_minus_SH_pp']} n_stable={r['n_stable']} "
            f"done={r['cmp_summary_exists']}"
        )


if __name__ == "__main__":
    main()
