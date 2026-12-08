#!/usr/bin/env python3
"""Run collect → train → pair-calibrate → soft multi-step compare for one object/G.

Example
-------
  python run_g_budget_pipeline.py --obj_name bunny_lowpoly --num_grasps 20 \\
      --data_range 10000 --num_pose_pairs 1000 --device cuda:0
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJ_DIR = os.path.dirname(_SCRIPT_DIR)
_PY = sys.executable


def _path_tag(n_pose: int, k: int, fps_seed: int) -> str:
    return f"n{n_pose}_g{k}_fps{fps_seed}"


def _run(cmd, log_path: str):
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print(f"\n>>> {' '.join(cmd)}", flush=True)
    print(f"    log → {log_path}", flush=True)
    t0 = time.time()
    with open(log_path, "w") as logf:
        logf.write(f"CMD: {' '.join(cmd)}\n\n")
        logf.flush()
        proc = subprocess.run(
            cmd, cwd=_SCRIPT_DIR, stdout=logf, stderr=subprocess.STDOUT,
        )
    dt = time.time() - t0
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode} after {dt/60:.1f}min → {log_path}"
        )
    print(f"    OK in {dt/60:.1f}min", flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--obj_name", default="bottle")
    p.add_argument("--num_grasps", type=int, required=True)
    p.add_argument("--data_range", type=int, default=10000)
    p.add_argument("--fps_seed", type=int, default=0)
    p.add_argument("--n_hard", type=int, default=5)
    p.add_argument("--num_pose_pairs", type=int, default=5000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip_collect", action="store_true")
    p.add_argument("--skip_train", action="store_true")
    p.add_argument("--skip_calibrate", action="store_true")
    p.add_argument("--skip_compare", action="store_true")
    p.add_argument("--resume_collect", action="store_true")
    p.add_argument("--resume_compare", action="store_true")
    p.add_argument(
        "--path_loss_mode", default="pairwise_sum",
        choices=["pairwise_sum"],
        help="Soft planner path loss (default pairwise_sum / A4)",
    )
    p.add_argument(
        "--skeleton_mode", default="random",
        choices=["random", "enumerate"],
    )
    p.add_argument(
        "--compare_tag", default="",
        help="Optional suffix for compare output dir (e.g. _pairwise)",
    )
    return p.parse_args()


def main():
    args = parse_args()
    obj = str(args.obj_name)
    k = int(args.num_grasps)
    n = int(args.data_range)
    fps = int(args.fps_seed)
    tag = _path_tag(n, k, fps)

    flat = os.path.join(
        _SCRIPT_DIR, "results", "hardneg_data",
        f"{obj}_flat_{tag}_se2ik_nll.pickle",
    )
    ckpt = os.path.join(
        _PROJ_DIR, "model_checkpoint",
        f"best_energy_base_model_{obj}_nll_g{k}_fps{fps}_se2ik_{n}.pth",
    )
    thr_dir = os.path.join(_SCRIPT_DIR, "results", f"{obj}_g{k}_nll_pair_threshold")
    thr = os.path.join(thr_dir, f"best_threshold_{obj}_g{k}_nll_pair.pickle")
    out_cmp = os.path.join(
        _SCRIPT_DIR, "results",
        f"{obj}_g{k}_nll_soft_multistep_pairh_n{args.num_pose_pairs}{args.compare_tag}",
    )
    log_dir = os.path.join(
        _SCRIPT_DIR, "results", "logs", f"pipeline_{obj}_{tag}",
    )
    os.makedirs(log_dir, exist_ok=True)

    print(f"=== PIPELINE {obj} G{k} N{n} fps{fps} ===")
    print(f"  flat={flat}")
    print(f"  ckpt={ckpt}")
    print(f"  thr ={thr}")
    print(f"  cmp ={out_cmp}")

    if not args.skip_collect:
        cmd = [
            _PY, "collect_bottle_g5_se2ik_nll.py",
            "--obj_name", obj,
            "--data_range", str(n),
            "--num_grasps", str(k),
            "--fps_seed", str(fps),
            "--n_hard", str(args.n_hard),
            "--seed", str(args.seed),
            "--out", flat,
        ]
        if args.resume_collect:
            cmd.append("--resume")
        _run(cmd, os.path.join(log_dir, "01_collect.log"))
    else:
        print("[skip] collect")

    if not args.skip_train:
        cmd = [
            _PY, "train_bottle_g5_contrastive_nll.py",
            "--flat_data", flat,
            "--model_save_path", ckpt,
            "--seed", str(args.seed),
        ]
        _run(cmd, os.path.join(log_dir, "02_train.log"))
    else:
        print("[skip] train")

    if not args.skip_calibrate:
        cmd = [
            _PY, "calibrate_g5_nll_pair_threshold.py",
            "--obj_name", obj,
            "--flat_path", flat,
            "--ckpt", ckpt,
            "--out_dir", thr_dir,
            "--skip_poses", str(n),
            "--n_pairs", "20000",
            "--device", args.device,
        ]
        _run(cmd, os.path.join(log_dir, "03_calibrate.log"))
    else:
        print("[skip] calibrate")

    if not args.skip_compare:
        cmd = [
            _PY, "-u", "run_g5_nll_soft_multistep_compare.py",
            "--obj_name", obj,
            "--flat_data", flat,
            "--ckpt", ckpt,
            "--threshold_path", thr,
            "--output_dir", out_cmp,
            "--num_pose_pairs", str(args.num_pose_pairs),
            "--device", args.device,
            "--seed", str(args.seed),
            "--ktop", "50",
            "--iterations", "10",
            "--nmax", "5",
            "--batch_size", "200",
            "--path_loss_mode", args.path_loss_mode,
            "--skeleton_mode", args.skeleton_mode,
        ]
        if args.resume_compare:
            cmd.append("--resume")
        _run(cmd, os.path.join(log_dir, "04_compare.log"))
    else:
        print("[skip] compare")

    print(f"[DONE] pipeline {obj} G{k} N{n}")


if __name__ == "__main__":
    main()
