#!/usr/bin/env python3
"""Batch-train ranking-loss EBMs for the 8-object ACCESS2026 plan.

Stage 1: data_range=20000 → canonical checkpoint paths used by Table I/III.
Stage 3: data_range in {1000,5000,10000} → size-suffixed checkpoints; 20k
reuses Stage 1.

Examples
--------
    # Smoke-test one object at 20k
    python run_train_ranking_batch.py --only_objects bottle --data_ranges 20000

    # Stage 1: all 8 objects at 20k
    python run_train_ranking_batch.py --data_ranges 20000

    # Stage 3: 1k/5k/10k for all objects
    python run_train_ranking_batch.py --data_ranges 1000,5000,10000
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
PYTHON = sys.executable

ORIG_TRAIN = os.path.join(BASE_DIR, "train", "energy_model_train.py")
EXTRA_TRAIN = os.path.join(
    BASE_DIR, "extra_experimenets", "extra_object_related", "train", "energy_model_train.py"
)
GRASP_DIR = os.path.join(BASE_DIR, "experiments", "exp1-grasp_pose", "grasp")
MODEL_DIR = os.path.join(BASE_DIR, "model_checkpoint")
EXTRA_SHARED = os.path.join(
    BASE_DIR, "extra_experimenets", "extra_object_related",
    "shared_grasp_related", "shared_grasp_data",
)
EXTRA_GRASP = os.path.join(
    BASE_DIR, "extra_experimenets", "extra_object_related", "grasp", "data",
)
EXTRA_MODEL = os.path.join(
    BASE_DIR, "extra_experimenets", "extra_object_related", "model_checkpoint",
)

# Original 4: 19D with ee_value. Extra 4: 18D no_eevalue.
OBJECT_SPECS = {
    "bottle": {
        "group": "orig",
        "data": os.path.join(GRASP_DIR, "SharedGraspNetwork_bottle_experiment_data_final_352_with_goal.pickle"),
        "grasp": os.path.join(GRASP_DIR, "bottle_grasp_352.pickle"),
        "canonical": os.path.join(MODEL_DIR, "best_energy_base_model_bottle.pth"),
        "sized": os.path.join(MODEL_DIR, "best_energy_base_model_bottle_ranking_{n}.pth"),
    },
    "bunny_lowpoly": {
        "group": "orig",
        "data": os.path.join(GRASP_DIR, "SharedGraspNetwork_bunny_lowpoly_experiment_data_final_217_with_goal.pickle"),
        "grasp": os.path.join(GRASP_DIR, "bunny_lowpoly_grasp_217.pickle"),
        "canonical": os.path.join(MODEL_DIR, "best_energy_base_model_bunny_lowpoly.pth"),
        "sized": os.path.join(MODEL_DIR, "best_energy_base_model_bunny_lowpoly_ranking_{n}.pth"),
    },
    "mug": {
        "group": "orig",
        "data": os.path.join(GRASP_DIR, "SharedGraspNetwork_mug_experiment_data_final_195_with_goal.pickle"),
        "grasp": os.path.join(GRASP_DIR, "mug_grasp_195.pickle"),
        "canonical": os.path.join(MODEL_DIR, "best_energy_base_model_mug.pth"),
        "sized": os.path.join(MODEL_DIR, "best_energy_base_model_mug_ranking_{n}.pth"),
    },
    "big_screwer": {
        "group": "orig",
        "data": os.path.join(GRASP_DIR, "SharedGraspNetwork_big_screwer_experiment_data_final_236_with_goal.pickle"),
        "grasp": os.path.join(GRASP_DIR, "big_screwer_grasp_236.pickle"),
        "canonical": os.path.join(MODEL_DIR, "best_energy_base_model_big_screwer.pth"),
        "sized": os.path.join(MODEL_DIR, "best_energy_base_model_big_screwer_ranking_{n}.pth"),
    },
    "pitcher": {
        "group": "extra",
        "data": os.path.join(EXTRA_SHARED, "shared_pitcher_wrs3gripper.pickle"),
        "grasp": os.path.join(EXTRA_GRASP, "pitcher_grasp_wrs3gripper_224.pickle"),
        "canonical": os.path.join(EXTRA_MODEL, "ebm_pitcher_wrs3gripper_no_eevalue.pth"),
        "sized": os.path.join(EXTRA_MODEL, "ebm_pitcher_wrs3gripper_no_eevalue_ranking_{n}.pth"),
    },
    "cracker_box": {
        "group": "extra",
        "data": os.path.join(EXTRA_SHARED, "shared_cracker_box_wrs3gripper.pickle"),
        "grasp": os.path.join(EXTRA_GRASP, "cracker_box_wrs3gripper_grasp_244.pickle"),
        "canonical": os.path.join(EXTRA_MODEL, "ebm_cracker_box_wrs3gripper_no_eevalue.pth"),
        "sized": os.path.join(EXTRA_MODEL, "ebm_cracker_box_wrs3gripper_no_eevalue_ranking_{n}.pth"),
    },
    "chips_can": {
        "group": "extra",
        "data": os.path.join(EXTRA_SHARED, "shared_chips_can_wrs3gripper.pickle"),
        "grasp": os.path.join(EXTRA_GRASP, "chips_can_wrs3gripper_grasp_206.pickle"),
        "canonical": os.path.join(EXTRA_MODEL, "ebm_chips_can_wrs3gripper_no_eevalue.pth"),
        "sized": os.path.join(EXTRA_MODEL, "ebm_chips_can_wrs3gripper_no_eevalue_ranking_{n}.pth"),
    },
    "power_drill": {
        "group": "extra",
        "data": os.path.join(EXTRA_SHARED, "shared_power_drill_wrs3gripper.pickle"),
        "grasp": os.path.join(EXTRA_GRASP, "power_drill_wrs3gripper_grasp_251.pickle"),
        "canonical": os.path.join(EXTRA_MODEL, "ebm_power_drill_wrs3gripper_no_eevalue.pth"),
        "sized": os.path.join(EXTRA_MODEL, "ebm_power_drill_wrs3gripper_no_eevalue_ranking_{n}.pth"),
    },
}


def _save_path(spec: dict, data_range: int, variant: str = "ranking") -> str:
    """Save path for a training variant.

    variant='ranking': legacy random-pool ranking (may overwrite paper paths at 20k)
    variant='pert':    ranking + feasible-grasp perturbation hard neg (new paths)
    """
    if variant == "pert":
        sized = spec["sized"].replace("_ranking_{n}.pth", "_ranking_pert_{n}.pth")
        if "{n}" not in sized:
            # sized already had ranking_{n}; ensure pert tag
            sized = spec["sized"].replace("ranking_{n}", "ranking_pert_{n}")
        return sized.format(n=data_range)
    if data_range >= 20000:
        return spec["canonical"]
    return spec["sized"].format(n=data_range)


def _build_cmd(obj: str, spec: dict, data_range: int, args) -> list[str]:
    save_path = _save_path(spec, data_range, variant=args.variant)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    train_py = ORIG_TRAIN if spec["group"] == "orig" else EXTRA_TRAIN
    tag = "pert" if args.variant == "pert" else "ranking"
    wandb_name = f"{tag}_{obj}_n{data_range}"
    cmd = [
        PYTHON, train_py,
        "--obj_name", obj,
        "--data_path", spec["data"],
        "--grasp_data_path", spec["grasp"],
        "--model_save_path", save_path,
        "--data_range", str(data_range),
        "--loss_type", "ranking",
        "--num_epochs", str(args.num_epochs),
        "--early_stop_patience", str(args.early_stop_patience),
        "--group_batch_size", str(args.group_batch_size),
        "--num_pairs_per_group", str(args.num_pairs_per_group),
        "--margin", str(args.margin),
        "--lambda_reg", str(args.lambda_reg),
        "--seed", str(args.seed),
        "--wandb_project", args.wandb_project,
        "--wandb_name", wandb_name,
        "--num_workers", str(args.num_workers),
        "--hard_neg_ratio", str(args.hard_neg_ratio),
        "--n_hard_neg_per_group", str(args.n_hard_neg_per_group),
        "--pert_pos_std", str(args.pert_pos_std),
        "--pert_angle_deg", str(args.pert_angle_deg),
        "--pert_ee_std", str(args.pert_ee_std),
    ]
    if args.variant == "pert":
        cmd.append("--use_perturb_hardneg")
    else:
        cmd.append("--no_perturb_hardneg")
    # Extra-object script defaults to 18D (no --use_ee_value). Orig script is always 19D.
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Batch ranking-loss EBM training")
    parser.add_argument("--only_objects", type=str, default="",
                        help="Comma-separated subset, e.g. bottle,mug")
    parser.add_argument("--data_ranges", type=str, default="20000",
                        help="Comma-separated pose budgets, e.g. 1000,5000,10000,20000")
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--early_stop_patience", type=int, default=20)
    parser.add_argument("--group_batch_size", type=int, default=32)
    parser.add_argument("--num_pairs_per_group", type=int, default=16)
    parser.add_argument("--margin", type=float, default=1.0)
    parser.add_argument("--lambda_reg", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--wandb_project", type=str, default="Mid_pose_generation_ranking")
    parser.add_argument("--variant", type=str, default="pert", choices=["ranking", "pert"],
                        help="'pert'=feasible-grasp perturbation hard neg (default); "
                             "'ranking'=legacy pool-random negatives")
    parser.add_argument("--hard_neg_ratio", type=float, default=0.7)
    parser.add_argument("--n_hard_neg_per_group", type=int, default=16)
    parser.add_argument("--pert_pos_std", type=float, default=0.008)
    parser.add_argument("--pert_angle_deg", type=float, default=12.0)
    parser.add_argument("--pert_ee_std", type=float, default=0.0,
                        help="Disabled: hard-neg never perturbs jaw/ee")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--skip_existing", action="store_true",
                        help="Skip jobs whose save_path already exists")
    args = parser.parse_args()

    objects = list(OBJECT_SPECS.keys())
    if args.only_objects.strip():
        objects = [o.strip() for o in args.only_objects.split(",") if o.strip()]
        for o in objects:
            if o not in OBJECT_SPECS:
                raise SystemExit(f"Unknown object: {o}")

    ranges = [int(x) for x in args.data_ranges.split(",") if x.strip()]
    jobs = []
    for obj in objects:
        for n in ranges:
            spec = OBJECT_SPECS[obj]
            save = _save_path(spec, n, variant=args.variant)
            if args.skip_existing and os.path.isfile(save):
                print(f"[SKIP] {obj} n={n} exists: {save}")
                continue
            for key in ("data", "grasp"):
                if not os.path.isfile(spec[key]):
                    raise SystemExit(f"Missing {key} for {obj}: {spec[key]}")
            jobs.append((obj, n, _build_cmd(obj, spec, n, args), save))

    print(f"Planned jobs: {len(jobs)}")
    for obj, n, cmd, save in jobs:
        print(f"  - {obj} n={n} → {save}")
        if args.dry_run:
            print("    CMD:", " ".join(cmd))

    if args.dry_run:
        return

    log_dir = os.path.join(SCRIPT_DIR, "results", "logs", "ranking_train")
    os.makedirs(log_dir, exist_ok=True)
    results = []
    for obj, n, cmd, save in jobs:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        log_path = os.path.join(log_dir, f"{obj}_n{n}_{stamp}.log")
        print(f"\n===== TRAIN {obj} n={n} =====")
        print(f"log: {log_path}")
        t0 = time.time()
        env = os.environ.copy()
        env.setdefault("WANDB_MODE", "disabled")
        env["PYTHONUNBUFFERED"] = "1"
        with open(log_path, "w") as logf:
            proc = subprocess.run(
                cmd, stdout=logf, stderr=subprocess.STDOUT,
                cwd=os.path.dirname(cmd[1]), env=env,
            )
        elapsed = time.time() - t0
        ok = proc.returncode == 0 and os.path.isfile(save)
        results.append((obj, n, ok, elapsed, save, log_path))
        print(f"[{'OK' if ok else 'FAIL'}] {obj} n={n} in {elapsed/60:.1f} min  rc={proc.returncode}")

    print("\n===== SUMMARY =====")
    for obj, n, ok, elapsed, save, log_path in results:
        print(f"{'OK' if ok else 'FAIL':4s} {obj:14s} n={n:<6d} {elapsed/60:6.1f}min  {save}")
    n_fail = sum(1 for r in results if not r[2])
    if n_fail:
        raise SystemExit(f"{n_fail} job(s) failed")


if __name__ == "__main__":
    main()
