#!/usr/bin/env python3
"""Post-hoc classification metrics for ranking-loss EBM checkpoints.

Finds the best energy threshold on the validation set (max F1), then reports
test accuracy / precision / recall with that fixed threshold.

Uses the same seed / train-val-test split as training (seed=42, 0.7/0.1/0.2).
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import os
import sys
import types

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, "/home/lqin/Desktop/wrs")

from run_train_ranking_batch import OBJECT_SPECS, _save_path  # noqa: E402


def _load_train_module(group: str):
    if group == "orig":
        path = os.path.join(BASE_DIR, "train", "energy_model_train.py")
    else:
        path = os.path.join(
            BASE_DIR, "extra_experimenets", "extra_object_related",
            "train", "energy_model_train.py",
        )
    # Unique module name per group to avoid caching the wrong dataset class.
    name = f"energy_model_train_{group}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    # Register before exec so dataclasses / pickling edge cases are fine.
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _collect_energies(model, loader, device):
    energies, labels = [], []
    model.eval()
    with torch.no_grad():
        for inputs, y in tqdm(loader, desc="infer", leave=False):
            e = model(inputs.to(device)).cpu().numpy().flatten()
            energies.append(e)
            labels.append(y.numpy().flatten())
    return np.concatenate(energies), np.concatenate(labels)


def eval_one(obj: str, data_range: int, batch_size: int, num_workers: int, device):
    spec = OBJECT_SPECS[obj]
    ckpt_path = _save_path(spec, data_range)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(ckpt_path)

    mod = _load_train_module(spec["group"])
    mod.set_seed(42)

    args = argparse.Namespace(
        obj_name=obj,
        data_path=spec["data"],
        grasp_data_path=spec["grasp"],
        model_save_path=ckpt_path,
        train_split=0.7,
        val_split=0.1,
        data_range=data_range,
        data_ratio=None,
        use_6d_rotation=True,
        use_ee_value=(spec["group"] == "orig"),
        hidden_dims=[512, 512, 512],
        num_layers=3,
        dropout_rate=0.1,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=42,
        loss_type="ranking",
    )

    raw_data = mod.load_raw_data(args.data_path, args.data_ratio, args.data_range)
    indices = mod.split_data_indices(len(raw_data), args.train_split, args.val_split)
    _, val_ds, test_ds = mod.create_datasets(raw_data, indices, args)
    del raw_data

    val_loader = DataLoader(
        val_ds, shuffle=False, batch_size=batch_size,
        num_workers=num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, shuffle=False, batch_size=batch_size,
        num_workers=num_workers, pin_memory=True,
    )

    input_dim = 19 if spec["group"] == "orig" else 18
    model = mod.GraspEnergyNetwork(
        input_dim=input_dim,
        hidden_dims=args.hidden_dims,
        num_layers=args.num_layers,
        dropout_rate=args.dropout_rate,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device)

    val_e, val_l = _collect_energies(model, val_loader, device)
    val_best = mod.calculate_metrics(val_e, val_l)
    thr = val_best["optimal_threshold"]

    test_e, test_l = _collect_energies(model, test_loader, device)
    test_fixed = mod.calculate_metrics_with_fixed_threshold(test_e, test_l, thr)
    test_oracle = mod.calculate_metrics(test_e, test_l)  # reference only

    row = {
        "object": obj,
        "group": spec["group"],
        "data_range": data_range,
        "checkpoint": ckpt_path,
        "val_best_f1": float(val_best["f1"]),
        "val_threshold": float(thr),
        "test_accuracy": float(test_fixed["accuracy"]),
        "test_precision": float(test_fixed["precision"]),
        "test_recall": float(test_fixed["recall"]),
        "test_f1": float(test_fixed["f1"]),
        "test_auc": float(test_oracle["auc"]),
        "test_oracle_f1": float(test_oracle["f1"]),
        "n_val": int(len(val_l)),
        "n_test": int(len(test_l)),
        "pos_rate_test": float(test_l.mean()),
    }

    # Free GPU / RAM before next object.
    del model, val_ds, test_ds, val_loader, test_loader, val_e, val_l, test_e, test_l
    torch.cuda.empty_cache()
    return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_range", type=int, default=10000)
    p.add_argument("--only_objects", type=str, default="")
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument(
        "--out_csv",
        type=str,
        default=os.path.join(
            SCRIPT_DIR, "results", "ranking_cls_metrics",
            "ranking_10k_valF1_test_cls.csv",
        ),
    )
    args = p.parse_args()

    objects = list(OBJECT_SPECS.keys())
    if args.only_objects.strip():
        objects = [o.strip() for o in args.only_objects.split(",") if o.strip()]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}, objects={objects}, data_range={args.data_range}")

    rows = []
    for obj in objects:
        print(f"\n===== {obj} =====")
        row = eval_one(obj, args.data_range, args.batch_size, args.num_workers, device)
        rows.append(row)
        print(
            f"  thr(val F1)={row['val_threshold']:.4f}  "
            f"acc={row['test_accuracy']:.4f}  "
            f"prec={row['test_precision']:.4f}  "
            f"rec={row['test_recall']:.4f}  "
            f"f1={row['test_f1']:.4f}  auc={row['test_auc']:.4f}"
        )

    os.makedirs(os.path.dirname(args.out_csv), exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {args.out_csv}")

    print("\n===== SUMMARY (val-best-F1 threshold → test) =====")
    print(f"{'object':14s} {'acc':>8s} {'prec':>8s} {'rec':>8s} {'f1':>8s} {'thr':>10s}")
    for r in rows:
        print(
            f"{r['object']:14s} {r['test_accuracy']:8.4f} "
            f"{r['test_precision']:8.4f} {r['test_recall']:8.4f} "
            f"{r['test_f1']:8.4f} {r['val_threshold']:10.4f}"
        )
    mean_acc = np.mean([r["test_accuracy"] for r in rows])
    mean_p = np.mean([r["test_precision"] for r in rows])
    mean_r = np.mean([r["test_recall"] for r in rows])
    mean_f = np.mean([r["test_f1"] for r in rows])
    print(
        f"{'MEAN':14s} {mean_acc:8.4f} {mean_p:8.4f} {mean_r:8.4f} {mean_f:8.4f}"
    )


if __name__ == "__main__":
    main()
