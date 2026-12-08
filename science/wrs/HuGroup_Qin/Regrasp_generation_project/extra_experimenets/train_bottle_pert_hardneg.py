#!/usr/bin/env python3
"""Train bottle ranking EBM on object-pose hard-neg groups (grasp fixed)."""

from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, random_split

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAIN_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "train")
sys.path.insert(0, _TRAIN_DIR)
import energy_model_train as E

DEFAULT_DATA = os.path.join(
    _SCRIPT_DIR, "results", "hardneg_data",
    "bottle_groups_n10000_g30_fps0_se2ik.pickle",
)
DEFAULT_SAVE = os.path.join(
    os.path.dirname(_SCRIPT_DIR), "model_checkpoint",
    "best_energy_base_model_bottle_ranking_g30_fps0_se2ik_10000.pth",
)


class PrecomputedGroupedDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.float32))

    def __len__(self):
        return int(self.features.shape[0])

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grouped_data", default=DEFAULT_DATA)
    p.add_argument("--model_save_path", default=DEFAULT_SAVE)
    p.add_argument("--train_split", type=float, default=0.7)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--early_stop_patience", type=int, default=20)
    p.add_argument("--group_batch_size", type=int, default=32)
    p.add_argument("--num_pairs_per_group", type=int, default=16)
    p.add_argument("--hard_neg_ratio", type=float, default=0.7,
                   help="Fraction of pairs taken from appended hard-neg slots "
                        "(labels==0 beyond original pool still work as pool negs too)")
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--lambda_reg", type=float, default=1e-4)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    args = p.parse_args()

    E.set_seed(args.seed)
    with open(args.grouped_data, "rb") as f:
        payload = pickle.load(f)
    meta = payload["meta"]
    feats = payload["features"]
    labels = payload["labels"]
    print(f"[data] {args.grouped_data}")
    print(f"[meta] {meta}")
    assert not meta.get("jaw_perturbed", False), "jaw must not be perturbed"
    assert not meta.get("grasp_perturbed", False), "grasp must stay fixed"
    mode = meta.get("hardneg_mode", "")
    if mode and mode != "object_se2_ik_verified":
        raise SystemExit(
            f"Expected hardneg_mode=object_se2_ik_verified, got {mode!r}"
        )
    if not meta.get("ik_collision_verified", False):
        raise SystemExit("Data must be IK+collision verified hard-negs.")
    n_pool = int(meta.get("n_pool_grasps", -1))
    if n_pool != 30:
        raise SystemExit(
            f"Expected n_pool_grasps=30 (plan g30), got {n_pool}. Re-collect data."
        )
    print(
        f"[check] grasp pool size={n_pool} tag={meta.get('grasp_tag')} "
        f"hardneg={mode} verified_rate={meta.get('verified_hard_rate')}"
    )

    full = PrecomputedGroupedDataset(feats, labels)
    n = len(full)
    n_train = int(n * args.train_split)
    n_val = int(n * args.val_split)
    n_test = n - n_train - n_val
    train_ds, val_ds, test_ds = random_split(
        full, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"[split] train={n_train} val={n_val} test={n_test}")

    train_loader = DataLoader(
        train_ds, batch_size=args.group_batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.group_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds, batch_size=args.group_batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_dim = int(feats.shape[-1])
    model = E.GraspEnergyNetwork(
        input_dim=input_dim, hidden_dims=[512, 512, 512], num_layers=3, dropout_rate=0.1
    )
    # Offline hard-negs already appended → train with pool ranking only
    # (no online re-perturb). All label-0 slots (pool infeas + offline hard) are negatives.
    criterion = E.PairwiseRankingLoss(
        temperature=args.temperature,
        margin=args.margin,
        lambda_reg=args.lambda_reg,
        num_pairs_per_group=args.num_pairs_per_group,
        hard_neg_ratio=0.0,
    )
    criterion.use_perturb_hardneg = False
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.model_save_path)), exist_ok=True)
    print(f"[train] device={device} save={args.model_save_path}")
    print("[train] online perturb OFF; using offline-collected hard-negs in each group")

    model = E.train_model_ranking(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, args.num_epochs, args.model_save_path,
        early_stop_patience=args.early_stop_patience,
    )

    # Test metrics
    class _A:
        pass
    a = _A()
    a.model_save_path = args.model_save_path
    a.temperature = args.temperature
    a.margin = args.margin
    a.lambda_reg = args.lambda_reg
    a.num_pairs_per_group = args.num_pairs_per_group
    E.evaluate_model_ranking(model, test_loader, device, a)
    print("[DONE] bottle pert-nojaw EBM training finished")


if __name__ == "__main__":
    main()
