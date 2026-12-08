#!/usr/bin/env python3
"""Train bottle EBM with original EnergyBasedLoss: NLL + contrastive + L2 reg.

Expects flat pickle from collect_bottle_g5_se2ik_nll.py:
  features (N, 19), labels (N,)  — base 5k×5 plus verified SE(2) hard-negs.
"""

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
    "bottle_flat_n5000_g5_fps0_se2ik_nll.pickle",
)
DEFAULT_SAVE = os.path.join(
    os.path.dirname(_SCRIPT_DIR), "model_checkpoint",
    "best_energy_base_model_bottle_nll_g5_fps0_se2ik_5000.pth",
)


class FlatEnergyDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.from_numpy(np.asarray(features, dtype=np.float32))
        self.labels = torch.from_numpy(np.asarray(labels, dtype=np.float32))

    def __len__(self):
        return int(self.features.shape[0])

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--flat_data", default=DEFAULT_DATA)
    p.add_argument("--model_save_path", default="",
                   help="Default: auto from flat meta n/g/fps tag")
    p.add_argument("--train_split", type=float, default=0.7)
    p.add_argument("--val_split", type=float, default=0.1)
    p.add_argument("--batch_size", type=int, default=1024)
    p.add_argument("--num_epochs", type=int, default=100)
    p.add_argument("--early_stop_patience", type=int, default=20)
    p.add_argument("--temperature", type=float, default=0.5)
    p.add_argument("--learning_rate", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--wandb_project", type=str, default="")
    p.add_argument("--wandb_name", type=str, default="")
    args = p.parse_args()

    E.set_seed(args.seed)
    with open(args.flat_data, "rb") as f:
        payload = pickle.load(f)
    meta = payload["meta"]
    feats = payload["features"]
    labels = payload["labels"]
    k = int(meta.get("num_grasps", 0))
    n_pose = int(meta.get("data_range", meta.get("n_poses", 0)))
    fps_seed = int(str(meta.get("grasp_selection", "fps:0")).split(":")[-1])
    if meta.get("fps_seed") is not None:
        fps_seed = int(meta["fps_seed"])
    obj_name = str(meta.get("obj_name") or meta.get("object") or "bottle")
    feat_dim = int(feats.shape[-1])
    if not args.model_save_path:
        args.model_save_path = os.path.join(
            os.path.dirname(_SCRIPT_DIR), "model_checkpoint",
            f"best_energy_base_model_{obj_name}_nll_g{k}_fps{fps_seed}_se2ik_{n_pose}.pth",
        )
    if not args.wandb_project:
        args.wandb_project = f"Mid_pose_generation_nll_g{k}"
    if not args.wandb_name:
        args.wandb_name = f"{obj_name}_nll_g{k}_se2ik_{n_pose}"
    print(f"[data] {args.flat_data}")
    print(f"[meta] {meta}")
    assert k > 0, meta.get("num_grasps")
    assert meta.get("loss_target") == "contrastive_nll"
    assert meta.get("ik_collision_verified", False)
    assert feat_dim in (18, 19), feat_dim
    print(
        f"[check] obj={obj_name} K={k} poses={n_pose} feat_dim={feat_dim} "
        f"base_(T,g)={meta.get('n_base_tg')} "
        f"hard={meta.get('n_verified_hard')} flat={meta.get('n_flat_total')} "
        f"pos_rate={meta.get('pos_rate'):.3f}"
    )

    full = FlatEnergyDataset(feats, labels)
    n = len(full)
    n_train = int(n * args.train_split)
    n_val = int(n * args.val_split)
    n_test = n - n_train - n_val
    train_ds, val_ds, test_ds = random_split(
        full, [n_train, n_val, n_test],
        generator=torch.Generator().manual_seed(args.seed),
    )
    print(f"[split] train={n_train} val={n_val} test={n_test}")

    # Minimal namespace for create_data_loaders / train_model
    ns = argparse.Namespace(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=True,
        temperature=args.temperature,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        hidden_dims=[512, 512, 512],
        num_layers=3,
        dropout_rate=0.1,
        loss_type="contrastive_nll",
        lr_factor=0.5,
        lr_patience=10,
        min_lr=1e-6,
        margin=1.0,
        lambda_reg=1e-4,
        num_pairs_per_group=16,
        group_batch_size=32,
        use_perturb_hardneg=False,
        hard_neg_ratio=0.0,
        n_hard_neg_per_group=0,
        pert_pos_std=0.0,
        pert_angle_deg=0.0,
        pert_ee_std=0.0,
        model_save_path=args.model_save_path,
        obj_name=obj_name,
    )

    train_loader, val_loader, test_loader = E.create_data_loaders(
        train_ds, val_ds, test_ds, ns,
    )

    # Build model + EnergyBasedLoss directly (avoid setup_training side effects)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = E.GraspEnergyNetwork(
        input_dim=int(feats.shape[-1]),
        hidden_dims=[512, 512, 512], num_layers=3, dropout_rate=0.1,
    )
    criterion = E.EnergyBasedLoss(temperature=args.temperature)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=10, min_lr=1e-6,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.model_save_path)), exist_ok=True)
    try:
        import wandb
        wandb.init(
            project=args.wandb_project, name=args.wandb_name,
            config={**vars(args), "meta": meta},
            settings=wandb.Settings(x_save_requirements=False),
        )
    except Exception as e:
        print(f"[WARNING] wandb disabled: {e}")
        os.environ["WANDB_MODE"] = "disabled"
        try:
            import wandb
            wandb.init(mode="disabled")
        except Exception:
            pass

    print("[train] loss = NLL + contrastive + L2 reg (EnergyBasedLoss)")
    E.train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        criterion=criterion, optimizer=optimizer, scheduler=scheduler,
        device=device, num_epochs=args.num_epochs,
        save_path=args.model_save_path,
        early_stop_patience=args.early_stop_patience,
    )
    print("[eval] test set")
    try:
        E.evaluate_model(model, test_loader, device, ns)
    except Exception as e:
        # Checkpoint already saved by train_model; eval plots are best-effort.
        print(f"[WARNING] evaluate_model failed (ckpt kept): {e}")
    print(f"[OK] saved → {args.model_save_path}")


if __name__ == "__main__":
    main()
