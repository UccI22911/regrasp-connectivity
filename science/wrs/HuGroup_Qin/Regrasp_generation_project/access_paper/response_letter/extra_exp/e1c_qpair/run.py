#!/usr/bin/env python3
"""E1-C: Q_pair vs. shared-grasp count under the Table I setup."""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib as L


def pose_split(n, seed=42):
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    return ids[: int(0.7 * n)], ids[int(0.7 * n): int(0.8 * n)], ids[int(0.8 * n):]


def labeled(raw, ids):
    return [i for i in ids if raw[i][1] is not None]


def nll_json_path(obj):
    return os.path.join(L.RESULTS, "e1c_nll", f"{obj}.json")


def nll_model_path(obj):
    return os.path.join(L.RESULTS, "e1c_nll", f"{obj}_composed.pth")


def find_nll_ckpt(obj, n_full):
    local = nll_model_path(obj)
    if L.done(local):
        return local
    reused = os.path.join(L.RESULTS, "e1b_nll", obj, f"n{n_full}", "composed_seed0.pth")
    if L.done(reused):
        return reused
    return None


def load_nll(path, device):
    E = L._E()
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = E.GraspEnergyNetwork(
        input_dim=int(ckpt["input_dim"]), hidden_dims=[512, 512, 512],
        num_layers=3, dropout_rate=0.1,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    model.requires_grad_(False)
    return model, ckpt


def grouped_xy(raw, grasp_list, pose_ids, device, use_ee_value):
    C = L._C()
    poses = torch.stack([
        C.compute_pose_feature(
            np.asarray(raw[i][0][0], dtype=np.float32),
            np.asarray(raw[i][0][1], dtype=np.float32),
            device,
        )
        for i in pose_ids
    ])
    grasps = C.build_grasp_features(grasp_list, device, use_ee_value)
    n, k = len(pose_ids), len(grasps)
    x = torch.cat([
        poses[:, None, :].expand(n, k, -1),
        grasps[None, :, :].expand(n, k, -1),
    ], dim=2).cpu().numpy()
    source_ids = np.asarray(grasp_list._source_indices)
    y = np.zeros((n, k), dtype=np.float32)
    for row, pose_id in enumerate(pose_ids):
        feasible = raw[pose_id][1]
        if feasible is not None:
            y[row] = np.isin(source_ids, np.asarray(feasible, dtype=int))
    return x, y


def train_nll(raw, grasp_list, tr, va, device, save_path, use_ee_value, seed=0, epochs=100):
    E = L._E()
    E.set_seed(seed)
    feat_dev = torch.device("cpu")
    x, y = grouped_xy(raw, grasp_list, tr, feat_dev, use_ee_value)
    xv, yv = grouped_xy(raw, grasp_list, va, feat_dev, use_ee_value)
    x = np.ascontiguousarray(x.reshape(-1, x.shape[-1]), dtype=np.float32)
    y = np.ascontiguousarray(y.reshape(-1), dtype=np.float32)
    xv = np.ascontiguousarray(xv.reshape(-1, xv.shape[-1]), dtype=np.float32)
    yv = np.ascontiguousarray(yv.reshape(-1), dtype=np.float32)
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=1024, shuffle=True, num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(xv), torch.from_numpy(yv)),
        batch_size=2048, shuffle=False, num_workers=0,
    )
    model = E.GraspEnergyNetwork(
        input_dim=int(x.shape[-1]), hidden_dims=[512, 512, 512],
        num_layers=3, dropout_rate=0.1,
    ).to(device)
    criterion = E.EnergyBasedLoss(temperature=0.5, l2_coeff=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    best, wait, state = -1.0, 0, None
    t0 = time.time()
    print(f"  train nll n={len(x)} d={x.shape[-1]} poses={len(tr)}", flush=True)
    for epoch in range(epochs):
        model.train()
        for xb, yb in train_loader:
            if not yb.bool().any() or not (~yb.bool()).any():
                continue
            optimizer.zero_grad()
            loss = criterion(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        energies = []
        with torch.no_grad():
            for xb, _ in val_loader:
                energies.append(model(xb.to(device)).squeeze(-1).cpu().numpy())
        metrics = E.calculate_metrics(np.concatenate(energies), yv)
        print(f"  nll ep={epoch} val_f1={metrics['f1']:.3f}", flush=True)
        if metrics["f1"] > best:
            best, wait = float(metrics["f1"]), 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= 20:
                break
    model.load_state_dict(state)
    torch.save({
        "model_state_dict": state,
        "best_val_metric": best,
        "loss_type": "contrastive_nll",
        "input_dim": int(x.shape[-1]),
        "n_train_poses": len(tr),
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_s": time.time() - t0,
        "kind": "composed",
    }, save_path)
    model.to(device).eval()
    model.requires_grad_(False)
    print(f"[OK] {save_path} val_f1={best:.3f} train_s={time.time() - t0:.1f}", flush=True)
    return model


def pair_scores(model, raw, grasp_list, pairs, device, use_ee_value):
    C = L._C()
    pose_ids = sorted({i for pair in pairs for i in pair})
    poses = torch.stack([
        C.compute_pose_feature(
            np.asarray(raw[i][0][0], dtype=np.float32),
            np.asarray(raw[i][0][1], dtype=np.float32),
            device,
        )
        for i in pose_ids
    ])
    grasps = C.build_grasp_features(grasp_list, device, use_ee_value)
    n, k = len(pose_ids), len(grasps)
    x = torch.cat([
        poses[:, None, :].expand(n, k, -1),
        grasps[None, :, :].expand(n, k, -1),
    ], dim=2).reshape(n * k, -1)
    energies = np.empty(n * k, dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(x), 4096):
            energies[s:s + 4096] = model(x[s:s + 4096]).squeeze(-1).cpu().numpy()
    energies = energies.reshape(n, k)

    source_ids = np.asarray(grasp_list._source_indices)
    labels = np.zeros((n, k), dtype=np.int32)
    for row, pose_id in enumerate(pose_ids):
        feasible = raw[pose_id][1]
        if feasible is not None:
            labels[row] = np.isin(source_ids, np.asarray(feasible, dtype=int))

    index = {pose_id: row for row, pose_id in enumerate(pose_ids)}
    a = np.asarray([index[i] for i, _ in pairs])
    b = np.asarray([index[j] for _, j in pairs])
    shared = labels[a] * labels[b]
    energy_sum = energies[a] + energies[b]
    return {
        "q": np.asarray([L.q_pair(row) for row in energy_sum]),
        "pair_s": energy_sum.min(axis=1),
        "count": shared.sum(axis=1),
        "pair_y": shared.any(axis=1).astype(int),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj", default="bottle")
    p.add_argument("--loss", choices=["ranking", "nll"], default="ranking")
    p.add_argument("--n_pairs", type=int, default=2000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    tag = "e1c_table1" if args.loss == "ranking" else "e1c_nll"
    path = os.path.join(L.RESULTS, tag, f"{args.obj}.json")
    if L.done(path) and not args.force:
        print("skip", path)
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    C = L._C()
    paths = C.get_object_paths(args.obj)
    raw = L.load_pickle(paths["shared_val"])[:20000]
    grasp_list = C.load_grasp_candidates(
        args.obj, top_n=200, grasp_role="table_I_known"
    )
    tr, va, te = pose_split(len(raw))
    tr, va, te = labeled(raw, tr), labeled(raw, va), labeled(raw, te)
    if args.loss == "ranking":
        ebm = C.load_ebm_for_object(args.obj, device)
        ckpt_src = "table1_canonical"
    else:
        ckpt = find_nll_ckpt(args.obj, len(tr))
        if ckpt is None:
            ckpt = nll_model_path(args.obj)
            train_nll(raw, grasp_list, tr, va, device, ckpt,
                      C.use_ee_value_for_object(args.obj))
        ebm, meta = load_nll(ckpt, device)
        ckpt_src = ckpt
        print(f"nll ckpt={ckpt} val_f1={meta.get('best_val_metric')}", flush=True)
    te_p = L.sample_pairs(te, args.n_pairs, args.seed)
    va_p = L.sample_pairs(va, min(500, args.n_pairs), args.seed + 1)
    use_ee_value = C.use_ee_value_for_object(args.obj)
    sc_te = pair_scores(ebm, raw, grasp_list, te_p, device, use_ee_value)
    sc_va = pair_scores(ebm, raw, grasp_list, va_p, device, use_ee_value)
    h_pair, _ = L.max_f1_h(sc_va["pair_s"], sc_va["pair_y"])
    rho_all = spearmanr(-sc_te["q"], sc_te["count"])
    pos = sc_te["count"] > 0
    rho_pos = spearmanr(-sc_te["q"][pos], sc_te["count"][pos]) if pos.any() else (None, None)
    out = {
        "obj": args.obj,
        "loss": args.loss,
        "ckpt": ckpt_src,
        "setup": "Table I: 20k poses, first 200 known grasps",
        "n_train_poses": len(tr),
        "n_validation_pairs": len(va_p),
        "n_test_pairs": len(te_p),
        "n_connected_test_pairs": int(sc_te["pair_y"].sum()),
        "h_pair_val": h_pair,
        "spearman_all": {
            "rho": float(getattr(rho_all, "statistic", rho_all[0])),
            "p": float(getattr(rho_all, "pvalue", rho_all[1])),
        },
        "spearman_pos": (
            {
                "rho": float(getattr(rho_pos, "statistic", rho_pos[0])),
                "p": float(getattr(rho_pos, "pvalue", rho_pos[1])),
            }
            if pos.any() else None
        ),
        "n_zero": int((sc_te["count"] == 0).sum()),
        "pair_gate_fpr_fnr": L.fpr_fnr(
            sc_te["pair_s"], sc_te["pair_y"], h_pair
        ),
        "count_mean": float(sc_te["count"].mean()),
        "q_mean": float(sc_te["q"].mean()),
    }
    L.dump_json(path, out)
    print(path)
    print(
        f"rho={out['spearman_all']['rho']:.3f}  "
        f"rho+={out['spearman_pos']['rho'] if out['spearman_pos'] else None}  "
        f"pair-gate FPR/FNR={out['pair_gate_fpr_fnr']['fpr']:.3f}/"
        f"{out['pair_gate_fpr_fnr']['fnr']:.3f}"
    )


if __name__ == "__main__":
    main()
