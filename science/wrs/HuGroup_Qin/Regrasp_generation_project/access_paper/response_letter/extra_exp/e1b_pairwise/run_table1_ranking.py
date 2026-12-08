#!/usr/bin/env python3
"""E1-B ranking under Table I: 20k poses, 200 known grasps."""
from __future__ import annotations

import argparse
import os
import random
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib as L
import energy_model_train as E
import _common as C


class GroupSet(Dataset):
    def __init__(self, x, y):
        self.x = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
        self.y = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def pose_split(n, seed=42):
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    return ids[: int(0.7 * n)], ids[int(0.7 * n): int(0.8 * n)], ids[int(0.8 * n):]


def labeled(pack, ids):
    keep = pack["has_feasible"]
    return [i for i in ids if keep[i]]


def budget_dir(obj, data_size):
    return os.path.join(L.RESULTS, "e1b_nll", obj, f"n{data_size}")


def model_path(obj, data_size, seed, kind):
    return os.path.join(budget_dir(obj, data_size), f"{kind}_seed{seed}.pth")


def pack_path(obj):
    return os.path.join(L.RESULTS, "e1b_rank", "packs", f"{obj}_table1_g200.pickle")


def build_pack(obj):
    out = pack_path(obj)
    if L.done(out):
        return L.load_pickle(out)
    use_ee = C.use_ee_value_for_object(obj)
    paths = C.get_object_paths(obj)
    raw = L.load_pickle(paths["shared_val"])[:20000]
    grasp_list = C.load_grasp_candidates(obj, top_n=200, grasp_role="table_I_known")
    src = {int(g): j for j, g in enumerate(np.asarray(grasp_list._source_indices, int))}
    gfeat = []
    for g in grasp_list._grasp_list:
        pos = np.asarray(g.ac_pos, np.float32).reshape(-1)
        rot6 = E.rotmat_to_6d(torch.from_numpy(np.asarray(g.ac_rotmat, np.float32))).numpy()
        if use_ee:
            raw_ee = 0.0 if g.ee_values is None else g.ee_values
            ee = float(raw_ee[0]) if isinstance(raw_ee, (list, np.ndarray)) else float(raw_ee)
            gfeat.append(np.concatenate([pos, rot6, np.array([ee], np.float32)]))
        else:
            gfeat.append(np.concatenate([pos, rot6]))
    gfeat = np.asarray(gfeat, np.float32)
    k, gd = gfeat.shape
    n = len(raw)
    feats = np.zeros((n, k, 9 + gd), np.float32)
    labs = np.zeros((n, k), np.float32)
    for i, item in enumerate(raw):
        pos = np.asarray(item[0][0], np.float32).reshape(3)
        rot6 = E.rotmat_to_6d(torch.from_numpy(np.asarray(item[0][1], np.float32))).numpy()
        pose = np.concatenate([pos, rot6])
        feats[i] = np.concatenate([np.broadcast_to(pose, (k, 9)), gfeat], 1)
        for gid in item[1] or []:
            if int(gid) in src:
                labs[i, src[int(gid)]] = 1.0
    pack = {
        "meta": {
            "obj_name": obj, "num_grasps": k, "feat_dim": int(9 + gd),
            "n_poses": n, "use_ee_value": bool(use_ee),
            "setup": "Table I: 20k poses, first 200 known grasps",
        },
        "grouped_features": feats,
        "grouped_labels": labs,
        "has_feasible": np.array([item[1] is not None for item in raw], dtype=bool),
    }
    C.ensure_dir(os.path.dirname(out))
    import pickle
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(pack, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out)
    print("[OK] pack", out, "n=", n, "k=", k, "d=", 9 + gd, flush=True)
    return pack


def pair_groups(pack, pairs, swap=True):
    feats = pack["grouped_features"]
    labs = pack["grouped_labels"]
    k = int(pack["meta"]["num_grasps"])
    pose = feats[:, 0, :9]
    gfeat = feats[0, :k, 9:]
    xs, ys = [], []
    for i, j in pairs:
        y = labs[i, :k] * labs[j, :k]
        a = np.concatenate(
            [np.broadcast_to(pose[i], (k, 9)), np.broadcast_to(pose[j], (k, 9)), gfeat],
            1,
        )
        xs.append(a)
        ys.append(y)
        if swap:
            b = np.concatenate(
                [np.broadcast_to(pose[j], (k, 9)), np.broadcast_to(pose[i], (k, 9)), gfeat],
                1,
            )
            xs.append(b)
            ys.append(y)
    return np.stack(xs, 0), np.stack(ys, 0)


def single_groups(pack, pose_ids):
    k = int(pack["meta"]["num_grasps"])
    return pack["grouped_features"][pose_ids, :k], pack["grouped_labels"][pose_ids, :k]


def make_criterion():
    crit = E.PairwiseRankingLoss(
        temperature=0.5, margin=1.0, lambda_reg=1e-4,
        num_pairs_per_group=16, hard_neg_ratio=0.7,
    )
    crit.use_perturb_hardneg = True
    crit.n_hard_neg_per_group = 16
    crit.pert_pos_std = 0.008
    crit.pert_angle_deg = 12.0
    crit.pert_ee_std = 0.0
    return crit


def fit_nll(x, y, xv, yv, device, epochs, seed, save_path, tag):
    E.set_seed(seed)
    x = np.ascontiguousarray(x.reshape(-1, x.shape[-1]), dtype=np.float32)
    y = np.ascontiguousarray(y.reshape(-1), dtype=np.float32)
    xv = np.ascontiguousarray(xv.reshape(-1, xv.shape[-1]), dtype=np.float32)
    yv = np.ascontiguousarray(yv.reshape(-1), dtype=np.float32)
    train_loader = DataLoader(GroupSet(x, y), batch_size=1024, shuffle=True, num_workers=0)
    val_loader = DataLoader(GroupSet(xv, yv), batch_size=2048, shuffle=False, num_workers=0)
    model = E.GraspEnergyNetwork(
        input_dim=int(x.shape[-1]), hidden_dims=[512, 512, 512],
        num_layers=3, dropout_rate=0.1,
    ).to(device)
    criterion = E.EnergyBasedLoss(temperature=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    C.ensure_dir(os.path.dirname(save_path))
    best, wait, state = -1.0, 0, None
    t0 = time.time()
    print(f"  train {tag} n={len(x)} d={x.shape[-1]} loss=nll", flush=True)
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
        print(f"  {tag} ep={epoch} val_f1={metrics['f1']:.3f}", flush=True)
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
    }, save_path)
    return model, time.time() - t0


def fit_ranking(x, y, xv, yv, device, epochs, seed, save_path, tag):
    E.set_seed(seed)
    train_loader = DataLoader(GroupSet(x, y), batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(GroupSet(xv, yv), batch_size=32, shuffle=False, num_workers=0)
    model = E.GraspEnergyNetwork(
        input_dim=int(x.shape[-1]), hidden_dims=[512, 512, 512],
        num_layers=3, dropout_rate=0.1,
    )
    criterion = make_criterion()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=10, min_lr=1e-6,
    )
    C.ensure_dir(os.path.dirname(save_path))
    t0 = time.time()
    print(f"  train {tag} n={len(x)} d={x.shape[-1]}", flush=True)
    model = E.train_model_ranking(
        model, train_loader, val_loader, criterion, optimizer, scheduler,
        device, epochs, save_path, early_stop_patience=20,
    )
    return model, time.time() - t0


def pair_scores(model, pack, pairs, device):
    x, y = pair_groups(pack, pairs, swap=True)
    k = int(pack["meta"]["num_grasps"])
    e = np.zeros(len(x) * k, dtype=np.float32)
    t = torch.from_numpy(x.reshape(-1, x.shape[-1])).to(device)
    with torch.no_grad():
        for s in range(0, len(t), 4096):
            e[s:s + 4096] = model(t[s:s + 4096]).squeeze(-1).cpu().numpy()
    e = 0.5 * (e.reshape(-1, 2, k)[:, 0] + e.reshape(-1, 2, k)[:, 1])
    y = y.reshape(-1, 2, k)[:, 0].astype(np.int32)
    return {
        "grasp_s": e.reshape(-1),
        "grasp_y": y.reshape(-1),
        "pair_s": e.min(axis=1),
        "pair_y": (y.sum(axis=1) > 0).astype(int),
        "q": np.array([L.q_pair(r) for r in e]),
        "count": y.sum(axis=1),
    }


def report(tag, sc, h):
    ys, yy = sc["grasp_s"], sc["grasp_y"]
    ps, py = sc["pair_s"], sc["pair_y"]
    return {
        "tag": tag, "h": h,
        "grasp": L.fpr_fnr(ys, yy, h),
        "pair": L.fpr_fnr(ps, py, h),
        "grasp_auroc": float(roc_auc_score(yy, -ys)) if yy.min() != yy.max() else None,
        "grasp_ap": float(average_precision_score(yy, -ys)) if yy.min() != yy.max() else None,
        "pair_auroc": float(roc_auc_score(py, -ps)) if py.min() != py.max() else None,
        "pair_ap": float(average_precision_score(py, -ps)) if py.min() != py.max() else None,
        "n_grasp": int(yy.size), "n_pair": int(py.size),
        "pos_grasp": int(yy.sum()), "pos_pair": int(py.sum()),
    }


def load_trained(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = E.GraspEnergyNetwork(
        input_dim=int(ckpt["input_dim"]), hidden_dims=[512, 512, 512],
        num_layers=3, dropout_rate=0.1,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    model.requires_grad_(False)
    return model, ckpt


def finished_ckpt(path, kind):
    if not L.done(path):
        return False
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt.get("kind") != kind:
        return False
    return ckpt.get("loss_type") == "contrastive_nll"


def train_budget(pack, obj, data_size, seed, device, train_ids, val_ids,
                 val_pairs, epochs, composed_mode):
    paths = {kind: model_path(obj, data_size, seed, kind) for kind in ("composed", "pairwise")}
    pose_ids = np.asarray(train_ids, dtype=int)
    jobs = []
    n_pose = min(data_size, len(pose_ids))
    if composed_mode == "train" and not finished_ckpt(paths["composed"], "composed"):
        x, y = single_groups(pack, pose_ids[:n_pose])
        xv, yv = single_groups(pack, val_ids)
        jobs.append(("composed", "contrastive_nll", x, y, xv, yv, paths["composed"]))
    if not finished_ckpt(paths["pairwise"], "pairwise"):
        subset = pose_ids[:n_pose]
        x, y = pair_groups(pack, L.sample_pairs(subset, n_pose, seed), swap=False)
        xv, yv = pair_groups(pack, val_pairs, swap=False)
        jobs.append(("pairwise", "contrastive_nll", x, y, xv, yv, paths["pairwise"]))
    for kind, loss_type, x, y, xv, yv, path in jobs:
        fit = fit_ranking if loss_type == "ranking" else fit_nll
        model, train_s = fit(
            x, y, xv, yv, device, epochs, seed, path, f"{obj}@{data_size}/{kind}",
        )
        extra = torch.load(path, map_location="cpu", weights_only=False)
        extra.update({
            "input_dim": int(x.shape[-1]),
            "obj": obj, "seed": seed, "kind": kind, "data_size": data_size,
            "n_train_poses": n_pose,
            "n_train_pairs": n_pose if kind == "pairwise" else None,
            "n_train_groups": int(len(x)),
            "n_params": sum(p.numel() for p in model.parameters()),
            "train_s": train_s,
            "loss_type": loss_type,
            "composed_mode": composed_mode,
        })
        torch.save(extra, path)
        print(f"[OK] {path} train_s={train_s:.1f}", flush=True)
    return paths


def eval_budget(pack, obj, data_size, seed, device, val_pairs, test_pairs, composed_mode, n_full=None):
    path = os.path.join(budget_dir(obj, data_size), f"eval_seed{seed}.json")
    if L.done(path):
        old = L.load_json(path)
        if (old.get("composed_mode") == composed_mode
                and old.get("composed_loss") == "contrastive_nll"
                and old.get("pairwise_loss") == "contrastive_nll"):
            print("skip", path)
            return old
    if composed_mode == "frozen":
        composed = C.load_ebm_for_object(obj, device)
        ck_c = {"n_params": sum(p.numel() for p in composed.parameters()), "train_s": 0.0,
                "n_train_poses": None}
    else:
        composed, ck_c = load_trained(model_path(obj, data_size, seed, "composed"), device)
    pairwise, ck_p = load_trained(model_path(obj, data_size, seed, "pairwise"), device)
    sc_c_val = L.composed_pair_scores(composed, pack, val_pairs, device)
    sc_p_val = pair_scores(pairwise, pack, val_pairs, device)
    h_c, f1_c = L.max_f1_h(sc_c_val["pair_s"], sc_c_val["pair_y"])
    h_p, f1_p = L.max_f1_h(sc_p_val["pair_s"], sc_p_val["pair_y"])
    out = {
        "obj": obj, "seed": seed, "data_size": data_size,
        "setup": pack["meta"]["setup"],
        "composed_loss": "contrastive_nll",
        "pairwise_loss": "contrastive_nll",
        "composed_mode": composed_mode,
        "n_train_poses": data_size,
        "n_train_pairs": data_size,
        "drop": None if n_full is None else round(1.0 - data_size / n_full, 3),
        "n_val_pairs": len(val_pairs),
        "n_test_pairs": len(test_pairs),
        "composed": report(
            "composed", L.composed_pair_scores(composed, pack, test_pairs, device), h_c,
        ),
        "pairwise": report(
            "pairwise", pair_scores(pairwise, pack, test_pairs, device), h_p,
        ),
        "val_pair_f1": {"composed": f1_c, "pairwise": f1_p},
        "n_params_composed": int(ck_c["n_params"]),
        "n_params_pairwise": int(ck_p["n_params"]),
        "train_s_composed": float(ck_c.get("train_s", 0.0)),
        "train_s_pairwise": float(ck_p["train_s"]),
    }
    L.dump_json(path, out)
    print(path, flush=True)
    return out


def parse_sizes(value):
    return [int(item) for item in value.split(",") if item.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    p.add_argument("--obj", default="bottle")
    p.add_argument("--data_sizes", default="")
    p.add_argument("--fracs", default="1.0,0.7,0.4")
    p.add_argument("--composed", choices=["frozen", "train"], default="train")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n_val_pairs", type=int, default=500)
    p.add_argument("--n_test_pairs", type=int, default=2000)
    p.add_argument("--epochs", type=int, default=100)
    args = p.parse_args()

    pack = build_pack(args.obj)
    tr, va, te = pose_split(int(pack["meta"]["n_poses"]), args.split_seed)
    tr, va, te = labeled(pack, tr), labeled(pack, va), labeled(pack, te)
    n_full = len(tr)
    if args.data_sizes.strip():
        sizes = parse_sizes(args.data_sizes)
    else:
        sizes = [max(2, int(round(n_full * float(f)))) for f in args.fracs.split(",") if f.strip()]
    val_pairs = L.sample_pairs(va, args.n_val_pairs, args.split_seed + 1)
    test_pairs = L.sample_pairs(te, args.n_test_pairs, args.split_seed + 2)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(
        f"{args.obj} train/val/test poses={n_full}/{len(va)}/{len(te)} "
        f"N={sizes} drops={[round(1 - s / n_full, 3) for s in sizes]} "
        f"composed={args.composed} both_loss=nll pair_swap=0",
        flush=True,
    )
    for data_size in sizes:
        if args.stage in ("train", "all"):
            train_budget(
                pack, args.obj, data_size, args.seed, device,
                tr, va, val_pairs, args.epochs, args.composed,
            )
        if args.stage in ("eval", "all"):
            ev = eval_budget(
                pack, args.obj, data_size, args.seed, device,
                val_pairs, test_pairs, args.composed, n_full=n_full,
            )
            c, q = ev["composed"], ev["pairwise"]
            print(
                f"{args.obj}@{data_size} poses={ev.get('n_train_poses')} pairs={ev.get('n_train_pairs')} "
                f"AUROC {c['pair_auroc']:.3f}/{q['pair_auroc']:.3f} "
                f"AP {c['pair_ap']:.3f}/{q['pair_ap']:.3f} "
                f"FPR {c['pair']['fpr']:.3f}/{q['pair']['fpr']:.3f} "
                f"FNR {c['pair']['fnr']:.3f}/{q['pair']['fnr']:.3f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
