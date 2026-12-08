#!/usr/bin/env python3
"""E1-B: composed E(Ta,g)+E(Tb,g) vs trained E_pair(Ta,Tb,g)."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib as L
import energy_model_train as E
import _common as C


def pair_xy(pack, pairs, swap=True):
    labs = pack["grouped_labels"]
    feats = pack["grouped_features"]
    k = int(pack["meta"]["num_grasps"])
    pose = feats[:, 0, :9].astype(np.float32)
    gfeat = feats[0, :k, 9:].astype(np.float32)
    yk = labs[:, :k].astype(np.float32)
    xs, ys = [], []
    for i, j in pairs:
        y = yk[i] * yk[j]
        a = np.concatenate(
            [np.broadcast_to(pose[i], (k, 9)), np.broadcast_to(pose[j], (k, 9)), gfeat],
            axis=1,
        )
        xs.append(a)
        ys.append(y)
        if swap:
            b = np.concatenate(
                [np.broadcast_to(pose[j], (k, 9)), np.broadcast_to(pose[i], (k, 9)), gfeat],
                axis=1,
            )
            xs.append(b)
            ys.append(y)
    return np.concatenate(xs, 0), np.concatenate(ys, 0)


composed_scores = L.composed_pair_scores


def pair_scores(model, pack, pairs, device):
    x, y = pair_xy(pack, pairs, swap=True)
    k = int(pack["meta"]["num_grasps"])
    t = torch.from_numpy(x).to(device)
    e = np.zeros(len(x), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, len(x), 4096):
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
    g = L.fpr_fnr(ys, yy, h)
    p = L.fpr_fnr(ps, py, h)
    return {
        "tag": tag, "h": h,
        "grasp": g,
        "pair": p,
        "grasp_auroc": float(roc_auc_score(yy, -ys)) if yy.min() != yy.max() else None,
        "grasp_ap": float(average_precision_score(yy, -ys)) if yy.min() != yy.max() else None,
        "pair_auroc": float(roc_auc_score(py, -ps)) if py.min() != py.max() else None,
        "pair_ap": float(average_precision_score(py, -ps)) if py.min() != py.max() else None,
        "n_grasp": int(yy.size), "n_pair": int(py.size),
        "pos_grasp": int(yy.sum()), "pos_pair": int(py.sum()),
    }


def split_ids(pack, max_train_poses, n_val_poses, n_test_poses, seed=42):
    n = int(pack["grouped_labels"].shape[0])
    needed = max_train_poses + n_val_poses + n_test_poses
    if n < needed:
        raise ValueError(f"flat pack has {n} poses, but {needed} are required")
    ids = np.random.RandomState(seed).permutation(n)
    train = ids[:max_train_poses]
    val = ids[max_train_poses:max_train_poses + n_val_poses]
    test = ids[max_train_poses + n_val_poses:needed]
    return train, val, test


def single_xy(pack, pose_ids):
    k = int(pack["meta"]["num_grasps"])
    x = pack["grouped_features"][pose_ids, :k].astype(np.float32)
    y = pack["grouped_labels"][pose_ids, :k].astype(np.float32)
    return np.ascontiguousarray(x.reshape(-1, x.shape[-1])), y.reshape(-1)


def budget_dir(obj, data_size):
    return os.path.join(L.RESULTS, "e1b", obj, f"n{data_size}")


def model_path(obj, data_size, seed, kind):
    return os.path.join(budget_dir(obj, data_size), f"{kind}_seed{seed}.pth")


def fit_model(x, y, xv, yv, input_dim, device, epochs, seed, tag):
    C.set_seed(seed)
    train = TensorDataset(torch.from_numpy(x), torch.from_numpy(y))
    val = TensorDataset(torch.from_numpy(xv), torch.from_numpy(yv))
    train_loader = DataLoader(train, batch_size=1024, shuffle=True)
    val_loader = DataLoader(val, batch_size=2048, shuffle=False)
    model = E.GraspEnergyNetwork(
        input_dim=input_dim, hidden_dims=[512, 512, 512],
        num_layers=3, dropout_rate=0.1,
    ).to(device)
    criterion = E.EnergyBasedLoss(temperature=0.5)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    best, wait, state = -1.0, 0, None
    t0 = time.time()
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
            state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
        else:
            wait += 1
            if wait >= 20:
                break
    model.load_state_dict(state)
    return model, time.time() - t0, best


def train_budget(pack, obj, data_size, seed, device, train_ids, val_pairs, epochs):
    paths = {
        kind: model_path(obj, data_size, seed, kind)
        for kind in ("composed", "pairwise")
    }
    if all(L.done(path) for path in paths.values()):
        print("skip", budget_dir(obj, data_size))
        return paths

    pose_ids = train_ids[:data_size]
    x_c, y_c = single_xy(pack, pose_ids)
    val_pose_ids = np.unique(np.asarray(val_pairs).reshape(-1))
    xv_c, yv_c = single_xy(pack, val_pose_ids)
    x_p, y_p = pair_xy(pack, L.sample_pairs(pose_ids, data_size, seed))
    xv_p, yv_p = pair_xy(pack, val_pairs)

    for kind, x, y, xv, yv in (
        ("composed", x_c, y_c, xv_c, yv_c),
        ("pairwise", x_p, y_p, xv_p, yv_p),
    ):
        path = paths[kind]
        if L.done(path):
            print("skip", path)
            continue
        model, train_s, val_f1 = fit_model(
            x, y, xv, yv, x.shape[-1], device, epochs, seed,
            f"{obj}@{data_size}/{kind}",
        )
        C.ensure_dir(os.path.dirname(path))
        torch.save({
            "model_state_dict": model.state_dict(),
            "input_dim": int(x.shape[-1]),
            "obj": obj,
            "seed": seed,
            "kind": kind,
            "data_size": data_size,
            "n_train_poses": data_size if kind == "composed" else None,
            "n_train_pairs": data_size if kind == "pairwise" else None,
            "n_params": sum(p.numel() for p in model.parameters()),
            "train_s": train_s,
            "val_grasp_f1": val_f1,
        }, path)
        print(f"[OK] {path} train_s={train_s:.1f}", flush=True)
    return paths


def load_model(path, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = E.GraspEnergyNetwork(
        input_dim=int(ckpt["input_dim"]), hidden_dims=[512, 512, 512],
        num_layers=3, dropout_rate=0.1,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    model.requires_grad_(False)
    return model, ckpt


def eval_budget(pack, obj, data_size, seed, device, val_pairs, test_pairs):
    path = os.path.join(budget_dir(obj, data_size), f"eval_seed{seed}.json")
    if L.done(path):
        print("skip", path)
        return L.load_json(path)
    composed, ck_c = load_model(model_path(obj, data_size, seed, "composed"), device)
    pairwise, ck_p = load_model(model_path(obj, data_size, seed, "pairwise"), device)
    sc_c_val = composed_scores(composed, pack, val_pairs, device)
    sc_p_val = pair_scores(pairwise, pack, val_pairs, device)
    h_c, f1_c = L.max_f1_h(sc_c_val["pair_s"], sc_c_val["pair_y"])
    h_p, f1_p = L.max_f1_h(sc_p_val["pair_s"], sc_p_val["pair_y"])
    out = {
        "obj": obj,
        "seed": seed,
        "data_size": data_size,
        "n_train_poses": data_size,
        "n_train_pairs": data_size,
        "n_val_pairs": len(val_pairs),
        "n_test_pairs": len(test_pairs),
        "composed": report(
            "composed", composed_scores(composed, pack, test_pairs, device), h_c,
        ),
        "pairwise": report(
            "pairwise", pair_scores(pairwise, pack, test_pairs, device), h_p,
        ),
        "val_pair_f1": {"composed": f1_c, "pairwise": f1_p},
        "n_params_composed": int(ck_c["n_params"]),
        "n_params_pairwise": int(ck_p["n_params"]),
        "train_s_composed": float(ck_c["train_s"]),
        "train_s_pairwise": float(ck_p["train_s"]),
    }
    L.dump_json(path, out)
    print(path)
    return out


def plan_budget(obj, data_size, seed, device, n_pairs, nmax):
    path = os.path.join(budget_dir(obj, data_size), f"plan_seed{seed}.json")
    if L.done(path):
        print("skip", path)
        return L.load_json(path)
    composed, _ = load_model(model_path(obj, data_size, seed, "composed"), device)
    pairwise, _ = load_model(model_path(obj, data_size, seed, "pairwise"), device)
    ev = L.load_json(os.path.join(budget_dir(obj, data_size), f"eval_seed{seed}.json"))
    pairs = C.load_pose_pairs(obj, "one_step")[:n_pairs]
    grasp = C.load_plan_grasp_candidates(obj, top_n=20)
    obj_cm, fs, robot, reasoner = L.setup_hard(obj, grasp)
    rows = {"composed": [], "pairwise": []}
    for name, h, pair_model in (
        ("composed", ev["composed"]["h"], None),
        ("pairwise", ev["pairwise"]["h"], pairwise),
    ):
        planner = L.make_planner(
            composed, h, fs, grasp, device, obj, pair_model=pair_model,
        )
        for query_id, pose_pair in enumerate(pairs):
            query_path = os.path.join(
                budget_dir(obj, data_size), f"plan_s{seed}", name,
                f"q{query_id}.json",
            )

            def run_query(
                pose_pair=pose_pair, query_id=query_id, planner=planner, h=h,
            ):
                C.set_init_seed(0)
                T0 = C.make_T(pose_pair["init_pos"], pose_pair["init_rotmat"])
                T1 = C.make_T(pose_pair["goal_pos"], pose_pair["goal_rotmat"])
                row = L.plan_query(
                    planner, T0, T1, h, nmax, L.PLAN_SMALL,
                    reasoner=reasoner, obj_cmodel=obj_cm,
                    unified_metrics=True,
                )
                row["query_id"] = query_id
                if row["r_ret"] and row["v_sel"] != L.sk_get(row, 1):
                    raise AssertionError("unified metrics require V_sel == S_1")
                print(
                    f"  {name}@{data_size} q={query_id} "
                    f"R={row['r_ret']} V={row['v_sel']} "
                    f"S1={L.sk_get(row, 1)} S50={L.sk_get(row, 50)}",
                    flush=True,
                )
                return row

            rows[name].append(L.resume_json(
                query_path, run_query,
                fail=lambda query_id=query_id: L.fail_query(query_id),
            ))
        C.cleanup(planner)
    out = {
        "obj": obj,
        "seed": seed,
        "data_size": data_size,
        "ranking": "own_Jseq_all_optimization_history",
        "composed": L.summarize_queries(rows["composed"]),
        "pairwise": L.summarize_queries(rows["pairwise"]),
    }
    L.dump_json(path, out)
    C.cleanup(obj_cm, fs, grasp, robot, reasoner)
    print(path)
    return out


def parse_sizes(value):
    return [int(item) for item in value.split(",") if item.strip()]


def _grasp_feat(grasp_list, use_ee):
    rows = []
    for g in grasp_list:
        pos = np.asarray(g.ac_pos, np.float32).reshape(-1)
        rot6 = E.rotmat_to_6d(torch.from_numpy(np.asarray(g.ac_rotmat, np.float32))).numpy()
        if use_ee:
            raw = 0.0 if g.ee_values is None else g.ee_values
            ee = float(raw[0]) if isinstance(raw, (list, np.ndarray)) else float(raw)
            rows.append(np.concatenate([pos, rot6, np.array([ee], np.float32)]))
        else:
            rows.append(np.concatenate([pos, rot6]))
    return np.asarray(rows, np.float32)


def build_grouped_pack(obj, n_pose, out):
    if L.done(out):
        print("skip pack", out)
        return out
    use_ee = C.use_ee_value_for_object(obj)
    grasp_list = C.load_plan_grasp_candidates(obj, top_n=20)
    src = {int(g): j for j, g in enumerate(np.asarray(grasp_list._source_indices, int))}
    gfeat = _grasp_feat(grasp_list, use_ee)
    k, d = gfeat.shape[0], 9 + gfeat.shape[1]
    raw = E.load_raw_data(C.get_shared_pose_data_path(obj), ratio=None, data_range=n_pose)
    n = len(raw)
    feats = np.zeros((n, k, d), np.float32)
    labs = np.zeros((n, k), np.float32)
    for i, item in enumerate(raw):
        pos = np.asarray(item[0][0], np.float32).reshape(3)
        rot6 = E.rotmat_to_6d(torch.from_numpy(np.asarray(item[0][1], np.float32))).numpy()
        pose = np.concatenate([pos, rot6])
        feats[i] = np.concatenate([np.broadcast_to(pose, (k, 9)), gfeat], 1)
        for gid in item[1] or []:
            if int(gid) in src:
                labs[i, src[int(gid)]] = 1.0
    C.ensure_dir(os.path.dirname(out))
    import pickle
    tmp = out + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump({
            "meta": {
                "obj_name": obj, "num_grasps": k, "feat_dim": d,
                "n_poses": n, "data_range": n, "use_ee_value": bool(use_ee),
            },
            "grouped_features": feats,
            "grouped_labels": labs,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out)
    print("[OK] pack", out, "n=", n)
    return out


def ensure_pack(obj, sizes, n_val_poses, n_test_poses, flat_data):
    need = max(sizes) + n_val_poses + n_test_poses
    if not flat_data:
        flat_data = os.path.join(
            L.EXTRA_OLD, "results", "hardneg_data",
            f"{obj}_flat_n{need}_g20_fps0_se2ik_nll.pickle",
        )
    if not os.path.isfile(flat_data):
        build_grouped_pack(obj, need, flat_data)
    pack = L.load_pickle(flat_data)
    n = int(pack["grouped_labels"].shape[0])
    if n < need:
        max_train = n - n_val_poses - n_test_poses
        if max_train < min(sizes):
            raise ValueError(f"{obj} pack has {n} poses, need {need}")
        sizes = [s for s in sizes if s <= max_train]
        if max_train not in sizes:
            sizes = [max_train] + sizes
        print(f"[warn] {obj} only {n} poses; train sizes={sizes}")
    return pack, sizes, flat_data


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["train", "eval", "plan", "all"], default="all")
    p.add_argument("--obj", default="bottle")
    p.add_argument("--flat_data", default="")
    p.add_argument("--data_sizes", default="20000,10000,5000")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--n_val_poses", type=int, default=1000)
    p.add_argument("--n_test_poses", type=int, default=2000)
    p.add_argument("--n_val_pairs", type=int, default=500)
    p.add_argument("--n_test_pairs", type=int, default=2000)
    p.add_argument("--n_plan_pairs", type=int, default=10)
    p.add_argument("--nmax", type=int, default=1)
    p.add_argument("--epochs", type=int, default=100)
    args = p.parse_args()

    sizes = parse_sizes(args.data_sizes)
    pack, sizes, args.flat_data = ensure_pack(
        args.obj, sizes, args.n_val_poses, args.n_test_poses, args.flat_data,
    )
    train_ids, val_ids, test_ids = split_ids(
        pack, max(sizes), args.n_val_poses, args.n_test_poses, args.split_seed,
    )
    val_pairs = L.sample_pairs(val_ids, args.n_val_pairs, args.split_seed + 1)
    test_pairs = L.sample_pairs(test_ids, args.n_test_pairs, args.split_seed + 2)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    for data_size in sizes:
        if args.stage in ("train", "all"):
            train_budget(
                pack, args.obj, data_size, args.seed, device,
                train_ids, val_pairs, args.epochs,
            )
        if args.stage in ("eval", "all"):
            eval_budget(
                pack, args.obj, data_size, args.seed, device,
                val_pairs, test_pairs,
            )
        if args.stage in ("plan", "all"):
            plan_budget(
                args.obj, data_size, args.seed, device,
                args.n_plan_pairs, args.nmax,
            )


if __name__ == "__main__":
    main()
