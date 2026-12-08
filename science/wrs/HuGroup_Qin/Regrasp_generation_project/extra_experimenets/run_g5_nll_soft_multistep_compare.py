#!/usr/bin/env python3
"""Pilot: bottle g5 NLL EBM soft multi-step S.H. (via h) vs discrete-graph D.H.

Protocol (user-specified)
-------------------------
1) Load pair-level energy threshold h (preferred), calibrated on held-out
   shared-grasp pose pairs via min_g[E(Ta,g)+E(Tb,g)] max-F1
   (see calibrate_g5_nll_pair_threshold.py). Fallback: legacy single-point F1.
2) Build a shared-grasp graph from the SAME 5k training poses × FPS-5 grasps.
3) Sample 100 pose pairs with NO shared grasp among the 5 grasps.
4) EBM multi-step: K_opt=10, K_top=50, N_max=5 (adaptive deepen as in access.tex).
   Soft success: among top-50 sequences, any one where every adjacent pair
   satisfies min_g (E(Ta,g)+E(Tb,g)) < h.
5) Discrete D.H.: BFS on the training shared-grasp graph (label-based, no IK).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import pickle
import sys
import time
from collections import defaultdict, deque

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAIN_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "train")
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _TRAIN_DIR)
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(_SCRIPT_DIR),
        "experiments", "exp2_transfer_pose", "mid_pose_traj_opt",
    ),
)
import _common as C
import energy_model_train as E
import wrs.basis.robot_math as rm

DEFAULT_FLAT = os.path.join(
    _SCRIPT_DIR, "results", "hardneg_data",
    "bottle_flat_n5000_g5_fps0_se2ik_nll.pickle",
)
DEFAULT_CKPT = os.path.join(
    os.path.dirname(_SCRIPT_DIR), "model_checkpoint",
    "best_energy_base_model_bottle_nll_g5_fps0_se2ik_5000.pth",
)
DEFAULT_OUT = os.path.join(
    _SCRIPT_DIR, "results", "g5_nll_soft_multistep",
)
DEFAULT_PAIR_THR = os.path.join(
    _SCRIPT_DIR, "results", "g5_nll_pair_threshold",
    "best_threshold_bottle_g5_nll_pair.pickle",
)


def _load_ebm(ckpt_path, device, input_dim: int = 19):
    model = E.GraspEnergyNetwork(
        input_dim=int(input_dim), hidden_dims=[512, 512, 512], num_layers=3,
        dropout_rate=0.1,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def calibrate_h_max_f1(model, features, labels, seed=42, train_split=0.7, val_split=0.1):
    """Best-F1 threshold on shared-grasp (T,g) val split (base 5k×5 only)."""
    n = len(labels)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(n)
    n_train = int(n * train_split)
    n_val = int(n * val_split)
    val_idx = idx[n_train:n_train + n_val]
    feats = torch.from_numpy(features[val_idx]).float()
    labs = labels[val_idx].astype(np.float32)
    device = next(model.parameters()).device
    energies = []
    bs = 4096
    with torch.no_grad():
        for i in range(0, len(feats), bs):
            e = model(feats[i:i + bs].to(device)).squeeze(-1).cpu().numpy()
            energies.append(e)
    energies = np.concatenate(energies, axis=0)
    metrics = E.calculate_metrics(energies, labs)
    return float(metrics["optimal_threshold"]), metrics


def build_graph_from_labels(pose_labels_k):
    """pose_labels_k: (N, K) 0/1. Return feasible sets + inverted index."""
    n, k = pose_labels_k.shape
    feas = []
    g2nodes = [set() for _ in range(k)]
    for i in range(n):
        gs = set(np.where(pose_labels_k[i] > 0.5)[0].tolist())
        feas.append(gs)
        for g in gs:
            g2nodes[g].add(i)
    return feas, g2nodes


def sample_no_shared_pairs(
    feas, g2nodes=None, n_pairs=100, seed=42, nmax=5, require_graph_path=False,
):
    """Sample (i,j) with feas[i] ∩ feas[j] == ∅ (need regrasp).

    Default require_graph_path=False: D.H. may be 0 (user OK). Set True to
    keep only pairs that still have a discrete path with 1..nmax intermediates.
    """
    rng = np.random.RandomState(seed)
    cand = [i for i, s in enumerate(feas) if len(s) > 0]
    if len(cand) < 2:
        raise RuntimeError("not enough poses with feasible grasps in G5")
    pairs = []
    seen = set()
    trials = 0
    max_trials = n_pairs * 20000
    while len(pairs) < n_pairs and trials < max_trials:
        trials += 1
        i, j = rng.choice(cand, size=2, replace=False)
        a, b = (int(i), int(j)) if i < j else (int(j), int(i))
        if (a, b) in seen:
            continue
        if not feas[a].isdisjoint(feas[b]):
            continue
        if require_graph_path:
            if g2nodes is None:
                raise ValueError("g2nodes required when require_graph_path=True")
            ok, _ = graph_has_path(feas, g2nodes, a, b, nmax=nmax)
            if not ok:
                continue
        seen.add((a, b))
        pairs.append((a, b))
    if len(pairs) < n_pairs:
        raise RuntimeError(
            f"only found {len(pairs)}/{n_pairs} no-shared pairs "
            f"(require_graph_path={require_graph_path}, trials={trials})"
        )
    return pairs


def _grasp_mask(gs):
    m = 0
    for g in gs:
        m |= 1 << int(g)
    return int(m)


def build_type_index(feas):
    """Collapse poses by nonempty grasp-subset mask (≤2^K-1 types)."""
    type_of = [_grasp_mask(gs) for gs in feas]
    count = defaultdict(int)
    for m in type_of:
        if m:
            count[m] += 1
    types = sorted(count.keys())
    type_nbrs = {
        t: [u for u in types if (u & t) and u != t]
        for t in types
    }
    return {
        "type_of": type_of,
        "count": dict(count),
        "types": types,
        "type_nbrs": type_nbrs,
    }


def graph_has_path(feas, g2nodes, src, dst, nmax=5, type_index=None):
    """Path in shared-grasp graph. N = #intermediate poses.

    Path src - m1 - ... - mN - dst ⇒ N ∈ [1, nmax] for multi-step.
    Search on grasp-subset types (≤31 for G5), not on all poses.
    """
    del g2nodes  # unused; kept for call-site compatibility
    if src == dst:
        return True, 0
    if not feas[src] or not feas[dst]:
        return False, None
    if not feas[src].isdisjoint(feas[dst]):
        return True, 0

    if type_index is None:
        type_index = build_type_index(feas)
    type_of = type_index["type_of"]
    count = type_index["count"]
    type_nbrs = type_index["type_nbrs"]
    ts, td = type_of[src], type_of[dst]
    if ts == 0 or td == 0:
        return False, None

    # depth = #hops from src (= #intermediates if next step is dst)
    q = deque([(ts, 0)])
    best = {ts: 0}
    while q:
        t, depth = q.popleft()
        if depth >= 1 and (t & td) and depth <= nmax:
            return True, depth
        if depth >= nmax:
            continue
        cand_types = list(type_nbrs.get(t, []))
        if count.get(t, 0) >= 2:
            cand_types.append(t)  # another pose of same type
        for u in cand_types:
            need = 1
            if u == ts:
                need += 1  # src already consumes one pose of type ts
            if u == td:
                need += 1  # dst consumes one pose of type td
            if count.get(u, 0) < need:
                continue
            nd = depth + 1
            if nd < best.get(u, 1 << 30):
                best[u] = nd
                q.append((u, nd))
    return False, None


def _obj_pose_9d(pos, rotmat):
    pos = np.asarray(pos, dtype=np.float32).reshape(3)
    rot6 = E.rotmat_to_6d(
        torch.from_numpy(np.asarray(rotmat, dtype=np.float32))
    ).numpy().astype(np.float32)
    return np.concatenate([pos, rot6])


def _energies_at_pose(model, grasp_np, pose_9d, device):
    """grasp_np: (K,10); pose_9d: (9,) -> energies (K,)"""
    k = grasp_np.shape[0]
    obj = np.tile(pose_9d.reshape(1, -1), (k, 1))
    feats = np.concatenate([obj, grasp_np], axis=1).astype(np.float32)
    with torch.no_grad():
        e = model(torch.from_numpy(feats).to(device)).squeeze(-1).cpu().numpy()
    return e


def soft_pair_ok(model, grasp_np, pose_a, pose_b, h, device):
    ea = _energies_at_pose(model, grasp_np, pose_a, device)
    eb = _energies_at_pose(model, grasp_np, pose_b, device)
    return bool(np.min(ea + eb) < h)


def soft_verify_top_k(
    model, grasp_np, fs_ref, planar_params, skeleton_indices,
    init_pos, init_rot, goal_pos, goal_rot, h, device, top_k=50,
):
    """Return (success, n_soft_ok_in_topk, N).

    planar_params: (B, N, 3)
    skeleton_indices: (B, N) or (N,) — per-particle stable modes preferred.
    Soft-OK: every adjacent pair has min_g(E(Ta)+E(Tb)) < h.
    Rank by sum of segment min-Esum; check top_k.
    """
    if planar_params is None:
        return False, 0, None
    B, N, _ = planar_params.shape
    sk = np.asarray(skeleton_indices)
    if sk.ndim == 1:
        sk = np.tile(sk.reshape(1, -1), (B, 1))

    init_9 = _obj_pose_9d(init_pos, init_rot)
    goal_9 = _obj_pose_9d(goal_pos, goal_rot)

    scores = np.zeros(B, dtype=np.float64)
    seq_ok = np.zeros(B, dtype=bool)
    for b in range(B):
        poses_9 = [init_9]
        for mid in range(N):
            x, y, theta = planar_params[b, mid]
            sid = int(sk[b, mid])
            base_pos, base_rot = fs_ref._poses[sid]
            world_pos = np.array([x, y, base_pos[2]], dtype=np.float32)
            world_rot = rm.rotmat_from_euler(0, 0, float(theta)) @ base_rot
            poses_9.append(_obj_pose_9d(world_pos, world_rot))
        poses_9.append(goal_9)
        ok = True
        seg_cost = 0.0
        for s in range(len(poses_9) - 1):
            ea = _energies_at_pose(model, grasp_np, poses_9[s], device)
            eb = _energies_at_pose(model, grasp_np, poses_9[s + 1], device)
            m = float(np.min(ea + eb))
            seg_cost += m
            if m >= h:
                ok = False
        scores[b] = seg_cost
        seq_ok[b] = ok

    order = np.argsort(scores)[: min(top_k, B)]
    n_ok = int(seq_ok[order].sum())
    return bool(n_ok > 0), n_ok, N


def grasp_feature_matrix(grasp_list):
    rows = []
    for g in grasp_list._grasp_list:
        pos = np.array(g.ac_pos, dtype=np.float32).flatten()
        rot6 = E.rotmat_to_6d(
            torch.from_numpy(np.asarray(g.ac_rotmat, dtype=np.float32))
        ).numpy()
        raw = g.ee_values
        if raw is None:
            ee = 0.0
        elif isinstance(raw, (list, np.ndarray)):
            ee = float(raw[0]) if len(raw) else 0.0
        else:
            ee = float(raw)
        rows.append(np.concatenate([pos, rot6, np.array([ee], dtype=np.float32)]))
    return np.asarray(rows, dtype=np.float32)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj_name", default="",
                   help="Default: from flat meta")
    p.add_argument("--flat_data", default=DEFAULT_FLAT)
    p.add_argument("--ckpt", default=DEFAULT_CKPT)
    p.add_argument("--num_pose_pairs", type=int, default=100)
    p.add_argument("--ktop", type=int, default=50)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--nmax", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=200)
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--noise_scale", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--path_loss_mode", default="pairwise_sum",
        choices=["pairwise_sum"],
        help="Path objective: manuscript pairwise_sum",
    )
    p.add_argument(
        "--skeleton_mode", default="random",
        choices=["random", "enumerate"],
        help="Mode-sequence init: random or enumerate",
    )
    p.add_argument("--output_dir", default=DEFAULT_OUT)
    p.add_argument(
        "--threshold_path", default="",
        help="Pair-level threshold pickle; default results/g{K}_nll_pair_threshold/...",
    )
    p.add_argument(
        "--legacy_single_point_h", action="store_true",
        help="Fallback: calibrate h by single-point E(T,g) max-F1 (incorrect for multi-step)",
    )
    p.add_argument(
        "--reuse_pairs_json", default="",
        help="Reuse previously sampled no-shared pairs JSON for fair h comparison",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Resume EBM scoring from existing per_pair_compare.csv in output_dir",
    )
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    E.set_seed(args.seed)

    with open(args.flat_data, "rb") as f:
        payload = pickle.load(f)
    meta = payload["meta"]
    k = int(meta["num_grasps"])
    assert k > 0
    obj_name = args.obj_name or str(
        meta.get("obj_name") or meta.get("object") or "bottle"
    )
    use_ee = C.use_ee_value_for_object(obj_name)
    input_dim = int(meta.get("feat_dim", 19 if use_ee else 18))
    fps_seed = int(meta.get("fps_seed", 0))
    if "fps_seed" not in meta and "grasp_selection" in meta:
        try:
            fps_seed = int(str(meta["grasp_selection"]).split(":")[-1])
        except Exception:
            fps_seed = 0
    grouped_labs = payload["grouped_labels"][:, :k]
    assert grouped_labs.shape[1] == k

    fs_info = C.preflight_fs_reference(obj_name, strict=True)

    # Reload poses (same order as collection)
    raw = E.load_raw_data(meta["data_path"], ratio=None, data_range=int(meta["data_range"]))
    assert len(raw) == grouped_labs.shape[0]
    poses = []
    for item in raw:
        pos = np.asarray(item[0][0], dtype=np.float64).reshape(3).copy()
        rot = np.asarray(item[0][1], dtype=np.float64).reshape(3, 3).copy()
        poses.append((pos, rot))
    del raw

    print(
        f"[1] load EBM + pair-level h (obj={obj_name}, G{k}, "
        f"fps_seed={fps_seed}, input_dim={input_dim})"
    )
    model = _load_ebm(args.ckpt, device, input_dim=input_dim)
    if not args.threshold_path:
        args.threshold_path = os.path.join(
            _SCRIPT_DIR, "results", f"{obj_name}_g{k}_nll_pair_threshold",
            f"best_threshold_{obj_name}_g{k}_nll_pair.pickle",
        )
    thr_meta = {
        "ckpt": args.ckpt, "data": args.flat_data, "obj_name": obj_name,
        "n_stable": fs_info["n_stable"],
        "expected_n_stable": fs_info.get("expected_n_stable"),
        "fs_poses_pickle": fs_info.get("fs_poses_pickle"),
    }
    if (not args.legacy_single_point_h) and os.path.isfile(args.threshold_path):
        with open(args.threshold_path, "rb") as f:
            thr_pack = pickle.load(f)
        h = float(thr_pack["best_threshold"])
        sel = thr_pack.get("selection", "pair")
        pm = thr_pack.get("pair_max_f1", thr_pack.get("test_metrics", {}))
        print(
            f"  h={h:.6f}  source=pair_threshold ({sel})  "
            f"P/R/F1={pm.get('precision', float('nan')):.3f}/"
            f"{pm.get('recall', float('nan')):.3f}/"
            f"{pm.get('f1', float('nan')):.3f}"
        )
        print(f"  threshold_path={args.threshold_path}")
        thr_meta.update({
            "h": h,
            "selection": sel,
            "threshold_path": args.threshold_path,
            "pair_metrics": {
                k: float(v) for k, v in pm.items()
                if isinstance(v, (int, float, np.floating, np.integer))
            },
            "old_single_point_h_ref": float(
                thr_pack.get("old_single_point_h_ref", -3.2558250427246094)
            ),
        })
    else:
        base_f = payload["features"][: meta["n_base_tg"]]
        base_l = payload["labels"][: meta["n_base_tg"]]
        h, f1m = calibrate_h_max_f1(model, base_f, base_l, seed=args.seed)
        print(
            f"  h={h:.6f}  source=legacy_single_point_maxF1  "
            f"val_f1={f1m['f1']:.4f}  P={f1m['precision']:.3f} R={f1m['recall']:.3f}"
        )
        thr_meta.update({
            "h": h,
            "selection": "legacy_single_point_maxF1",
            "metrics": {
                k: float(v) if isinstance(v, (float, np.floating, int)) else v
                for k, v in f1m.items() if k != "confusion_matrix"
            },
        })
    thr_path = os.path.join(args.output_dir, "threshold_used.json")
    with open(thr_path, "w") as f:
        json.dump(thr_meta, f, indent=2)

    print("[2] build shared-grasp graph from training labels")
    feas, g2nodes = build_graph_from_labels(grouped_labs)
    n_nodes = sum(1 for s in feas if s)
    n_edges_est = 0
    for g, nodes in enumerate(g2nodes):
        m = len(nodes)
        n_edges_est += m * (m - 1) // 2
    print(f"  poses={len(feas)} nonempty={n_nodes} clique-edges(approx)={n_edges_est}")

    pairs_path = os.path.join(
        args.output_dir, f"no_shared_pairs_{args.num_pose_pairs}.json"
    )
    if args.reuse_pairs_json and os.path.isfile(args.reuse_pairs_json):
        print(f"[3] reuse no-shared pairs from {args.reuse_pairs_json}")
        with open(args.reuse_pairs_json, "r") as f:
            reused = json.load(f)
        pair_ids = [(int(r["i"]), int(r["j"])) for r in reused][: args.num_pose_pairs]
        if len(pair_ids) < args.num_pose_pairs:
            raise RuntimeError(
                f"reuse json has only {len(pair_ids)} pairs, need {args.num_pose_pairs}"
            )
    else:
        print(f"[3] sample {args.num_pose_pairs} no-shared-grasp pairs (G{k})")
        # D.H. need not be >0 — only require no shared grasp among the K.
        pair_ids = sample_no_shared_pairs(
            feas, g2nodes=g2nodes, n_pairs=args.num_pose_pairs, seed=args.seed,
            nmax=args.nmax, require_graph_path=False,
        )
    with open(pairs_path, "w") as f:
        json.dump([{"i": a, "j": b,
                    "feas_i": sorted(feas[a]), "feas_j": sorted(feas[b])}
                   for a, b in pair_ids], f)
    print(f"  saved pairs → {pairs_path}")

    print("[4] discrete graph D.H.")
    type_index = build_type_index(feas)
    print(f"  grasp-subset types={len(type_index['types'])} "
          f"(fast DH on type graph)")
    dh_rows = []
    t_graph0 = time.time()
    for pid, (i, j) in enumerate(pair_ids):
        t0 = time.time()
        ok, n_mid = graph_has_path(
            feas, g2nodes, i, j, nmax=args.nmax, type_index=type_index,
        )
        dh_rows.append({
            "pair_id": pid, "i": i, "j": j,
            "dh_success": int(ok),
            "sequence_length": n_mid if ok else "",
            "planning_time": round(time.time() - t0, 6),
        })
    print(f"  D.H. = {100*np.mean([r['dh_success'] for r in dh_rows]):.1f}%  "
          f"({sum(r['dh_success'] for r in dh_rows)}/{len(dh_rows)})  "
          f"total_t={time.time()-t_graph0:.2f}s")

    print(
        f"[5] EBM multi-step soft S.H. (h-based, K_top={args.ktop}, "
        f"K_opt={args.iterations}, path_loss={args.path_loss_mode}, "
        f"skeleton={args.skeleton_mode})"
    )
    # Follow access.tex Alg.1: deepen N=1..N_max; each N run K_opt Langevin steps;
    # accept first N where any of top-K_top sequences passes soft threshold h on all segments.
    grasp_list = C.load_grasp_candidates(
        obj_name, top_n=k, seed=fps_seed, sample="fps",
    )
    print(f"  grasps src={grasp_list._source_indices.tolist()}")
    print(f"  torch device={device} use_ee_value={use_ee}")
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    print(f"  fs_ref n_stable={len(fs_ref._poses)}")
    CostModePlanner = C.get_cost_mode_planner_class()
    planner = CostModePlanner(
        ebm_model=model, shared_grasp_threshold=h,
        fs_reference_poses=fs_ref, grasp_list=grasp_list,
        device=device, cost_mode="Jseq", use_ee_value=use_ee,
        path_loss_mode=args.path_loss_mode,
        skeleton_mode=args.skeleton_mode,
    )
    workspace_bounds = [[-0.45, 0.45], [0.1, 0.6], [0.0, 2 * np.pi]]

    out_csv = os.path.join(args.output_dir, "per_pair_compare.csv")
    csv_fields = [
        "pair_id", "i", "j", "sh_success", "dh_success",
        "n_soft_ok_topk", "ebm_N", "graph_N", "ebm_time", "graph_time",
    ]
    done_ids = set()
    sh_by_id = {}
    if args.resume and os.path.isfile(out_csv):
        with open(out_csv, "r", newline="") as f:
            for row in csv.DictReader(f):
                pid = int(row["pair_id"])
                done_ids.add(pid)
                sh_by_id[pid] = {
                    "pair_id": pid,
                    "i": int(row["i"]),
                    "j": int(row["j"]),
                    "sh_success": int(row["sh_success"]),
                    "n_soft_ok_topk": int(row["n_soft_ok_topk"]),
                    "sequence_length": int(row["ebm_N"]) if row["ebm_N"] != "" else args.nmax,
                    "deepen_n": int(row["ebm_N"]) if row["ebm_N"] != "" else args.nmax,
                    "planning_time": float(row["ebm_time"]),
                }
        print(f"  resume: {len(done_ids)}/{len(pair_ids)} pairs already in {out_csv}")
    else:
        with open(out_csv, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writeheader()

    t_ebm0 = time.time()
    for pid, (i, j) in enumerate(pair_ids):
        if pid in done_ids:
            continue
        init_pos, init_rot = poses[i]
        goal_pos, goal_rot = poses[j]
        T_init = C.make_T(init_pos, init_rot)
        T_goal = C.make_T(goal_pos, goal_rot)
        init_9d = planner._transform_to_9d(T_init)
        goal_9d = planner._transform_to_9d(T_goal)
        t0 = time.time()
        success, n_ok, deepen_n = False, 0, args.nmax
        for N in range(1, args.nmax + 1):
            opt = planner._optimize_N_steps(
                init_9d, goal_9d, N,
                args.batch_size, args.iterations, args.lr,
                workspace_bounds, args.noise_scale, verbose=False,
            )
            hist = opt["history"]
            pp = hist["planar_params"][-1]          # (B, N, 3)
            sk = np.asarray(hist["skeleton_indices"][-1])  # (B, N)
            losses = hist["losses"][-1]             # (B,)
            chk = planner.check_planning_top_k(
                pp, sk, losses, T_init, T_goal, h, [args.ktop],
            )[args.ktop]
            deepen_n = N
            n_ok = int(chk["num_passed"])
            if chk["success"]:
                success = True
                break
            del opt
        plan_t = time.time() - t0
        srow = {
            "pair_id": pid, "i": i, "j": j,
            "sh_success": int(success),
            "n_soft_ok_topk": n_ok,
            "sequence_length": deepen_n,
            "deepen_n": deepen_n,
            "planning_time": round(plan_t, 4),
        }
        sh_by_id[pid] = srow
        d = dh_rows[pid]
        with open(out_csv, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=csv_fields).writerow({
                "pair_id": pid, "i": i, "j": j,
                "sh_success": srow["sh_success"], "dh_success": d["dh_success"],
                "n_soft_ok_topk": srow["n_soft_ok_topk"],
                "ebm_N": srow["sequence_length"],
                "graph_N": d["sequence_length"],
                "ebm_time": srow["planning_time"],
                "graph_time": d["planning_time"],
            })
        done_n = len(sh_by_id)
        if pid < 20 or done_n % 50 == 0 or done_n == len(pair_ids):
            rate = done_n / max(time.time() - t_ebm0, 1e-6)
            eta = (len(pair_ids) - done_n) / max(rate, 1e-6)
            sh_so_far = 100.0 * np.mean([r["sh_success"] for r in sh_by_id.values()])
            print(
                f"  [EBM] {done_n}/{len(pair_ids)} softSH={success} "
                f"n_ok@{args.ktop}={n_ok} N={deepen_n} t={plan_t:.2f}s "
                f"SHsofar={sh_so_far:.2f}% eta={eta/60:.1f}min",
                flush=True,
            )
        if done_n % 100 == 0:
            C.release_memory()

    C.cleanup(planner, obj_cmodel, fs_ref, grasp_list)

    sh_rows = [sh_by_id[pid] for pid in range(len(pair_ids))]
    sh = np.mean([r["sh_success"] for r in sh_rows]) * 100
    dh = np.mean([r["dh_success"] for r in dh_rows]) * 100
    both = np.mean([s["sh_success"] and d["dh_success"] for s, d in zip(sh_rows, dh_rows)]) * 100
    sh_only = np.mean([s["sh_success"] and not d["dh_success"] for s, d in zip(sh_rows, dh_rows)]) * 100
    dh_only = np.mean([d["dh_success"] and not s["sh_success"] for s, d in zip(sh_rows, dh_rows)]) * 100
    ebm_succ = [r for r in sh_rows if r["sh_success"]]
    el = float(np.mean([r["sequence_length"] for r in ebm_succ])) if ebm_succ else float("nan")
    et = float(np.mean([r["planning_time"] for r in ebm_succ])) if ebm_succ else float("nan")
    pair_f1 = None
    if "pair_metrics" in thr_meta:
        pair_f1 = thr_meta["pair_metrics"].get("f1")
    elif "metrics" in thr_meta:
        pair_f1 = thr_meta["metrics"].get("f1")
    summary = {
        "obj_name": obj_name,
        "h": h,
        "val_f1": float(pair_f1) if pair_f1 is not None else None,
        "h_selection": thr_meta.get("selection"),
        "threshold_path": thr_meta.get("threshold_path"),
        "num_grasps": int(k),
        "fps_seed": int(fps_seed),
        "input_dim": int(input_dim),
        "use_ee_value": bool(use_ee),
        "n_stable": int(fs_info["n_stable"]),
        "expected_n_stable": fs_info.get("expected_n_stable"),
        "fs_poses_pickle": fs_info.get("fs_poses_pickle"),
        "n_poses": int(meta.get("data_range", meta.get("n_poses", 0))),
        "n_pairs": args.num_pose_pairs,
        "ktop": args.ktop, "iterations": args.iterations, "nmax": args.nmax,
        "batch_size": args.batch_size,
        "path_loss_mode": args.path_loss_mode,
        "skeleton_mode": args.skeleton_mode,
        "SH_pct": sh, "DH_pct": dh,
        "both_pct": both, "SH_only_pct": sh_only, "DH_only_pct": dh_only,
        "EL_ebm_success": el, "ET_ebm_success": et,
        "nonempty_poses": int(n_nodes),
        "n_types": int(len(type_index["types"])),
        "pos_rate": float(meta.get("pos_rate", float("nan"))),
        "ckpt": args.ckpt,
        "flat_data": args.flat_data,
        "pairs_path": pairs_path,
        "csv_path": out_csv,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n========== SUMMARY ==========")
    print(f"h ({thr_meta.get('selection', 'unknown')}) = {h:.6f}")
    print(f"EBM soft S.H.@K_top={args.ktop} = {sh:.1f}%")
    print(f"Graph D.H. (train graph, N_max={args.nmax}) = {dh:.1f}%")
    print(f"both={both:.1f}%  SH_only={sh_only:.1f}%  DH_only={dh_only:.1f}%")
    print(f"E.L.(EBM succ)={el:.2f}  E.T.={et:.2f}s")
    print(f"wrote → {args.output_dir}")


if __name__ == "__main__":
    main()
