#!/usr/bin/env python3
"""Shared pose-budget data, graph, calibration and training helpers; no unpaired legacy launcher."""
from __future__ import annotations

import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from collections import deque

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXTRA = os.path.join(PROJ, "extra_experimenets")
PLANNER = os.path.join(PROJ, "experiments", "exp2_transfer_pose", "mid_pose_traj_opt")
TRAIN = os.path.join(PROJ, "train")
for _p in ("/home/lqin/Desktop/wrs", EXTRA, TRAIN, PLANNER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _common as C
import energy_model_train as E
import run_pool_sweep as P

OBJS = ["bottle", "big_screwer", "mug", "power_drill"]
BUDGETS = (1000, 2500, 5000, 8000)
HOLD = 8000
N_PAIRS = 200
N_MAX = 5
K_GRASP = 20
FLAT_DIR = os.path.join(EXTRA, "results", "hardneg_data")
TRAIN_PY = os.path.join(EXTRA, "train_bottle_g5_contrastive_nll.py")


def flat_path(obj):
    return os.path.join(FLAT_DIR, f"{obj}_flat_n10000_g20_fps0_se2ik_nll.pickle")


def load_pack(obj):
    with open(flat_path(obj), "rb") as f:
        pack = pickle.load(f)
    labels = np.asarray(pack["grouped_labels"][:, :K_GRASP])
    feats = np.asarray(pack["grouped_features"][:, :K_GRASP])
    raw = E.load_raw_data(pack["meta"]["data_path"], ratio=None, data_range=labels.shape[0])
    poses = []
    for item in raw:
        pos = np.asarray(item[0][0], np.float64).reshape(3).copy()
        rot = np.asarray(item[0][1], np.float64).reshape(3, 3).copy()
        poses.append((pos, rot))
    if len(poses) != labels.shape[0]:
        raise RuntimeError(f"{obj}: {len(poses)} poses != {labels.shape[0]} labels")
    return labels, feats, poses, pack["meta"]


def sets_of(labels):
    return [set(np.where(row > 0.5)[0].tolist()) for row in labels]


def sample_queries(labels, n_pairs, seed):
    feas = sets_of(labels[HOLD:])
    rng = np.random.RandomState(seed)
    nodes = [i for i, s in enumerate(feas) if s]
    pairs, seen = [], set()
    trials = 0
    while len(pairs) < n_pairs and trials < n_pairs * 50000:
        trials += 1
        i, j = rng.choice(nodes, 2, replace=False)
        a, b = (int(i), int(j)) if i < j else (int(j), int(i))
        if (a, b) in seen or not feas[a].isdisjoint(feas[b]):
            continue
        seen.add((a, b))
        pairs.append((HOLD + a, HOLD + b))
    if len(pairs) < n_pairs:
        raise RuntimeError(f"only {len(pairs)}/{n_pairs} held-out pairs")
    return pairs


def graph_n(feas, g2n, g_src, g_dst, nmax):
    if not g_src or not g_dst:
        return "endpoint", ""
    if not g_src.isdisjoint(g_dst):
        return "direct", 0
    src = set()
    for g in g_src:
        src.update(g2n[g])
    dst = set()
    for g in g_dst:
        dst.update(g2n[g])
    if not src or not dst:
        return "none", ""
    if src & dst:
        return "path", 1
    seen = set(src)
    q = deque((i, 1) for i in src)
    while q:
        i, n = q.popleft()
        if n >= nmax:
            continue
        for g in feas[i]:
            for j in g2n[g]:
                if j in seen:
                    continue
                if j in dst:
                    return "path", n + 1
                seen.add(j)
                q.append((j, n + 1))
    return "none", ""


def write_slice(obj, feats, labels, meta, budget, path):
    f = np.asarray(feats[:budget], np.float32).reshape(-1, feats.shape[-1])
    y = (np.asarray(labels[:budget]) > 0.5).astype(np.float32).reshape(-1)
    sliced = dict(meta)
    sliced.update({
        "data_range": int(budget),
        "n_poses": int(budget),
        "num_grasps": K_GRASP,
        "n_base_tg": int(budget * K_GRASP),
        "n_verified_hard": 0,
        "n_flat_total": int(y.size),
        "n_pos": int(y.sum()),
        "pos_rate": float(y.mean()),
        "loss_target": "contrastive_nll",
        "ik_collision_verified": True,
    })
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as out:
        pickle.dump({"features": f, "labels": y, "meta": sliced}, out)


def train_budget(obj, feats, labels, meta, budget, ckpt, flat_out):
    if os.path.isfile(ckpt):
        print(f"  ckpt exists {ckpt}", flush=True)
        return
    write_slice(obj, feats, labels, meta, budget, flat_out)
    env = os.environ.copy()
    env["WANDB_MODE"] = "disabled"
    cmd = [
        sys.executable, "-u", TRAIN_PY,
        "--flat_data", flat_out,
        "--model_save_path", ckpt,
        "--num_workers", "2",
        "--num_epochs", "40",
        "--early_stop_patience", "8",
    ]
    print("  train", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=EXTRA, env=env, check=True)


def calibrate(planner, poses, feas, seed):
    rng = np.random.RandomState(seed)
    nodes = [i for i, s in enumerate(feas) if s]
    scores, ys = [], []
    seen = set()
    while len(scores) < 400:
        i, j = rng.choice(nodes, 2, replace=False)
        key = (int(min(i, j)), int(max(i, j)))
        if key in seen:
            continue
        seen.add(key)
        pa, ra = poses[key[0]]
        pb, rb = poses[key[1]]
        energy = planner._compute_segment_energies(pa, ra, pb, rb)
        scores.append(float(np.min(energy)))
        ys.append(0 if feas[key[0]].isdisjoint(feas[key[1]]) else 1)
    return P.max_f1_h(scores, ys)






