#!/usr/bin/env python3
"""E1-D: h_F1 vs h_plan. Cache all N; h_plan max hard S_K on val."""
from __future__ import annotations

import argparse
import os
import pickle
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib as L
import _common as C


def cache_obj(obj, n_pairs, nmax, device, seed, split):
    ebm, _, _ = L.load_nll_ebm(obj, device)
    h = L.load_h(obj)
    ids = [(int(r["i"]), int(r["j"])) for r in L.no_shared(obj, n_pairs * 2)]
    n_val = max(10, n_pairs // 3)
    use = ids[:n_val] if split == "val" else ids[n_val:n_val + n_pairs]
    poses = L.raw_poses(obj)
    grasp = C.load_plan_grasp_candidates(obj, top_n=20)
    obj_cm, fs, robot, reasoner = L.setup_hard(obj, grasp)
    planner = L.make_planner(ebm, h, fs, grasp, device, obj)
    out_dir = os.path.join(L.RESULTS, "e1d", obj, split)
    C.ensure_dir(out_dir)
    for qi, (i, j) in enumerate(use):
        dest = os.path.join(out_dir, f"q{qi}.pickle")
        lock = dest + ".lock"
        if L.done(dest):
            print(f"  skip {dest}")
            continue
        nlock = int(open(lock).read().strip() or "0") if os.path.isfile(lock) else 0
        if nlock >= 2:
            with open(dest, "wb") as f:
                pickle.dump({"i": i, "j": j, "recs": {}, "gen_time": 0.0, "oom": True}, f)
            os.remove(lock)
            print(f"  fail-skip {dest}")
            continue
        with open(lock, "w") as f:
            f.write(str(nlock + 1))
        C.set_init_seed(0)
        T0 = C.make_T(*poses[i])
        T1 = C.make_T(*poses[j])
        r = L.plan_query(
            planner, T0, T1, h, nmax, L.PLAN_SMALL, cache=True, stop=False,
            reasoner=reasoner, obj_cmodel=obj_cm,
        )
        slim = {
            n: {"best_seg_min": rec["best_seg_min"], "hard": rec["hard"]}
            for n, rec in r["recs"].items()
        }
        with open(dest, "wb") as f:
            pickle.dump({"i": i, "j": j, "recs": slim, "gen_time": r["gen_time"]}, f)
        if os.path.isfile(lock):
            os.remove(lock)
        print(f"  {split} q={qi} r_ret={r['r_ret']} N={r['n_ret']} V={r['v_sel']}", flush=True)
    C.cleanup(planner, obj_cm, fs, grasp, robot, reasoner)
    return out_dir


def load_recs(split_dir):
    items = []
    for name in sorted(os.listdir(split_dir)):
        if not name.endswith(".pickle"):
            continue
        items.append(L.load_pickle(os.path.join(split_dir, name)))
    return items


def score_h(items, h, k_list):
    rows = []
    for it in items:
        r = L.replay_h(it["recs"], h, k_list)
        r["gen_time"] = it["gen_time"]
        rows.append(r)
    return L.summarize_queries(rows, k_list)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["cache", "replay", "all"], default="all")
    p.add_argument("--obj", default="bottle")
    p.add_argument("--n_pairs", type=int, default=40)
    p.add_argument("--nmax", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--k", default="1,10,50")
    args = p.parse_args()
    k_list = [int(x) for x in args.k.split(",")]
    replay_path = os.path.join(L.RESULTS, "e1d", args.obj, "replay.json")
    if L.done(replay_path):
        print("skip", replay_path)
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    if args.stage in ("cache", "all"):
        cache_obj(args.obj, args.n_pairs, args.nmax, device, args.seed, "val")
        cache_obj(args.obj, args.n_pairs, args.nmax, device, args.seed, "test")
    val = load_recs(os.path.join(L.RESULTS, "e1d", args.obj, "val"))
    test = load_recs(os.path.join(L.RESULTS, "e1d", args.obj, "test"))
    h_f1 = L.load_h(args.obj)
    mins = np.concatenate([
        it["recs"][n]["best_seg_min"].reshape(-1) for it in val for n in it["recs"]
    ])
    best, h_plan = -1.0, h_f1
    for t in np.unique(np.percentile(mins, np.linspace(5, 95, 40))):
        s = score_h(val, float(t), k_list)
        sk = s[f"S_{max(k_list)}"]["rate"]
        if sk > best:
            best, h_plan = sk, float(t)
    out = {
        "obj": args.obj,
        "h_F1": h_f1,
        "h_plan": h_plan,
        "h_plan_val_S": best,
        "val_hF1": score_h(val, h_f1, k_list),
        "val_hplan": score_h(val, h_plan, k_list),
        "test_hF1": score_h(test, h_f1, k_list),
        "test_hplan": score_h(test, h_plan, k_list),
    }
    L.dump_json(replay_path, out)
    path = replay_path
    print(path)
    print(
        f"h_F1={h_f1:.4f}  h_plan={h_plan:.4f}  "
        f"test S_{max(k_list)} F1={out['test_hF1'][f'S_{max(k_list)}']['rate']:.3f} "
        f"plan={out['test_hplan'][f'S_{max(k_list)}']['rate']:.3f}"
    )


if __name__ == "__main__":
    main()
