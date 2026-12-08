#!/usr/bin/env python3
"""One extra horizon on the original multi-step queries.

Same planner, 1000 pairs, and energy gate as results/t3off. A query that
already passed analytical verification is left unchanged. A returned sequence
that failed the check is optimized at n_ret+1. A query with no return is
optimized at N=6. The new horizon is kept only when it passes the energy gate
and the selected sequence passes the analytical check.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

OLD = "/home/lqin/Desktop/qinl/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/access_paper/response_letter/extra_exp"
sys.path.insert(0, OLD)
import lib as L
import _common as C

PLAN = dict(batch_size=1000, iterations=10, lr=0.3, noise_scale=0.1)
SRC = os.path.join(L.RESULTS, "t3off")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "r22_continue")
OBJS = [
    "bottle", "mug", "bunny_lowpoly", "big_screwer",
    "cracker_box", "pitcher", "chips_can", "power_drill",
]


def _T(end):
    return C.make_T(np.asarray(end["pos"]), np.asarray(end["rot"]))


def _load(path):
    with open(path) as f:
        return json.load(f)


def _dump(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f)


def one(planner, h, reasoner, obj_cm, T0, T1, n):
    C.set_init_seed(0)
    opt = planner._optimize_N_steps(
        planner._transform_to_9d(T0), planner._transform_to_9d(T1), n,
        PLAN["batch_size"], PLAN["iterations"], PLAN["lr"],
        L.WORKSPACE, PLAN["noise_scale"], verbose=False,
    )
    rec = L.record_batch(planner, opt, T0, T1)
    del opt
    L.empty_cuda()
    passed = int(np.all(rec["best_seg_min"] < h))
    v_next = 0
    if passed:
        v_next = int(L.alg2(planner, rec, T0, T1, reasoner, obj_cm)["v_sel"])
    return passed, v_next


def run_obj(obj, device, limit):
    pairs = {int(r["pair_id"]): r for r in _load(os.path.join(SRC, "pairs", f"{obj}.json"))["rows"]}
    src_dir = os.path.join(SRC, "plan", obj)
    dst_dir = os.path.join(OUT, obj)
    ebm, _, _ = L.load_nll_ebm(obj, device)
    h = L.load_h(obj)
    grasp = C.load_plan_grasp_candidates(obj, top_n=20)
    obj_cm, fs, robot, reasoner = L.setup_hard(obj, grasp)
    planner = L.make_planner(ebm, h, fs, grasp, device, obj)
    done = 0
    for name in sorted(os.listdir(src_dir), key=lambda s: int(s[1:-5])):
        src = _load(os.path.join(src_dir, name))
        pid = int(src["pair_id"])
        dst = os.path.join(dst_dir, f"p{pid}.json")
        if os.path.isfile(dst):
            continue
        if src.get("v_sel"):
            out = {"pair_id": pid, "need": 0, "n_next": None, "pass_h": 0, "v_next": 0}
        else:
            n_ret = src.get("n_ret")
            n_next = int(n_ret) + 1 if n_ret else 6
            pair = pairs[pid]
            passed, v_next = one(planner, h, reasoner, obj_cm, _T(pair["init"]), _T(pair["goal"]), n_next)
            out = {"pair_id": pid, "need": 1, "n_next": n_next, "pass_h": passed, "v_next": v_next}
            print(f"  {obj} p={pid} N={n_next} h={passed} v={v_next}", flush=True)
        _dump(dst, out)
        if out["need"]:
            done += 1
            if limit and done >= limit:
                break
    C.cleanup(planner, obj_cm, fs, grasp, robot, reasoner)


def summary():
    rows = []
    for obj in OBJS:
        d = os.path.join(OUT, obj)
        if not os.path.isdir(d):
            continue
        files = [x for x in os.listdir(d) if x.endswith(".json")]
        recs = [_load(os.path.join(d, x)) for x in files]
        n = len(recs)
        hit = sum(int(r["v_next"]) for r in recs)
        rows.append((obj, n, hit, 100.0 * hit / 1000.0))
        print(f"{obj} done {n}/1000 recovered {hit} ({100.0 * hit / 1000.0:.1f} pp)", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objs", default=",".join(OBJS))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--sum", action="store_true")
    args = p.parse_args()
    if args.sum:
        summary()
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    for obj in args.objs.split(","):
        print(f"== {obj}", flush=True)
        run_obj(obj, device, args.limit)
    summary()


if __name__ == "__main__":
    main()
