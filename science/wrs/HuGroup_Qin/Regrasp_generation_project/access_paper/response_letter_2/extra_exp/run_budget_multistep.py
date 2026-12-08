#!/usr/bin/env python3
"""R2-4: Table 3 multi-step protocol with a grasp pool of m (own NLL EBM per m).

Needs the artifacts of run_g_budget_pipeline.py (collect/train/calibrate) for g=m.
Pairs: both ends feasible, no shared grasp among the m grasps (10k-pose labels).
Planner, h, hard check (lib.alg2) and metrics are the same as Table 3.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

LIB = "/home/lqin/Desktop/qinl/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/access_paper/response_letter/extra_exp"
sys.path.insert(0, LIB)
import lib as L
import _common as C

PLAN = dict(batch_size=1000, iterations=10, lr=0.3, noise_scale=0.1)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "budget_ms")


def sample_pairs(feas, n, seed):
    rng = np.random.RandomState(seed)
    nodes = [i for i, s in enumerate(feas) if s]
    pairs, seen = [], set()
    while len(pairs) < n:
        i, j = rng.choice(nodes, 2, replace=False)
        a, b = int(min(i, j)), int(max(i, j))
        if (a, b) in seen or not feas[a].isdisjoint(feas[b]):
            continue
        seen.add((a, b))
        pairs.append((a, b))
    return pairs


def run(obj, m, n_pairs, nmax, device):
    paths = L.nll_paths(obj, k=m)
    pack = L.load_pickle(paths["flat"])
    meta = pack["meta"]
    labs = np.asarray(pack["grouped_labels"])[:10000, :m]
    feas = [set(np.where(r > 0.5)[0].tolist()) for r in labs]
    tidx = L._type_index(feas)
    pairs = sample_pairs(feas, n_pairs, 42)

    raw = L._E().load_raw_data(meta["data_path"], ratio=None, data_range=int(meta["data_range"]))
    poses = [(np.asarray(it[0][0], np.float64).reshape(3),
              np.asarray(it[0][1], np.float64).reshape(3, 3)) for it in raw]
    dim = int(meta.get("feat_dim", pack["features"].shape[-1]))
    ebm = C.load_ebm_model(paths["ckpt"], device, input_dim=dim)
    thr = os.path.join(L.EXTRA_OLD, "results", f"{obj}_g{m}_nll_pair_threshold",
                       f"best_threshold_{obj}_g{m}_nll_pair.pickle")
    if not os.path.isfile(thr):
        thr = paths["thr"]
    h = float(L.load_pickle(thr)["best_threshold"])
    grasp = C.load_plan_grasp_candidates(obj, top_n=m)
    obj_cm, fs, robot, reasoner = L.setup_hard(obj, grasp)
    planner = L.make_planner(ebm, h, fs, grasp, device, obj)
    out = os.path.join(OUT, f"{obj}_m{m}")

    rows = []
    for pid, (i, j) in enumerate(pairs):
        def _do(pid=pid, i=i, j=j):
            t0 = time.perf_counter()
            gn = L._graph_n(feas, i, j, tidx, nmax)
            gt = time.perf_counter() - t0
            rec = {"pair_id": pid, "i": i, "j": j, "dh": int(gn is not None),
                   "graph_N": gn, "graph_time": gt, "r_ret": 0, "n_ret": None,
                   "v_sel": 0, "s_1": 0, "s_50": 0, "gen_time": 0.0}
            T0, T1 = C.make_T(*poses[i]), C.make_T(*poses[j])
            C.set_init_seed(0)
            init_9, goal_9 = planner._transform_to_9d(T0), planner._transform_to_9d(T1)
            t0 = time.time()
            for n in range(1, nmax + 1):
                opt = planner._optimize_N_steps(
                    init_9, goal_9, n, PLAN["batch_size"], PLAN["iterations"],
                    PLAN["lr"], L.WORKSPACE, PLAN["noise_scale"], verbose=False,
                )
                last = L.record_batch(planner, opt, T0, T1)
                del opt
                L.empty_cuda()
                if np.all(last["best_seg_min"] < h):
                    rec.update(r_ret=1, n_ret=n)
                    break
            rec["gen_time"] = time.time() - t0
            if rec["r_ret"]:
                hd = L.alg2(planner, last, T0, T1, reasoner, obj_cm)
                rec.update(v_sel=int(hd["v_sel"]), s_1=int(hd["s_k"][1]), s_50=int(hd["s_k"][50]))
            print(f"  {obj} m={m} p={pid} dh={rec['dh']} ret={rec['r_ret']} s50={rec['s_50']}", flush=True)
            return rec
        path = os.path.join(out, f"p{pid}.json")
        if os.path.isfile(path):
            row = L.load_json(path)
            # no-path rows written before EBM ran on every query have gen_time 0
            if "dh" in row and (row["dh"] or row["gen_time"] > 0):
                rows.append(row)
                continue
            os.remove(path)
        row = _do()
        L.dump_json(path, row)
        rows.append(row)

    ret = [r for r in rows if r["r_ret"]]
    dh = [r for r in rows if r["dh"]]
    nop = [r for r in rows if not r["dh"]]
    mean = lambda x: float(np.mean(x)) if len(x) else None
    s = {
        "obj": obj, "m": m, "n": len(rows), "h": h,
        "SH_r": 100 * mean([r["v_sel"] for r in rows]),
        "SH_1": 100 * mean([r["s_1"] for r in rows]),
        "SH": 100 * mean([r["s_50"] for r in rows]),
        "DH": 100 * mean([r["dh"] for r in rows]),
        "EL": mean([r["n_ret"] for r in ret]),
        "DL": mean([r["graph_N"] for r in dh]),
        "ET": mean([r["gen_time"] for r in ret]),
        "DT": mean([r["graph_time"] for r in dh]),
        "ET_all": mean([r["gen_time"] for r in rows]),
        "DT_all": mean([r["graph_time"] for r in rows]),
        "nopath": len(nop),
        "nopath_cfail": sum(1 for r in nop if not r["r_ret"]),
        "nopath_fret": sum(1 for r in nop if r["r_ret"] and not r["v_sel"]),
        "nopath_off": sum(1 for r in nop if r["v_sel"]),
    }
    L.dump_json(os.path.join(OUT, f"{obj}_m{m}_summary.json"), s)
    print(s, flush=True)
    C.cleanup(planner, obj_cm, fs, grasp, robot, reasoner)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj", required=True)
    p.add_argument("--m", type=int, required=True)
    p.add_argument("--n_pairs", type=int, default=1000)
    p.add_argument("--nmax", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    a = p.parse_args()
    run(a.obj, a.m, a.n_pairs, a.nmax, torch.device(a.device))


if __name__ == "__main__":
    main()
