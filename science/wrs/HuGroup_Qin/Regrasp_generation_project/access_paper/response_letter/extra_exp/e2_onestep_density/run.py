#!/usr/bin/env python3
"""R3-11: one-step candidate-density scan on independent Table-I-style queries."""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib as L
import _common as C

N100 = os.path.join(
    L.EXTRA_OLD, "results", "tableI_one_step_pairs_n100", "{obj}_pose_pairs.pickle",
)
GRAPH_DIRS = [
    os.path.join(L.EXTRA_OLD, "results", "discrete_graph_cache_datascale"),
    os.path.join(L.EXTRA_OLD, "results", "discrete_graph_cache"),
]
TAG = "e2os"
OBJS = ["bottle", "big_screwer"]


def graph_path(obj):
    name = f"{obj}_g200_target20000_theta60_stable{C.EXPECTED_N_STABLE[obj]}_v2.pickle"
    for d in GRAPH_DIRS:
        p = os.path.join(d, name)
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(name)


def load_pairs(obj, n, skip_old):
    path = N100.format(obj=obj)
    rows = L.load_pickle(path) if os.path.isfile(path) else C.load_pose_pairs(obj, "one_step")
    rows = rows[skip_old:]
    if len(rows) < n:
        print(f"  {obj}: {len(rows)} pairs after skip_old={skip_old}", flush=True)
    return rows[:n]


def one_step(fg_i, fg_g, g2c, keep):
    a, b = set(fg_i) & keep, set(fg_g) & keep
    if not a or not b or a & b:
        return 0
    ia, ib = set(), set()
    for g in a:
        ia.update(g2c.get(g, ()))
    for g in b:
        ib.update(g2c.get(g, ()))
    return int(bool(ia & ib))


def pool_idx(g_ref, m, mode, seed):
    n = len(g_ref._grasp_list)
    if m >= n:
        return np.arange(n, dtype=int)
    if mode == "fps":
        return C._fps_grasp_indices(g_ref._grasp_list, m, seed)
    return np.random.RandomState(seed).choice(n, m, replace=False).astype(int)


def cells(m_list, modes, seeds):
    out = []
    for m in m_list:
        for mode in modes:
            use = [0] if mode == "fps" or m >= 200 else seeds
            for seed in use:
                out.append((m, mode, seed))
    return out


def plan_one(planner, T0, T1, h, cfg, reasoner, obj_cm):
    out = L.plan_query(
        planner, T0, T1, h, 1, cfg,
        reasoner=reasoner, obj_cmodel=obj_cm,
        unified_metrics=True, cache=True,
    )
    hd = out.pop("recs")[1]["hard"]
    out["s_k_all"] = {int(k): int(L.sk_get({"s_k": hd["s_k"]}, k)) for k in L.K_LIST}
    out["sv"] = {int(k): float(hd["sv"][k] if k in hd["sv"] else hd["sv"][str(k)]) for k in L.K_LIST}
    return out


def q_path(obj, m, mode, seed, qi):
    return os.path.join(L.RESULTS, TAG, obj, f"m{m}_{mode}_s{seed}", f"q{qi}.json")


def cell_done(obj, m, mode, seed, n_q):
    return n_q > 0 and all(
        os.path.isfile(q_path(obj, m, mode, seed, qi)) for qi in range(n_q)
    )


def _sv(row, k):
    sv = row.get("sv", {})
    return float(sv[k] if k in sv else sv[str(k)])


def summarize(rows):
    n = len(rows)
    cov = np.array([r["solvable_m"] for r in rows], int)
    s1 = np.array([L.sk_get({"s_k": r["s_k_all"]}, 1) for r in rows], int)
    s50 = np.array([L.sk_get({"s_k": r["s_k_all"]}, 50) for r in rows], int)
    sv50 = np.array([_sv(r, 50) for r in rows], float)
    keep = cov == 1
    ret = np.array([r["r_ret"] for r in rows], int)
    return {
        "Q": n,
        "coverage": float(cov.mean()) if n else 0.0,
        "S1": float(s1.mean()) if n else 0.0,
        "S50": float(s50.mean()) if n else 0.0,
        "S50_solvable": float(s50[keep].mean()) if keep.any() else None,
        "SV50": float(sv50.mean()) if n else 0.0,
        "R_ret": float(ret.mean()) if n else 0.0,
        "C50": float(s50[ret == 1].mean()) if ret.any() else None,
        "E_T": float(np.mean([r["gen_time"] for r in rows])) if n else 0.0,
    }


def run_cell(args, m, mode, seed):
    pairs = load_pairs(args.obj, args.n_pairs, args.skip_old)
    g2c = {int(k): tuple(v) for k, v in L.load_pickle(graph_path(args.obj))["grasp_to_candidates"].items()}
    g_ref = C.load_grasp_candidates(args.obj, top_n=200, grasp_role="table_I_known")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ebm = C.load_ebm_for_object(args.obj, device)
    h = C.load_threshold(args.obj)
    idx = pool_idx(g_ref, m, mode, seed)
    keep = set(int(i) for i in idx)
    gm = L.take_grasps(g_ref, idx)
    obj_cm, fs, robot, reasoner = L.setup_hard(args.obj, gm)
    planner = L.make_planner(
        ebm, h, fs, gm, device, args.obj, skeleton_mode="enumerate",
    )
    cfg = dict(
        batch_size=args.per_mode * int(planner.K),
        iterations=args.iters, lr=0.3, noise_scale=0.1,
    )
    for qi, rec in enumerate(pairs):
        solvable = one_step(
            rec["init_available_gids"], rec["goal_available_gids"], g2c, keep,
        )
        qp = q_path(args.obj, m, mode, seed, qi)

        def _do(rec=rec, qi=qi, solvable=solvable):
            C.set_init_seed(0)
            r = plan_one(
                planner,
                C.make_T(rec["init_pos"], rec["init_rotmat"]),
                C.make_T(rec["goal_pos"], rec["goal_rotmat"]),
                h, cfg, reasoner, obj_cm,
            )
            r["query_id"] = qi
            r["solvable_m"] = solvable
            print(
                f"  {args.obj} m={m} {mode}s{seed} q={qi} "
                f"cov={solvable} S50={r['s_k_all'][50]}",
                flush=True,
            )
            return r

        L.resume_json(qp, _do, fail=lambda qi=qi: {
            **L.fail_query(qi),
            "s_k_all": {k: 0 for k in L.K_LIST},
            "sv": {k: 0.0 for k in L.K_LIST},
            "solvable_m": solvable,
        })
    C.cleanup(planner, obj_cm, fs, gm, robot, reasoner, ebm, g_ref)


def cell_rows(obj, m, mode, seed, n_q):
    rows = []
    for qi in range(n_q):
        qp = q_path(obj, m, mode, seed, qi)
        row = L.load_json(qp) if os.path.isfile(qp) else {
            **L.fail_query(qi),
            "s_k_all": {k: 0 for k in L.K_LIST},
            "sv": {k: 0.0 for k in L.K_LIST},
            "solvable_m": 0,
        }
        if "s_k_all" not in row:
            row["s_k_all"] = row.get("s_k", {k: 0 for k in L.K_LIST})
        if "sv" not in row:
            row["sv"] = {k: 0.0 for k in L.K_LIST}
        if "solvable_m" not in row:
            row["solvable_m"] = 0
        rows.append(row)
    return rows


def summarize_obj(obj, n_pairs, skip_old, m_list, modes, seeds):
    n_q = len(load_pairs(obj, n_pairs, skip_old))
    h = C.load_threshold(obj)
    table = []
    for m, mode, seed in cells(m_list, modes, seeds):
        summ = summarize(cell_rows(obj, m, mode, seed, n_q))
        summ.update({"obj": obj, "m": m, "mode": mode, "seed": seed, "h": h})
        table.append(summ)
    path = os.path.join(L.RESULTS, TAG, f"{obj}.json")
    L.dump_json(path, table)
    print(path, flush=True)
    return table


def summarize_all(objs, n_pairs, skip_old, m_list, modes, seeds):
    rows = []
    for obj in objs:
        rows.extend(summarize_obj(obj, n_pairs, skip_old, m_list, modes, seeds))
    path = os.path.join(L.RESULTS, TAG, "summary.json")
    L.dump_json(path, rows)
    print(path, flush=True)
    return rows


def launch_cell(args, obj, m, mode, seed):
    n_q = len(load_pairs(obj, args.n_pairs, args.skip_old))
    if cell_done(obj, m, mode, seed, n_q):
        print(f"skip {obj} m={m} {mode} s={seed}", flush=True)
        return
    cmd = [
        sys.executable, os.path.abspath(__file__),
        "--obj", obj, "--m", str(m), "--mode", mode, "--seed", str(seed),
        "--n_pairs", str(args.n_pairs), "--skip_old", str(args.skip_old),
        "--per_mode", str(args.per_mode), "--iters", str(args.iters),
        "--device", args.device,
    ]
    rc = 1
    for t in range(args.max_retry):
        print(
            f"==== {obj} m={m} {mode} s={seed} "
            f"try {t + 1}/{args.max_retry} ====",
            flush=True,
        )
        rc = L.watch_run(
            cmd, device=args.device,
            gpu_lim_mib=args.gpu_lim_mib,
            timeout_sec=args.cell_timeout,
        )
        if rc == 0 and cell_done(obj, m, mode, seed, n_q):
            return
        print(f"cell rc={rc}, resume in 8s", flush=True)
        time.sleep(8)
        L.empty_cuda()
    print(f"FAIL {obj} m={m} {mode} s={seed}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj", default="bottle,big_screwer")
    p.add_argument("--m_list", default="25,50,100,200")
    p.add_argument("--modes", default="random,fps")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--m", type=int)
    p.add_argument("--mode")
    p.add_argument("--seed", type=int)
    p.add_argument("--n_pairs", type=int, default=50)
    p.add_argument("--skip_old", type=int, default=10)
    p.add_argument("--per_mode", type=int, default=200)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--gpu_lim_mib", type=int, default=int(os.environ.get("GPU_LIM_MIB", "12000")))
    p.add_argument("--cell_timeout", type=int, default=21600)
    p.add_argument("--max_retry", type=int, default=5)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    m_list = [int(x) for x in args.m_list.split(",")]
    modes = args.modes.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    objs = [x for x in args.obj.split(",") if x]
    if args.m is not None:
        run_cell(args, args.m, args.mode, args.seed)
        return
    if args.summarize:
        summarize_all(objs, args.n_pairs, args.skip_old, m_list, modes, seeds)
        return
    for obj in objs:
        for m, mode, seed in cells(m_list, modes, seeds):
            launch_cell(args, obj, m, mode, seed)
    summarize_all(objs, args.n_pairs, args.skip_old, m_list, modes, seeds)


if __name__ == "__main__":
    main()
