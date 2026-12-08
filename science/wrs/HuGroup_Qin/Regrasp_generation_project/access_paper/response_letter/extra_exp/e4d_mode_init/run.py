#!/usr/bin/env python3
"""R2-13: N=3 random vs full mode-sequence coverage, B=1000."""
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

N = 3
CFG = L.PLAN_MULTI
WB = L.WORKSPACE


def pairs_path(tag, obj):
    return os.path.join(L.RESULTS, tag, obj, "pairs.json")


def q_path(tag, obj, seed, qi):
    return os.path.join(L.RESULTS, tag, obj, f"seed{seed}", f"q{qi}.json")


def coverage_sk(S, n, B):
    grids = np.meshgrid(*[np.arange(S) for _ in range(n)], indexing="ij")
    all_seq = np.stack([g.reshape(-1) for g in grids], axis=1)
    reps = int(np.ceil(B / float(len(all_seq))))
    return np.tile(all_seq, (reps, 1))[:B]


def make_inits(S, B, seed):
    rng = np.random.RandomState(seed)
    planar = np.zeros((B, N, 3), np.float32)
    planar[:, :, 0] = rng.uniform(WB[0][0], WB[0][1], (B, N))
    planar[:, :, 1] = rng.uniform(WB[1][0], WB[1][1], (B, N))
    planar[:, :, 2] = rng.uniform(WB[2][0], WB[2][1], (B, N))
    return planar, rng.randint(0, S, size=(B, N)), coverage_sk(S, N, B)


def n_unique(sk):
    return len({tuple(row.tolist()) for row in np.asarray(sk)})


def collect_pairs(obj, k, seed):
    rows, seen = [], set()
    for n in (3, 2, 1):
        need = k - len(rows)
        if need <= 0:
            break
        for r in L.graph_solvable_pairs(obj, n, k=need, seed=seed + n):
            key = (min(int(r["i"]), int(r["j"])), max(int(r["i"]), int(r["j"])))
            if key in seen:
                continue
            seen.add(key)
            rows.append(r)
            if len(rows) >= k:
                break
    return rows[:k]


def write_pairs(tag, obj, k, seed):
    path = pairs_path(tag, obj)
    if L.done(path):
        rows = L.load_json(path)
        print(f"  {obj} pairs={len(rows)} (keep)", flush=True)
        return rows
    rows = collect_pairs(obj, k, seed)
    L.dump_json(path, rows)
    print(f"  {obj} pairs={len(rows)}", flush=True)
    return rows


def plan_init(planner, T0, T1, cfg, sk, planar, reasoner, obj_cm, top_k):
    planner._initialize_trajectories = lambda _n, _b, _w: (sk.copy(), planar.copy())
    t0 = time.time()
    opt = planner._optimize_N_steps(
        planner._transform_to_9d(T0), planner._transform_to_9d(T1), N,
        cfg["batch_size"], cfg["iterations"], cfg["lr"],
        WB, cfg["noise_scale"], verbose=False,
    )
    hist = opt["history"]
    pp = np.asarray(hist["planar_params"][-1])
    sk_out = np.asarray(hist["skeleton_indices"][-1])
    if sk_out.ndim == 1:
        sk_out = np.broadcast_to(sk_out, (len(pp), sk_out.size))
    jseq = np.asarray(hist["losses"][-1]).reshape(-1)
    del opt
    order = np.argsort(jseq)[: min(top_k, len(pp))]
    counts = [
        L.hard_seq(planner, pp[i], sk_out[i], T0, T1, reasoner, obj_cm)[1]
        for i in order
    ]
    L.empty_cuda()
    ok = int(any(c > 0 for c in counts))
    return {
        "sh": ok,
        "n_pass": int(sum(c > 0 for c in counts)),
        "n_unique": n_unique(sk),
        "gen_time": time.time() - t0,
    }


def run_seed(args):
    pairs = L.load_json(pairs_path(args.result_tag, args.obj))
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ebm, _, _ = L.load_nll_ebm(args.obj, device)
    h = L.load_h(args.obj)
    grasp = C.load_plan_grasp_candidates(args.obj, top_n=20)
    obj_cm, fs, robot, reasoner = L.setup_hard(args.obj, grasp)
    poses = L.raw_poses(args.obj)
    planner = L.make_planner(ebm, h, fs, grasp, device, args.obj)
    S = int(planner.K)
    B = CFG["batch_size"]
    for qi, rec in enumerate(pairs):
        qp = q_path(args.result_tag, args.obj, args.seed, qi)

        def _do(rec=rec, qi=qi):
            planar, rand_sk, cov_sk = make_inits(S, B, args.seed * 10000 + qi)
            T0 = C.make_T(*poses[int(rec["i"])])
            T1 = C.make_T(*poses[int(rec["j"])])
            torch.manual_seed(args.seed * 10000 + qi)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed * 10000 + qi)
            rand = plan_init(
                planner, T0, T1, CFG, rand_sk, planar, reasoner, obj_cm, args.top_k,
            )
            torch.manual_seed(args.seed * 10000 + qi)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(args.seed * 10000 + qi)
            cov = plan_init(
                planner, T0, T1, CFG, cov_sk, planar, reasoner, obj_cm, args.top_k,
            )
            row = {
                "query_id": qi, "i": int(rec["i"]), "j": int(rec["j"]),
                "pair_id": rec.get("pair_id"), "graph_N": rec.get("graph_N"),
                "seed": args.seed, "S": S, "S3": S ** N, "B": B,
                "rand_sh": rand["sh"], "cov_sh": cov["sh"],
                "rand_n_pass": rand["n_pass"], "cov_n_pass": cov["n_pass"],
                "rand_unique": rand["n_unique"], "cov_unique": cov["n_unique"],
                "rand_time": rand["gen_time"], "cov_time": cov["gen_time"],
                "recovered": int(rand["sh"] == 0 and cov["sh"] == 1),
                "reverse": int(rand["sh"] == 1 and cov["sh"] == 0),
            }
            print(
                f"  {args.obj} seed={args.seed} q={qi} "
                f"rand={row['rand_sh']} cov={row['cov_sh']} "
                f"rec={row['recovered']}",
                flush=True,
            )
            return row

        L.resume_json(qp, _do, fail=lambda qi=qi: {
            "query_id": qi, "rand_sh": 0, "cov_sh": 0,
            "recovered": 0, "reverse": 0, "oom": True,
        })
    C.cleanup(planner, obj_cm, fs, grasp, robot, reasoner, ebm)


def seed_done(tag, obj, seed, n_q):
    return n_q > 0 and all(
        os.path.isfile(q_path(tag, obj, seed, qi)) for qi in range(n_q)
    )


def summarize(tag, objs, seeds):
    table, all_rows = [], []
    for obj in objs:
        path = pairs_path(tag, obj)
        pairs = L.load_json(path) if os.path.isfile(path) else []
        rows = []
        for qi in range(len(pairs)):
            for seed in seeds:
                qp = q_path(tag, obj, seed, qi)
                rows.append(L.load_json(qp) if os.path.isfile(qp) else {
                    "rand_sh": 0, "cov_sh": 0, "recovered": 0, "reverse": 0,
                })
        F = int(sum(1 - r["rand_sh"] for r in rows))
        R = int(sum(r.get("recovered", 0) for r in rows))
        rev = int(sum(r.get("reverse", 0) for r in rows))
        row = {
            "obj": obj, "Q": len(pairs), "trials": len(rows),
            "S": rows[0].get("S") if rows else None,
            "S3": rows[0].get("S3") if rows else None,
            "rand_sh": float(np.mean([r["rand_sh"] for r in rows])) if rows else None,
            "cov_sh": float(np.mean([r["cov_sh"] for r in rows])) if rows else None,
            "F": F, "R": R, "R_over_F": (R / F if F else None),
            "reverse": rev,
            "rand_unique": float(np.mean([r.get("rand_unique", 0) or 0 for r in rows])) if rows else None,
        }
        table.append(row)
        all_rows.extend(rows)
    F = int(sum(1 - r["rand_sh"] for r in all_rows))
    R = int(sum(r.get("recovered", 0) for r in all_rows))
    out = {
        "N": N, "B": CFG["batch_size"], "K_opt": CFG["iterations"],
        "objects": table,
        "all": {
            "trials": len(all_rows),
            "rand_sh": float(np.mean([r["rand_sh"] for r in all_rows])) if all_rows else None,
            "cov_sh": float(np.mean([r["cov_sh"] for r in all_rows])) if all_rows else None,
            "F": F, "R": R, "R_over_F": (R / F if F else None),
            "reverse": int(sum(r.get("reverse", 0) for r in all_rows)),
        },
    }
    path = os.path.join(L.RESULTS, tag, "summary.json")
    L.dump_json(path, out)
    print(path, flush=True)
    print(out["all"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj", default="all")
    p.add_argument("--n_pairs", type=int, default=50)
    p.add_argument("--pair_seed", type=int, default=0)
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--seed", type=int)
    p.add_argument("--top_k", type=int, default=50)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--result_tag", default="e4d_mode")
    p.add_argument("--gpu_lim_mib", type=int, default=int(os.environ.get("GPU_LIM_MIB", "12000")))
    p.add_argument("--cell_timeout", type=int, default=14400)
    p.add_argument("--max_retry", type=int, default=5)
    args = p.parse_args()
    if args.obj == "pentagon":
        args.obj = "big_screwer"
    seeds = [int(x) for x in args.seeds.split(",")]
    objs = L.ALL_OBJS if args.obj == "all" else [args.obj]
    for obj in objs:
        write_pairs(args.result_tag, obj, args.n_pairs, args.pair_seed)
    if args.seed is not None:
        args.obj = objs[0]
        run_seed(args)
        return
    for obj in objs:
        n_q = len(L.load_json(pairs_path(args.result_tag, obj)))
        if n_q == 0:
            print(f"skip {obj} no pairs", flush=True)
            continue
        for seed in seeds:
            if seed_done(args.result_tag, obj, seed, n_q):
                print(f"skip {obj} seed={seed}", flush=True)
                continue
            cmd = [
                sys.executable, os.path.abspath(__file__),
                "--obj", obj, "--seed", str(seed),
                "--n_pairs", str(args.n_pairs),
                "--device", args.device,
                "--result_tag", args.result_tag,
                "--top_k", str(args.top_k),
            ]
            rc = 1
            for t in range(args.max_retry):
                print(f"==== {obj} seed={seed} try {t + 1}/{args.max_retry} ====", flush=True)
                rc = L.watch_run(
                    cmd, device=args.device,
                    gpu_lim_mib=args.gpu_lim_mib,
                    timeout_sec=args.cell_timeout,
                )
                if rc == 0 and seed_done(args.result_tag, obj, seed, n_q):
                    break
                print(f"cell rc={rc}, resume in 8s", flush=True)
                time.sleep(8)
                L.empty_cuda()
            if rc != 0:
                print(f"FAIL {obj} seed={seed}", flush=True)
    summarize(args.result_tag, objs, seeds)


if __name__ == "__main__":
    main()
