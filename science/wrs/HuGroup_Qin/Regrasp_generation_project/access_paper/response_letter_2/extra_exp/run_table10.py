#!/usr/bin/env python3
"""Table 10 on the Table 3 queries.

Same 1000 pairs, 10k-pose 20-grasp model, batch 1000, 10 Langevin steps,
N_max=5. Arms are lambda_reg=0, 0.5, and 1.0. All three start from seed 0.
Each arm stops at the first horizon whose best sequence passes h, as in
Table 3. That batch is ranked by the plain sum, and the top 50 are checked.
S.H. is 1 only when the arm returns and one of those 50 has a shared grasp
on every link. Zero is the share of those 50 whose weakest link is empty.
Queries with no graph path are skipped. Horizons come from the Table 3
per-pair CSV.
"""
from __future__ import annotations

import argparse
import csv
import fcntl
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OLD = os.path.abspath(os.path.join(HERE, "..", "..", "response_letter", "extra_exp"))
sys.path.insert(0, OLD)
import lib as L
import _common as C

OBJS = list(L.ALL_OBJS)
ARMS = (("sum", 0.0), ("reg", 0.5), ("reg1", 1.0))
PLAN = dict(batch_size=1000, iterations=10, lr=0.3, noise_scale=0.1)
TOP_K = 50
NMAX = 5
SHORT = {
    "bottle": "Bt", "mug": "M", "bunny_lowpoly": "Bn", "big_screwer": "P",
    "cracker_box": "Cb", "pitcher": "Pi", "chips_can": "Cc", "power_drill": "Pd",
}
OUT = os.path.join(HERE, "results", "table10", "rows.csv")
MIN_RAM_MB = int(os.environ.get("MIN_RAM_MB", "8192"))
MIN_GPU_MIB = int(os.environ.get("MIN_GPU_MIB", "1024"))
STOP_LOW_MEM = 75
FIELDS = [
    "object", "pair_id", "i", "j", "graph_N", "arm",
    "r_ret", "n_ret", "sh", "zero", "n_top", "gen_time",
]


def pairs_for(obj, n_max):
    rows = []
    for r in L.read_csv(L.nll_paths(obj)["csv"])[:n_max]:
        if str(r["dh_success"]).strip() not in ("1", "1.0"):
            continue
        n = int(float(r["graph_N"]))
        if n not in (1, 2, 3):
            continue
        rows.append({
            "pair_id": int(r["pair_id"]),
            "i": int(r["i"]),
            "j": int(r["j"]),
            "graph_N": n,
        })
    return rows


def load_done():
    if not os.path.isfile(OUT):
        return set()
    with open(OUT, newline="") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        rows = list(csv.DictReader(f))
    return {(r["object"], r["pair_id"], r["arm"]) for r in rows}


def append(row):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if f.tell() == 0:
            w.writeheader()
        w.writerow(row)
        f.flush()


def mem_left(device):
    ram = 0
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                ram = int(line.split()[1]) // 1024
                break
    idx = str(device).split(":")[-1] if ":" in str(device) else "0"
    out = os.popen(
        f"nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i {idx}"
    ).read().strip().splitlines()
    gpu = int(out[0]) if out and out[0].strip().isdigit() else 0
    return ram, gpu


def stop_if_low(device, why):
    ram, gpu = mem_left(device)
    print(f"MEM ram_avail={ram}MB gpu_free={gpu}MiB", flush=True)
    if ram < MIN_RAM_MB or gpu < MIN_GPU_MIB:
        print(
            f"STOP {why} ram_avail={ram}MB gpu_free={gpu}MiB "
            f"(need ram>={MIN_RAM_MB} gpu>={MIN_GPU_MIB})",
            flush=True,
        )
        sys.exit(STOP_LOW_MEM)


def plain_sum(scorer, T0, T1, planar, skeleton):
    init_9 = scorer._transform_to_9d(T0)
    goal_9 = scorer._transform_to_9d(T1)
    pp = torch.from_numpy(np.asarray(planar, np.float32)).to(scorer.device)
    with torch.no_grad():
        mid = scorer._assemble_poses(pp, np.asarray(skeleton))
        loss = scorer._compute_batch_path_loss(init_9, goal_9, mid)
    return loss.detach().cpu().numpy().reshape(-1)


def one_arm(planner, scorer, T0, T1, h, reasoner, obj_cm):
    stop_if_low(planner.device, "before arm")
    C.set_init_seed(0)
    init_9 = planner._transform_to_9d(T0)
    goal_9 = planner._transform_to_9d(T1)
    last = None
    n_ret = None
    t0 = time.perf_counter()
    for n in range(1, NMAX + 1):
        try:
            opt = planner._optimize_N_steps(
                init_9, goal_9, n,
                PLAN["batch_size"], PLAN["iterations"], PLAN["lr"],
                L.WORKSPACE, PLAN["noise_scale"], verbose=False,
            )
        except torch.cuda.OutOfMemoryError:
            L.empty_cuda()
            stop_if_low(planner.device, "cuda oom")
            sys.exit(STOP_LOW_MEM)
        last = L.record_batch(planner, opt, T0, T1)
        del opt
        L.empty_cuda()
        if np.all(last["best_seg_min"] < h):
            n_ret = n
            break
    planar = np.asarray(last["planar"])
    skeleton = np.asarray(last["last_sk"])
    if skeleton.ndim == 1:
        skeleton = np.broadcast_to(skeleton, (len(planar), skeleton.size))
    order = np.argsort(plain_sum(scorer, T0, T1, planar, skeleton))[:TOP_K]
    counts = np.asarray([
        L.hard_seq(planner, planar[i], skeleton[i], T0, T1, reasoner, obj_cm)[1]
        for i in order
    ])
    returned = n_ret is not None
    return {
        "r_ret": int(returned),
        "n_ret": "" if n_ret is None else n_ret,
        "sh": int(returned and np.any(counts > 0)),
        "zero": f"{float(np.mean(counts == 0)):.4f}",
        "cmin_mean": f"{float(np.mean(counts)):.4f}",
        "n_top": int(counts.size),
        "gen_time": f"{time.perf_counter() - t0:.2f}",
    }


def run(objs, n_max, device_name):
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    done = load_done()
    for obj in objs:
        pending = [
            rec for rec in pairs_for(obj, n_max)
            if any((obj, str(rec["pair_id"]), name) not in done for name, _ in ARMS)
        ]
        if not pending:
            print(f"[{obj}] done", flush=True)
            continue
        ebm, _, _ = L.load_nll_ebm(obj, device)
        h = L.load_h(obj)
        grasp = C.load_plan_grasp_candidates(obj, top_n=20)
        obj_cm, fs, robot, reasoner = L.setup_hard(obj, grasp)
        poses = L.raw_poses(obj)
        arms = {
            name: L.make_planner(
                ebm, h, fs, grasp, device, obj, lambda_reg=lam,
                agg="smoothmax" if name == "smax" else "sum", smooth_alpha=1.0,
            )
            for name, lam in ARMS
        }
        scorer = arms["sum"]
        for rec in pending:
            T0 = C.make_T(*poses[rec["i"]])
            T1 = C.make_T(*poses[rec["j"]])
            for name, _ in ARMS:
                key = (obj, str(rec["pair_id"]), name)
                if key in done:
                    continue
                row = one_arm(arms[name], scorer, T0, T1, h, reasoner, obj_cm)
                row.update({
                    "object": obj,
                    "pair_id": rec["pair_id"],
                    "i": rec["i"],
                    "j": rec["j"],
                    "graph_N": rec["graph_N"],
                    "arm": name,
                })
                append(row)
                done.add(key)
                print(
                    f"  {SHORT[obj]} p={rec['pair_id']} N={rec['graph_N']} {name} "
                    f"ret={row['r_ret']} sh={row['sh']} zero={row['zero']} "
                    f"t={row['gen_time']}s",
                    flush=True,
                )
        C.cleanup(*arms.values(), obj_cm, fs, grasp, robot, reasoner, ebm)
        print(f"[{obj}] finished", flush=True)


def summarize():
    if not os.path.isfile(OUT):
        print("no rows")
        return
    with open(OUT, newline="") as f:
        fcntl.flock(f, fcntl.LOCK_SH)
        rows = list(csv.DictReader(f))
    head = f"{'obj':<4} {'N':>3} {'n':>5}"
    for name, _ in ARMS:
        head += f"  {'SH ' + name:>8} {'z ' + name:>8}"
    print(head)
    for obj in OBJS:
        for n in (1, 2, 3):
            ids = {
                r["pair_id"] for r in rows
                if r["object"] == obj and int(r["graph_N"]) == n
                and all(
                    any(q["object"] == obj and q["pair_id"] == r["pair_id"] and q["arm"] == name
                        for q in rows)
                    for name, _ in ARMS
                )
            }
            if not ids:
                continue
            cell = {}
            for name, _ in ARMS:
                got = [
                    r for r in rows
                    if r["object"] == obj and r["pair_id"] in ids and r["arm"] == name
                ]
                cell[name] = (
                    100.0 * np.mean([int(r["sh"]) for r in got]),
                    100.0 * np.mean([float(r["zero"]) for r in got]),
                )
            line = f"{SHORT[obj]:<4} {n:>3} {len(ids):>5}"
            for name, _ in ARMS:
                line += f"  {cell[name][0]:8.1f} {cell[name][1]:8.1f}"
            print(line)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=["run", "sum"], default="run")
    p.add_argument("--objs", default=",".join(OBJS))
    p.add_argument("--n_max", type=int, default=1000)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--smax", action="store_true", help="add smooth-max arm (alpha=1)")
    args = p.parse_args()
    if args.smax:
        ARMS = ARMS + (("smax", 0.0),)
    if args.stage == "sum":
        summarize()
    else:
        run([s for s in args.objs.split(",") if s], args.n_max, args.device)
        summarize()
