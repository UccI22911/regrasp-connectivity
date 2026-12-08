#!/usr/bin/env python3
"""Langevin hyperparameter sensitivity for EBM multi-step S.H.

Fixed protocol (aligned with g30 main experiment):
  - ranking@10k EBM + balanced h (rec>=0.20 max-P) on FPS-seed0 top-30 grasps
  - num_grasps=30, N_max=5, K_top in {10,50}, hard check only
  - default Langevin center: K_opt=10, eta=0.3, tau=0.1

Sweep (two-stage):
  1) 1D: vary one axis at a time around the default
  2) cross: a few combos near 1D winners (high K_opt x larger noise, etc.)

Does NOT touch access.tex. Output → results/langevin_sensitivity_g30/
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import _common as C
from run_data_efficiency_multistep import (
    aggregate_metrics,
    load_ebm_for_budget,
)

DEFAULT_ITERS = 10
DEFAULT_LR = 0.3
DEFAULT_NOISE = 0.1
DEFAULT_OBJECTS = ["power_drill", "pitcher", "cracker_box"]


def build_1d_configs():
    """Unique (iters, lr, noise, tag) for one-at-a-time sweep."""
    cfgs = []
    seen = set()

    def add(it, lr, ns, tag):
        key = (it, float(lr), float(ns))
        if key in seen:
            return
        seen.add(key)
        cfgs.append({
            "iterations": int(it),
            "lr": float(lr),
            "noise_scale": float(ns),
            "sweep_stage": "1d",
            "config_tag": tag,
        })

    add(DEFAULT_ITERS, DEFAULT_LR, DEFAULT_NOISE, "default")
    for it in (5, 10, 20, 40):
        add(it, DEFAULT_LR, DEFAULT_NOISE, f"iters_{it}")
    for lr in (0.1, 0.3, 0.5):
        add(DEFAULT_ITERS, lr, DEFAULT_NOISE, f"lr_{lr}")
    for ns in (0.0, 0.1, 0.3):
        add(DEFAULT_ITERS, DEFAULT_LR, ns, f"noise_{ns}")
    return cfgs


def build_cross_configs(summary_1d_rows):
    """Pick a few cross configs near best 1D S.H.@50 (mean over objects)."""
    # Best iters / lr / noise from 1D (by mean s_mp@50)
    by_axis = {"iters": [], "lr": [], "noise": []}
    for r in summary_1d_rows:
        if r.get("sweep_stage") != "1d" or int(r["ktop"]) != 50:
            continue
        tag = r["config_tag"]
        if tag.startswith("iters_"):
            by_axis["iters"].append(r)
        elif tag.startswith("lr_"):
            by_axis["lr"].append(r)
        elif tag.startswith("noise_"):
            by_axis["noise"].append(r)

    def best_param(rows, key):
        if not rows:
            return None
        # average s_mp across objects for each param value
        buckets = defaultdict(list)
        for r in rows:
            buckets[float(r[key])].append(float(r["s_mp_mean"]))
        means = {k: float(np.mean(v)) for k, v in buckets.items()}
        return max(means.items(), key=lambda kv: kv[1])[0]

    best_it = int(best_param(by_axis["iters"], "iterations") or 20)
    best_lr = float(best_param(by_axis["lr"], "lr") or DEFAULT_LR)
    best_ns = float(best_param(by_axis["noise"], "noise_scale") or 0.3)

    candidates = [
        (best_it, best_lr, best_ns, f"cross_best1d"),
        (max(best_it, 20), DEFAULT_LR, 0.3, "cross_iters20+_noise0.3"),
        (40, DEFAULT_LR, 0.3, "cross_iters40_noise0.3"),
        (20, 0.5, 0.3, "cross_iters20_lr0.5_noise0.3"),
        (best_it, best_lr, 0.0, "cross_best_noise0"),
    ]
    # Always include paper-style K_opt=20 at default lr/noise if not already
    candidates.append((20, DEFAULT_LR, DEFAULT_NOISE, "cross_paper_kopt20"))

    cfgs, seen = [], set()
    # exclude pure 1d defaults already run
    base_1d = {
        (c["iterations"], c["lr"], c["noise_scale"]) for c in build_1d_configs()
    }
    for it, lr, ns, tag in candidates:
        key = (int(it), float(lr), float(ns))
        if key in seen or key in base_1d:
            continue
        seen.add(key)
        cfgs.append({
            "iterations": int(it),
            "lr": float(lr),
            "noise_scale": float(ns),
            "sweep_stage": "cross",
            "config_tag": tag,
        })
    return cfgs


def run_ebm_config(obj_name, budget, pose_pairs, args, device, cfg):
    """One (object, langevin-config) EBM multi-step evaluation."""
    from trajectory_validator import validate_trajectory_candidates

    CostModePlanner = C.get_cost_mode_planner_class()
    use_ee_value = C.use_ee_value_for_object(obj_name)
    grasp_list = C.load_plan_grasp_candidates(obj_name, top_n=args.num_grasps)
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm, ebm_path = load_ebm_for_budget(obj_name, budget, device)
    h = C.load_threshold_for_budget(
        obj_name, budget, model_path=ebm_path, num_grasps=args.num_grasps
    )
    print(
        f"  [EBM] {obj_name}@{budget} g{args.num_grasps} "
        f"tag={cfg['config_tag']} "
        f"iters={cfg['iterations']} lr={cfg['lr']} noise={cfg['noise_scale']} "
        f"h={h:.4f}"
    )

    max_k = max(args.ktop_list)
    planner = CostModePlanner(
        ebm_model=ebm, shared_grasp_threshold=h,
        fs_reference_poses=fs_ref, grasp_list=grasp_list,
        device=device, cost_mode="Jseq", use_ee_value=use_ee_value,
    )

    rows = []
    for pair_idx, pair in enumerate(pose_pairs[: args.num_pose_pairs]):
        T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
        t0 = time.time()
        result = planner.plan(
            T_init=T_init, T_goal=T_goal, user_threshold=h,
            max_steps=args.nmax, batch_size=args.batch_size,
            iterations=cfg["iterations"], lr=cfg["lr"],
            noise_scale=cfg["noise_scale"], verbose=False, debug_mode=False,
        )
        plan_time = time.time() - t0
        deepen_n = int(result.get("N", args.nmax))

        n_ver = {k: 0 for k in args.ktop_list}
        hard_any = {k: False for k in args.ktop_list}
        accepted_n = {k: deepen_n for k in args.ktop_list}
        if result.get("optimization_history") is not None:
            hist = result["optimization_history"]
            # hist["planar_params"]: list of (n_particles, N, 3) over Langevin steps
            pp = hist["planar_params"]
            last = pp[-1] if isinstance(pp, list) else pp[-1]
            mid_n = int(np.asarray(last).shape[1])
            val = validate_trajectory_candidates(
                trajectories=hist["planar_params"],
                stable_indices=hist["skeleton_indices"][-1],
                grasp_list=grasp_list, fs_reference_poses=fs_ref,
                grasp_reasoner=reasoner, obj_cmodel=obj_cmodel,
                energy_model=ebm, device=device, threshold=h,
                top_k=max_k,
                init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
                goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
                use_ee_value=use_ee_value, verbose=False,
                energy_prefilter=False,
                ranking_scores=np.asarray(hist["losses"][-1]).reshape(-1),
            )
            for k in args.ktop_list:
                feas = [r for r in val[:k] if r["feasible"]]
                n_ver[k] = len(feas)
                hard_any[k] = len(feas) > 0
                if feas:
                    accepted_n[k] = mid_n
            del val
        del result
        C.release_memory()

        for k in args.ktop_list:
            rows.append({
                "method": "ebm",
                "object": obj_name,
                "budget": budget,
                "ktop": k,
                "pair_id": pair_idx,
                "n_ver": n_ver[k],
                "hard_success": int(hard_any[k]),
                "sequence_length": accepted_n[k],
                "deepen_n": deepen_n,
                "planning_time": round(plan_time, 4),
                "iterations": cfg["iterations"],
                "lr": cfg["lr"],
                "noise_scale": cfg["noise_scale"],
                "sweep_stage": cfg["sweep_stage"],
                "config_tag": cfg["config_tag"],
            })
        print(
            f"    [{cfg['config_tag']}|{obj_name}] pair {pair_idx:02d} "
            f"n_ver@{max_k}={n_ver[max_k]} smp={hard_any[max_k]} "
            f"N={accepted_n[max_k]} t={plan_time:.2f}s"
        )

    C.cleanup(planner, robot_s, reasoner, obj_cmodel, fs_ref, ebm, grasp_list)
    return rows


PER_PAIR_FIELDS = [
    "method", "object", "budget", "ktop", "pair_id",
    "n_ver", "hard_success", "sequence_length", "deepen_n", "planning_time",
    "iterations", "lr", "noise_scale", "sweep_stage", "config_tag",
]


def _coerce(r):
    out = dict(r)
    for k in ("budget", "ktop", "pair_id", "hard_success", "deepen_n",
              "iterations", "n_ver"):
        if out.get(k, "") not in ("", None):
            out[k] = int(float(out[k])) if k != "n_ver" else float(out[k])
    for k in ("sequence_length", "planning_time", "lr", "noise_scale"):
        if out.get(k, "") not in ("", None):
            out[k] = float(out[k])
    out["n_ver"] = float(out["n_ver"])
    out["hard_success"] = int(float(out["hard_success"]))
    return out


def config_key(r):
    return (
        str(r["object"]),
        int(r["budget"]),
        int(r["iterations"]),
        float(r["lr"]),
        float(r["noise_scale"]),
        str(r.get("config_tag", "")),
    )


def already_done(all_rows, obj, budget, cfg, n_pairs, ktop_list):
    want = n_pairs * len(ktop_list)
    have = [
        r for r in all_rows
        if r["object"] == obj
        and int(r["budget"]) == budget
        and int(r["iterations"]) == cfg["iterations"]
        and abs(float(r["lr"]) - cfg["lr"]) < 1e-9
        and abs(float(r["noise_scale"]) - cfg["noise_scale"]) < 1e-9
    ]
    return len(have) >= want


def write_summary(all_rows, out_dir, ktop_list):
    """Per (object, config, ktop) aggregate + N-stratified S.H."""
    summary_path = os.path.join(out_dir, "summary.csv")
    by_n_path = os.path.join(out_dir, "summary_by_N.csv")
    fields = [
        "object", "budget", "ktop", "iterations", "lr", "noise_scale",
        "sweep_stage", "config_tag",
        "n_ver_mean", "s_mp_mean", "el_mean", "time_mean", "n_pairs",
    ]
    # group
    groups = defaultdict(list)
    for r in all_rows:
        key = (
            r["object"], int(r["budget"]), int(r["ktop"]),
            int(r["iterations"]), float(r["lr"]), float(r["noise_scale"]),
            r.get("sweep_stage", ""), r.get("config_tag", ""),
        )
        groups[key].append(r)

    summary_rows = []
    with open(summary_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for key, rows in sorted(groups.items()):
            obj, budget, ktop, it, lr, ns, stage, tag = key
            agg = aggregate_metrics(rows, [ktop])[ktop]
            row = {
                "object": obj, "budget": budget, "ktop": ktop,
                "iterations": it, "lr": lr, "noise_scale": ns,
                "sweep_stage": stage, "config_tag": tag,
                "n_ver_mean": round(agg["n_ver"], 4),
                "s_mp_mean": round(agg["s_mp"], 4),
                "el_mean": round(agg["el"], 4) if agg["el"] == agg["el"] else "",
                "time_mean": round(agg["time"], 4) if agg["time"] == agg["time"] else "",
                "n_pairs": len(rows),
            }
            w.writerow(row)
            summary_rows.append(row)
    print(f"[OK] {summary_path}")

    # Stratify hard-success rate by accepted N (among all pairs; fail → bucket 'fail')
    by_n_fields = [
        "object", "budget", "ktop", "iterations", "lr", "noise_scale",
        "config_tag", "N_bucket", "n_pairs", "n_success", "s_mp", "el_mean",
    ]
    with open(by_n_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=by_n_fields)
        w.writeheader()
        for key, rows in sorted(groups.items()):
            obj, budget, ktop, it, lr, ns, stage, tag = key
            buckets = defaultdict(list)
            for r in rows:
                if int(r["hard_success"]):
                    n = int(float(r["sequence_length"]))
                    buckets[f"N={n}"].append(r)
                else:
                    buckets["fail"].append(r)
            for bname, brows in sorted(buckets.items()):
                succ = [r for r in brows if int(r["hard_success"])]
                el = (
                    float(np.mean([float(r["sequence_length"]) for r in succ]))
                    if succ else float("nan")
                )
                w.writerow({
                    "object": obj, "budget": budget, "ktop": ktop,
                    "iterations": it, "lr": lr, "noise_scale": ns,
                    "config_tag": tag, "N_bucket": bname,
                    "n_pairs": len(brows),
                    "n_success": len(succ),
                    "s_mp": round(100.0 * len(succ) / max(len(rows), 1), 4),
                    "el_mean": round(el, 4) if el == el else "",
                })
    print(f"[OK] {by_n_path}")
    return summary_rows


def plot_sensitivity(summary_rows, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[WARN] matplotlib unavailable: {e}")
        return

    # Only ktop=50, 1d tags
    rows = [r for r in summary_rows
            if int(r["ktop"]) == 50 and r["sweep_stage"] == "1d"]
    if not rows:
        return

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes_meta = [
        ("iterations", "iters_", "K_opt (iterations)"),
        ("lr", "lr_", r"$\eta$ (lr)"),
        ("noise_scale", "noise_", r"$\tau$ (noise_scale)"),
    ]
    objects = sorted({r["object"] for r in rows})
    for ax, (key, prefix, xlabel) in zip(axes, axes_meta):
        for obj in objects:
            pts = [r for r in rows
                   if r["object"] == obj and str(r["config_tag"]).startswith(prefix)]
            # include default in each panel
            if prefix != "iters_":
                pts = pts + [
                    r for r in rows
                    if r["object"] == obj and r["config_tag"] == "default"
                ]
            # unique by param
            by_x = {}
            for r in pts:
                by_x[float(r[key])] = float(r["s_mp_mean"])
            if not by_x:
                continue
            xs = sorted(by_x)
            ys = [by_x[x] for x in xs]
            ax.plot(xs, ys, marker="o", label=obj)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$S_{mp}@50$ (%)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    out = os.path.join(out_dir, "langevin_1d_smp50.pdf")
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {out}")

    # Mean over objects: compare all configs at ktop=50
    fig2, ax = plt.subplots(figsize=(8, 4))
    conf_means = defaultdict(list)
    labels = {}
    for r in summary_rows:
        if int(r["ktop"]) != 50:
            continue
        cid = (
            int(r["iterations"]), float(r["lr"]), float(r["noise_scale"])
        )
        conf_means[cid].append(float(r["s_mp_mean"]))
        labels[cid] = r["config_tag"]
    items = sorted(
        ((cid, float(np.mean(v)), labels[cid]) for cid, v in conf_means.items()),
        key=lambda t: t[1],
    )
    ys = [t[1] for t in items]
    xt = [f"{t[2]}\n({t[0][0]},{t[0][1]},{t[0][2]})" for t in items]
    colors = [
        "darkorange" if t[0] == (DEFAULT_ITERS, DEFAULT_LR, DEFAULT_NOISE)
        else "steelblue"
        for t in items
    ]
    ax.barh(range(len(items)), ys, color=colors)
    ax.set_yticks(range(len(items)))
    ax.set_yticklabels(xt, fontsize=7)
    ax.set_xlabel(r"mean $S_{mp}@50$ (%) over objects")
    ax.grid(True, axis="x", alpha=0.3)
    fig2.tight_layout()
    out2 = os.path.join(out_dir, "langevin_config_rank_smp50.pdf")
    fig2.savefig(out2, bbox_inches="tight")
    plt.close(fig2)
    print(f"[OK] {out2}")


def write_decision(summary_rows, out_dir):
    """Compare default vs best; recommend keep/change main-exp Langevin defaults."""
    rows50 = [r for r in summary_rows if int(r["ktop"]) == 50]
    conf_scores = defaultdict(list)
    conf_meta = {}
    for r in rows50:
        cid = (int(r["iterations"]), float(r["lr"]), float(r["noise_scale"]))
        conf_scores[cid].append(float(r["s_mp_mean"]))
        conf_meta[cid] = (r.get("config_tag", ""), r.get("sweep_stage", ""))

    means = {c: float(np.mean(v)) for c, v in conf_scores.items()}
    default = (DEFAULT_ITERS, DEFAULT_LR, DEFAULT_NOISE)
    default_score = means.get(default, float("nan"))
    best_c = max(means.items(), key=lambda kv: kv[1])[0] if means else default
    best_score = means.get(best_c, float("nan"))
    delta = best_score - default_score if default_score == default_score else float("nan")

    # Long-sequence sensitivity: among success rows with N>=3, does higher iters help?
    # Use summary_by_N if present
    by_n_path = os.path.join(out_dir, "summary_by_N.csv")
    long_note = ""
    if os.path.isfile(by_n_path):
        with open(by_n_path) as f:
            nr = list(csv.DictReader(f))
        # fraction of successes with N>=3 under default vs best
        def long_frac(cid):
            it, lr, ns = cid
            sub = [
                r for r in nr
                if int(float(r["ktop"])) == 50
                and int(float(r["iterations"])) == it
                and abs(float(r["lr"]) - lr) < 1e-9
                and abs(float(r["noise_scale"]) - ns) < 1e-9
                and r["N_bucket"] != "fail"
            ]
            n_long = sum(
                int(r["n_success"]) for r in sub
                if r["N_bucket"] not in ("N=1", "N=2")
            )
            n_all = sum(int(r["n_success"]) for r in sub)
            return n_long, n_all
        dl, da = long_frac(default)
        bl, ba = long_frac(best_c)
        long_note = (
            f"- Among hard successes, N>=3 count: "
            f"default {dl}/{da}, best {bl}/{ba}\n"
        )

    # Decision rule: change only if mean S.H.@50 improves by >= 5 absolute points
    # and best is not identical to default.
    change = (
        best_c != default
        and delta == delta
        and delta >= 5.0
    )
    decision = "CHANGE_DEFAULT" if change else "KEEP_DEFAULT"
    path = os.path.join(out_dir, "DECISION.md")
    with open(path, "w") as f:
        f.write("# Langevin sensitivity decision\n\n")
        f.write("Protocol: ranking@10k, g30 grasps, aligned shared-grasp h, "
                "N_max=5, hard S.H.\n\n")
        f.write(f"- Default: K_opt={DEFAULT_ITERS}, eta={DEFAULT_LR}, "
                f"tau={DEFAULT_NOISE} → mean S_mp@50 = {default_score:.2f}%\n")
        f.write(
            f"- Best: K_opt={best_c[0]}, eta={best_c[1]}, tau={best_c[2]} "
            f"({conf_meta.get(best_c, ('',''))[0]}) → mean S_mp@50 = {best_score:.2f}%\n"
        )
        f.write(f"- Delta (best - default) = {delta:.2f} points\n")
        f.write(long_note)
        f.write(f"\n## Decision: **{decision}**\n\n")
        if change:
            f.write(
                "Best config improves mean S.H.@50 by ≥5 points. "
                "Recommend updating main g30 eval defaults and re-running "
                "the paper Multi-Step / data-efficiency EBM columns.\n"
            )
        else:
            f.write(
                "Keep main-experiment Langevin defaults "
                f"(K_opt={DEFAULT_ITERS}, η={DEFAULT_LR}, τ={DEFAULT_NOISE}). "
                "Either the default is near-best, or gains are <5 absolute "
                "S.H.@50 points and do not justify a full re-run.\n"
            )
        f.write("\n## All configs (mean S_mp@50 over objects)\n\n")
        f.write("| tag | K_opt | eta | tau | mean S_mp@50 |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for cid, score in sorted(means.items(), key=lambda kv: -kv[1]):
            tag = conf_meta.get(cid, ("", ""))[0]
            f.write(
                f"| {tag} | {cid[0]} | {cid[1]} | {cid[2]} | {score:.2f} |\n"
            )
    print(f"[OK] {path} → {decision}")
    # also copy to paper_tables_draft
    draft = os.path.join(_SCRIPT_DIR, "results", "paper_tables_draft")
    os.makedirs(draft, exist_ok=True)
    import shutil
    shutil.copy2(path, os.path.join(draft, "langevin_sensitivity_DECISION.md"))
    for name in ("summary.csv", "summary_by_N.csv",
                 "langevin_1d_smp50.pdf", "langevin_config_rank_smp50.pdf"):
        src = os.path.join(out_dir, name)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(draft, f"langevin_{name}" if not name.startswith("langevin") else name))
    return decision, best_c, default_score, best_score, delta


def parse_args():
    p = argparse.ArgumentParser(description="Langevin sensitivity for EBM S.H.")
    p.add_argument("--object_list", default="")
    p.add_argument("--only_objects", default=",".join(DEFAULT_OBJECTS))
    p.add_argument("--budget", type=int, default=10000)
    p.add_argument("--num_pose_pairs", type=int, default=50)
    p.add_argument("--nmax", type=int, default=5)
    p.add_argument("--ktop_list", default="10,50")
    p.add_argument("--batch_size", type=int, default=200)
    p.add_argument("--num_grasps", type=int, default=30)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--stage", choices=["1d", "cross", "all", "summarize"],
                   default="all")
    p.add_argument(
        "--output_dir",
        default=os.path.join(_SCRIPT_DIR, "results", "langevin_sensitivity_g30"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.ktop_list = [int(x) for x in args.ktop_list.split(",") if x.strip()]
    objects = [o.strip() for o in args.only_objects.split(",") if o.strip()]
    if args.object_list:
        path = args.object_list
        if not os.path.isabs(path):
            path = os.path.join(_SCRIPT_DIR, path)
        objects = C.load_object_list(path)

    os.makedirs(args.output_dir, exist_ok=True)
    per_pair_path = os.path.join(args.output_dir, "per_pair.csv")
    raw = C.load_partial_csv(per_pair_path) if os.path.isfile(per_pair_path) else []
    all_rows = [_coerce(r) for r in raw]

    print(
        f"[PROTO] Langevin sensitivity on {device} | objects={objects} | "
        f"budget={args.budget} g{args.num_grasps} pairs={args.num_pose_pairs} "
        f"stage={args.stage}"
    )

    if args.stage in ("1d", "all"):
        configs = build_1d_configs()
        print(f"[STAGE 1d] {len(configs)} configs")
        for cfg in configs:
            for obj in objects:
                if already_done(
                    all_rows, obj, args.budget, cfg,
                    args.num_pose_pairs, args.ktop_list,
                ):
                    print(f"[SKIP] {obj} {cfg['config_tag']}")
                    continue
                pose_pairs = C.load_pose_pairs(obj, pose_pair_type="multi_step")
                if not pose_pairs:
                    print(f"[SKIP] {obj}: no pairs")
                    continue
                rows = run_ebm_config(
                    obj, args.budget, pose_pairs, args, device, cfg
                )
                for row in rows:
                    C.append_csv_row(row, PER_PAIR_FIELDS, per_pair_path)
                all_rows.extend(rows)

    # refresh summary for cross selection
    summary_rows = write_summary(all_rows, args.output_dir, args.ktop_list)

    if args.stage in ("cross", "all"):
        configs = build_cross_configs(summary_rows)
        print(f"[STAGE cross] {len(configs)} configs: "
              f"{[c['config_tag'] for c in configs]}")
        for cfg in configs:
            for obj in objects:
                if already_done(
                    all_rows, obj, args.budget, cfg,
                    args.num_pose_pairs, args.ktop_list,
                ):
                    print(f"[SKIP] {obj} {cfg['config_tag']}")
                    continue
                pose_pairs = C.load_pose_pairs(obj, pose_pair_type="multi_step")
                if not pose_pairs:
                    continue
                rows = run_ebm_config(
                    obj, args.budget, pose_pairs, args, device, cfg
                )
                for row in rows:
                    C.append_csv_row(row, PER_PAIR_FIELDS, per_pair_path)
                all_rows.extend(rows)

    summary_rows = write_summary(all_rows, args.output_dir, args.ktop_list)
    plot_sensitivity(summary_rows, args.output_dir)
    decision, best_c, dscore, bscore, delta = write_decision(
        summary_rows, args.output_dir
    )
    print(
        f"[DONE] decision={decision} default={dscore:.2f} "
        f"best={bscore:.2f} (K={best_c[0]},η={best_c[1]},τ={best_c[2]}) "
        f"delta={delta:.2f}"
    )


if __name__ == "__main__":
    main()
