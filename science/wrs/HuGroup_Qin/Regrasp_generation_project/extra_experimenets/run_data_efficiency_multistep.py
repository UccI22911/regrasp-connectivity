#!/usr/bin/env python3
"""Stage-3 data-efficiency comparison (multi-step).

Matched offline pose budget N in {1k,5k,10k,20k}:
  - EBM: ranking checkpoint trained with --data_range=N
  - Graph: discrete grid with --target_grid_nodes=N

Metrics (task-level, no joint-space RRT):
  - N_ver: # top-K seeds that pass exact hard checks
  - S_mp@K: query solved if any of the first K seeds is fully verified
  - E.L.: mean sequence length of successful solutions

Usage
-----
    python run_data_efficiency_multistep.py \\
        --object_list configs/object_lists/objects_8.txt \\
        --only_objects bottle \\
        --budgets 1000,5000,10000,20000 \\
        --run_ebm --run_graph \\
        --output_dir results/data_efficiency_multistep
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from collections import defaultdict, deque

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import _common as C

BASE_DIR = C.BASE_DIR
MODEL_DIR = os.path.join(BASE_DIR, "model_checkpoint")
EXTRA_MODEL = os.path.join(
    BASE_DIR, "extra_experimenets", "extra_object_related", "model_checkpoint"
)


# ---------------------------------------------------------------------------
# Checkpoint resolution
# ---------------------------------------------------------------------------
def resolve_ebm_path(obj_name: str, budget: int) -> str:
    """Return ranking checkpoint for (object, budget). 20k uses canonical path."""
    if C.is_extra_object(obj_name):
        if budget >= 20000:
            return os.path.join(EXTRA_MODEL, f"ebm_{obj_name}_wrs3gripper_no_eevalue.pth")
        return os.path.join(
            EXTRA_MODEL, f"ebm_{obj_name}_wrs3gripper_no_eevalue_ranking_{budget}.pth"
        )
    if budget >= 20000:
        return os.path.join(MODEL_DIR, f"best_energy_base_model_{obj_name}.pth")
    return os.path.join(MODEL_DIR, f"best_energy_base_model_{obj_name}_ranking_{budget}.pth")


def load_ebm_for_budget(obj_name: str, budget: int, device):
    path = resolve_ebm_path(obj_name, budget)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing EBM checkpoint for {obj_name}@{budget}: {path}")
    input_dim = 18 if C.is_extra_object(obj_name) else 19
    return C.load_ebm_model(path, device, input_dim=input_dim), path


# ---------------------------------------------------------------------------
# Shared metric aggregation
# ---------------------------------------------------------------------------
def _coerce_per_pair_row(r):
    """Normalize CSV-loaded (str) or in-memory (numeric) per-pair rows."""
    out = dict(r)
    out["budget"] = int(float(out["budget"]))
    out["ktop"] = int(float(out["ktop"]))
    out["pair_id"] = int(float(out.get("pair_id", 0)))
    out["n_ver"] = float(out["n_ver"])
    out["hard_success"] = int(float(out["hard_success"]))
    out["sequence_length"] = float(out["sequence_length"])
    if out.get("planning_time", "") not in ("", None):
        out["planning_time"] = float(out["planning_time"])
    return out


def aggregate_metrics(per_pair_rows, k_list):
    """Aggregate per-pair rows into mean N_ver / S_mp@K / E.L. / time."""
    out = {}
    for k in k_list:
        subset = [_coerce_per_pair_row(r) for r in per_pair_rows
                  if int(float(r["ktop"])) == int(k)]
        if not subset:
            out[k] = {
                "n_ver": float("nan"), "s_mp": float("nan"),
                "el": float("nan"), "time": float("nan"),
            }
            continue
        n_ver = float(np.mean([r["n_ver"] for r in subset]))
        s_mp = float(np.mean([r["hard_success"] for r in subset]) * 100.0)
        succ = [r for r in subset if r["hard_success"]]
        el = float(np.mean([r["sequence_length"] for r in succ])) if succ else float("nan")
        times = [r["planning_time"] for r in succ
                 if isinstance(r.get("planning_time"), (int, float))]
        tmean = float(np.mean(times)) if times else float("nan")
        out[k] = {"n_ver": n_ver, "s_mp": s_mp, "el": el, "time": tmean}
    return out


# Short names matching access.tex Multi-Step table.
_OBJ_SHORT = {
    "bottle": "Bt",
    "bunny_lowpoly": "Bn",
    "mug": "M",
    "big_screwer": "P",
    "cracker_box": "Cb",
    "pitcher": "Pi",
    "chips_can": "Cc",
    "power_drill": "Pd",
}
_PAPER_TABLE_ORDER = [
    ("bottle", "bunny_lowpoly"),
    ("mug", "big_screwer"),
    ("cracker_box", "pitcher"),
    ("chips_can", "power_drill"),
]


# ---------------------------------------------------------------------------
# EBM multi-step evaluation
# ---------------------------------------------------------------------------
def run_ebm_object(obj_name, budget, pose_pairs, args, device):
    from trajectory_validator import validate_trajectory_candidates

    CostModePlanner = C.get_cost_mode_planner_class()
    use_ee_value = C.use_ee_value_for_object(obj_name)
    grasp_list = C.load_plan_grasp_candidates(obj_name, top_n=args.num_grasps)
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm, ebm_path = load_ebm_for_budget(obj_name, budget, device)
    # Strict alignment: deepen with shared-grasp F1 threshold of THIS checkpoint.
    h = C.load_threshold_for_budget(
        obj_name, budget, model_path=ebm_path, num_grasps=args.num_grasps
    )
    print(f"  [EBM] {obj_name}@{budget} ← {ebm_path}")
    print(
        f"  [EBM] aligned h (rec>=0.20 max-P, {C.plan_grasp_cache_tag(args.num_grasps)}) = {h:.6f}"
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
            iterations=args.iterations, lr=args.lr,
            noise_scale=args.noise_scale, verbose=False, debug_mode=False,
        )
        plan_time = time.time() - t0
        seq_len = int(result.get("N", args.nmax))

        n_ver = {k: 0 for k in args.ktop_list}
        hard_any = {k: False for k in args.ktop_list}
        if result.get("optimization_history") is not None:
            hist = result["optimization_history"]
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
                "sequence_length": seq_len,
                "planning_time": round(plan_time, 4),
            })
        print(f"    [EBM {obj_name}@{budget}] pair {pair_idx:02d} "
              f"n_ver@{max_k}={n_ver[max_k]} smp={hard_any[max_k]} N={seq_len}")

    C.cleanup(planner, robot_s, reasoner, obj_cmodel, fs_ref, ebm, grasp_list)
    return rows


# ---------------------------------------------------------------------------
# Graph multi-step: collect up to K seeds via BFS, reuse offline hard checks
# ---------------------------------------------------------------------------
def _collect_graph_seeds(pair, candidate_fg, grasp_to_candidates, grasp_list,
                          obj_cmodel, reasoner, max_steps, k_seed):
    """Return list of (N, mid_cand_indices) up to k_seed distinct solutions.

    Graph nodes are already IK+collision verified offline, so a path that
    connects init→mids→goal through shared grasps counts as hard-valid.
    """
    # Import locally to avoid circular import at module load.
    from run_planning_time_comparison import _compute_feasible_grasps

    init_pos, init_rotmat = pair["init_pos"], pair["init_rotmat"]
    goal_pos, goal_rotmat = pair["goal_pos"], pair["goal_rotmat"]
    fg_init = _compute_feasible_grasps(init_pos, init_rotmat, grasp_list, obj_cmodel, reasoner)
    fg_goal = _compute_feasible_grasps(goal_pos, goal_rotmat, grasp_list, obj_cmodel, reasoner)

    empty = ()
    init_adj = set()
    for gid in fg_init:
        init_adj.update(grasp_to_candidates.get(gid, empty))
    goal_adj = set()
    for gid in fg_goal:
        goal_adj.update(grasp_to_candidates.get(gid, empty))

    seeds = []
    # N=1: direct shared mid nodes
    for mid in sorted(init_adj & goal_adj):
        seeds.append((1, (mid,)))
        if len(seeds) >= k_seed:
            return seeds

    # N>=2: BFS keeping parent pointers to reconstruct paths
    # state = (cand_idx, depth); parent[cand] = previous cand
    parent = {c: None for c in init_adj}
    frontier = list(init_adj)
    visited = set(init_adj)
    for depth in range(2, max_steps + 1):
        next_frontier = []
        for c1 in frontier:
            for gid in candidate_fg.get(c1, empty):
                for c2 in grasp_to_candidates.get(gid, empty):
                    if c2 in visited:
                        continue
                    visited.add(c2)
                    parent[c2] = c1
                    next_frontier.append(c2)
                    if c2 in goal_adj:
                        # reconstruct path c_start..c2 (depth-1 mids? depth nodes)
                        path = []
                        cur = c2
                        while cur is not None:
                            path.append(cur)
                            cur = parent.get(cur)
                        path.reverse()
                        # path length in nodes equals depth
                        seeds.append((depth, tuple(path)))
                        if len(seeds) >= k_seed:
                            return seeds
        if not next_frontier:
            break
        frontier = next_frontier
    return seeds


def run_graph_object(obj_name, budget, pose_pairs, args):
    """Build/load graph at target_grid_nodes=budget and extract multi-step seeds."""
    import run_planning_time_comparison as G

    grasp_list = C.load_plan_grasp_candidates(obj_name, top_n=args.num_grasps)
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)

    # Build a minimal args namespace for the graph builder.
    gargs = argparse.Namespace(
        target_grid_nodes=budget,
        grid_xy_resolution=0.01,
        grid_theta_resolution_deg=args.grid_theta_resolution_deg,
        num_grasps=args.num_grasps,
        graph_chunk_start=0,
        graph_chunk_size=0,
        mem_debug_every=0,
        resume=True,
        output_dir=args.graph_cache_dir,
        graph_cache_dir=args.graph_cache_dir,
        no_graph_cache=False,
        pose_pair_type="multi_step",
        max_steps=args.nmax,
    )
    os.makedirs(args.graph_cache_dir, exist_ok=True)

    cached = G._load_graph_cache(obj_name, fs_ref, gargs)
    if cached is not None:
        candidate_fg, grasp_to_candidates, metrics = cached
        print(f"  [Graph] {obj_name}@{budget} loaded cache")
    else:
        candidate_fg, grasp_to_candidates, metrics = G.build_discrete_graph_for_object(
            obj_name, grasp_list, obj_cmodel, fs_ref, reasoner, gargs
        )
        G._save_graph_cache(
            obj_name, fs_ref, candidate_fg, grasp_to_candidates, metrics, gargs
        )

    max_k = max(args.ktop_list)
    rows = []
    for pair_idx, pair in enumerate(pose_pairs[: args.num_pose_pairs]):
        t0 = time.time()
        seeds = _collect_graph_seeds(
            pair, candidate_fg, grasp_to_candidates, grasp_list,
            obj_cmodel, reasoner, args.nmax, max_k,
        )
        plan_time = time.time() - t0
        # Graph seeds are hard-valid by construction.
        for k in args.ktop_list:
            top = seeds[:k]
            n_ver = len(top)
            hard_success = int(n_ver > 0)
            el = float(np.mean([s[0] for s in top])) if top else float("nan")
            # For per-pair E.L. of successful query, use first seed's N
            seq_len = int(top[0][0]) if top else args.nmax
            rows.append({
                "method": "graph",
                "object": obj_name,
                "budget": budget,
                "ktop": k,
                "pair_id": pair_idx,
                "n_ver": n_ver,
                "hard_success": hard_success,
                "sequence_length": seq_len,
                "planning_time": round(plan_time, 4),
            })
        print(f"    [Graph {obj_name}@{budget}] pair {pair_idx:02d} "
              f"n_seeds={len(seeds)} n_ver@{max_k}={len(seeds[:max_k])}")

    C.cleanup(robot_s, reasoner, obj_cmodel, fs_ref, grasp_list)
    return rows


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------
def save_csv(rows, path, fields):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})


def write_summary_tex(summary_rows, path):
    """Write a compact TeX snippet for the data-efficiency curve table."""
    # Aggregate across objects for each (method, budget) at k=50 (primary).
    groups = defaultdict(list)
    for r in summary_rows:
        if int(r["ktop"]) != 50:
            continue
        groups[(r["method"], int(r["budget"]))].append(r)

    lines = [
        "% Auto-generated by run_data_efficiency_multistep.py",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Method & Offline pose budget & $N_{\\mathrm{ver}}\\uparrow$ "
        "& $S_{\\mathrm{mp}}@10\\uparrow$ & $S_{\\mathrm{mp}}@50\\uparrow$ "
        "& $E.L.\\downarrow$ \\\\",
        "\\midrule",
    ]
    order = [("graph", 1000), ("graph", 5000), ("graph", 10000), ("graph", 20000),
             ("ebm", 1000), ("ebm", 5000), ("ebm", 10000), ("ebm", 20000)]
    labels = {
        ("graph", 1000): ("Discrete graph", "1k grid poses"),
        ("graph", 5000): ("Discrete graph", "5k grid poses"),
        ("graph", 10000): ("Discrete graph", "10k grid poses"),
        ("graph", 20000): ("Discrete graph", "20k grid poses"),
        ("ebm", 1000): ("EBM", "1k training samples"),
        ("ebm", 5000): ("EBM", "5k training samples"),
        ("ebm", 10000): ("EBM", "10k training samples"),
        ("ebm", 20000): ("EBM", "20k training samples"),
    }
    # Also need S_mp@10 from ktop=10 rows
    groups10 = defaultdict(list)
    for r in summary_rows:
        if int(r["ktop"]) == 10:
            groups10[(r["method"], int(r["budget"]))].append(r)

    for key in order:
        method_label, budget_label = labels[key]
        rows50 = groups.get(key, [])
        rows10 = groups10.get(key, [])
        if not rows50:
            lines.append(f"{method_label} & {budget_label} & -- & -- & -- & -- \\\\")
            continue
        n_ver = np.mean([r["n_ver_mean"] for r in rows50])
        s50 = np.mean([r["s_mp_mean"] for r in rows50])
        el_vals = [float(r["el_mean"]) for r in rows50
                   if r.get("el_mean") not in ("", None)]
        el = float(np.mean(el_vals)) if el_vals else float("nan")
        s10 = np.mean([r["s_mp_mean"] for r in rows10]) if rows10 else float("nan")
        el_s = f"{el:.2f}" if np.isfinite(el) else "--"
        lines.append(
            f"{method_label} & {budget_label} & {n_ver:.2f} & {s10:.1f} & {s50:.1f} & {el_s} \\\\"
        )
        if key == ("graph", 20000):
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _fmt_num(x, nd=1):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return "--"
    if not np.isfinite(x):
        return "--"
    return f"{x:.{nd}f}"


def collect_storage_mb(budget=10000, num_grasps=30, graph_cache_dir=None):
    """Return {object: {ebm_mb, graph_mb}} for the matched offline budget."""
    import argparse as _ap
    import run_planning_time_comparison as G

    if graph_cache_dir is None:
        graph_cache_dir = os.path.join(
            _SCRIPT_DIR, "results", "discrete_graph_cache_datascale"
        )
    out = {}
    for obj in _OBJ_SHORT:
        ebm_path = resolve_ebm_path(obj, budget)
        ebm_mb = (
            os.path.getsize(ebm_path) / (1024 * 1024)
            if os.path.isfile(ebm_path) else float("nan")
        )
        graph_mb = float("nan")
        try:
            _, fs = C.setup_object_env(obj)
            gargs = _ap.Namespace(
                target_grid_nodes=budget, grid_xy_resolution=0.01,
                grid_theta_resolution_deg=60.0, num_grasps=num_grasps,
                graph_cache_dir=graph_cache_dir,
            )
            gpath = G._graph_cache_path(obj, fs, gargs)
            if os.path.isfile(gpath):
                graph_mb = os.path.getsize(gpath) / (1024 * 1024)
            C.cleanup(fs)
        except Exception as e:
            print(f"[WARN] storage probe failed for {obj}: {e}")
        out[obj] = {"ebm_mb": ebm_mb, "graph_mb": graph_mb,
                    "ebm_path": ebm_path}
    return out


def write_multistep_paper_tex(summary_rows, path, budget=10000, ktop=50,
                              num_grasps=30, graph_cache_dir=None):
    """Write access.tex-style Multi-Step Search table from budget slice."""
    by_key = {}
    for r in summary_rows:
        if int(r["budget"]) != int(budget) or int(r["ktop"]) != int(ktop):
            continue
        by_key[(r["method"], r["object"])] = r

    paper_csv_rows = []
    lines = [
        "% Auto-generated Multi-Step Search table (budget=10k, K_top=50).",
        "% Paste candidate for tab_extended_multi_step_response; do NOT auto-edit access.tex.",
        "\\begin{tabular}{@{}lccc>{\\columncolor{gray!20}}c>{\\columncolor{gray!20}}c"
        "@{\\hspace{14pt}}lccc>{\\columncolor{gray!20}}c>{\\columncolor{gray!20}}c@{}}",
        "\\toprule",
        "    & \\multicolumn{3}{c}{Proposed}",
        "    & \\multicolumn{2}{c}{Discrete}",
        "    & & \\multicolumn{3}{c}{Proposed}",
        "    & \\multicolumn{2}{c}{Discrete} \\\\",
        "    \\cmidrule(lr){2-4}\\cmidrule(lr){5-6}\\cmidrule(lr){8-10}\\cmidrule(lr){11-12}",
        "Obj. & E.L. & S.H. & E.T. & D.H. & D.T.",
        "& Obj. & E.L. & S.H. & E.T. & D.H. & D.T. \\\\",
        "\\midrule",
    ]

    def _cell(obj):
        e = by_key.get(("ebm", obj), {})
        g = by_key.get(("graph", obj), {})
        short = _OBJ_SHORT.get(obj, obj)
        el = _fmt_num(e.get("el_mean"), 2)
        sh = _fmt_num(e.get("s_mp_mean"), 1)
        et = _fmt_num(e.get("time_mean"), 2)
        dh = _fmt_num(g.get("s_mp_mean"), 1)
        dt = _fmt_num(g.get("time_mean"), 2)
        paper_csv_rows.append({
            "object": obj, "short": short, "budget": budget, "ktop": ktop,
            "EL": e.get("el_mean", ""), "SH": e.get("s_mp_mean", ""),
            "ET": e.get("time_mean", ""),
            "DH": g.get("s_mp_mean", ""), "DT": g.get("time_mean", ""),
            "n_pairs_ebm": e.get("n_pairs", ""),
            "n_pairs_graph": g.get("n_pairs", ""),
        })
        return f"{short} & {el} & {sh} & {et} & {dh} & {dt}"

    for left, right in _PAPER_TABLE_ORDER:
        lines.append(f"    {_cell(left)}\n    & {_cell(right)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]

    storage = collect_storage_mb(
        budget=budget, num_grasps=num_grasps, graph_cache_dir=graph_cache_dir
    )
    ebm_mbs = [v["ebm_mb"] for v in storage.values() if np.isfinite(v["ebm_mb"])]
    graph_mbs = [v["graph_mb"] for v in storage.values() if np.isfinite(v["graph_mb"])]
    note = (
        f"% Storage @ {budget}: EBM mean={np.mean(ebm_mbs):.2f} MB "
        f"(n={len(ebm_mbs)}); graph mean={np.mean(graph_mbs):.2f} MB "
        f"(n={len(graph_mbs)})."
        if ebm_mbs or graph_mbs else
        "% Storage: checkpoints/caches not fully available yet."
    )
    lines.append(note)

    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")

    csv_path = os.path.join(os.path.dirname(path), "multistep_paper_summary.csv")
    save_csv(
        paper_csv_rows, csv_path,
        ["object", "short", "budget", "ktop", "EL", "SH", "ET", "DH", "DT",
         "n_pairs_ebm", "n_pairs_graph"],
    )
    # Also dump storage
    stor_rows = [
        {"object": o, "ebm_mb": round(v["ebm_mb"], 4) if np.isfinite(v["ebm_mb"]) else "",
         "graph_mb": round(v["graph_mb"], 4) if np.isfinite(v["graph_mb"]) else ""}
        for o, v in storage.items()
    ]
    save_csv(
        stor_rows,
        os.path.join(os.path.dirname(path), "storage_10k.csv"),
        ["object", "ebm_mb", "graph_mb"],
    )
    print(f"[OK] wrote {path}")
    print(f"[OK] wrote {csv_path}")


def plot_core_figure(summary_rows, out_pdf):
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("[WARN] matplotlib unavailable; skip plot")
        return

    # Average across objects for each method/budget at k=50
    buckets = defaultdict(list)
    for r in summary_rows:
        if int(r["ktop"]) != 50:
            continue
        buckets[(r["method"], int(r["budget"]))].append(r)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for method, color, marker in [("ebm", "C0", "o"), ("graph", "C1", "s")]:
        xs, ys_s, ys_n = [], [], []
        for budget in sorted({b for (m, b) in buckets if m == method}):
            rows = buckets[(method, budget)]
            xs.append(budget)
            ys_s.append(np.mean([r["s_mp_mean"] for r in rows]))
            ys_n.append(np.mean([r["n_ver_mean"] for r in rows]))
        if not xs:
            continue
        axes[0].plot(xs, ys_s, marker=marker, color=color, label=method)
        axes[1].plot(xs, ys_n, marker=marker, color=color, label=method)
    axes[0].set_xlabel("Offline pose budget")
    axes[0].set_ylabel(r"$S_{mp}@50$ (%)")
    axes[0].set_xscale("log")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[1].set_xlabel("Offline pose budget")
    axes[1].set_ylabel(r"$N_{ver}$")
    axes[1].set_xscale("log")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf) or ".", exist_ok=True)
    fig.savefig(out_pdf, bbox_inches="tight")
    # Also emit the success-only companion figure referenced in access.tex.
    out_s = out_pdf.replace("seed_quality_vs_data.pdf", "seed_success_vs_budget.pdf")
    if out_s != out_pdf:
        fig2, ax = plt.subplots(figsize=(5, 4))
        for method, color, marker in [("ebm", "C0", "o"), ("graph", "C1", "s")]:
            xs, ys = [], []
            for budget in sorted({b for (m, b) in buckets if m == method}):
                rows = buckets[(method, budget)]
                xs.append(budget)
                ys.append(np.mean([r["s_mp_mean"] for r in rows]))
            if xs:
                ax.plot(xs, ys, marker=marker, color=color, label=method)
        ax.set_xlabel("Offline pose budget")
        ax.set_ylabel(r"$S_{mp}@50$ (%)")
        ax.set_xscale("log")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig2.tight_layout()
        fig2.savefig(out_s, bbox_inches="tight")
        plt.close(fig2)
        print(f"[OK] wrote {out_s}")
    plt.close(fig)
    print(f"[OK] wrote {out_pdf}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(
        description="Multi-step data-efficiency + paper Multi-Step table"
    )
    p.add_argument("--object_list", default="configs/object_lists/objects_8.txt")
    p.add_argument("--only_objects", default="")
    p.add_argument("--budgets", default="1000,5000,10000,20000")
    p.add_argument("--run_ebm", action="store_true")
    p.add_argument("--run_graph", action="store_true")
    # Paper-aligned protocol defaults (50 pairs available on disk; K_opt=10).
    p.add_argument("--num_pose_pairs", type=int, default=50)
    p.add_argument("--nmax", type=int, default=5)
    p.add_argument("--ktop_list", default="10,50")
    p.add_argument("--batch_size", type=int, default=200)
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--lr", type=float, default=0.3)
    p.add_argument("--noise_scale", type=float, default=0.1)
    # Paper Multi-Step eval used ~30 grasps; 200 saturates discrete-graph D.H.
    p.add_argument("--num_grasps", type=int, default=30)
    p.add_argument("--grid_theta_resolution_deg", type=float, default=60)
    p.add_argument("--graph_cache_dir",
                   default=os.path.join(_SCRIPT_DIR, "results", "discrete_graph_cache_datascale"),
                   help="Cache dir for budget-swept graphs. 20k graphs may also be "
                        "copied/linked from results/discrete_graph_cache/.")
    p.add_argument("--output_dir",
                   default=os.path.join(_SCRIPT_DIR, "results", "data_efficiency_multistep_g30"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--reset_csv", action="store_true",
        help="Backup and clear per_pair.csv before running (paper-protocol rerun).",
    )
    p.add_argument(
        "--paper_budget", type=int, default=10000,
        help="Budget slice used for table_multistep_paper.tex",
    )
    return p.parse_args()


def _backup_and_reset_csv(per_pair_path):
    if not os.path.isfile(per_pair_path):
        return
    stamp = time.strftime("%Y%m%d_%H%M%S")
    bak = per_pair_path.replace(
        ".csv", f"_pre_paper_protocol_{stamp}.bak.csv"
    )
    os.replace(per_pair_path, bak)
    print(f"[OK] backed up old per_pair → {bak}")


def main():
    args = parse_args()
    if not args.run_ebm and not args.run_graph:
        args.run_ebm = args.run_graph = True

    C.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    budgets = [int(x) for x in args.budgets.split(",") if x.strip()]
    # Prefer paper operating point first so Multi-Step table fills early.
    if args.paper_budget in budgets:
        budgets = [args.paper_budget] + [b for b in budgets if b != args.paper_budget]
    args.ktop_list = [int(x) for x in args.ktop_list.split(",") if x.strip()]

    obj_list_path = args.object_list
    if not os.path.isabs(obj_list_path):
        obj_list_path = os.path.join(_SCRIPT_DIR, obj_list_path)
    objects = C.load_object_list(obj_list_path)
    if args.only_objects.strip():
        objects = [o.strip() for o in args.only_objects.split(",") if o.strip()]

    os.makedirs(args.output_dir, exist_ok=True)
    fields = ["method", "object", "budget", "ktop", "pair_id",
              "n_ver", "hard_success", "sequence_length", "planning_time"]
    per_pair_path = os.path.join(args.output_dir, "per_pair.csv")
    if args.reset_csv:
        _backup_and_reset_csv(per_pair_path)
    raw_rows = C.load_partial_csv(per_pair_path) if os.path.isfile(per_pair_path) else []
    all_rows = [_coerce_per_pair_row(r) for r in raw_rows]

    print(
        f"[PROTO] pairs={args.num_pose_pairs} iters={args.iterations} "
        f"nmax={args.nmax} ktop={args.ktop_list} grasps={args.num_grasps} "
        f"budgets={budgets}"
    )

    for obj in objects:
        pose_pairs = C.load_pose_pairs(obj, pose_pair_type="multi_step")
        if not pose_pairs:
            print(f"[SKIP] {obj}: no multi-step pose pairs")
            continue
        n_avail = len(pose_pairs)
        if n_avail < args.num_pose_pairs:
            print(f"[WARN] {obj}: only {n_avail} pairs available "
                  f"(requested {args.num_pose_pairs})")
        for budget in budgets:
            if args.run_ebm:
                done = any(
                    r.get("method") == "ebm" and r.get("object") == obj
                    and int(r.get("budget", -1)) == budget
                    for r in all_rows
                )
                if done:
                    print(f"[SKIP] ebm {obj}@{budget} already in CSV")
                else:
                    try:
                        rows = run_ebm_object(obj, budget, pose_pairs, args, device)
                        for r in rows:
                            C.append_csv_row(r, fields, per_pair_path)
                        all_rows.extend(rows)
                    except FileNotFoundError as e:
                        print(f"[WARN] {e}")

            if args.run_graph:
                done = any(
                    r.get("method") == "graph" and r.get("object") == obj
                    and int(r.get("budget", -1)) == budget
                    for r in all_rows
                )
                if done:
                    print(f"[SKIP] graph {obj}@{budget} already in CSV")
                else:
                    rows = run_graph_object(obj, budget, pose_pairs, args)
                    for r in rows:
                        C.append_csv_row(r, fields, per_pair_path)
                    all_rows.extend(rows)

    # Per-(method, object, budget, ktop) summary
    summary = []
    keys = sorted({(r["method"], r["object"], int(r["budget"]), int(r["ktop"]))
                   for r in all_rows})
    for method, obj, budget, k in keys:
        subset = [r for r in all_rows
                  if r["method"] == method and r["object"] == obj
                  and int(r["budget"]) == budget and int(r["ktop"]) == k]
        succ = [r for r in subset if int(r["hard_success"])]
        time_vals = [
            float(r["planning_time"]) for r in succ
            if r.get("planning_time", "") not in ("", None)
        ]
        summary.append({
            "method": method, "object": obj, "budget": budget, "ktop": k,
            "n_ver_mean": round(float(np.mean([float(r["n_ver"]) for r in subset])), 4),
            "s_mp_mean": round(
                float(np.mean([int(r["hard_success"]) for r in subset]) * 100), 2),
            "el_mean": (
                round(float(np.mean([float(r["sequence_length"]) for r in succ])), 4)
                if succ else ""
            ),
            "time_mean": (
                round(float(np.mean(time_vals)), 4) if time_vals else ""
            ),
            "n_pairs": len(subset),
        })
    summary_path = os.path.join(args.output_dir, "summary.csv")
    save_csv(
        summary, summary_path,
        ["method", "object", "budget", "ktop", "n_ver_mean", "s_mp_mean",
         "el_mean", "time_mean", "n_pairs"],
    )
    write_summary_tex(summary, os.path.join(args.output_dir, "table_data_efficiency.tex"))
    write_multistep_paper_tex(
        summary,
        os.path.join(args.output_dir, "table_multistep_paper.tex"),
        budget=args.paper_budget,
        ktop=50,
        num_grasps=args.num_grasps,
        graph_cache_dir=args.graph_cache_dir,
    )
    plot_core_figure(summary, os.path.join(args.output_dir, "seed_quality_vs_data.pdf"))
    # Copy tables/plots into the draft folder (do NOT touch ACCESS2026_qin/access.tex).
    try:
        import shutil
        draft_dir = os.path.join(_SCRIPT_DIR, "results", "paper_tables_draft")
        os.makedirs(draft_dir, exist_ok=True)
        for name in (
            "summary.csv",
            "table_data_efficiency.tex",
            "table_multistep_paper.tex",
            "multistep_paper_summary.csv",
            "storage_10k.csv",
            "seed_quality_vs_data.pdf",
            "seed_success_vs_budget.pdf",
        ):
            src = os.path.join(args.output_dir, name)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(draft_dir, name))
        print(f"[OK] copied artifacts → {draft_dir}")
    except Exception as e:
        print(f"[WARN] could not copy artifacts to paper_tables_draft: {e}")
    print(f"[DONE] summary → {summary_path}")


if __name__ == "__main__":
    main()
