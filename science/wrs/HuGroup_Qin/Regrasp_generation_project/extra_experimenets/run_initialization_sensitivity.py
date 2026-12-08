"""
Experiment 5 – Initialization Sensitivity Analysis
====================================================
Evaluates robustness of the gradient-based intermediate-pose optimizer to
random initialization by running the same (object, pose_pair) with multiple
different random seeds.

Supports both benchmarks:
  - one_step:   {obj}_pose_pairs.pickle          (10 pairs, max_steps=1)
  - multi_step: {obj}_pose_pairs_diffstable.pickle (50 pairs, max_steps=5)

What is varied:  random seed for intermediate-pose initialization only
                 (skeleton_indices + planar_params x,y,theta).
What is fixed:   EBM, grasp candidates, planner hyper-parameters, pose pair,
                 and Langevin noise (torch seed held constant via --langevin_seed).

Usage
-----
    python run_initialization_sensitivity.py \\
        --object_list configs/object_lists/objects_10.txt \\
        --modes one_step,multi_step \\
        --num_seeds 30 \\
        --ktop 200 \\
        --output_dir results/initialization_sensitivity

Output
------
    results/initialization_sensitivity/
        per_run.csv
        summary.csv
        convergence_trace.csv
        init_sensitivity_table.tex
        convergence_curves.pdf
        boxplots.pdf
        init_sensitivity_summary.txt
        missing_resources.csv
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import _common as C

MODE_DEFAULTS = {
    "one_step":   {"pose_pair_type": "one_step",   "max_steps": 1,  "num_pose_pairs": 10},
    "multi_step": {"pose_pair_type": "multi_step", "max_steps": 5,  "num_pose_pairs": 50},
}


def _parse_modes(args):
    # Support both --modes and --benchmarks
    mode_str = getattr(args, "benchmarks", None) or getattr(args, "modes", "one_step,multi_step")
    modes = [m.strip() for m in mode_str.split(",") if m.strip()]
    unknown = [m for m in modes if m not in MODE_DEFAULTS]
    if unknown:
        raise ValueError(f"Unknown modes {unknown}; choose from {list(MODE_DEFAULTS)}")
    configs = []
    for mode in modes:
        cfg = dict(MODE_DEFAULTS[mode])
        cfg["mode"] = mode
        if mode == "one_step":
            cfg["max_steps"] = 1
            if getattr(args, "num_pose_pairs_one_step", None) is not None:
                cfg["num_pose_pairs"] = args.num_pose_pairs_one_step
            elif getattr(args, "num_pose_pairs", None) is not None:
                cfg["num_pose_pairs"] = args.num_pose_pairs
            # per-mode ktop list
            if getattr(args, "ktop_list_one_step", None) is not None:
                cfg["ktop_list"] = C.parse_comma_list(args.ktop_list_one_step, int)
            elif getattr(args, "ktop", None) is not None:
                cfg["ktop_list"] = [args.ktop]
            else:
                cfg["ktop_list"] = [200, 100]
        else:
            cfg["max_steps"] = getattr(args, "nmax", None) or getattr(args, "max_steps", 5)
            if getattr(args, "num_pose_pairs_multi_step", None) is not None:
                cfg["num_pose_pairs"] = args.num_pose_pairs_multi_step
            elif getattr(args, "num_pose_pairs", None) is not None:
                cfg["num_pose_pairs"] = args.num_pose_pairs
            if getattr(args, "ktop_list_multi_step", None) is not None:
                cfg["ktop_list"] = C.parse_comma_list(args.ktop_list_multi_step, int)
            elif getattr(args, "ktop", None) is not None:
                cfg["ktop_list"] = [args.ktop]
            else:
                cfg["ktop_list"] = [10, 50]
        configs.append(cfg)
    return configs


# ---------------------------------------------------------------------------
# Core: one seed run
# ---------------------------------------------------------------------------

def _run_one_seed(planner, pose_pair, h, args, device,
                  grasp_list, fs_ref, obj_cmodel, reasoner, ebm_model,
                  max_steps, ktop_list, use_ee_value=True):
    from trajectory_validator import validate_trajectory_candidates

    vverb = getattr(args, "validator_verbose", False)
    T_init = C.make_T(pose_pair["init_pos"], pose_pair["init_rotmat"])
    T_goal = C.make_T(pose_pair["goal_pos"], pose_pair["goal_rotmat"])

    t0     = time.time()
    result = planner.plan(
        T_init         = T_init,
        T_goal         = T_goal,
        user_threshold = h,
        max_steps      = max_steps,
        batch_size     = args.batch_size,
        iterations     = args.iterations,
        lr             = args.lr,
        noise_scale    = args.noise_scale,
        verbose        = False,
        debug_mode     = False,
    )
    elapsed = time.time() - t0

    conv_trace = []
    history    = result.get("optimization_history")
    if history and "losses" in history:
        conv_trace = [float(np.min(losses_arr))
                      for losses_arr in history["losses"]]

    initial_cost  = conv_trace[0]  if conv_trace else float("nan")
    final_cost    = conv_trace[-1] if conv_trace else float("nan")
    cost_decrease = (initial_cost - final_cost if conv_trace else float("nan"))

    max_k = max(ktop_list)
    val_results = []
    if history is not None:
        val_results = validate_trajectory_candidates(
            trajectories       = history["planar_params"],
            stable_indices     = history["skeleton_indices"][-1],
            grasp_list         = grasp_list,
            fs_reference_poses = fs_ref,
            grasp_reasoner     = reasoner,
            obj_cmodel         = obj_cmodel,
            energy_model       = ebm_model,
            device             = device,
            threshold          = h,
            top_k              = max_k,
            init_pos           = pose_pair["init_pos"],
            init_rotmat        = pose_pair["init_rotmat"],
            goal_pos           = pose_pair["goal_pos"],
            goal_rotmat        = pose_pair["goal_rotmat"],
            use_ee_value       = use_ee_value,
            verbose            = vverb,
            ranking_scores     = np.asarray(history["losses"][-1]).reshape(-1),
        )

    # S.T. per ktop
    st_per_k = {}
    sh_per_k = {}
    if history is not None and max_steps > 1:
        hist = history
        planar  = hist["planar_params"][-1]
        sk_idx  = hist["skeleton_indices"][-1]
        losses  = hist["losses"][-1]
        st_dict = planner.check_planning_top_k(
            planar, sk_idx, losses, T_init, T_goal, h, ktop_list
        )
        for k in ktop_list:
            st_per_k[k] = int(st_dict[k]["success"])
            sh_per_k[k] = int(any(r["feasible"] for r in val_results[:k]))
    else:
        for k in ktop_list:
            st_per_k[k] = int(result["success"])
            sh_per_k[k] = int(any(r["feasible"] for r in val_results[:k]))

    sv_per_k  = {k: round(C.compute_sv(val_results, k), 2) for k in ktop_list}
    vr_per_k  = {k: round(sum(1 for r in val_results[:k] if r["feasible"]) / k
                          if k > 0 else 0.0, 4) for k in ktop_list}
    suc_per_k = {k: int(sv_per_k[k] > 0) for k in ktop_list}

    si = result.get("stable_indices")
    sel_stable = ",".join(str(int(x)) for x in si) if si is not None and len(si) > 0 else ""

    # Use first ktop as default scalars for summary aggregation
    k0 = ktop_list[0]
    metrics = {
        "planning_success": int(result["success"]),
        "hard_success":     suc_per_k[k0],
        "seq_len":          int(result.get("N", max_steps)),
        "sv":               sv_per_k[k0],
        "st":               st_per_k[k0],
        "sh":               sh_per_k[k0],
        "valid_ratio":      vr_per_k[k0],
        "initial_cost":     round(initial_cost, 6),
        "final_cost":       round(final_cost, 6),
        "cost_decrease":    round(cost_decrease, 6),
        "time":             round(elapsed, 4),
        "selected_stable_id": sel_stable,
        "_sv_per_k":        sv_per_k,
        "_st_per_k":        st_per_k,
        "_sh_per_k":        sh_per_k,
        "_vr_per_k":        vr_per_k,
    }
    return metrics, conv_trace


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save_figures(conv_rows, per_run_path, objects, modes, output_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib not available – skipping figures.")
        return

    import pandas as pd
    conv_df = pd.DataFrame(conv_rows)

    # --- Figure 1: one_step convergence curves ---
    one_step_objs = [obj for obj in objects]
    if not conv_df.empty and "one_step" in conv_df.get("mode", pd.Series()).values:
        sub_df = conv_df[conv_df["mode"] == "one_step"]
        if not sub_df.empty:
            objs_1 = sorted(sub_df["object"].unique())
            if objs_1:
                fig, axes = plt.subplots(1, len(objs_1),
                                          figsize=(4 * len(objs_1), 4),
                                          squeeze=False)
                for oi, obj in enumerate(objs_1):
                    ax  = axes[0][oi]
                    sub = sub_df[sub_df["object"] == obj]
                    max_iter = int(sub["iteration"].max()) + 1
                    means = [np.mean(sub[sub["iteration"] == it]["cost"].values)
                             for it in range(max_iter)]
                    stds  = [np.std(sub[sub["iteration"] == it]["cost"].values)
                             for it in range(max_iter)]
                    means = np.array(means)
                    stds  = np.array(stds)
                    xs = np.arange(max_iter)
                    ax.plot(xs, means, "b-")
                    ax.fill_between(xs, means - stds, means + stds, alpha=0.2)
                    ax.set_xlabel("Iteration")
                    ax.set_ylabel("Min $J_{seq}$")
                    ax.set_title(obj.replace("_", " "))
                fig.suptitle("One-step: convergence over seeds (mean ± std)")
                fig.tight_layout()
                path = os.path.join(output_dir, "one_step_convergence.pdf")
                fig.savefig(path)
                plt.close(fig)
                print(f"[INFO] Saved: {path}")

    if not os.path.exists(per_run_path):
        return
    df_run = pd.read_csv(per_run_path)

    # --- Figure 2: multi_step seed success rate ---
    mode_col = "mode" if "mode" in df_run.columns else "benchmark"
    ms_df = df_run[df_run[mode_col] == "multi_step"] if mode_col in df_run.columns else df_run
    if not ms_df.empty and "st" in ms_df.columns:
        objs_m = sorted(ms_df["object"].unique())
        if objs_m:
            fig, ax = plt.subplots(figsize=(max(6, len(objs_m) * 1.5), 4))
            x = np.arange(len(objs_m))
            st_vals = [ms_df[ms_df["object"] == o]["st"].mean() * 100 for o in objs_m]
            sh_vals = [ms_df[ms_df["object"] == o]["sh"].mean() * 100 for o in objs_m]
            w = 0.35
            ax.bar(x - w/2, st_vals, w, label="S.T. mean")
            ax.bar(x + w/2, sh_vals, w, label="S.H. mean")
            ax.set_xticks(x)
            ax.set_xticklabels([o.replace("_", "\n") for o in objs_m], fontsize=8)
            ax.set_ylabel("Rate (%)")
            ax.set_title("Multi-step: S.T./S.H. across seeds")
            ax.legend()
            fig.tight_layout()
            path = os.path.join(output_dir, "multi_step_seed_success.pdf")
            fig.savefig(path)
            plt.close(fig)
            print(f"[INFO] Saved: {path}")

    # --- Figure 3: final cost distribution ---
    if "final_cost" in df_run.columns:
        fig, ax = plt.subplots(figsize=(max(6, len(objects) * len(modes) * 0.8), 4))
        labels, data = [], []
        for obj in objects:
            for mode in modes:
                vals = df_run[(df_run["object"] == obj) & (df_run[mode_col] == mode)]["final_cost"].values
                if len(vals) == 0:
                    continue
                labels.append(f"{obj.replace('_',' ')}\n{mode}")
                data.append(vals)
        if data:
            ax.boxplot(data, labels=labels)
            ax.set_ylabel("Final $J_{seq}$")
            ax.set_title("Initialization Sensitivity: Final Cost Distribution")
            fig.tight_layout()
            path = os.path.join(output_dir, "final_cost_distribution.pdf")
            fig.savefig(path)
            plt.close(fig)
            print(f"[INFO] Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Initialization Sensitivity Analysis")
    parser.add_argument("--object_list",                default="configs/object_lists/objects_8.txt")
    parser.add_argument("--benchmarks",                 default=None,
                        help="Alias for --modes. Comma-separated: one_step, multi_step")
    parser.add_argument("--modes",                      default="one_step,multi_step",
                        help="Comma-separated: one_step, multi_step")
    # Per-mode pose pair counts
    parser.add_argument("--num_pose_pairs_one_step",    type=int, default=10)
    parser.add_argument("--num_pose_pairs_multi_step",  type=int, default=20)
    parser.add_argument("--num_pose_pairs",             type=int, default=None,
                        help="Override all modes if set.")
    # Per-mode ktop lists
    parser.add_argument("--ktop_list_one_step",         default="200,100")
    parser.add_argument("--ktop_list_multi_step",       default="10,50")
    # General
    parser.add_argument("--num_seeds",                  type=int,   default=30)
    parser.add_argument("--nmax",                       type=int,   default=5,
                        help="Max intermediate poses for multi_step mode.")
    parser.add_argument("--num_grasps",                 type=int,   default=200)
    parser.add_argument("--batch_size",                 type=int,   default=1000)
    parser.add_argument("--iterations",                 type=int,   default=20)
    parser.add_argument("--lr",                         type=float, default=0.3)
    parser.add_argument("--noise_scale",                type=float, default=0.1)
    parser.add_argument("--langevin_seed",              type=int,   default=42)
    parser.add_argument("--method",                     default="Jseq")
    parser.add_argument("--output_dir",                 default="results/initialization_sensitivity")
    parser.add_argument("--resume",                     action="store_true",
                        help="Skip already-done (benchmark,object,pair_id,seed,ktop) rows.")
    parser.add_argument("--validator_verbose",          action="store_true")
    args = parser.parse_args()

    mode_configs = _parse_modes(args)

    obj_list_path   = os.path.join(_SCRIPT_DIR, args.object_list)
    args.output_dir = os.path.join(_SCRIPT_DIR, args.output_dir)
    C.ensure_dir(args.output_dir)

    object_list = C.load_object_list(obj_list_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Objects: {object_list}")
    print(f"Benchmarks: {[c['mode'] for c in mode_configs]}")
    print(f"Seeds per pair: {args.num_seeds}")
    print(f"Langevin seed (fixed): {args.langevin_seed}\n")

    CostModePlanner = C.get_cost_mode_planner_class()

    _RUN_FIELDS = [
        "benchmark", "max_steps", "object", "pair_id", "seed", "ktop",
        "success", "sv", "st", "sh", "valid_ratio",
        "planning_success", "seq_len",
        "initial_cost", "final_cost", "cost_decrease",
        "time", "selected_stable_id",
    ]
    partial_run_path = os.path.join(args.output_dir, "per_run.csv")
    done_runs = {(r["benchmark"], r["object"], str(r["pair_id"]),
                  str(r["seed"]), str(r["ktop"]))
                 for r in C.load_partial_csv(partial_run_path)}
    per_run_rows = []
    conv_rows    = []
    summary_rows = []
    missing_all  = []

    for mode_cfg in mode_configs:
        mode      = mode_cfg["mode"]
        ktop_list = mode_cfg["ktop_list"]
        print(f"\n{'#'*60}")
        print(f"  Benchmark: {mode}  max_steps={mode_cfg['max_steps']}  "
              f"pairs={mode_cfg['num_pose_pairs']}  ktop_list={ktop_list}")
        print(f"{'#'*60}")

        available, missing_summary = C.preflight_check(
            object_list, pose_pair_type=mode_cfg["pose_pair_type"]
        )
        for row in missing_summary:
            row["mode"] = mode
            missing_all.append(row)

        if not available:
            print(f"[WARNING] No objects available for {mode} – skipping.")
            continue

        for obj_name in available:
            print(f"\n{'='*60}")
            print(f"  [{mode}] Object: {obj_name}")
            print(f"{'='*60}")

            use_ee_value       = C.use_ee_value_for_object(obj_name)
            grasp_role         = "table_I_known" if mode == "one_step" else "table_III"
            ebm_model          = C.load_ebm_for_object(obj_name, device)
            grasp_list         = C.load_grasp_candidates(
                obj_name, top_n=args.num_grasps, grasp_role=grasp_role)
            h                  = C.load_threshold(obj_name)
            pose_pairs         = C.load_pose_pairs(obj_name, pose_pair_type=mode_cfg["pose_pair_type"])
            obj_cmodel, fs_ref = C.setup_object_env(obj_name)
            robot_s, reasoner  = C.setup_robot_and_reasoner(grasp_list)

            planner = CostModePlanner(
                ebm_model              = ebm_model,
                shared_grasp_threshold = h,
                fs_reference_poses     = fs_ref,
                grasp_list             = grasp_list,
                device                 = device,
                cost_mode              = "Jseq",
                use_ee_value           = use_ee_value,
            )

            obj_agg = {k: {"sv": [], "valid_ratio": [], "final_cost": [],
                           "time": [], "hard": [], "st": [], "sh": []}
                       for k in ktop_list}

            for pair_idx, pair in enumerate(pose_pairs[: mode_cfg["num_pose_pairs"]]):
                print(f"  Pair {pair_idx:02d}: ", end="", flush=True)
                for seed in range(args.num_seeds):
                    if all((mode, obj_name, str(pair_idx), str(seed), str(k)) in done_runs
                           for k in ktop_list):
                        # aggregate from already-done run rows for summary
                        for k in ktop_list:
                            matched = [r for r in C.load_partial_csv(partial_run_path)
                                       if r["benchmark"] == mode and r["object"] == obj_name
                                       and str(r["pair_id"]) == str(pair_idx)
                                       and str(r["seed"]) == str(seed)
                                       and str(r["ktop"]) == str(k)]
                            if matched:
                                r = matched[0]
                                obj_agg[k]["sv"].append(float(r["sv"]))
                                obj_agg[k]["valid_ratio"].append(float(r["valid_ratio"]))
                                obj_agg[k]["final_cost"].append(float(r["final_cost"]))
                                obj_agg[k]["time"].append(float(r["time"]))
                                obj_agg[k]["hard"].append(int(r["success"]))
                                obj_agg[k]["st"].append(int(r["st"]))
                                obj_agg[k]["sh"].append(int(r["sh"]))
                        continue
                    C.set_init_seed(seed, langevin_seed=args.langevin_seed)

                    metrics, conv_trace = _run_one_seed(
                        planner, pair, h, args, device,
                        grasp_list, fs_ref, obj_cmodel, reasoner, ebm_model,
                        max_steps=mode_cfg["max_steps"],
                        ktop_list=ktop_list,
                        use_ee_value=use_ee_value,
                    )

                    # One row per (mode, object, pair, seed, ktop)
                    sv_pk  = metrics.pop("_sv_per_k")
                    st_pk  = metrics.pop("_st_per_k")
                    sh_pk  = metrics.pop("_sh_per_k")
                    vr_pk  = metrics.pop("_vr_per_k")

                    for k in ktop_list:
                        run_row = {
                            "benchmark":     mode,
                            "max_steps":     mode_cfg["max_steps"],
                            "object":        obj_name,
                            "pair_id":       pair_idx,
                            "seed":          seed,
                            "ktop":          k,
                            "success":       int(sv_pk[k] > 0),
                            "sv":            sv_pk[k],
                            "st":            st_pk[k],
                            "sh":            sh_pk[k],
                            "valid_ratio":   vr_pk[k],
                            **{key: metrics[key] for key in [
                                "planning_success", "seq_len",
                                "initial_cost", "final_cost", "cost_decrease",
                                "time", "selected_stable_id"]},
                        }
                        per_run_rows.append(run_row)
                        C.append_csv_row(run_row, _RUN_FIELDS, partial_run_path)
                        obj_agg[k]["sv"].append(sv_pk[k])
                        obj_agg[k]["valid_ratio"].append(vr_pk[k])
                        obj_agg[k]["final_cost"].append(metrics["final_cost"])
                        obj_agg[k]["time"].append(metrics["time"])
                        obj_agg[k]["hard"].append(int(sv_pk[k] > 0))
                        obj_agg[k]["st"].append(st_pk[k])
                        obj_agg[k]["sh"].append(sh_pk[k])
                    C.release_memory()

                    for it, cost in enumerate(conv_trace):
                        conv_rows.append({
                            "benchmark": mode, "object": obj_name,
                            "pair_id": pair_idx, "seed": seed,
                            "iteration": it, "cost": round(cost, 6),
                        })

                k_rep = ktop_list[0]
                sv_arr = np.array(obj_agg[k_rep]["sv"][-args.num_seeds:])
                print(f"sv@{k_rep}={sv_arr.mean():.1f}±{sv_arr.std():.1f}%")

            # Per-(mode, object, ktop) summary
            for k in ktop_list:
                agg = obj_agg[k]
                if not agg["sv"]:
                    continue
                summary_rows.append({
                    "benchmark":           mode,
                    "object":              obj_name,
                    "ktop":                k,
                    "num_seeds":           args.num_seeds,
                    "success_rate_mean":   round(float(np.mean(agg["hard"]))*100, 2),
                    "success_rate_std":    round(float(np.std(agg["hard"]))*100, 2),
                    "sv_mean":             round(float(np.mean(agg["sv"])), 2),
                    "sv_std":              round(float(np.std(agg["sv"])), 2),
                    "st_mean":             round(float(np.mean(agg["st"]))*100, 2),
                    "st_std":              round(float(np.std(agg["st"]))*100, 2),
                    "sh_mean":             round(float(np.mean(agg["sh"]))*100, 2),
                    "sh_std":              round(float(np.std(agg["sh"]))*100, 2),
                    "valid_ratio_mean":    round(float(np.mean(agg["valid_ratio"])), 4),
                    "valid_ratio_std":     round(float(np.std(agg["valid_ratio"])), 4),
                    "final_cost_mean":     round(float(np.nanmean(agg["final_cost"])), 6),
                    "final_cost_std":      round(float(np.nanstd(agg["final_cost"])), 6),
                    "time_mean":           round(float(np.mean(agg["time"])), 3),
                    "time_std":            round(float(np.std(agg["time"])), 3),
                })

            C.cleanup(planner, reasoner, robot_s, obj_cmodel, fs_ref,
                      ebm_model, grasp_list)

    if missing_all:
        C.save_csv(missing_all, ["mode", "object", "missing", "paths"],
                   os.path.join(args.output_dir, "missing_resources.csv"))

    # Reload full partial CSV (includes resumed runs not in per_run_rows)
    all_run_rows = C.load_partial_csv(partial_run_path)
    if not all_run_rows:
        print("[ERROR] No runs completed. Exiting.")
        return

    run_cols = [
        "benchmark", "max_steps", "object", "pair_id", "seed", "ktop",
        "success", "sv", "st", "sh", "valid_ratio",
        "planning_success", "seq_len",
        "initial_cost", "final_cost", "cost_decrease",
        "time", "selected_stable_id",
    ]
    per_run_path = os.path.join(args.output_dir, "per_run.csv")
    # partial_run_path is already live; write merged for convergence/summary users
    C.save_csv(conv_rows,
               ["benchmark", "object", "pair_id", "seed", "iteration", "cost"],
               os.path.join(args.output_dir, "convergence_trace.csv"))
    C.save_csv(summary_rows,
               ["benchmark", "object", "ktop", "num_seeds",
                "success_rate_mean", "success_rate_std",
                "sv_mean", "sv_std", "st_mean", "st_std", "sh_mean", "sh_std",
                "valid_ratio_mean", "valid_ratio_std",
                "final_cost_mean", "final_cost_std", "time_mean", "time_std"],
               os.path.join(args.output_dir, "summary.csv"))

    modes    = [c["mode"] for c in mode_configs]
    objects  = sorted({r["object"] for r in summary_rows})
    _save_latex_tables(summary_rows, objects, mode_configs, args.output_dir)
    _save_figures(conv_rows, per_run_path, objects, modes, args.output_dir)
    _save_interpretation(summary_rows, modes, args.output_dir)

    print(f"\n[DONE] All results saved to {args.output_dir}")


def _save_latex_tables(summary_rows, objects, mode_configs, output_dir):
    """Two LaTeX tables: one for one_step, one for multi_step."""
    for mode_cfg in mode_configs:
        mode = mode_cfg["mode"]
        ktop_list = mode_cfg["ktop_list"]
        rows = [r for r in summary_rows if r["benchmark"] == mode]
        if not rows:
            continue

        if mode == "one_step":
            cap = (r"Initialization Sensitivity (one-step benchmark): "
                   r"S.V. mean$\pm$std (\%) over random seeds.")
            label = r"tab_init_sensitivity_one_step"
            fname = "initialization_sensitivity_one_step.tex"
            hdr = r"Object & $K_{\mathrm{top}}$ & S.V. mean$\pm$std & "
            hdr += r"Valid Ratio & Final $J_{seq}$ & Time (s) \\"
            col_spec = "llcccc"
        else:
            cap = (r"Initialization Sensitivity (multi-step benchmark): "
                   r"S.T. / S.H. mean$\pm$std (\%) over random seeds.")
            label = r"tab_init_sensitivity_multi_step"
            fname = "initialization_sensitivity_multi_step.tex"
            hdr = r"Object & $K_{\mathrm{top}}$ & S.T. mean$\pm$std & "
            hdr += r"S.H. mean$\pm$std & E.L. & Time (s) \\"
            col_spec = "llcccc"

        lines = [
            r"\begin{table}[!htbp]", r"\centering",
            r"\caption{" + cap + "}",
            r"\label{" + label + "}",
            r"\begin{tabular}{" + col_spec + "}",
            r"\toprule",
            hdr,
            r"\midrule",
        ]
        lookup = {(r["object"], r["ktop"]): r for r in rows}
        for obj in objects:
            lines.append(r"\multirow{" + str(len(ktop_list)) + r"}{*}{"
                         + C.latex_safe(obj) + "}")
            for i, k in enumerate(ktop_list):
                r = lookup.get((obj, k), {})
                if mode == "one_step":
                    sv_s = (f"{r.get('sv_mean','--'):.1f}"
                            r"$\pm$" + f"{r.get('sv_std','--'):.1f}")
                    vr_s = (f"{r.get('valid_ratio_mean','--'):.3f}"
                            r"$\pm$" + f"{r.get('valid_ratio_std','--'):.3f}")
                    jseq = (f"{r.get('final_cost_mean','--'):.3f}"
                            r"$\pm$" + f"{r.get('final_cost_std','--'):.3f}")
                    t_s  = (f"{r.get('time_mean','--'):.2f}"
                            r"$\pm$" + f"{r.get('time_std','--'):.2f}")
                    lines.append((" " if i else "") +
                                 f" & {k} & {sv_s} & {vr_s} & {jseq} & {t_s} \\\\")
                else:
                    st_s = (f"{r.get('st_mean','--'):.1f}"
                            r"$\pm$" + f"{r.get('st_std','--'):.1f}")
                    sh_s = (f"{r.get('sh_mean','--'):.1f}"
                            r"$\pm$" + f"{r.get('sh_std','--'):.1f}")
                    el   = r.get("final_cost_mean", "--")
                    t_s  = (f"{r.get('time_mean','--'):.2f}"
                            r"$\pm$" + f"{r.get('time_std','--'):.2f}")
                    lines.append((" " if i else "") +
                                 f" & {k} & {st_s} & {sh_s} & {el} & {t_s} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        path = os.path.join(output_dir, fname)
        with open(path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[INFO] Saved: {path}")


def _save_interpretation(summary_rows, modes, output_dir):
    path = os.path.join(output_dir, "init_sensitivity_summary.txt")
    with open(path, "w") as f:
        f.write("Initialization Sensitivity – Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(
            "Setting: tabletop regrasp; each run varies init seed only.\n"
            "Benchmarks:\n"
            "  one_step   – pose_pairs.pickle (10 pairs), max_steps=1\n"
            "  multi_step – pose_pairs_diffstable.pickle (50 pairs), max_steps=5\n"
            "Langevin noise fixed via --langevin_seed.\n"
            "Obstacle-conditioned planning is outside scope (EBM has no obstacle input).\n\n"
        )
        for mode in modes:
            f.write(f"--- {mode} ---\n")
            for r in summary_rows:
                if r["benchmark"] != mode:
                    continue
                f.write(f"  {r['object']} (k={r['ktop']}): "
                        f"sv={r['sv_mean']:.1f}±{r['sv_std']:.1f}%  "
                        f"st={r['st_mean']:.1f}±{r['st_std']:.1f}%\n")
                if r["sv_std"] < 5.0:
                    f.write("    -> Low variance: robust to initialization.\n")
                else:
                    f.write("    -> Higher variance: sparse connectivity or limited coverage.\n")
            f.write("\n")
    print(f"[INFO] Saved: {path}")


if __name__ == "__main__":
    main()
