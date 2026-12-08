"""
Experiment 1 – Extended Object Evaluation
==========================================
Extend Table I to more objects: compare Jseq / Jseq_plus / Jseq_h on one-step
intermediate-pose generation for each object in the list.

Usage
-----
    python run_extended_object_eval.py \\
        --object_list configs/object_lists/objects_10.txt \\
        --methods Jseq,Jseq_plus,Jseq_h \\
        --ktop_list 200,100,50,10 \\
        --num_pose_pairs 10 \\
        --num_grasps 200 \\
        --output_dir results/extended_object_eval

Output
------
    results/extended_object_eval/
        table_extended_object_eval.csv   – summary (mean S.V. per object/method/Ktop)
        table_extended_object_eval.tex   – LaTeX table similar to paper Table I
        per_pair/<object>.csv            – raw per-pair results
        missing_resources.csv            – objects skipped due to missing files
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


# ---------------------------------------------------------------------------
# Core evaluation function
# ---------------------------------------------------------------------------

def _run_one_object_one_mode(obj_name, cost_mode, pose_pairs, args, device):
    """
    Run one-step evaluation for (obj_name × cost_mode).
    Returns a list of per-pair result dicts.
    """
    from trajectory_validator import validate_trajectory_candidates

    ebm_model            = C.load_ebm_for_object(obj_name, device)
    grasp_list           = C.load_grasp_candidates(obj_name, top_n=args.num_grasps)
    h                    = C.load_threshold(obj_name)
    obj_cmodel, fs_ref   = C.setup_object_env(obj_name)
    robot_s, reasoner    = C.setup_robot_and_reasoner(grasp_list)

    CostModePlanner = C.get_cost_mode_planner_class()
    planner = CostModePlanner(
        ebm_model              = ebm_model,
        shared_grasp_threshold = h,
        fs_reference_poses     = fs_ref,
        grasp_list             = grasp_list,
        device                 = device,
        cost_mode              = cost_mode,
    )

    max_k   = max(args.ktop_list)
    rows    = []

    for pair_idx, pair in enumerate(pose_pairs[: args.num_pose_pairs]):
        T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])

        t0     = time.time()
        result = planner.plan(
            T_init          = T_init,
            T_goal          = T_goal,
            user_threshold  = h,
            max_steps       = 1,
            batch_size      = args.batch_size,
            iterations      = args.iterations,
            lr              = args.lr,
            noise_scale     = args.noise_scale,
            verbose         = False,
            debug_mode      = False,
        )
        plan_time = time.time() - t0

        row = {
            "object":           obj_name,
            "cost_mode":        cost_mode,
            "pair_idx":         pair_idx,
            "planning_success": result["success"],
            "planning_time":    round(plan_time, 4),
        }

        if result.get("optimization_history") is not None:
            hist = result["optimization_history"]
            val_results = validate_trajectory_candidates(
                trajectories       = hist["planar_params"],
                stable_indices     = hist["skeleton_indices"][-1],
                grasp_list         = grasp_list,
                fs_reference_poses = fs_ref,
                grasp_reasoner     = reasoner,
                obj_cmodel         = obj_cmodel,
                energy_model       = ebm_model,
                device             = device,
                threshold          = h,
                top_k              = max_k,
                init_pos           = pair["init_pos"],
                init_rotmat        = pair["init_rotmat"],
                goal_pos           = pair["goal_pos"],
                goal_rotmat        = pair["goal_rotmat"],
                ranking_scores     = np.asarray(hist["losses"][-1]).reshape(-1),
            )
            for k in args.ktop_list:
                row[f"sv_top{k}"] = round(C.compute_sv(val_results, k), 2)
        else:
            for k in args.ktop_list:
                row[f"sv_top{k}"] = 0.0

        rows.append(row)
        print(f"  [{obj_name}|{cost_mode}] pair {pair_idx:02d}: "
              f"plan_ok={result['success']}  t={plan_time:.2f}s  "
              f"sv@10={row.get('sv_top10', '-')}")

    C.cleanup(planner, reasoner, robot_s, obj_cmodel, fs_ref, ebm_model)
    return rows


# ---------------------------------------------------------------------------
# LaTeX output
# ---------------------------------------------------------------------------

def _save_latex_table(summary_df, ktop_list, methods, objects, output_dir):
    """Generate a LaTeX table in the style of paper Table I."""
    # Build lookup: (obj, method, ktop) -> sv_mean
    lookup = {}
    for _, r in summary_df.iterrows():
        lookup[(r["object"], r["cost_mode"], int(r["ktop"]))] = r["sv_mean"]

    method_labels = {
        "Jseq":      r"$J_{\mathrm{seq}}$",
        "Jseq_plus": r"$J^{+}_{\mathrm{seq}}$",
        "Jseq_h":    r"$J^{h}_{\mathrm{seq}}$",
    }

    col_headers = " & ".join(method_labels.get(m, m) for m in methods)
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Average Verification Success Rates (S.V.\,\%) for Extended Object Evaluation.}",
        r"\label{tab_extended_object_eval}",
        r"\begin{tabular}{ll" + "c" * len(methods) + "}",
        r"\toprule",
        f"& $K_{{\\mathrm{{top}}}}$ & {col_headers} \\\\",
        r"\midrule",
    ]

    for obj in objects:
        obj_label = obj.replace("_", r"\_")
        lines.append(r"\multirow{" + str(len(ktop_list)) + r"}{*}{" + obj_label + "}")
        for i, k in enumerate(ktop_list):
            vals = []
            best_sv = max(
                lookup.get((obj, m, k), 0.0) for m in methods
            )
            for m in methods:
                sv = lookup.get((obj, m, k), float("nan"))
                cell = f"{sv:.1f}" if not (sv != sv) else "--"
                if abs(sv - best_sv) < 1e-6:
                    cell = r"\limebox{" + cell + "}"
                vals.append(cell)
            prefix = "" if i == 0 else " "
            lines.append(f"{prefix} & {k} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]

    path = os.path.join(output_dir, "table_extended_object_eval.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Extended Object Evaluation")
    parser.add_argument("--object_list",    default="configs/object_lists/objects_10.txt")
    parser.add_argument("--methods",        default="Jseq,Jseq_plus,Jseq_h")
    parser.add_argument("--ktop_list",      default="200,100,50,10")
    parser.add_argument("--num_pose_pairs", type=int,   default=10)
    parser.add_argument("--num_grasps",     type=int,   default=200)
    parser.add_argument("--batch_size",     type=int,   default=1000)
    parser.add_argument("--iterations",     type=int,   default=20)
    parser.add_argument("--lr",             type=float, default=0.3)
    parser.add_argument("--noise_scale",    type=float, default=0.1)
    parser.add_argument("--output_dir",     default="results/extended_object_eval")
    args = parser.parse_args()

    args.methods   = [m.strip() for m in args.methods.split(",")]
    args.ktop_list = [int(k) for k in args.ktop_list.split(",")]

    # Resolve paths relative to script directory
    obj_list_path   = os.path.join(_SCRIPT_DIR, args.object_list)
    args.output_dir = os.path.join(_SCRIPT_DIR, args.output_dir)
    C.ensure_dir(args.output_dir)

    object_list               = C.load_object_list(obj_list_path)
    available, missing_summary = C.preflight_check(object_list)

    if missing_summary:
        C.save_csv(missing_summary, ["object", "missing"],
                   os.path.join(args.output_dir, "missing_resources.csv"))

    if not available:
        print("[ERROR] No objects available. Exiting.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Objects: {available}")
    print(f"Methods: {args.methods}")
    print(f"K_top  : {args.ktop_list}\n")

    all_rows = []

    for obj_name in available:
        pose_pairs = C.load_pose_pairs(obj_name)
        for cost_mode in args.methods:
            print(f"\n{'='*60}")
            print(f"  {obj_name}  |  {cost_mode}")
            print(f"{'='*60}")
            rows = _run_one_object_one_mode(
                obj_name, cost_mode, pose_pairs, args, device
            )
            all_rows.extend(rows)

    if not all_rows:
        print("[ERROR] No results collected.")
        return

    import pandas as pd

    df = pd.DataFrame(all_rows)

    # Per-pair CSV (one file per object)
    per_pair_dir = os.path.join(args.output_dir, "per_pair")
    C.ensure_dir(per_pair_dir)
    for obj_name in available:
        sub = df[df["object"] == obj_name]
        sub.to_csv(os.path.join(per_pair_dir, f"{obj_name}.csv"), index=False)

    # Summary CSV
    sv_cols = [f"sv_top{k}" for k in args.ktop_list]
    summary_rows = []
    for obj_name in available:
        for cost_mode in args.methods:
            sub = df[(df["object"] == obj_name) & (df["cost_mode"] == cost_mode)]
            for k in args.ktop_list:
                col = f"sv_top{k}"
                vals = sub[col].dropna().values if col in sub else []
                summary_rows.append({
                    "object":    obj_name,
                    "cost_mode": cost_mode,
                    "ktop":      k,
                    "sv_mean":   round(float(np.mean(vals)), 2) if len(vals) else 0.0,
                    "sv_std":    round(float(np.std(vals)),  2) if len(vals) else 0.0,
                    "n_pairs":   len(vals),
                })

    C.save_csv(
        summary_rows,
        ["object", "cost_mode", "ktop", "sv_mean", "sv_std", "n_pairs"],
        os.path.join(args.output_dir, "table_extended_object_eval.csv"),
    )

    summary_df = pd.DataFrame(summary_rows)
    _save_latex_table(summary_df, args.ktop_list, args.methods, available, args.output_dir)

    print(f"\n[DONE] All results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
