"""
Experiment 2 – Cross-Object Transfer Evaluation
================================================
Build an N×N matrix where entry (src, tgt) = S.V. when using the EBM trained
on 'src' to guide intermediate-pose optimization for 'tgt'.

Row  = source object (whose EBM is used for cost/gradient)
Column = target object (whose mesh / grasps / stable placements / pose pairs
         are used for optimization and verification)

This reveals the transferability of the learned energy landscape across objects.
Off-diagonal drops are expected because the current EBM has no geometry input.

Usage
-----
    python run_cross_object_transfer.py \\
        --object_list configs/object_lists/objects_10.txt \\
        --ktop 200 \\
        --num_pose_pairs 10 \\
        --num_grasps 200 \\
        --output_dir results/cross_object_transfer

Output
------
    results/cross_object_transfer/
        transfer_matrix_sv.csv      – flat (source, target, sv_mean, ...) CSV
        transfer_ratio_matrix.csv   – R(src->tgt) = sv(src->tgt) / sv(tgt->tgt)
        transfer_matrix_sv.tex      – LaTeX table (bold diagonal)
        transfer_summary.txt        – human-readable notes
        missing_resources.csv       – if any objects were skipped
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
# Core transfer function
# ---------------------------------------------------------------------------

def _run_source_target(src_obj, tgt_obj, tgt_pose_pairs,
                       tgt_cmodel, tgt_fs_ref, tgt_grasp,
                       robot_s, reasoner,
                       args, device):
    """
    Optimize intermediate pose using source EBM, verify using target data.
    Returns dict with sv_mean, sv_std, time_mean, n_pairs.
    """
    from trajectory_validator import validate_trajectory_candidates

    src_ebm = C.load_ebm_for_object(src_obj, device)
    # Match cross-EE protocol: threshold belongs to the source/training EBM.
    src_h   = C.load_threshold(src_obj)
    src_use_ee_value = C.use_ee_value_for_object(src_obj)

    CostModePlanner = C.get_cost_mode_planner_class()
    planner = CostModePlanner(
        ebm_model              = src_ebm,
        shared_grasp_threshold = src_h,
        fs_reference_poses     = tgt_fs_ref,
        grasp_list             = tgt_grasp,
        device                 = device,
        cost_mode              = "Jseq",
        use_ee_value           = src_use_ee_value,
    )

    sv_list, time_list, pair_rows = [], [], []
    vverb = getattr(args, "validator_verbose", False)

    for pair_idx, pair in enumerate(tgt_pose_pairs[: args.num_pose_pairs]):
        T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])

        t0     = time.time()
        result = planner.plan(
            T_init         = T_init,
            T_goal         = T_goal,
            user_threshold = src_h,
            max_steps      = 1,
            batch_size     = args.batch_size,
            iterations     = args.iterations,
            lr             = args.lr,
            noise_scale    = args.noise_scale,
            verbose        = False,
            debug_mode     = False,
        )
        elapsed = time.time() - t0
        time_list.append(elapsed)

        sv = 0.0
        n_valid = 0
        if result.get("optimization_history") is not None:
            hist = result["optimization_history"]
            val_results = validate_trajectory_candidates(
                trajectories       = hist["planar_params"],
                stable_indices     = hist["skeleton_indices"][-1],
                grasp_list         = tgt_grasp,
                fs_reference_poses = tgt_fs_ref,
                grasp_reasoner     = reasoner,
                obj_cmodel         = tgt_cmodel,
                energy_model       = src_ebm,
                device             = device,
                threshold          = src_h,
                top_k              = args.ktop,
                init_pos           = pair["init_pos"],
                init_rotmat        = pair["init_rotmat"],
                goal_pos           = pair["goal_pos"],
                goal_rotmat        = pair["goal_rotmat"],
                use_ee_value       = src_use_ee_value,
                verbose            = vverb,
                ranking_scores     = np.asarray(hist["losses"][-1]).reshape(-1),
            )
            sv = C.compute_sv(val_results, args.ktop)
            n_valid = sum(1 for r in val_results[:args.ktop] if r["feasible"])
            del val_results
        del result
        C.release_memory()
        sv_list.append(sv)
        pair_rows.append({
            "source_object": src_obj,
            "target_object": tgt_obj,
            "ktop":          args.ktop,
            "pair_id":       pair_idx,
            "sv":            round(sv, 2),
            "num_valid":     n_valid,
            "num_total":     args.ktop,
            "planning_time": round(elapsed, 4),
        })

    C.cleanup(planner, src_ebm)

    return {
        "sv_mean":   round(float(np.mean(sv_list)),  2),
        "sv_std":    round(float(np.std(sv_list)),   2),
        "time_mean": round(float(np.mean(time_list)), 3),
        "n_pairs":   len(sv_list),
    }, pair_rows


# ---------------------------------------------------------------------------
# LaTeX output
# ---------------------------------------------------------------------------

def _save_latex_matrix(matrix_rows, objects, ktop, output_dir):
    """NxN LaTeX table with bold diagonal entries and bold column-max."""
    pivot = {}
    for r in matrix_rows:
        pivot.setdefault(r["source_object"], {})[r["target_object"]] = r["sv_mean"]

    obj_labels = [C.latex_safe(o) for o in objects]
    col_spec   = "l" + "c" * len(objects)

    # Bold column maxima
    col_max = {}
    for tgt in objects:
        vals = [pivot.get(src, {}).get(tgt, float("nan")) for src in objects]
        col_max[tgt] = max((v for v in vals if v == v), default=float("nan"))

    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Cross-Object Transfer: S.V.~(\%) at $K_{\\mathrm{top}}=" +
        str(ktop) + r"$. "
        r"Rows: training object; Columns: test object. "
        r"\textbf{Bold diagonal} = same-object baseline; "
        r"\\textbf{bold max} per column.}",
        r"\label{tab_cross_object_transfer_k" + str(ktop) + "}",
        r"\setlength\tabcolsep{3pt}",
        r"\begin{tabular}{" + col_spec + "}",
        r"\toprule",
        r"Source $\backslash$ Target & " +
        " & ".join(obj_labels) + r" \\",
        r"\midrule",
    ]

    for src, src_label in zip(objects, obj_labels):
        vals = []
        for tgt in objects:
            sv   = pivot.get(src, {}).get(tgt, float("nan"))
            if sv != sv:
                cell = "--"
            else:
                cell = f"{sv:.1f}"
                is_diag = (src == tgt)
                is_max  = (abs(sv - col_max.get(tgt, float("nan"))) < 1e-6)
                if is_diag or is_max:
                    cell = r"\textbf{" + cell + "}"
            vals.append(cell)
        lines.append(src_label + " & " + " & ".join(vals) + r" \\")

    lines += [r"\bottomrule", r"\end{tabular}",
              r"\begin{tablenotes}\footnotesize",
              r"\item Diagonal = object-specific EBM. "
              r"Off-diagonal = cross-object transfer without retraining.",
              r"\end{tablenotes}",
              r"\end{table}"]

    suffix = f"ktop{ktop}"
    path = os.path.join(output_dir, f"transfer_matrix_sv_{suffix}.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Saved: {path}")


def _save_summary_notes(diag, objects, output_dir):
    path = os.path.join(output_dir, "transfer_summary.txt")
    with open(path, "w") as f:
        f.write("Cross-Object Transfer – Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write("Diagonal (same-object, object-specific baseline):\n")
        for obj in objects:
            sv = diag.get(obj, float("nan"))
            f.write(f"  {obj}: {sv:.1f}%\n")
        f.write(
            "\nNote: The current EBM has no explicit object geometry input.\n"
            "Off-diagonal performance drops are therefore expected and do not\n"
            "indicate a failure of the framework – they show that the energy\n"
            "landscape is object-specific. Geometry-conditioned EBMs would be\n"
            "needed for systematic cross-object generalization.\n"
        )
    print(f"[INFO] Saved: {path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="8×8 Cross-Object Transfer Evaluation")
    parser.add_argument("--object_list",    default="configs/object_lists/objects_8.txt")
    parser.add_argument("--ktop_list",      default="200,100",
                        help="Comma-separated Ktop values, one matrix per value.")
    parser.add_argument("--num_pose_pairs", type=int,   default=10)
    parser.add_argument("--num_grasps",     type=int,   default=200)
    parser.add_argument("--batch_size",     type=int,   default=1000)
    parser.add_argument("--iterations",     type=int,   default=20)
    parser.add_argument("--lr",             type=float, default=0.3)
    parser.add_argument("--noise_scale",    type=float, default=0.1)
    parser.add_argument("--output_dir",     default="results/cross_object_transfer_8x8")
    parser.add_argument("--resume",         action="store_true",
                        help="Skip already-completed (src, tgt, ktop) rows.")
    parser.add_argument("--validator_verbose", action="store_true")
    args = parser.parse_args()

    args.ktop_list  = C.parse_comma_list(args.ktop_list, int)
    # Keep single-ktop backwards compat via first entry
    args.ktop       = args.ktop_list[0]

    obj_list_path   = os.path.join(_SCRIPT_DIR, args.object_list)
    args.output_dir = os.path.join(_SCRIPT_DIR, args.output_dir)
    C.ensure_dir(args.output_dir)

    object_list                = C.load_object_list(obj_list_path)
    available, missing_summary = C.preflight_check(object_list)

    if missing_summary:
        C.save_csv(missing_summary, ["object", "missing", "paths"],
                   os.path.join(args.output_dir, "missing_resources.csv"))

    if not available:
        print("[ERROR] No objects available. Exiting.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Objects: {available}  K_top_list={args.ktop_list}\n")

    # Pre-load pose pairs (one-step)
    pose_pairs_map = {obj: C.load_pose_pairs(obj) for obj in available}

    # Run matrix for each ktop
    _MATRIX_FIELDS = ["source_object", "target_object", "ktop",
                      "sv_mean", "sv_std", "time_mean", "n_pairs"]
    for ktop_val in args.ktop_list:
        args.ktop = ktop_val
        suffix = f"ktop{ktop_val}"
        partial_matrix_path = os.path.join(
            args.output_dir, f"transfer_matrix_sv_{suffix}.csv")
        done = {(r["source_object"], r["target_object"])
                for r in C.load_partial_csv(partial_matrix_path)}

        matrix_rows = list(C.load_partial_csv(partial_matrix_path))
        # Re-type loaded rows
        matrix_rows = [{**r, "ktop": int(r["ktop"]),
                        "sv_mean": float(r["sv_mean"]),
                        "sv_std": float(r["sv_std"]),
                        "time_mean": float(r["time_mean"]),
                        "n_pairs": int(r["n_pairs"])}
                       for r in matrix_rows]
        all_pair_rows = []

        for tgt_obj in available:
            print(f"\n── Target object: {tgt_obj} (ktop={ktop_val}) ──")
            tgt_grasp            = C.load_grasp_candidates(tgt_obj, top_n=args.num_grasps,
                                                              grasp_role="table_III")
            tgt_cmodel, tgt_fs_ref = C.setup_object_env(tgt_obj)
            robot_s, reasoner    = C.setup_robot_and_reasoner(tgt_grasp)

            for src_obj in available:
                if (src_obj, tgt_obj) in done:
                    print(f"  src={src_obj} -> tgt={tgt_obj}  already done – skip")
                    continue
                print(f"  src={src_obj} -> tgt={tgt_obj}", end="  ", flush=True)
                stats, pair_rows = _run_source_target(
                    src_obj, tgt_obj,
                    pose_pairs_map[tgt_obj],
                    tgt_cmodel, tgt_fs_ref, tgt_grasp,
                    robot_s, reasoner,
                    args, device,
                )
                print(f"sv={stats['sv_mean']:.1f}%  t={stats['time_mean']:.2f}s")
                row = {"source_object": src_obj, "target_object": tgt_obj,
                       "ktop": ktop_val, **stats}
                matrix_rows.append(row)
                C.append_csv_row(row, _MATRIX_FIELDS, partial_matrix_path)
                all_pair_rows.extend(pair_rows)

            C.cleanup(robot_s, reasoner, tgt_cmodel, tgt_fs_ref, tgt_grasp)

        # Summary matrix CSV
        C.save_csv(
            matrix_rows,
            ["source_object", "target_object", "ktop",
             "sv_mean", "sv_std", "time_mean", "n_pairs"],
            os.path.join(args.output_dir, f"transfer_matrix_sv_{suffix}.csv"),
        )

        # Per-pair details CSV (append-only across all ktop values)
        _PAIR_FIELDS = ["source_object", "target_object", "ktop", "pair_id",
                        "sv", "num_valid", "num_total", "planning_time"]
        for pr in all_pair_rows:
            C.append_csv_row(pr, _PAIR_FIELDS,
                             os.path.join(args.output_dir, "per_pair_details.csv"))

        # Transfer ratio matrix
        diag = {r["target_object"]: r["sv_mean"]
                for r in matrix_rows if r["source_object"] == r["target_object"]}
        ratio_rows = []
        for r in matrix_rows:
            denom = diag.get(r["target_object"], 0.0)
            ratio = round(r["sv_mean"] / denom, 4) if denom > 1e-6 else float("nan")
            ratio_rows.append({
                "source_object": r["source_object"],
                "target_object": r["target_object"],
                "ktop":          ktop_val,
                "ratio":         ratio,
            })
        C.save_csv(
            ratio_rows,
            ["source_object", "target_object", "ktop", "ratio"],
            os.path.join(args.output_dir, f"transfer_ratio_matrix_{suffix}.csv"),
        )

        _save_latex_matrix(matrix_rows, available, ktop_val, args.output_dir)
        _save_summary_notes(diag, available, args.output_dir)

    print(f"\n[DONE] All results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
