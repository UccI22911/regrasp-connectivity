"""
Experiment 3 – Threshold h Sensitivity Analysis
================================================
Analyzes sensitivity of the energy threshold h (reviewed comment about S.T./S.H. gap).

Reports planning metrics only: S.T., S.H., S.T.-S.H., E.L., E.T.
h* calibration (max F1 on shared-grasp validation set) is background only.

Usage
-----
    python run_threshold_sensitivity.py \\
        --object_list configs/object_lists/objects_8.txt \\
        --threshold_scales 0.8,0.9,1.0,1.1,1.2 \\
        --ktop_list 10,50 \\
        --num_pose_pairs 50 \\
        --max_steps 5 \\
        --output_dir results/threshold_sensitivity_8objects

Output
------
    results/threshold_sensitivity_8objects/
        threshold_sensitivity.csv
        threshold_sensitivity_summary.csv
        threshold_sensitivity_8objects.tex
        threshold_planning_metrics.pdf
        threshold_gap.pdf
        threshold_summary.txt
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


def _run_planning_at_h(obj_name, pose_pairs, planner, h_mod,
                       top_k_list, args, device):
    """Run planner with threshold h_mod; return per-ktop S.T., S.H., E.L., E.T."""
    from trajectory_validator import validate_trajectory_candidates

    use_ee_value = C.use_ee_value_for_object(obj_name)
    vverb = getattr(args, "validator_verbose", False)
    # ParallelRegraspPlanner also uses this member inside the differentiable
    # loss, so update it when sweeping h rather than only passing h_mod to plan().
    planner.ebm_model_shared_grasp_threshold = h_mod
    grasp_list         = C.load_grasp_candidates(obj_name, top_n=args.num_grasps,
                                                   grasp_role="table_III")
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    robot_s, reasoner  = C.setup_robot_and_reasoner(grasp_list)
    ebm_model          = C.load_ebm_for_object(obj_name, device)

    max_k = max(top_k_list)
    st_count  = {k: 0 for k in top_k_list}
    sh_count  = {k: 0 for k in top_k_list}
    el_sum    = {k: 0.0 for k in top_k_list}
    et_sum    = {k: 0.0 for k in top_k_list}
    n_success = {k: 0 for k in top_k_list}

    for pair in pose_pairs[: args.num_pose_pairs]:
        T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])

        t0     = time.time()
        result = planner.plan(
            T_init=T_init, T_goal=T_goal, user_threshold=h_mod,
            max_steps=args.max_steps, batch_size=args.batch_size,
            iterations=args.iterations, lr=args.lr,
            noise_scale=args.noise_scale, verbose=False, debug_mode=False,
        )
        elapsed = time.time() - t0

        val_results = []
        if result.get("optimization_history") is not None:
            hist = result["optimization_history"]
            planar  = hist["planar_params"][-1]
            sk_idx  = hist["skeleton_indices"][-1]
            losses  = hist["losses"][-1]
            st_dict = planner.check_planning_top_k(
                planar, sk_idx, losses, T_init, T_goal, h_mod, top_k_list
            )
            val_results = validate_trajectory_candidates(
                trajectories=hist["planar_params"],
                stable_indices=sk_idx,
                grasp_list=grasp_list, fs_reference_poses=fs_ref,
                grasp_reasoner=reasoner, obj_cmodel=obj_cmodel,
                energy_model=ebm_model, device=device, threshold=h_mod,
                top_k=max_k,
                init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
                goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
                use_ee_value=use_ee_value, verbose=vverb,
                ranking_scores=np.asarray(losses).reshape(-1),
            )
        else:
            st_dict = {k: {"success": False} for k in top_k_list}

        for k in top_k_list:
            st = st_dict[k]["success"]
            sh = any(r["feasible"] for r in val_results[:k]) if val_results else False
            st_count[k] += int(st)
            sh_count[k] += int(sh)
            if st:
                n_success[k] += 1
                el_sum[k] += result.get("N", 1)
                et_sum[k] += elapsed
        del result
        C.release_memory()

    n = args.num_pose_pairs
    C.cleanup(obj_cmodel, fs_ref, robot_s, reasoner, ebm_model)

    per_ktop = {}
    for k in top_k_list:
        ns = n_success[k]
        per_ktop[k] = {
            "st":  round(st_count[k] / n * 100, 2),
            "sh":  round(sh_count[k] / n * 100, 2),
            "gap": round((st_count[k] - sh_count[k]) / n * 100, 2),
            "el":  round(el_sum[k] / ns, 3) if ns > 0 else float("nan"),
            "et":  round(et_sum[k] / ns, 3) if ns > 0 else float("nan"),
        }
    return per_ktop


def _save_figures(rows_by_obj, output_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("[INFO] matplotlib not available – skipping figures.")
        return

    objects = list(rows_by_obj.keys())
    if not objects:
        return

    ktops = sorted({r["ktop"] for rs in rows_by_obj.values() for r in rs})
    if not ktops:
        return

    fig, axes = plt.subplots(len(ktops), len(objects),
                              figsize=(4 * len(objects), 3.5 * len(ktops)),
                              squeeze=False)
    for ki, k in enumerate(ktops):
        for oi, obj in enumerate(objects):
            ax   = axes[ki][oi]
            rows = [r for r in rows_by_obj[obj] if r["ktop"] == k]
            sc   = [r["scale"] for r in rows]
            st   = [r["st"]    for r in rows]
            sh   = [r["sh"]    for r in rows]
            ax.plot(sc, st, "o-", label="S.T.")
            ax.plot(sc, sh, "s-", label="S.H.")
            ax.axvline(1.0, color="gray", linestyle="--", alpha=0.5)
            ax.set_xlabel("h scale")
            ax.set_title(f"{obj.replace('_',' ')} k={k}")
            ax.legend(fontsize=8)
        axes[ki][0].set_ylabel("Success rate (%)")
    fig.suptitle("Threshold Sensitivity: Planning Metrics")
    fig.tight_layout()
    path = os.path.join(output_dir, "threshold_planning_metrics.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"[INFO] Saved: {path}")

    fig, axes = plt.subplots(len(ktops), len(objects),
                              figsize=(4 * len(objects), 3.5 * len(ktops)),
                              squeeze=False)
    for ki, k in enumerate(ktops):
        for oi, obj in enumerate(objects):
            ax   = axes[ki][oi]
            rows = [r for r in rows_by_obj[obj] if r["ktop"] == k]
            sc   = [r["scale"] for r in rows]
            gap  = [r["gap"]   for r in rows]
            ax.bar(sc, gap, width=0.08)
            ax.axhline(0, color="k", linewidth=0.8)
            ax.axvline(1.0, color="gray", linestyle="--", alpha=0.5)
            ax.set_xlabel("h scale")
            ax.set_ylabel("S.T. - S.H. (%)")
            ax.set_title(f"{obj.replace('_',' ')} k={k}")
    fig.suptitle("Threshold Sensitivity: S.T. - S.H. Gap")
    fig.tight_layout()
    path = os.path.join(output_dir, "threshold_gap.pdf")
    fig.savefig(path)
    plt.close(fig)
    print(f"[INFO] Saved: {path}")


def main():
    parser = argparse.ArgumentParser(description="Threshold h Sensitivity Analysis")
    parser.add_argument("--object_list",       default="configs/object_lists/objects_8.txt")
    parser.add_argument("--threshold_scales",  default="0.8,0.9,1.0,1.1,1.2")
    parser.add_argument("--ktop_list",         default="10,50")
    parser.add_argument("--num_pose_pairs",    type=int,   default=50)
    parser.add_argument("--num_grasps",        type=int,   default=200)
    parser.add_argument("--max_steps",         type=int,   default=5)
    parser.add_argument("--nmax",              type=int,   default=None)
    parser.add_argument("--batch_size",        type=int,   default=1000)
    parser.add_argument("--iterations",        type=int,   default=20)
    parser.add_argument("--lr",                type=float, default=0.3)
    parser.add_argument("--noise_scale",       type=float, default=0.1)
    parser.add_argument("--output_dir",        default="results/threshold_sensitivity_8objects")
    parser.add_argument("--resume",            action="store_true",
                        help="Skip already-completed (object, scale, ktop) rows.")
    parser.add_argument("--validator_verbose", action="store_true")
    args = parser.parse_args()

    if args.nmax is not None:
        args.max_steps = args.nmax

    args.scales    = C.parse_comma_list(args.threshold_scales, float)
    args.ktop_list = C.parse_comma_list(args.ktop_list, int)

    obj_list_path   = os.path.join(_SCRIPT_DIR, args.object_list)
    args.output_dir = os.path.join(_SCRIPT_DIR, args.output_dir)
    C.ensure_dir(args.output_dir)

    pose_pair_type = "multi_step" if args.max_steps > 1 else "one_step"
    object_list                = C.load_object_list(obj_list_path)
    available, missing_summary = C.preflight_check(object_list, pose_pair_type=pose_pair_type)

    if missing_summary:
        C.save_csv(missing_summary, ["object", "missing", "paths"],
                   os.path.join(args.output_dir, "missing_resources.csv"))

    if not available:
        print("[ERROR] No objects available. Exiting.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nDevice: {device}")
    print(f"Objects: {available}")
    print(f"Pose pairs: {pose_pair_type}  max_steps: {args.max_steps}")
    print(f"h scales: {args.scales}  ktop_list: {args.ktop_list}\n")

    CostModePlanner = C.get_cost_mode_planner_class()
    _SENS_FIELDS = ["object", "ktop", "h_star", "scale", "h",
                    "st", "sh", "gap", "el", "et"]
    partial_path = os.path.join(args.output_dir, "threshold_sensitivity.csv")
    done = {(r["object"], r["scale"], str(r["ktop"]))
            for r in C.load_partial_csv(partial_path)}
    all_rows    = [{**r, "ktop": int(r["ktop"]), "scale": float(r["scale"]),
                   "h_star": float(r["h_star"]), "h": float(r["h"]),
                   "st": float(r["st"]), "sh": float(r["sh"]),
                   "gap": float(r["gap"])}
                  for r in C.load_partial_csv(partial_path)]
    rows_by_obj = {}

    for obj_name in available:
        print(f"\n{'='*60}")
        print(f"  Object: {obj_name}")
        print(f"{'='*60}")

        ebm_model  = C.load_ebm_for_object(obj_name, device)
        h_star     = C.load_threshold(obj_name)
        pose_pairs = C.load_pose_pairs(obj_name, pose_pair_type=pose_pair_type)
        grasp_list = C.load_grasp_candidates(obj_name, top_n=args.num_grasps,
                                              grasp_role="table_III")
        _, fs_ref  = C.setup_object_env(obj_name)

        planner = CostModePlanner(
            ebm_model=ebm_model, shared_grasp_threshold=h_star,
            fs_reference_poses=fs_ref, grasp_list=grasp_list,
            device=device, cost_mode="Jseq",
            use_ee_value=C.use_ee_value_for_object(obj_name),
        )

        obj_rows = [r for r in all_rows if r["object"] == obj_name]
        for scale in args.scales:
            if all((obj_name, str(scale), str(k)) in done for k in args.ktop_list):
                print(f"  scale={scale:.1f}  already done – skip")
                continue
            h_mod = scale * h_star
            print(f"  scale={scale:.1f}  h={h_mod:.4f} ...", flush=True)

            per_ktop = _run_planning_at_h(
                obj_name, pose_pairs, planner, h_mod,
                args.ktop_list, args, device,
            )

            for k, stats in per_ktop.items():
                row = {
                    "object": obj_name, "ktop": k,
                    "h_star": round(h_star, 6),
                    "scale": scale, "h": round(scale * h_star, 6),
                    **stats,
                }
                all_rows.append(row)
                obj_rows.append(row)
                C.append_csv_row(row, _SENS_FIELDS, partial_path)

            k0 = args.ktop_list[0]
            s0 = per_ktop[k0]
            print(f"    k={k0}: S.T.={s0['st']:.1f}%  S.H.={s0['sh']:.1f}%  "
                  f"gap={s0['gap']:+.1f}%")

        rows_by_obj[obj_name] = obj_rows
        C.cleanup(planner, ebm_model, fs_ref, grasp_list)

    detailed_cols = [
        "object", "ktop", "h_star", "scale", "h",
        "st", "sh", "gap", "el", "et",
    ]
    # partial_path already up-to-date from append; write the final merged copy
    C.save_csv(all_rows, detailed_cols,
               os.path.join(args.output_dir, "threshold_sensitivity.csv"))

    summary_rows = []
    for scale in args.scales:
        for k in args.ktop_list:
            subset = [r for r in all_rows if r["scale"] == scale and r["ktop"] == k]
            if not subset:
                continue
            def _m(key):
                vals = [r[key] for r in subset if r.get(key) is not None
                        and str(r[key]) != "nan"]
                return round(float(np.mean(vals)), 3) if vals else float("nan")
            def _s(key):
                vals = [r[key] for r in subset if r.get(key) is not None
                        and str(r[key]) != "nan"]
                return round(float(np.std(vals)), 3) if vals else float("nan")
            summary_rows.append({
                "scale": scale, "ktop": k,
                "st_mean": _m("st"), "st_std": _s("st"),
                "sh_mean": _m("sh"), "sh_std": _s("sh"),
                "gap_mean": _m("gap"), "gap_std": _s("gap"),
                "el_mean": _m("el"), "et_mean": _m("et"),
            })
    C.save_csv(summary_rows,
               ["scale", "ktop", "st_mean", "st_std", "sh_mean", "sh_std",
                "gap_mean", "gap_std", "el_mean", "et_mean"],
               os.path.join(args.output_dir, "threshold_sensitivity_summary.csv"))

    _save_latex_table(all_rows, args.scales, args.ktop_list, available, args.output_dir)
    _save_figures(rows_by_obj, args.output_dir)
    _save_interpretation(all_rows, args.scales, args.ktop_list, available, args.output_dir)

    print(f"\n[DONE] All results saved to {args.output_dir}")


def _save_latex_table(all_rows, scales, ktop_list, objects, output_dir):
    lines = [
        r"\begin{table}[!htbp]",
        r"\centering",
        r"\caption{Threshold $h$ Sensitivity on Table III multi-step benchmark. "
        r"Scale $= h / h^\ast$.}",
        r"\label{tab_threshold_sensitivity}",
        r"\begin{tabular}{lllcccc}",
        r"\toprule",
        r"Object & Scale & $K_{\mathrm{top}}$ & S.T. & S.H. & Gap & E.L. \\",
        r"\midrule",
    ]

    lookup = {(r["object"], r["scale"], r["ktop"]): r for r in all_rows}
    for obj in objects:
        n_rows = len(scales) * len(ktop_list)
        lines.append(r"\multirow{" + str(n_rows) + r"}{*}{" + C.latex_safe(obj) + "}")
        first = True
        for sc in scales:
            for k in ktop_list:
                r   = lookup.get((obj, sc, k), {})
                st  = f"{r.get('st', '--')}"
                sh  = f"{r.get('sh', '--')}"
                gap = f"{r.get('gap', '--')}"
                el  = f"{r.get('el', '--')}"
                pfx = "" if first else " "
                first = False
                lines.append(f"{pfx} & {sc:.1f} & {k} & {st} & {sh} & {gap} & {el} \\\\")
        lines.append(r"\midrule")

    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    path = os.path.join(output_dir, "threshold_sensitivity_8objects.tex")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Saved: {path}")


def _save_interpretation(all_rows, scales, ktop_list, objects, output_dir):
    path = os.path.join(output_dir, "threshold_summary.txt")
    lookup = {(r["object"], r["scale"], r["ktop"]): r for r in all_rows}
    with open(path, "w") as f:
        f.write("Threshold h Sensitivity – Summary\n")
        f.write("=" * 50 + "\n\n")
        f.write(
            "h* is calibrated by maximizing F1 on the shared-grasp validation set.\n"
            "This experiment reports planning metrics only (S.T., S.H., gap).\n\n"
            "Expected trends:\n"
            "  h < h*  (conservative): threshold check rejects marginal cases\n"
            "          → S.H. > S.T. (under-acceptance).\n"
            "  h > h*  (permissive):   threshold check accepts infeasible cases\n"
            "          → S.T. > S.H. (over-acceptance).\n"
            "  h = h*: gap reflects calibration quality on the planning benchmark.\n\n"
        )
        for obj in objects:
            f.write(f"Object: {obj}\n")
            for k in ktop_list:
                f.write(f"  K_top={k}\n")
                for sc in scales:
                    r = lookup.get((obj, sc, k), {})
                    f.write(f"    scale={sc:.1f}  S.T.={r.get('st','--')}%  "
                            f"S.H.={r.get('sh','--')}%  gap={r.get('gap','--')}%\n")
            f.write("\n")
    print(f"[INFO] Saved: {path}")


if __name__ == "__main__":
    main()
