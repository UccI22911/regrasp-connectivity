"""
Experiment Group 1 – 8-Object Extended Tables I / II / III
===========================================================
Extends the original Table I, Table II, and Table III to 8 objects.
Selectively run via --run_table_I / --run_table_II / --run_table_III flags.

Usage
-----
    python run_extended_8object_tables.py \\
        --object_list configs/object_lists/objects_8.txt \\
        --run_table_I --run_table_II --run_table_III \\
        --output_dir results/extended_8object_tables

    # Single table:
    python run_extended_8object_tables.py --run_table_I
    python run_extended_8object_tables.py --run_table_II
    python run_extended_8object_tables.py --run_table_III

Output
------
    results/extended_8object_tables/
        table_I_8objects_per_pair.csv
        table_I_8objects_summary.csv
        table_I_8objects.tex
        table_II_8objects_cross_ee.csv
        table_II_8objects_cross_ee.tex
        cross_ee_matrices/{object}.tex
        table_III_8objects_per_pair.csv
        table_III_8objects_summary.csv
        table_III_8objects.tex
        missing_resources.csv
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import _common as C

_PROJ = os.path.dirname(_SCRIPT_DIR)
_E1C = os.path.join(
    _PROJ, "access_paper", "response_letter", "extra_exp", "results", "e1c_nll",
)
_E1B = os.path.join(
    _PROJ, "access_paper", "response_letter", "extra_exp", "results", "e1b_nll",
)


def _nll_tableI_ckpt(obj):
    local = os.path.join(_E1C, f"{obj}_composed.pth")
    if os.path.isfile(local):
        return local
    if os.path.isdir(os.path.join(_E1B, obj)):
        cands = sorted(
            p for p in os.listdir(os.path.join(_E1B, obj))
            if p.startswith("n") and os.path.isfile(
                os.path.join(_E1B, obj, p, "composed_seed0.pth")
            )
        )
        if cands:
            best = max(cands, key=lambda p: int(p[1:]))
            return os.path.join(_E1B, obj, best, "composed_seed0.pth")
    raise FileNotFoundError(f"missing Table I NLL ckpt for {obj}")


def _nll_tableI_h(obj):
    path = os.path.join(_E1C, f"{obj}.json")
    with open(path) as f:
        return float(json.load(f)["h_pair_val"])


def _load_tableI_pairs(obj, args):
    if args.tableI_pair_dir:
        path = os.path.join(args.tableI_pair_dir, f"{obj}_pose_pairs.pickle")
        with open(path, "rb") as f:
            pairs = pickle.load(f)
        print(f"    [{obj}|I] {len(pairs)} pairs from {path}", flush=True)
        return pairs
    return C.load_pose_pairs(obj, pose_pair_type="one_step")


def _nll_tableIII_ckpt(obj):
    return os.path.join(
        C.MODEL_DIR,
        f"best_energy_base_model_{obj}_nll_g20_fps0_se2ik_10000.pth",
    )


def _nll_tableIII_h(obj):
    if obj == "bottle":
        path = os.path.join(
            _SCRIPT_DIR, "results", "g20_nll_pair_threshold",
            "best_threshold_bottle_g20_nll_pair.pickle",
        )
    else:
        path = os.path.join(
            _SCRIPT_DIR, "results", f"{obj}_g20_nll_pair_threshold",
            f"best_threshold_{obj}_g20_nll_pair.pickle",
        )
    with open(path, "rb") as f:
        return float(pickle.load(f)["best_threshold"])


def _load_nll_ebm(path, obj, device):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    dim = int(ckpt.get("input_dim") or (18 if C.is_extra_object(obj) else 19))
    return C.load_ebm_model(path, device, input_dim=dim)


# ===========================================================================
# Table I – One-step intermediate-pose generation
# ===========================================================================

RECYCLE_RC = 75


def _table_I_done(path):
    return {(r["object"], r["method"], str(r["pair_id"]), str(r["ktop"]))
            for r in C.load_partial_csv(path)}


def _recycle_reason(n_new, args):
    if args.max_queries_per_proc and n_new >= args.max_queries_per_proc:
        return f"max_queries={n_new}"
    if args.gpu_lim_mib:
        used = C.gpu_used_mib()
        if used >= args.gpu_lim_mib:
            return f"gpu {used}>={args.gpu_lim_mib} MiB"
    if getattr(args, "ram_min_avail_mib", 0):
        avail = C.ram_avail_mib()
        if avail <= args.ram_min_avail_mib:
            return f"ram_avail {avail}<={args.ram_min_avail_mib} MiB"
    return None


def _last_planar(result):
    hist = result.get("optimization_history") if result else None
    if not hist or not hist.get("planar_params") or not hist.get("losses"):
        return None, None, None
    last = [hist["planar_params"][-1]]
    scores = np.asarray(hist["losses"][-1]).reshape(-1)
    skeleton = np.asarray(hist["skeleton_indices"][-1])
    hist.clear()
    return last, scores, skeleton


def _slim_val(val_results):
    return [{"feasible": bool(r["feasible"])} for r in val_results]


def _recycle(reason, *objs):
    print(f"[recycle] {reason}", flush=True)
    C.cleanup(*objs)
    sys.exit(RECYCLE_RC)


def _run_table_I_object(obj_name, pose_pairs, args, device):
    """Run one-step evaluation for all methods and all Ktop values.
    Also runs Usn (Jseq on held-out unseen grasp) if file exists.
    Returns list of new rows (already-done combinations already skipped by caller).
    """
    from trajectory_validator import validate_trajectory_candidates

    CostModePlanner = C.get_cost_mode_planner_class()
    use_ee_value = C.use_ee_value_for_object(obj_name)
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    grasp_list = C.load_grasp_candidates(obj_name, top_n=args.num_grasps,
                                          grasp_role="table_I_known")
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    if args.ebm == "nll":
        ckpt = _nll_tableI_ckpt(obj_name)
        ebm = _load_nll_ebm(ckpt, obj_name, device)
        h = _nll_tableI_h(obj_name)
        print(f"    [{obj_name}|I] nll {ckpt} h={h:.3f}", flush=True)
    else:
        ebm = C.load_ebm_for_object(obj_name, device)
        h = C.load_threshold(obj_name)
    max_k = max(args.ktop_list)
    vverb = getattr(args, "validator_verbose", False)

    _I_FIELDS = ["object", "method", "pair_id", "ktop",
                 "num_candidates", "num_valid", "sv", "planning_time"]
    partial_path = os.path.join(args.output_dir, "table_I_8objects_per_pair.csv")
    done = _table_I_done(partial_path)
    n_new = 0
    rows = []
    n_pairs = min(len(pose_pairs), args.num_pose_pairs_tableI)
    for cost_mode in args.methods:
        if all((obj_name, cost_mode, str(i), str(k)) in done
               for i in range(n_pairs) for k in args.ktop_list):
            print(f"    [{obj_name}|{cost_mode}] all {n_pairs} pairs done – skip", flush=True)
            continue
        planner = CostModePlanner(
            ebm_model=ebm, shared_grasp_threshold=h,
            fs_reference_poses=fs_ref, grasp_list=grasp_list,
            device=device, cost_mode=cost_mode,
            use_ee_value=use_ee_value,
        )
        for pair_idx, pair in enumerate(pose_pairs[: args.num_pose_pairs_tableI]):
            if all((obj_name, cost_mode, str(pair_idx), str(k)) in done
                   for k in args.ktop_list):
                print(f"    [{obj_name}|{cost_mode}] pair {pair_idx:02d} already done – skip")
                continue
            T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
            T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
            t0 = time.time()
            result = planner.plan(
                T_init=T_init, T_goal=T_goal, user_threshold=h,
                max_steps=1, batch_size=args.batch_size,
                iterations=args.iterations, lr=args.lr,
                noise_scale=args.noise_scale, verbose=False, debug_mode=False,
            )
            plan_time = time.time() - t0
            val_results = []
            last, jseq, sk = _last_planar(result)
            del result
            C.release_memory()
            if last is not None:
                val_results = _slim_val(validate_trajectory_candidates(
                    trajectories=last,
                    stable_indices=sk,
                    grasp_list=grasp_list, fs_reference_poses=fs_ref,
                    grasp_reasoner=reasoner, obj_cmodel=obj_cmodel,
                    energy_model=ebm, device=device, threshold=h,
                    top_k=max_k,
                    init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
                    goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
                    use_ee_value=use_ee_value, verbose=vverb,
                    energy_prefilter=args.energy_prefilter,
                    ranking_scores=jseq,
                ))
            del last, jseq, sk
            for k in args.ktop_list:
                sv = C.compute_sv(val_results, k)
                n_valid = sum(1 for r in val_results[:k] if r["feasible"])
                row = {
                    "object": obj_name, "method": cost_mode, "pair_id": pair_idx,
                    "ktop": k, "num_candidates": k, "num_valid": n_valid,
                    "sv": round(sv, 2), "planning_time": round(plan_time, 4),
                }
                rows.append(row)
                C.append_csv_row(row, _I_FIELDS, partial_path)
            del val_results
            n_new += 1
            C.release_memory()
            print(f"    [{obj_name}|{cost_mode}] pair {pair_idx:02d}  "
                  f"t={plan_time:.2f}s  sv={rows[-1]['sv']}", flush=True)
            reason = _recycle_reason(n_new, args)
            if reason:
                _recycle(reason, planner, robot_s, reasoner, obj_cmodel, fs_ref, ebm, grasp_list)
        C.cleanup(planner)

    # Usn column: Jseq evaluated on held-out unseen wrs3gripper grasps
    if getattr(args, "skip_unseen", False):
        unseen_grasp = None
    else:
        unseen_grasp = C.load_grasp_candidates(obj_name, top_n=args.num_grasps,
                                                grasp_role="table_I_unseen")
    if unseen_grasp is not None and all(
        (obj_name, "Usn", str(i), str(k)) in done
        for i in range(n_pairs) for k in args.ktop_list
    ):
        print(f"    [{obj_name}|Usn] all {n_pairs} pairs done – skip", flush=True)
        unseen_grasp = None
    if unseen_grasp is not None:
        usn_robot_s, usn_reasoner = C.setup_robot_and_reasoner(unseen_grasp)
        usn_planner  = CostModePlanner(
            ebm_model=ebm, shared_grasp_threshold=h,
            fs_reference_poses=fs_ref, grasp_list=unseen_grasp,
            device=device, cost_mode="Jseq",
            use_ee_value=use_ee_value,
        )
        for pair_idx, pair in enumerate(pose_pairs[: args.num_pose_pairs_tableI]):
            if all((obj_name, "Usn", str(pair_idx), str(k)) in done
                   for k in args.ktop_list):
                print(f"    [{obj_name}|Usn] pair {pair_idx:02d} already done – skip")
                continue
            T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
            T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
            t0 = time.time()
            result = usn_planner.plan(
                T_init=T_init, T_goal=T_goal, user_threshold=h,
                max_steps=1, batch_size=args.batch_size,
                iterations=args.iterations, lr=args.lr,
                noise_scale=args.noise_scale, verbose=False, debug_mode=False,
            )
            plan_time = time.time() - t0
            val_results = []
            last, jseq, sk = _last_planar(result)
            del result
            C.release_memory()
            if last is not None:
                val_results = _slim_val(validate_trajectory_candidates(
                    trajectories=last,
                    stable_indices=sk,
                    grasp_list=unseen_grasp, fs_reference_poses=fs_ref,
                    grasp_reasoner=usn_reasoner, obj_cmodel=obj_cmodel,
                    energy_model=ebm, device=device, threshold=h,
                    top_k=max_k,
                    init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
                    goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
                    use_ee_value=use_ee_value, verbose=vverb,
                    energy_prefilter=args.energy_prefilter,
                    ranking_scores=jseq,
                ))
            del last, jseq, sk
            for k in args.ktop_list:
                sv = C.compute_sv(val_results, k)
                n_valid = sum(1 for r in val_results[:k] if r["feasible"])
                row = {
                    "object": obj_name, "method": "Usn", "pair_id": pair_idx,
                    "ktop": k, "num_candidates": k, "num_valid": n_valid,
                    "sv": round(sv, 2), "planning_time": round(plan_time, 4),
                }
                rows.append(row)
                C.append_csv_row(row, _I_FIELDS, partial_path)
            del val_results
            n_new += 1
            C.release_memory()
            print(f"    [{obj_name}|Usn] pair {pair_idx:02d}  "
                  f"t={plan_time:.2f}s  sv={rows[-1]['sv']}", flush=True)
            reason = _recycle_reason(n_new, args)
            if reason:
                _recycle(reason, usn_planner, usn_robot_s, usn_reasoner, unseen_grasp,
                         robot_s, reasoner, obj_cmodel, fs_ref, ebm, grasp_list)
        C.cleanup(usn_planner, usn_robot_s, usn_reasoner, unseen_grasp)

    C.cleanup(robot_s, reasoner, obj_cmodel, fs_ref, ebm, grasp_list)
    return rows


def _save_table_I(per_pair_rows, available, ktop_list, methods, output_dir):
    all_methods = list(methods) + ["Usn"]
    C.save_csv(per_pair_rows,
               ["object", "method", "pair_id", "ktop",
                "num_candidates", "num_valid", "sv", "planning_time"],
               os.path.join(output_dir, "table_I_8objects_per_pair.csv"))

    summary = []
    for obj in available:
        for m in all_methods:
            for k in ktop_list:
                subset = [r for r in per_pair_rows
                          if r["object"] == obj and r["method"] == m and r["ktop"] == k]
                if not subset:
                    continue
                svs = [r["sv"] for r in subset]
                ts  = [r["planning_time"] for r in subset]
                summary.append({
                    "object": obj, "method": m, "ktop": k,
                    "sv_mean": round(float(np.mean(svs)), 2),
                    "sv_std":  round(float(np.std(svs, ddof=1)), 2),
                    "time_mean": round(float(np.mean(ts)), 3),
                    "time_std":  round(float(np.std(ts, ddof=1)), 3),
                })
    C.save_csv(summary,
               ["object", "method", "ktop", "sv_mean", "sv_std", "time_mean", "time_std"],
               os.path.join(output_dir, "table_I_8objects_summary.csv"))

    # Main Table I: only the three cost modes (Res./Usn goes to a separate table)
    main_methods = [m for m in all_methods if m != "Usn"]
    method_labels = {
        "Jseq":      r"$J_{\mathrm{seq}}$",
        "Jseq_plus": r"$J^{+}_{\mathrm{seq}}$",
        "Jseq_h":    r"$J^{h}_{\mathrm{seq}}$",
    }
    lookup = {(r["object"], r["method"], r["ktop"]): r["sv_mean"] for r in summary}
    col_hdr = " & ".join(method_labels.get(m, m) for m in main_methods)
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{One-step candidate-level S.V.~(\%) for 8 objects. "
        r"Best per row in \textbf{bold}. "
        r"No energy-threshold pre-filter is applied.}",
        r"\label{tab_extended_8obj_tableI}",
        r"\begin{tabular}{ll" + "c" * len(main_methods) + "}",
        r"\toprule",
        f"& $K_{{\\mathrm{{top}}}}$ & {col_hdr} \\\\",
        r"\midrule",
    ]
    for obj in available:
        lines.append(r"\multirow{" + str(len(ktop_list)) + r"}{*}{"
                     + C.latex_safe(obj) + "}")
        for i, k in enumerate(ktop_list):
            vals = [lookup.get((obj, m, k), float("nan")) for m in main_methods]
            finite = [v for v in vals if v == v]
            best = max(finite) if finite else float("nan")
            cells = []
            for v in vals:
                if v != v:
                    cells.append("--")
                elif best == best and abs(v - best) < 1e-6:
                    cells.append(r"\textbf{" + f"{v:.1f}" + "}")
                else:
                    cells.append(f"{v:.1f}")
            lines.append((" " if i else "") + f" & {k} & " + " & ".join(cells) + r" \\")
        lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_path = os.path.join(output_dir, "table_I_8objects.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Saved: {tex_path}")

    # Separate Res./Usn robustness table (Jseq on independently resampled grasps)
    res_lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Candidate-level S.V.~(\%) of $J_{\mathrm{seq}}$ with "
        r"independently resampled grasp candidates.}",
        r"\label{tab_extended_8obj_resampled}",
        r"\begin{tabular}{llc}",
        r"\toprule",
        r"Object & $K_{\mathrm{top}}$ & S.V. \\",
        r"\midrule",
    ]
    for obj in available:
        res_lines.append(r"\multirow{" + str(len(ktop_list)) + r"}{*}{"
                         + C.latex_safe(obj) + "}")
        for i, k in enumerate(ktop_list):
            v = lookup.get((obj, "Usn", k), float("nan"))
            cell = "--" if v != v else f"{v:.1f}"
            res_lines.append((" " if i else "") + f" & {k} & {cell} \\\\")
        res_lines.append(r"\midrule")
    res_lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    res_path = os.path.join(output_dir, "table_I_resampled.tex")
    with open(res_path, "w") as f:
        f.write("\n".join(res_lines) + "\n")
    print(f"[INFO] Saved: {res_path}")


# ===========================================================================
# Table II – Cross-end-effector evaluation
# ===========================================================================

def _run_table_II_object(obj_name, args, device):
    """Run 6×6 cross-EE evaluation for one object. Appends each row to partial CSV."""
    from trajectory_validator import validate_trajectory_candidates

    _II_FIELDS = ["object", "train_ee", "test_ee", "ktop", "sv",
                  "num_valid", "num_total", "planning_time_mean", "planning_time_std"]
    partial_path = os.path.join(args.output_dir, "table_II_8objects_cross_ee.csv")
    done = {(r["object"], r["train_ee"], r["test_ee"])
            for r in C.load_partial_csv(partial_path)}

    CostModePlanner = C.get_cost_mode_planner_class()
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    rows    = []
    missing = []
    use_no_eevalue = not args.tableII_use_eevalue
    vverb = getattr(args, "validator_verbose", False)

    for train_ee in args.end_effectors:
        ebm_path = C.get_ee_ebm_path(obj_name, train_ee,
                                     use_no_eevalue=use_no_eevalue)
        if ebm_path is None:
            print(f"  [SKIP] {obj_name} train_ee={train_ee}: no EBM checkpoint.")
            missing.append({"object": obj_name, "train_ee": train_ee, "reason": "no_ebm"})
            continue
        src_ebm = C.load_ee_ebm(obj_name, train_ee, device,
                                use_no_eevalue=use_no_eevalue)
        h = C.load_ee_threshold(obj_name, train_ee,
                                use_no_eevalue=use_no_eevalue)

        for test_ee in args.end_effectors:
            if (obj_name, train_ee, test_ee) in done:
                print(f"  {obj_name} {train_ee}->{test_ee}: already done – skip")
                continue
            pose_pairs = C.load_ee_pose_pairs(
                obj_name, test_ee, n=args.num_pose_pairs_tableII)
            if not pose_pairs:
                print(f"  [SKIP] {obj_name} test_ee={test_ee}: no EE pose pairs.")
                missing.append({"object": obj_name, "test_ee": test_ee,
                                 "reason": "no_pose_pairs"})
                continue
            if C.get_ee_grasp_path(obj_name, test_ee) is None:
                print(f"  [SKIP] {obj_name} test_ee={test_ee}: no grasp file.")
                missing.append({"object": obj_name, "test_ee": test_ee,
                                 "reason": "no_grasp"})
                continue
            tgt_grasp = C.load_ee_grasp_candidates(
                obj_name, test_ee, top_n=args.num_grasps)
            ebm_grasp = C.make_ebm_grasp_list_for_cross_ee(
                tgt_grasp, train_ee, test_ee)

            robot_s, reasoner = C.setup_ee_robot_and_reasoner(test_ee, tgt_grasp)
            planner = CostModePlanner(
                ebm_model=src_ebm, shared_grasp_threshold=h,
                fs_reference_poses=fs_ref, grasp_list=ebm_grasp,
                device=device, cost_mode="Jseq",
                use_ee_value=args.tableII_use_eevalue,
            )
            sv_list, t_list = [], []
            for pair in pose_pairs:
                T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
                T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
                t0 = time.time()
                result = planner.plan(
                    T_init=T_init, T_goal=T_goal, user_threshold=h,
                    max_steps=1, batch_size=args.batch_size,
                    iterations=args.iterations, lr=args.lr,
                    noise_scale=args.noise_scale, verbose=False,
                )
                elapsed = time.time() - t0
                t_list.append(elapsed)
                sv = 0.0
                if result.get("optimization_history") is not None:
                    hist = result["optimization_history"]
                    val = validate_trajectory_candidates(
                        trajectories=hist["planar_params"],
                        stable_indices=hist["skeleton_indices"][-1],
                        grasp_list=ebm_grasp, fs_reference_poses=fs_ref,
                        grasp_reasoner=reasoner, obj_cmodel=obj_cmodel,
                        energy_model=src_ebm, device=device,
                        threshold=h, top_k=args.ktop_tableII,
                        init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
                        goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
                        use_ee_value=args.tableII_use_eevalue, verbose=vverb,
                        energy_prefilter=args.energy_prefilter,
                        ranking_scores=np.asarray(hist["losses"][-1]).reshape(-1),
                    )
                    sv = C.compute_sv(val, args.ktop_tableII)
                    del val
                del result
                C.release_memory()
                sv_list.append(sv)
            row = {
                "object": obj_name, "train_ee": train_ee, "test_ee": test_ee,
                "ktop": args.ktop_tableII,
                "sv": round(float(np.mean(sv_list)), 2),
                "num_valid": int(round(np.mean(sv_list) / 100 * args.ktop_tableII)),
                "num_total": args.ktop_tableII,
                "planning_time_mean": round(float(np.mean(t_list)), 3),
                "planning_time_std":  round(float(np.std(t_list)), 3),
            }
            rows.append(row)
            C.append_csv_row(row, _II_FIELDS, partial_path)
            print(f"  {obj_name} {train_ee}->{test_ee}: sv={row['sv']:.1f}%")
            C.cleanup(planner, robot_s, reasoner, tgt_grasp, ebm_grasp)

        C.cleanup(src_ebm)

    C.cleanup(obj_cmodel, fs_ref)
    return rows, missing


def _save_table_II(all_rows, missing_rows, available, ees, output_dir):
    # EE order per response letter: rows=W,R1,R2,S1,S2,S3; cols=S1,S2,S3,W,R1,R2
    row_ees = ["W", "R1", "R2", "S1", "S2", "S3"]
    col_ees = ["S1", "S2", "S3", "W", "R1", "R2"]
    # Restrict to those actually in ees list
    row_ees = [e for e in row_ees if e in ees]
    col_ees = [e for e in col_ees if e in ees]

    C.save_csv(all_rows,
               ["object", "train_ee", "test_ee", "ktop", "sv",
                "num_valid", "num_total", "planning_time_mean", "planning_time_std"],
               os.path.join(output_dir, "table_II_8objects_cross_ee.csv"))
    if missing_rows:
        C.save_csv(missing_rows,
                   ["object", "train_ee", "test_ee", "reason"],
                   os.path.join(output_dir, "table_II_missing_resources.csv"))

    cross_dir = os.path.join(output_dir, "cross_ee_matrices")
    C.ensure_dir(cross_dir)
    for obj in available:
        obj_rows = [r for r in all_rows if r["object"] == obj]
        if not obj_rows:
            continue
        pivot = {(r["train_ee"], r["test_ee"]): r["sv"] for r in obj_rows}
        col_spec = "l" + "c" * len(col_ees)
        lines = [
            r"\begin{table}[!htbp]", r"\centering",
            r"\caption{Cross-EE S.V.~(\%) for " + C.latex_safe(obj) +
            r". Row=train EE; Col=test EE.}",
            r"\label{tab_cross_ee_" + obj + "}",
            r"\begin{tabular}{" + col_spec + "}",
            r"\toprule",
            "Train$\\backslash$Test & " + " & ".join(col_ees) + r" \\",
            r"\midrule",
        ]
        for tr in row_ees:
            vals = []
            for te in col_ees:
                sv = pivot.get((tr, te), float("nan"))
                cell = f"{sv:.1f}" if sv == sv else "--"
                if tr == te:
                    cell = r"\textbf{" + cell + "}"
                vals.append(cell)
            lines.append(tr + " & " + " & ".join(vals) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        tex_path = os.path.join(cross_dir, f"{obj}.tex")
        with open(tex_path, "w") as f:
            f.write("\n".join(lines) + "\n")
        print(f"[INFO] Saved: {tex_path}")

    # Aggregate LaTeX across objects
    lines = [
        r"\begin{table}[!htbp]", r"\centering",
        r"\caption{Cross-EE S.V.~(\%) averaged across 8 objects. "
        r"Rows: training EE; Columns: testing EE.}",
        r"\label{tab_table_II_8obj}",
        r"\begin{tabular}{l" + "c" * len(col_ees) + "}",
        r"\toprule",
        "Train$\\backslash$Test & " + " & ".join(col_ees) + r" \\",
        r"\midrule",
    ]
    agg = {}
    for r in all_rows:
        key = (r["train_ee"], r["test_ee"])
        agg.setdefault(key, []).append(r["sv"])
    for tr in row_ees:
        vals = []
        for te in col_ees:
            svs = agg.get((tr, te), [])
            cell = f"{np.mean(svs):.1f}" if svs else "--"
            if tr == te:
                cell = r"\textbf{" + cell + "}"
            vals.append(cell)
        lines.append(tr + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    tex_path = os.path.join(output_dir, "table_II_8objects_cross_ee.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Saved: {tex_path}")


# ===========================================================================
# Table III – Multi-step search
# ===========================================================================

def _run_table_III_object(obj_name, pose_pairs, args, device):
    """Run multi-step adaptive search for one object. Reports per (pair, ktop)."""
    from trajectory_validator import validate_trajectory_candidates

    _III_FIELDS = ["object", "ktop", "pair_id", "threshold_success",
                   "hard_success", "sequence_length", "planning_time", "n_found"]
    partial_path = os.path.join(args.output_dir, "table_III_8objects_per_pair.csv")
    done = {(r["object"], str(r["ktop"]), str(r["pair_id"]))
            for r in C.load_partial_csv(partial_path)}
    vverb = getattr(args, "validator_verbose", False)

    CostModePlanner = C.get_cost_mode_planner_class()
    use_ee_value = C.use_ee_value_for_object(obj_name)
    if args.ebm == "nll":
        grasp_list = C.load_plan_grasp_candidates(obj_name, top_n=20)
        ckpt = _nll_tableIII_ckpt(obj_name)
        ebm = _load_nll_ebm(ckpt, obj_name, device)
        h = _nll_tableIII_h(obj_name)
        print(f"    [{obj_name}|III] nll {ckpt} h={h:.3f} g=20fps", flush=True)
    else:
        h = C.load_threshold(obj_name)
        grasp_list = C.load_grasp_candidates(obj_name, top_n=args.num_grasps,
                                              grasp_role="table_III")
        ebm = C.load_ebm_for_object(obj_name, device)
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    robot_s, reasoner  = C.setup_robot_and_reasoner(grasp_list)
    max_k = max(args.ktop_list_III)

    planner = CostModePlanner(
        ebm_model=ebm, shared_grasp_threshold=h,
        fs_reference_poses=fs_ref, grasp_list=grasp_list,
        device=device, cost_mode="Jseq",
        use_ee_value=use_ee_value,
    )
    rows = []
    for pair_idx, pair in enumerate(pose_pairs[: args.num_pose_pairs_tableIII]):
        if all((obj_name, str(k), str(pair_idx)) in done for k in args.ktop_list_III):
            print(f"    [{obj_name}] pair {pair_idx:02d} already done – skip")
            continue
        T_init = C.make_T(pair["init_pos"], pair["init_rotmat"])
        T_goal = C.make_T(pair["goal_pos"], pair["goal_rotmat"])
        t0 = time.time()
        result = planner.plan(
            T_init=T_init, T_goal=T_goal, user_threshold=h,
            max_steps=args.nmax, batch_size=args.batch_size_tableIII,
            iterations=args.iterations, lr=args.lr,
            noise_scale=args.noise_scale, verbose=False, debug_mode=False,
        )
        plan_time = time.time() - t0
        seq_len = result.get("N", args.nmax)

        # Hard check
        hard_any = {k: False for k in args.ktop_list_III}
        if result.get("optimization_history") is not None:
            hist = result["optimization_history"]
            planar  = hist["planar_params"][-1]
            sk_idx  = hist["skeleton_indices"][-1]
            losses  = hist["losses"][-1]
            st_dict = planner.check_planning_top_k(
                planar, sk_idx, losses, T_init, T_goal, h, args.ktop_list_III
            )
            val = validate_trajectory_candidates(
                trajectories=hist["planar_params"],
                stable_indices=sk_idx,
                grasp_list=grasp_list, fs_reference_poses=fs_ref,
                grasp_reasoner=reasoner, obj_cmodel=obj_cmodel,
                energy_model=ebm, device=device, threshold=h,
                top_k=max_k,
                init_pos=pair["init_pos"], init_rotmat=pair["init_rotmat"],
                goal_pos=pair["goal_pos"], goal_rotmat=pair["goal_rotmat"],
                use_ee_value=use_ee_value, verbose=vverb,
                energy_prefilter=args.energy_prefilter,
                ranking_scores=np.asarray(losses).reshape(-1),
            )
            for k in args.ktop_list_III:
                hard_any[k] = any(r["feasible"] for r in val[:k])
            del val
        else:
            st_dict = {k: {"success": False} for k in args.ktop_list_III}
        del result
        C.release_memory()

        for k in args.ktop_list_III:
            row = {
                "object":             obj_name,
                "ktop":               k,
                "pair_id":            pair_idx,
                "threshold_success":  int(st_dict[k]["success"]),
                "hard_success":       int(hard_any[k]),
                "sequence_length":    seq_len,
                "planning_time":      round(plan_time, 4),
                "n_found":            1 if st_dict[k]["success"] else 0,
            }
            rows.append(row)
            C.append_csv_row(row, _III_FIELDS, partial_path)
        print(f"    [{obj_name}] pair {pair_idx:02d}  t={plan_time:.2f}s  "
              f"st@{min(args.ktop_list_III)}={st_dict[min(args.ktop_list_III)]['success']}")

    C.cleanup(planner, robot_s, reasoner, obj_cmodel, fs_ref, ebm, grasp_list)
    return rows


def _save_table_III(per_pair_rows, available, ktop_list, output_dir,
                    det_summary_path=None):
    C.save_csv(per_pair_rows,
               ["object", "ktop", "pair_id", "threshold_success",
                "hard_success", "sequence_length", "planning_time", "n_found"],
               os.path.join(output_dir, "table_III_8objects_per_pair.csv"))

    # Load optional discrete search time (D.S.T.) per object.
    # New field: discrete_online_time; legacy fallback: det.
    det_lookup        = {}   # object → display value for LaTeX column
    graph_memory_info = {}   # object → graph_memory_mb (optional note)
    if det_summary_path and os.path.exists(det_summary_path):
        import csv as _csv
        with open(det_summary_path, newline="") as f:
            for row in _csv.DictReader(f):
                obj = row["object"]
                # prefer new field; fall back to legacy det
                val = row.get("discrete_online_time") or row.get("det", "")
                det_lookup[obj] = val
                mb = row.get("graph_memory_mb", "")
                if mb:
                    graph_memory_info[obj] = mb
        print(f"[INFO] Loaded D.S.T. from {det_summary_path}")

    summary = []
    for obj in available:
        for k in ktop_list:
            subset = [r for r in per_pair_rows
                      if r["object"] == obj and r["ktop"] == k]
            if not subset:
                continue
            n = len(subset)
            st = sum(r["threshold_success"] for r in subset) / n * 100
            sh = sum(r["hard_success"] for r in subset) / n * 100
            succ = [r for r in subset if r["threshold_success"]]
            el = float(np.mean([r["sequence_length"] for r in succ])) if succ else float("nan")
            et = float(np.mean([r["planning_time"]    for r in succ])) if succ else float("nan")
            et_std = float(np.std([r["planning_time"] for r in succ])) if succ else float("nan")
            summary.append({
                "object": obj, "ktop": k,
                "st": round(st, 1), "sh": round(sh, 1),
                "el": round(el, 2) if el == el else "nan",
                "et": round(et, 2) if et == et else "nan",
                "et_std": round(et_std, 2) if et_std == et_std else "nan",
                "det": det_lookup.get(obj, "--"),
            })
    C.save_csv(summary,
               ["object", "ktop", "st", "sh", "el", "et", "et_std", "det"],
               os.path.join(output_dir, "table_III_8objects_summary.csv"))

    # LaTeX – mirror response letter Table III style, with D.S.T. column.
    # D.S.T. (Discrete Search Time) = online query time after prebuilt graph.
    # Displayed once per object using \multirow across K_top rows.
    lookup = {(r["object"], r["ktop"]): r for r in summary}
    has_det = bool(det_lookup)
    col_spec = r"@{}l" + r"@{\hspace{4pt}}r" * (5 if has_det else 4)
    header = (r"Object & $K_{\mathrm{top}}$ & S.T. & S.H. & E.L. & E.T.(s) & D.S.T.(s) \\"
              if has_det else
              r"Object & $K_{\mathrm{top}}$ & S.T. & S.H. & E.L. & E.T.(s) \\")
    lines = [
        r"\begin{table}[!htbp]", r"\centering",
        r"\caption{Multi-step search performance for 8 objects.}",
        r"\label{tab_table_III_8obj}",
        r"\setlength\tabcolsep{3.4pt}",
        r"\begin{tabular}{l l r r r r" + (" r" if has_det else "") + "}",
        r"\toprule",
        header,
        r"\midrule",
    ]
    for obj in available:
        dst_val = det_lookup.get(obj, "--")
        n_rows  = len(ktop_list)
        for i, k in enumerate(ktop_list):
            r = lookup.get((obj, k), {})
            st = f"{r.get('st','--')}" if r else "--"
            sh = f"{r.get('sh','--')}" if r else "--"
            el = f"{r.get('el','--')}" if r else "--"
            et = f"{r.get('et','--')}" if r else "--"
            if i == 0:
                obj_cell = r"\multirow{" + str(n_rows) + r"}{*}{" + C.latex_safe(obj) + "}"
                dst_cell = (r" & \multirow{" + str(n_rows) + r"}{*}{" + str(dst_val) + "}"
                            if has_det else "")
            else:
                obj_cell = " "
                dst_cell = " &" if has_det else ""
            row_str = obj_cell + f" & {k} & {st} & {sh} & {el} & {et}" + dst_cell + r" \\"
            lines.append(row_str)
        lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    # Add tablenote explaining D.S.T. and graph size if available
    if has_det:
        graph_note_parts = []
        for obj in available:
            mb = graph_memory_info.get(obj)
            if mb:
                graph_note_parts.append(f"{C.latex_safe(obj)}: {mb}~MB")
        if graph_note_parts:
            graph_note = r"\item D.S.T. = discrete online search time (endpoint + BFS) " \
                         r"after prebuilt graph. Graph memory: " + \
                         ", ".join(graph_note_parts) + "."
        else:
            graph_note = r"\item D.S.T. = discrete online search time after prebuilt graph."
        lines += [
            r"\begin{tablenotes}\footnotesize",
            graph_note,
            r"\end{tablenotes}",
        ]
    lines.append(r"\end{table}")
    tex_path = os.path.join(output_dir, "table_III_8objects.tex")
    with open(tex_path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[INFO] Saved: {tex_path}")


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="8-Object Extended Tables I / II / III")
    parser.add_argument("--object_list",     default="configs/object_lists/objects_8.txt")
    parser.add_argument("--run_table_I",     action="store_true")
    parser.add_argument("--run_table_II",    action="store_true")
    parser.add_argument("--run_table_III",   action="store_true")
    # Table I
    parser.add_argument("--methods",               default="Jseq,Jseq_plus,Jseq_h")
    parser.add_argument("--ktop_list",             default="100,50,10")
    parser.add_argument("--num_pose_pairs_tableI", type=int, default=10)
    # Table II
    parser.add_argument("--end_effectors",         default="W,R1,R2,S1,S2,S3")
    parser.add_argument("--ktop_tableII",           type=int, default=100)
    parser.add_argument("--num_pose_pairs_tableII", type=int, default=10)
    parser.add_argument("--tableII_use_eevalue", action="store_true",
                        help="Use 19D EE-value checkpoints instead of the paper's default no-eevalue checkpoints.")
    # Table III
    parser.add_argument("--ktop_list_III",             default="10,50")
    parser.add_argument("--num_pose_pairs_tableIII",   type=int, default=50)
    parser.add_argument("--nmax",                  type=int, default=5)
    parser.add_argument("--batch_size_tableIII",   type=int, default=800)
    parser.add_argument("--det_summary",           default=None,
                        help="Path to det_for_tableIII.csv from experiment 4. "
                             "If provided, D.E.T. column is added to Table III. "
                             "Example: results/planning_time_comparison/det_for_tableIII.csv")
    # Shared planner params
    parser.add_argument("--num_grasps",      type=int,   default=200)
    parser.add_argument("--batch_size",      type=int,   default=1000)
    parser.add_argument("--iterations",      type=int,   default=20)
    parser.add_argument("--lr",              type=float, default=0.3)
    parser.add_argument("--noise_scale",     type=float, default=0.1)
    parser.add_argument("--output_dir",      default="results/extended_8object_tables")
    # Resume / filter options
    parser.add_argument("--resume",          action="store_true",
                        help="Skip already-completed rows read from partial CSVs.")
    parser.add_argument("--max_queries_per_proc", type=int, default=0,
                        help="Exit 75 after this many new Table I queries so a watchdog can resume.")
    parser.add_argument("--gpu_lim_mib", type=int, default=0,
                        help="Exit 75 when nvidia-smi memory.used reaches this limit.")
    parser.add_argument("--ram_min_avail_mib", type=int, default=0,
                        help="Exit 75 when /proc MemAvailable falls to this limit.")
    parser.add_argument("--summarize_only", action="store_true",
                        help="Rebuild Table I summary/tex from the existing per-pair CSV.")
    parser.add_argument("--only_objects",    default=None,
                        help="Comma-separated subset of objects to run, e.g. bottle,mug")
    parser.add_argument("--validator_verbose", action="store_true",
                        help="Print per-candidate / per-segment validator output.")
    parser.add_argument("--skip_unseen", action="store_true",
                        help="Skip the Table I Usn column.")
    parser.add_argument("--energy_prefilter", action="store_true",
                        help="Legacy behavior: pre-filter grasps by EBM energy sum < threshold "
                             "before running IK/collision hard-check. Default (unset) checks "
                             "every grasp in the candidate set with multi-IK + collision, "
                             "without any energy-based filtering or ranking.")
    parser.add_argument("--ebm", choices=["canonical", "nll"], default="canonical",
                        help="canonical=official path; nll=Table I e1c/e1b, Table III 10k-g20")
    parser.add_argument("--extra_one_step_dir", default=None,
                        help="Override the directory that holds {obj}_{gripper}_pose_pairs.pickle "
                             "for extra objects (Table I / II). Relative paths are resolved from "
                             "the script directory. Default: built-in extra_object_related/one_step_pairs.")
    parser.add_argument("--tableI_pair_dir", default=None,
                        help="If set, Table I loads {obj}_pose_pairs.pickle from this directory.")
    args = parser.parse_args()

    if not (args.run_table_I or args.run_table_II or args.run_table_III or args.summarize_only):
        parser.error("Specify at least one of --run_table_I, --run_table_II, --run_table_III")

    args.methods      = C.parse_comma_list(args.methods)
    args.ktop_list    = C.parse_comma_list(args.ktop_list, int)
    args.ktop_list_III = C.parse_comma_list(args.ktop_list_III, int)
    args.end_effectors = C.parse_comma_list(args.end_effectors)
    if args.only_objects:
        args._only_objects = set(C.parse_comma_list(args.only_objects))
    else:
        args._only_objects = None

    if args.extra_one_step_dir is not None:
        d = args.extra_one_step_dir
        if not os.path.isabs(d):
            d = os.path.join(_SCRIPT_DIR, d)
        C.EXTRA_ONE_STEP_DIR = d
        print(f"[INFO] extra_one_step_dir overridden: {C.EXTRA_ONE_STEP_DIR}")
    if args.tableI_pair_dir is not None:
        if not os.path.isabs(args.tableI_pair_dir):
            args.tableI_pair_dir = os.path.join(_SCRIPT_DIR, args.tableI_pair_dir)
        print(f"[INFO] tableI_pair_dir: {args.tableI_pair_dir}")

    obj_list_path   = os.path.join(_SCRIPT_DIR, args.object_list)
    args.output_dir = os.path.join(_SCRIPT_DIR, args.output_dir)
    C.ensure_dir(args.output_dir)
    print(f"[INFO] ebm={args.ebm} output={args.output_dir}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if getattr(args, "resume", False):
        print("[INFO] --resume active: already-done rows will be skipped.")
    if args._only_objects:
        print(f"[INFO] --only_objects: {args._only_objects}")

    missing_all = []

    def _filter_objects(obj_list):
        if args._only_objects:
            return [o for o in obj_list if o in args._only_objects]
        return obj_list

    def _summarize_table_I():
        partial_I = C.load_partial_csv(
            os.path.join(args.output_dir, "table_I_8objects_per_pair.csv"))
        if not partial_I:
            return
        per_pair_I = []
        for r in partial_I:
            per_pair_I.append({
                "object": r["object"], "method": r["method"],
                "pair_id": int(r["pair_id"]), "ktop": int(r["ktop"]),
                "num_candidates": int(r["num_candidates"]),
                "num_valid": int(r["num_valid"]),
                "sv": float(r["sv"]),
                "planning_time": float(r["planning_time"]),
            })
        all_objs = C.load_object_list(obj_list_path)
        all_avail, _ = C.preflight_check(all_objs, pose_pair_type="one_step")
        _save_table_I(per_pair_I, all_avail, args.ktop_list, args.methods, args.output_dir)

    if args.summarize_only:
        _summarize_table_I()
        return

    # ── Table I ──────────────────────────────────────────────────────────────
    if args.run_table_I:
        print("\n" + "=" * 60)
        print("Table I – One-step generation")
        print("=" * 60)
        avail, miss = C.preflight_check(
            C.load_object_list(obj_list_path), pose_pair_type="one_step")
        for m in miss:
            m["table"] = "I"
            missing_all.append(m)
        avail = _filter_objects(avail)
        for obj in avail:
            pose_pairs = _load_tableI_pairs(obj, args)
            _run_table_I_object(obj, pose_pairs, args, device)
        _summarize_table_I()

    # ── Table II ─────────────────────────────────────────────────────────────
    if args.run_table_II:
        print("\n" + "=" * 60)
        print("Table II – Cross-end-effector evaluation")
        print("=" * 60)
        avail, miss = [], []
        for obj in C.load_object_list(obj_list_path):
            if obj not in C.OBJECT_REGISTRY:
                miss.append({"table": "II", "object": obj,
                             "missing": "not_in_registry", "paths": ""})
                continue
            paths = C.get_object_paths(obj, pose_pair_type="one_step")
            if not os.path.exists(paths["mesh"]):
                miss.append({"table": "II", "object": obj,
                             "missing": "mesh", "paths": paths["mesh"]})
                continue
            avail.append(obj)
        missing_all.extend(miss)
        avail = _filter_objects(avail)
        miss_II = []
        for obj in avail:
            _, obj_miss = _run_table_II_object(obj, args, device)
            miss_II.extend(obj_miss)
        # Rebuild output from full partial CSV (includes previous runs)
        all_avail_II = [o for o in C.load_object_list(obj_list_path)
                        if o in C.OBJECT_REGISTRY]
        partial_II = C.load_partial_csv(
            os.path.join(args.output_dir, "table_II_8objects_cross_ee.csv"))
        if partial_II:
            per_pair_II = []
            for r in partial_II:
                per_pair_II.append({
                    "object": r["object"], "train_ee": r["train_ee"],
                    "test_ee": r["test_ee"], "ktop": int(r["ktop"]),
                    "sv": float(r["sv"]),
                    "num_valid": int(r["num_valid"]),
                    "num_total": int(r["num_total"]),
                    "planning_time_mean": float(r["planning_time_mean"]),
                    "planning_time_std": float(r["planning_time_std"]),
                })
            _save_table_II(per_pair_II, miss_II, all_avail_II,
                           args.end_effectors, args.output_dir)

    # ── Table III ─────────────────────────────────────────────────────────────
    if args.run_table_III:
        print("\n" + "=" * 60)
        print("Table III – Multi-step search")
        print("=" * 60)
        avail, miss = C.preflight_check(
            C.load_object_list(obj_list_path), pose_pair_type="multi_step")
        for m in miss:
            m["table"] = "III"
            missing_all.append(m)
        avail = _filter_objects(avail)
        for obj in avail:
            pose_pairs = C.load_pose_pairs(obj, pose_pair_type="multi_step")
            _run_table_III_object(obj, pose_pairs, args, device)
        # Rebuild from full partial CSV
        partial_III = C.load_partial_csv(
            os.path.join(args.output_dir, "table_III_8objects_per_pair.csv"))
        if partial_III:
            per_pair_III = []
            for r in partial_III:
                per_pair_III.append({
                    "object": r["object"], "ktop": int(r["ktop"]),
                    "pair_id": int(r["pair_id"]),
                    "threshold_success": int(r["threshold_success"]),
                    "hard_success": int(r["hard_success"]),
                    "sequence_length": int(r["sequence_length"]),
                    "planning_time": float(r["planning_time"]),
                    "n_found": int(r["n_found"]),
                })
            all_avail_III, _ = C.preflight_check(
                C.load_object_list(obj_list_path), pose_pair_type="multi_step")
            det_path = (os.path.join(_SCRIPT_DIR, args.det_summary)
                        if args.det_summary else None)
            _save_table_III(per_pair_III, all_avail_III, args.ktop_list_III,
                            args.output_dir, det_summary_path=det_path)

    if missing_all:
        C.save_csv(missing_all, ["table", "object", "missing", "paths"],
                   os.path.join(args.output_dir, "missing_resources.csv"))

    print(f"\n[DONE] Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
