"""
Experiment 4 – Discrete Baseline Search Time for Table III
===========================================================
Separates the discrete SE(2) grid-search baseline into two phases:

  Phase A – Graph build (offline, per object):
    Enumerate stable_placement × x × y × theta grid.  For each candidate
    pose compute and cache its IK+collision feasible-grasp set.
    → graph_build_time, graph_memory_mb, n_grid_nodes, …

  Phase B – Per-pair online search:
    1. endpoint_time  – compute fg_init, fg_goal via IK+collision, then look
                        up their adjacency sets from the prebuilt graph.
    2. search_time    – N=1 set-intersection; N=2..max_steps BFS.
    3. online_time    = endpoint_time + search_time   ← the fair comparison
                        with EBM planning time E.T.

D.S.T. (Discrete Search Time) = online_time (per pair, then averaged).
The legacy field `det_time` is kept as an alias for online_time so that
run_extended_8object_tables.py --det_summary continues to work.

EBM size metrics (param count, checkpoint MB) are recorded alongside each
object's graph metrics for a storage-footprint comparison.

Usage
-----
    # Multi-step (Table III)
    python run_planning_time_comparison.py \\
        --object_list configs/object_lists/objects_8.txt \\
        --pose_pair_type multi_step \\
        --num_pose_pairs 10 \\
        --max_steps 5 \\
        --grid_xy_resolution 0.01 \\
        --grid_theta_resolution_deg 60 \\
        --output_dir results/planning_time_comparison

    # One-step (Table I comparison)
    python run_planning_time_comparison.py \\
        --pose_pair_type one_step \\
        --num_pose_pairs 10 \\
        --max_steps 1 \\
        --output_dir results/planning_time_comparison_one_step

Output
------
    <output_dir>/
        discrete_graph_summary.csv    ← graph build metrics + EBM size, per object
        discrete_time_per_pair.csv    ← per-pair endpoint/search/online times
        discrete_time_summary.csv     ← per-object mean/std summary
        det_for_tableIII.csv          ← consumed by run_extended_8object_tables.py
        missing_resources.csv
"""

import argparse
import os
import pickle
import subprocess
import sys
import time

import numpy as np

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _SCRIPT_DIR)
import _common as C


_GRID_X_RANGE = (-0.45, 0.45)
_GRID_Y_RANGE = (0.10, 0.60)


# ===========================================================================
# Feasible-grasp computation (per pose)
# ===========================================================================

_MEM_DEBUG_COLLISION_EVERY = 0
_COLLISION_CHECK_COUNT = 0


def _rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) / 1024, 1)
    return -1.0


def _print_memory_debug(obj_name, cand_idx, candidate_fg, n_postings,
                        reasoner, t0):
    cc = reasoner._robot.cc
    print(
        f"  [{obj_name}] mem cand={cand_idx:,} "
        f"feasible_nodes={len(candidate_fg):,} postings={n_postings:,} "
        f"rss={_rss_mb():.1f}MB "
        f"cd_children={cc.cd_pdndp.getNumChildren()} "
        f"handler_entries={cc.cd_handler.getNumEntries()} "
        f"elapsed={time.time() - t0:.1f}s",
        flush=True,
    )


def _print_collision_memory_debug(reasoner):
    cc = reasoner._robot.cc
    print(
        f"  collision_checks={_COLLISION_CHECK_COUNT:,} "
        f"rss={_rss_mb():.1f}MB "
        f"cd_children={cc.cd_pdndp.getNumChildren()} "
        f"handler_entries={cc.cd_handler.getNumEntries()}",
        flush=True,
    )


def _compute_feasible_grasps(pos, rotmat, grasp_list, obj_cmodel, reasoner):
    """Return frozenset of grasp IDs that are IK+collision-free at (pos, rotmat)."""
    global _COLLISION_CHECK_COUNT
    obj_cmodel.pos    = pos
    obj_cmodel.rotmat = rotmat
    _ = obj_cmodel.cdprim

    feasible = []
    for gid, grasp in enumerate(grasp_list._grasp_list):
        grasp_pos_w    = rotmat @ grasp.ac_pos + pos
        grasp_rotmat_w = rotmat @ grasp.ac_rotmat
        ee_val = (float(grasp.ee_values)
                  if grasp.ee_values is not None else None)

        jnt_values = reasoner._robot.ik(grasp_pos_w, grasp_rotmat_w,
                                         option="multiple")
        if jnt_values is None or (hasattr(jnt_values, '__len__')
                                   and len(jnt_values) == 0):
            continue
        for jv in jnt_values:
            reasoner._robot.goto_given_conf(jnt_values=jv, ee_values=ee_val)
            reasoner._robot.cc.cd_handler.clearEntries()
            collided = reasoner._robot.is_collided()
            reasoner._robot.cc.cd_handler.clearEntries()
            _COLLISION_CHECK_COUNT += 1
            if (_MEM_DEBUG_COLLISION_EVERY > 0 and
                    _COLLISION_CHECK_COUNT % _MEM_DEBUG_COLLISION_EVERY == 0):
                _print_collision_memory_debug(reasoner)
            if not collided:
                feasible.append(gid)
                break
    return frozenset(feasible)


# ===========================================================================
# Graph memory estimator
# ===========================================================================

def _estimate_graph_memory_mb(candidate_fg, grasp_to_candidates):
    """Shallow recursive estimate of graph structure memory in MB.

    Uses sys.getsizeof on each dict and each contained frozenset/set,
    which captures the internal hash-table overhead of every container.
    """
    import sys as _sys
    total = _sys.getsizeof(candidate_fg) + _sys.getsizeof(grasp_to_candidates)
    for k, v in candidate_fg.items():
        total += _sys.getsizeof(k) + _sys.getsizeof(v)
    for k, v in grasp_to_candidates.items():
        total += _sys.getsizeof(k) + _sys.getsizeof(v)
    return round(total / 1e6, 3)


def _axis_count(length, resolution):
    return int(np.floor(length / resolution + 1e-8)) + 1


def _theta_count(args):
    return len(np.arange(0, 2 * np.pi - 1e-8,
                         np.radians(args.grid_theta_resolution_deg)))


def _candidate_count(n_stable, resolution, args):
    x_len = _GRID_X_RANGE[1] - _GRID_X_RANGE[0]
    y_len = _GRID_Y_RANGE[1] - _GRID_Y_RANGE[0]
    return (n_stable *
            _axis_count(x_len, resolution) *
            _axis_count(y_len, resolution) *
            _theta_count(args))


def _resolve_grid_xy_resolution(n_stable, args):
    target = getattr(args, "target_grid_nodes", 0)
    if target <= 0:
        return args.grid_xy_resolution

    x_len = _GRID_X_RANGE[1] - _GRID_X_RANGE[0]
    y_len = _GRID_Y_RANGE[1] - _GRID_Y_RANGE[0]
    n_theta = _theta_count(args)
    approx = np.sqrt((x_len * y_len * max(n_stable, 1) * n_theta) / target)
    approx = max(float(approx), 1e-4)

    best_res = approx
    best_count = _candidate_count(n_stable, best_res, args)
    best_key = (abs(best_count - target), best_count > target)
    for scale in np.linspace(0.25, 4.0, 3001):
        res = approx * float(scale)
        count = _candidate_count(n_stable, res, args)
        key = (abs(count - target), count > target)
        if key < best_key:
            best_res = res
            best_count = count
            best_key = key
    return best_res


def _grid_axes_for_fs(fs_ref, args):
    resolution = _resolve_grid_xy_resolution(len(fs_ref._poses), args)
    args._effective_grid_xy_resolution = resolution
    xs = np.arange(_GRID_X_RANGE[0], _GRID_X_RANGE[1] + 1e-8, resolution)
    ys = np.arange(_GRID_Y_RANGE[0], _GRID_Y_RANGE[1] + 1e-8, resolution)
    thetas = np.arange(0, 2 * np.pi - 1e-8,
                       np.radians(args.grid_theta_resolution_deg))
    return xs, ys, thetas, resolution


def _make_graph_metrics(candidate_fg, grasp_to_candidates, graph_build_time,
                        total_cand, n_stable, args):
    graph_memory_mb  = _estimate_graph_memory_mb(candidate_fg, grasp_to_candidates)
    n_grid_nodes     = total_cand
    n_feasible_nodes = len(candidate_fg)
    n_empty_nodes    = n_grid_nodes - n_feasible_nodes
    n_grasp_postings = sum(len(fg) for fg in candidate_fg.values())
    mean_fg = (round(n_grasp_postings / n_feasible_nodes, 2)
               if n_feasible_nodes > 0 else 0.0)

    return {
        "graph_build_time":              round(graph_build_time, 3),
        "graph_memory_mb":               graph_memory_mb,
        "n_grid_nodes":                  n_grid_nodes,
        "n_feasible_nodes":              n_feasible_nodes,
        "n_empty_nodes":                 n_empty_nodes,
        "n_grasp_postings":              n_grasp_postings,
        "mean_feasible_grasps_per_node": mean_fg,
        "n_stable_poses":                n_stable,
        "grid_xy_resolution":            getattr(args, "_effective_grid_xy_resolution",
                                                args.grid_xy_resolution),
        "grid_theta_resolution_deg":     args.grid_theta_resolution_deg,
    }


# ===========================================================================
# Object-level graph construction  (Phase A – offline)
# ===========================================================================

def build_discrete_graph_for_object(obj_name, grasp_list, obj_cmodel,
                                     fs_ref, reasoner, args):
    """Build the full discrete feasibility graph for one object.

    Enumerates stable_poses × x-grid × y-grid × theta-grid.
    For each candidate pose the IK+collision feasible-grasp set is computed
    and indexed into two dicts:
        candidate_fg        : {cand_idx → tuple of gids}
        grasp_to_candidates : {gid      → tuple of cand_idx}

    Returns
    -------
    candidate_fg, grasp_to_candidates, metrics_dict
    """
    import wrs.basis.robot_math as rm

    stable_poses = fs_ref._poses
    xs, ys, thetas, xy_resolution = _grid_axes_for_fs(fs_ref, args)

    candidate_fg        = {}
    grasp_to_candidates = {}

    n_stable   = len(stable_poses)
    total_cand = n_stable * len(xs) * len(ys) * len(thetas)
    chunk_start = max(0, getattr(args, "graph_chunk_start", 0))
    chunk_size = max(0, getattr(args, "graph_chunk_size", 0))
    chunk_end = min(total_cand, chunk_start + chunk_size) if chunk_size else total_cand
    print(f"  [{obj_name}] Building graph: "
          f"{n_stable} stable × {len(xs)}x × {len(ys)}y × {len(thetas)}θ "
          f"= {total_cand:,} candidates ...", flush=True)
    if args.target_grid_nodes > 0:
        print(f"  [{obj_name}] Auto xy resolution: "
              f"{xy_resolution:.5f}m for target "
              f"{args.target_grid_nodes:,} candidates", flush=True)
    if chunk_size:
        print(f"  [{obj_name}] Chunk candidates: "
              f"{chunk_start:,} - {chunk_end - 1:,}", flush=True)

    t0 = time.time()
    cand_idx = 0
    n_postings = 0
    if args.mem_debug_every > 0:
        _print_memory_debug(obj_name, cand_idx, candidate_fg,
                            n_postings, reasoner, t0)
    stop_build = False
    for base_pos, base_rotmat in stable_poses:
        for x in xs:
            for y in ys:
                for theta in thetas:
                    if cand_idx >= chunk_end:
                        stop_build = True
                        break
                    if cand_idx < chunk_start:
                        cand_idx += 1
                        continue
                    world_rotmat = rm.rotmat_from_euler(0, 0, theta) @ base_rotmat
                    world_pos    = np.array([x, y, base_pos[2]])

                    fg_c = _compute_feasible_grasps(
                        world_pos, world_rotmat, grasp_list, obj_cmodel, reasoner)
                    if fg_c:
                        candidate_fg[cand_idx] = tuple(fg_c)

                        for gid in fg_c:
                            grasp_to_candidates.setdefault(gid, set()).add(cand_idx)
                        n_postings += len(fg_c)
                    cand_idx += 1
                    if (args.mem_debug_every > 0 and
                            cand_idx % args.mem_debug_every == 0):
                        _print_memory_debug(obj_name, cand_idx, candidate_fg,
                                            n_postings, reasoner, t0)
                if stop_build:
                    break
            if stop_build:
                break
        if stop_build:
            break

    for gid, candidates in list(grasp_to_candidates.items()):
        grasp_to_candidates[gid] = tuple(candidates)
    C.release_memory()
    if args.mem_debug_every > 0:
        _print_memory_debug(obj_name, cand_idx, candidate_fg,
                            n_postings, reasoner, t0)

    graph_build_time = time.time() - t0
    metrics = _make_graph_metrics(candidate_fg, grasp_to_candidates,
                                  graph_build_time, total_cand,
                                  n_stable, args)
    print(f"  [{obj_name}] Graph built in {graph_build_time:.1f}s: "
          f"{metrics['n_grid_nodes']:,} nodes "
          f"({metrics['n_feasible_nodes']:,} feasible), "
          f"{metrics['n_grasp_postings']:,} postings, "
          f"{metrics['graph_memory_mb']:.2f} MB")
    return candidate_fg, grasp_to_candidates, metrics


def _total_candidates_for_fs(fs_ref, args):
    xs, ys, thetas, _ = _grid_axes_for_fs(fs_ref, args)
    return len(fs_ref._poses) * len(xs) * len(ys) * len(thetas)


def _run_graph_chunk_worker(args):
    obj_name = args.graph_chunk_object
    grasp_list = C.load_plan_grasp_candidates(
        obj_name, top_n=args.num_grasps, grasp_role="table_III"
    )
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    obj_cmodel.attach_cdprim_to(robot_s.cc.cd_pdndp)

    candidate_fg, grasp_to_candidates, metrics = build_discrete_graph_for_object(
        obj_name, grasp_list, obj_cmodel, fs_ref, reasoner, args)

    obj_cmodel.detach_cdprim()
    C.cleanup(robot_s, reasoner, obj_cmodel, fs_ref, grasp_list)
    C.ensure_dir(os.path.dirname(os.path.abspath(args.graph_chunk_output)))
    with open(args.graph_chunk_output, "wb") as f:
        pickle.dump({
            "candidate_fg": candidate_fg,
            "grasp_to_candidates": grasp_to_candidates,
            "metrics": metrics,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)


def build_discrete_graph_for_object_chunked(obj_name, fs_ref, args):
    total_cand = _total_candidates_for_fs(fs_ref, args)
    chunk_size = args.graph_build_chunk_size
    n_chunks = (total_cand + chunk_size - 1) // chunk_size
    chunk_dir = os.path.join(
        args.output_dir,
        "_graph_chunks",
        f"{obj_name}_{args.pose_pair_type}_{os.getpid()}",
    )
    C.ensure_dir(chunk_dir)

    print(f"  [{obj_name}] Chunked graph build: "
          f"{total_cand:,} candidates, {chunk_size} per chunk, "
          f"{n_chunks} chunks", flush=True)

    t0 = time.time()
    candidate_fg = {}
    grasp_to_candidates = {}
    script_path = os.path.abspath(__file__)

    for chunk_idx in range(n_chunks):
        chunk_start = chunk_idx * chunk_size
        current_chunk_size = min(chunk_size, total_cand - chunk_start)
        chunk_output = os.path.join(chunk_dir, f"chunk_{chunk_idx:05d}.pickle")
        cmd = [
            sys.executable, script_path,
            "--pose_pair_type", args.pose_pair_type,
            "--num_grasps", str(args.num_grasps),
            "--grid_xy_resolution", str(args.grid_xy_resolution),
            "--target_grid_nodes", str(args.target_grid_nodes),
            "--grid_theta_resolution_deg", str(args.grid_theta_resolution_deg),
            "--output_dir", args.output_dir,
            "--graph_chunk_worker",
            "--graph_chunk_object", obj_name,
            "--graph_chunk_start", str(chunk_start),
            "--graph_chunk_size", str(current_chunk_size),
            "--graph_chunk_output", chunk_output,
        ]
        if args.mem_debug_every:
            cmd.extend(["--mem_debug_every", str(args.mem_debug_every)])
        if args.mem_debug_collision_every:
            cmd.extend(["--mem_debug_collision_every",
                        str(args.mem_debug_collision_every)])

        print(f"  [{obj_name}] Build chunk {chunk_idx + 1}/{n_chunks}: "
              f"{chunk_start:,} - {chunk_start + current_chunk_size - 1:,}",
              flush=True)
        subprocess.run(cmd, check=True)

        with open(chunk_output, "rb") as f:
            chunk_data = pickle.load(f)
        candidate_fg.update(chunk_data["candidate_fg"])
        for gid, cands in chunk_data["grasp_to_candidates"].items():
            grasp_to_candidates.setdefault(gid, []).extend(cands)
        os.remove(chunk_output)
        C.release_memory()

    for gid, cands in list(grasp_to_candidates.items()):
        grasp_to_candidates[gid] = tuple(cands)
    os.rmdir(chunk_dir)

    graph_build_time = time.time() - t0
    metrics = _make_graph_metrics(candidate_fg, grasp_to_candidates,
                                  graph_build_time, total_cand,
                                  len(fs_ref._poses), args)
    print(f"  [{obj_name}] Chunked graph built in {graph_build_time:.1f}s: "
          f"{metrics['n_grid_nodes']:,} nodes "
          f"({metrics['n_feasible_nodes']:,} feasible), "
          f"{metrics['n_grasp_postings']:,} postings, "
          f"{metrics['graph_memory_mb']:.2f} MB", flush=True)
    return candidate_fg, grasp_to_candidates, metrics


def _graph_cache_path(obj_name, fs_ref, args):
    cache_dir = args.graph_cache_dir
    if not os.path.isabs(cache_dir):
        cache_dir = os.path.join(_SCRIPT_DIR, cache_dir)
    theta = f"{args.grid_theta_resolution_deg:g}".replace(".", "p")
    if args.target_grid_nodes > 0:
        grid_key = f"target{args.target_grid_nodes}"
    else:
        grid_key = f"xy{args.grid_xy_resolution:.6g}".replace(".", "p")
    # Include grasp-sample tag so FPS/shuffle pools never reuse first-N caches.
    gtag = C.plan_grasp_cache_tag(args.num_grasps)
    fname = (
        f"{obj_name}_{gtag}_{grid_key}_theta{theta}"
        f"_stable{len(fs_ref._poses)}_v2.pickle"
    )
    return os.path.join(cache_dir, fname)


def _load_graph_cache(obj_name, fs_ref, args):
    """Load exact-key cache only (stable-count must match EBM training)."""
    if args.no_graph_cache:
        return None
    path = _graph_cache_path(obj_name, fs_ref, args)
    if not os.path.exists(path):
        return None
    print(f"  [{obj_name}] Loading cached graph: {path}", flush=True)
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["candidate_fg"], data["grasp_to_candidates"], data["metrics"]


def _save_graph_cache(obj_name, fs_ref, candidate_fg, grasp_to_candidates,
                      metrics, args):
    if args.no_graph_cache:
        return
    path = _graph_cache_path(obj_name, fs_ref, args)
    C.ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "wb") as f:
        pickle.dump({
            "object": obj_name,
            "candidate_fg": candidate_fg,
            "grasp_to_candidates": grasp_to_candidates,
            "metrics": metrics,
        }, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"  [{obj_name}] Saved graph cache: {path}", flush=True)


# ===========================================================================
# Per-pair search using prebuilt graph  (Phase B – online)
# ===========================================================================

def _search_pair_with_graph(pair_idx, pair, candidate_fg, grasp_to_candidates,
                             grasp_list, obj_cmodel, reasoner, args):
    """Search for a solution using the prebuilt graph.

    Returns dict with:
      endpoint_time, search_time, online_time,
      success, N, visited_nodes,
      det_time (= online_time, backward compat),
      n_nodes_checked (= visited_nodes, backward compat).
    """
    init_pos, init_rotmat = pair["init_pos"], pair["init_rotmat"]
    goal_pos, goal_rotmat = pair["goal_pos"], pair["goal_rotmat"]

    # ---- endpoint phase: fg for init/goal + adjacency look-up ---------------
    t_ep = time.time()
    fg_init = _compute_feasible_grasps(
        init_pos, init_rotmat, grasp_list, obj_cmodel, reasoner)
    fg_goal = _compute_feasible_grasps(
        goal_pos, goal_rotmat, grasp_list, obj_cmodel, reasoner)

    empty_candidates = ()
    init_adj = set()
    for gid in fg_init:
        init_adj.update(grasp_to_candidates.get(gid, empty_candidates))
    goal_adj = set()
    for gid in fg_goal:
        goal_adj.update(grasp_to_candidates.get(gid, empty_candidates))

    endpoint_time = time.time() - t_ep

    # ---- search phase --------------------------------------------------------
    t_srch = time.time()
    visited_nodes = len(init_adj) + len(goal_adj)

    # N=1: any candidate shared by init_adj and goal_adj
    if not init_adj.isdisjoint(goal_adj):
        search_time = time.time() - t_srch
        online_time = endpoint_time + search_time
        print(f"      pair {pair_idx:02d} N=1 ✓  "
              f"ep={endpoint_time:.3f}s  search={search_time:.4f}s  "
              f"online={online_time:.3f}s")
        return _make_result(True, 1, endpoint_time, search_time,
                            online_time, visited_nodes)

    # N=2..max_steps: BFS from init_adj toward goal_adj
    frontier = init_adj
    visited  = set(init_adj)
    for N in range(2, args.max_steps + 1):
        next_frontier = set()
        for c1 in frontier:
            for gid in candidate_fg[c1]:
                for c2 in grasp_to_candidates.get(gid, empty_candidates):
                    if c2 not in visited:
                        next_frontier.add(c2)
                        visited_nodes += 1
                        if c2 in goal_adj:
                            search_time = time.time() - t_srch
                            online_time = endpoint_time + search_time
                            print(f"      pair {pair_idx:02d} N={N} ✓  "
                                  f"ep={endpoint_time:.3f}s  "
                                  f"search={search_time:.4f}s  "
                                  f"online={online_time:.3f}s")
                            return _make_result(True, N, endpoint_time,
                                                search_time, online_time,
                                                visited_nodes)
        if not next_frontier:
            break
        visited  |= next_frontier
        frontier  = next_frontier

    search_time = time.time() - t_srch
    online_time = endpoint_time + search_time
    print(f"      pair {pair_idx:02d} FAILED  "
          f"ep={endpoint_time:.3f}s  search={search_time:.4f}s  "
          f"online={online_time:.3f}s  visited={visited_nodes}")
    return _make_result(False, args.max_steps + 1, endpoint_time,
                        search_time, online_time, visited_nodes)


def _make_result(success, N, endpoint_time, search_time, online_time,
                 visited_nodes):
    return {
        "success":         success,
        "N":               N,
        "endpoint_time":   round(endpoint_time, 4),
        "search_time":     round(search_time, 4),
        "online_time":     round(online_time, 4),
        "visited_nodes":   visited_nodes,
        "det_time":        round(online_time, 4),     # backward compat
        "n_nodes_checked": visited_nodes,              # backward compat
    }


# ===========================================================================
# Per-object driver
# ===========================================================================

_GRAPH_FIELDS = [
    "object", "pose_pair_type",
    "graph_build_time", "graph_memory_mb",
    "n_grid_nodes", "n_feasible_nodes", "n_empty_nodes",
    "n_grasp_postings", "mean_feasible_grasps_per_node",
    "n_stable_poses", "grid_xy_resolution", "grid_theta_resolution_deg",
    "ebm_num_params", "ebm_param_memory_mb", "ebm_checkpoint_mb",
]

_DET_FIELDS = [
    "object", "pose_pair_type", "pair_id", "success", "N",
    "endpoint_time", "search_time", "online_time", "visited_nodes",
    "det_time", "n_nodes_checked",
]


def _run_discrete_det_object(obj_name, pose_pairs, args):
    """Build graph once, then run per-pair search.

    Returns (pair_rows, graph_row).
    """
    partial_path = os.path.join(args.output_dir, "discrete_time_per_pair.csv")
    done = {(r["object"], str(r["pair_id"]))
            for r in C.load_partial_csv(partial_path)}

    grasp_list = C.load_plan_grasp_candidates(
        obj_name, top_n=args.num_grasps, grasp_role="table_III"
    )
    obj_cmodel, fs_ref = C.setup_object_env(obj_name)
    robot_s, reasoner  = C.setup_robot_and_reasoner(grasp_list)
    obj_cmodel.attach_cdprim_to(robot_s.cc.cd_pdndp)

    # EBM size info
    model_path = C.get_object_paths(obj_name)["model"]
    ebm_info   = C.get_ebm_size_info(model_path)

    cached_graph = _load_graph_cache(obj_name, fs_ref, args)
    if cached_graph is not None:
        candidate_fg, grasp_to_candidates, graph_metrics = cached_graph
    else:
        # Phase A: build graph (always timed fresh when cache is absent)
        if args.graph_build_chunk_size > 0:
            candidate_fg, grasp_to_candidates, graph_metrics = \
                build_discrete_graph_for_object_chunked(obj_name, fs_ref, args)
        else:
            candidate_fg, grasp_to_candidates, graph_metrics = \
                build_discrete_graph_for_object(
                    obj_name, grasp_list, obj_cmodel, fs_ref, reasoner, args)
        _save_graph_cache(obj_name, fs_ref, candidate_fg, grasp_to_candidates,
                          graph_metrics, args)

    graph_row = {
        "object":         obj_name,
        "pose_pair_type": args.pose_pair_type,
        **graph_metrics,
        **ebm_info,
    }

    if args.build_graph_only:
        del candidate_fg, grasp_to_candidates
        obj_cmodel.detach_cdprim()
        C.cleanup(robot_s, reasoner, obj_cmodel, fs_ref, grasp_list)
        return [], graph_row

    # Phase B: per-pair search
    pair_rows = []
    for pair_idx, pair in enumerate(pose_pairs[: args.num_pose_pairs]):
        if (obj_name, str(pair_idx)) in done:
            print(f"  [{obj_name}] pair {pair_idx:02d} already done – skip")
            continue
        print(f"  [{obj_name}] pair {pair_idx:02d}/{args.num_pose_pairs-1} ...")
        res = _search_pair_with_graph(
            pair_idx, pair, candidate_fg, grasp_to_candidates,
            grasp_list, obj_cmodel, reasoner, args)
        row = {
            "object":          obj_name,
            "pose_pair_type":  args.pose_pair_type,
            "pair_id":         pair_idx,
            "success":         int(res["success"]),
            "N":               res["N"],
            "endpoint_time":   res["endpoint_time"],
            "search_time":     res["search_time"],
            "online_time":     res["online_time"],
            "visited_nodes":   res["visited_nodes"],
            "det_time":        res["det_time"],
            "n_nodes_checked": res["n_nodes_checked"],
        }
        pair_rows.append(row)
        C.append_csv_row(row, _DET_FIELDS, partial_path)
        C.release_memory()

    del candidate_fg, grasp_to_candidates
    obj_cmodel.detach_cdprim()
    C.cleanup(robot_s, reasoner, obj_cmodel, fs_ref, grasp_list)
    return pair_rows, graph_row


# ===========================================================================
# Output helpers
# ===========================================================================

def _save_graph_summary(graph_rows, output_dir):
    graph_summary_path = os.path.join(output_dir, "discrete_graph_summary.csv")
    merged_graph_rows = C.load_partial_csv(graph_summary_path)
    new_keys = {(r["object"], r.get("pose_pair_type", "")) for r in graph_rows}
    merged_graph_rows = [
        r for r in merged_graph_rows
        if (r["object"], r.get("pose_pair_type", "")) not in new_keys
    ]
    merged_graph_rows.extend(graph_rows)
    C.save_csv(merged_graph_rows, _GRAPH_FIELDS, graph_summary_path)
    return merged_graph_rows


def _save_det_outputs(per_pair_rows, graph_rows, available, output_dir):
    """Save all D.E.T. / D.S.T. CSVs."""

    # discrete_time_per_pair.csv
    C.save_csv(per_pair_rows, _DET_FIELDS,
               os.path.join(output_dir, "discrete_time_per_pair.csv"))

    # discrete_graph_summary.csv
    merged_graph_rows = _save_graph_summary(graph_rows, output_dir)

    # discrete_time_summary.csv + det_for_tableIII.csv
    summary      = []
    det_tableIII = []
    for obj in available:
        subset = [r for r in per_pair_rows if r["object"] == obj]
        if not subset:
            continue
        online_times = [r["online_time"]   for r in subset]
        search_times = [r["search_time"]   for r in subset]
        ep_times     = [r["endpoint_time"] for r in subset]
        successes    = [r["success"]       for r in subset]
        online_mean  = round(float(np.mean(online_times)), 4)
        search_mean  = round(float(np.mean(search_times)), 4)

        gm = next((g for g in merged_graph_rows if g["object"] == obj), {})

        summary.append({
            "object":               obj,
            "pose_pair_type":       subset[0].get("pose_pair_type", ""),
            "online_time_mean":     online_mean,
            "online_time_std":      round(float(np.std(online_times)), 4),
            "search_time_mean":     search_mean,
            "search_time_std":      round(float(np.std(search_times)), 4),
            "endpoint_time_mean":   round(float(np.mean(ep_times)), 4),
            "endpoint_time_std":    round(float(np.std(ep_times)), 4),
            "success_rate":         round(float(np.mean(successes)) * 100, 1),
            "num_pairs":            len(subset),
            "det_mean":             online_mean,   # backward compat
            "det_std":              round(float(np.std(online_times)), 4),
        })

        det_tableIII.append({
            "object":                obj,
            "pose_pair_type":        subset[0].get("pose_pair_type", ""),
            "discrete_online_time":  online_mean,
            "discrete_search_time":  search_mean,
            "graph_build_time":      gm.get("graph_build_time", ""),
            "graph_memory_mb":       gm.get("graph_memory_mb", ""),
            "n_grid_nodes":          gm.get("n_grid_nodes", ""),
            "n_feasible_nodes":      gm.get("n_feasible_nodes", ""),
            "det":                   online_mean,   # backward compat
        })

        print(f"  [{obj}] D.S.T. (online) = {online_mean:.4f} s  "
              f"search = {search_mean:.4f} s  "
              f"success = {float(np.mean(successes))*100:.1f}%")

    C.save_csv(summary,
               ["object", "pose_pair_type",
                "online_time_mean", "online_time_std",
                "search_time_mean", "search_time_std",
                "endpoint_time_mean", "endpoint_time_std",
                "success_rate", "num_pairs",
                "det_mean", "det_std"],
               os.path.join(output_dir, "discrete_time_summary.csv"))

    C.save_csv(det_tableIII,
               ["object", "pose_pair_type",
                "discrete_online_time", "discrete_search_time",
                "graph_build_time", "graph_memory_mb",
                "n_grid_nodes", "n_feasible_nodes", "det"],
               os.path.join(output_dir, "det_for_tableIII.csv"))


# ===========================================================================
# Main
# ===========================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Experiment 4 – Discrete baseline: graph build + per-pair search")
    parser.add_argument("--object_list",
                        default="configs/object_lists/objects_8.txt")
    parser.add_argument("--pose_pair_type", default="multi_step",
                        choices=["one_step", "multi_step"])
    parser.add_argument("--num_pose_pairs",    type=int, default=10)
    parser.add_argument("--num_grasps",        type=int, default=200)
    parser.add_argument("--max_steps",         type=int, default=5)
    parser.add_argument("--grid_xy_resolution", type=float, default=0.01)
    parser.add_argument("--target_grid_nodes", type=int, default=0,
                        help="Auto-set xy resolution so each object has about this many grid poses.")
    parser.add_argument("--grid_theta_resolution_deg", type=float, default=60.0)
    parser.add_argument("--output_dir",
                        default="results/planning_time_comparison")
    parser.add_argument("--resume", action="store_true",
                        help="Already-done pairs (by object+pair_id) are skipped.")
    parser.add_argument("--only_objects", default=None,
                        help="Comma-separated subset, e.g. bottle,mug")
    parser.add_argument("--graph_build_chunk_size", type=int, default=500,
                        help="Build graph in subprocess chunks; 0 disables chunks.")
    parser.add_argument("--graph_cache_dir",
                        default="results/discrete_graph_cache",
                        help="Directory for per-object cached discrete graphs.")
    parser.add_argument("--no_graph_cache", action="store_true",
                        help="Disable loading/saving per-object graph cache.")
    parser.add_argument("--build_graph_only", action="store_true",
                        help="Build/cache the discrete graph and skip pair search.")
    parser.add_argument("--graph_chunk_worker", action="store_true",
                        help=argparse.SUPPRESS)
    parser.add_argument("--graph_chunk_object", default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--graph_chunk_start", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--graph_chunk_size", type=int, default=0,
                        help=argparse.SUPPRESS)
    parser.add_argument("--graph_chunk_output", default=None,
                        help=argparse.SUPPRESS)
    parser.add_argument("--mem_debug_every", type=int, default=0,
                        help="Print RSS and collision-tree stats every N candidates.")
    parser.add_argument("--mem_debug_collision_every", type=int, default=0,
                        help="Print RSS every N collision checks.")
    args = parser.parse_args()
    global _MEM_DEBUG_COLLISION_EVERY, _COLLISION_CHECK_COUNT
    _MEM_DEBUG_COLLISION_EVERY = args.mem_debug_collision_every
    _COLLISION_CHECK_COUNT = 0
    if args.graph_chunk_worker:
        _run_graph_chunk_worker(args)
        return
    args._only_objects = (set(C.parse_comma_list(args.only_objects))
                          if args.only_objects else None)

    obj_list_path   = os.path.join(_SCRIPT_DIR, args.object_list)
    args.output_dir = os.path.join(_SCRIPT_DIR, args.output_dir)
    C.ensure_dir(args.output_dir)

    object_list = C.load_object_list(obj_list_path)
    available, missing_summary = C.preflight_check(
        object_list, pose_pair_type=args.pose_pair_type)
    run_objects = ([o for o in available if o in args._only_objects]
                   if args._only_objects else available)
    if missing_summary:
        C.save_csv(missing_summary, ["object", "missing", "paths"],
                   os.path.join(args.output_dir, "missing_resources.csv"))
    if not run_objects:
        print("[ERROR] No objects available. Exiting.")
        return

    print(f"\nObjects: {run_objects}")
    if args._only_objects:
        print(f"Only objects: {sorted(args._only_objects)}")
    print(f"Pose-pair type: {args.pose_pair_type}")
    print(f"Pairs per object: {args.num_pose_pairs}")
    print(f"Max steps N: {args.max_steps}")
    if args.target_grid_nodes > 0:
        print(f"Grid: auto xy resolution for ~{args.target_grid_nodes:,} "
              f"candidates/object  theta={args.grid_theta_resolution_deg}°\n")
    else:
        n_cand_per_stable = (
            _axis_count(_GRID_X_RANGE[1] - _GRID_X_RANGE[0],
                        args.grid_xy_resolution) *
            _axis_count(_GRID_Y_RANGE[1] - _GRID_Y_RANGE[0],
                        args.grid_xy_resolution) *
            _theta_count(args)
        )
        print(f"Grid: xy={args.grid_xy_resolution}m  "
              f"theta={args.grid_theta_resolution_deg}°  "
              f"~{n_cand_per_stable}×n_stable candidates per object\n")

    all_pair_rows  = []
    all_graph_rows = []
    for obj in run_objects:
        print(f"\n{'='*60}")
        print(f"  Object: {obj}")
        print(f"{'='*60}")
        pose_pairs = [] if args.build_graph_only else C.load_pose_pairs(
            obj, pose_pair_type=args.pose_pair_type)
        pair_rows, graph_row = _run_discrete_det_object(obj, pose_pairs, args)
        all_pair_rows.extend(pair_rows)
        all_graph_rows.append(graph_row)
        C.release_memory()

    if args.build_graph_only:
        _save_graph_summary(all_graph_rows, args.output_dir)
        print(f"\n[DONE] Graph cache saved to {args.graph_cache_dir}")
        return

    # Reload full partial CSV (includes pairs done in previous runs)
    partial_path = os.path.join(args.output_dir, "discrete_time_per_pair.csv")
    loaded = C.load_partial_csv(partial_path)
    if loaded:
        all_pair_rows = [{
            **r,
            "pair_id":        int(r["pair_id"]),
            "success":        int(r["success"]),
            "N":              int(r["N"]),
            "endpoint_time":  float(r.get("endpoint_time",
                                           r.get("det_time", 0))),
            "search_time":    float(r.get("search_time", 0)),
            "online_time":    float(r.get("online_time",
                                           r.get("det_time", 0))),
            "visited_nodes":  int(r.get("visited_nodes",
                                         r.get("n_nodes_checked", 0))),
            "det_time":       float(r.get("det_time",
                                           r.get("online_time", 0))),
            "n_nodes_checked": int(r.get("n_nodes_checked",
                                          r.get("visited_nodes", 0))),
        } for r in loaded]

    _save_det_outputs(all_pair_rows, all_graph_rows, available, args.output_dir)
    print(f"\n[DONE] Results saved to {args.output_dir}")
    print(f"  det_for_tableIII.csv → pass to run_extended_8object_tables.py "
          f"via --det_summary")


if __name__ == "__main__":
    main()
