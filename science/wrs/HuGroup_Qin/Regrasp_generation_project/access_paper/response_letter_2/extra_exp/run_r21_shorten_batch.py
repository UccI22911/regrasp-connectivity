#!/usr/bin/env python3
"""Revised R2-1: immutable query split, W/S starts, F/C/J0/J, independent calibration.

Use --stage manifest first to inspect inputs. No old result is overwritten.
A short debug run must use a separate run directory and is not a formal benchmark.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import gc
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "../../response_letter/extra_exp"))
import run_r21_same as Q
import run_r21_shorten_onestep as S
import r21_shorten_controlled as R

M = S.M
N_PAIRS = 10
N_SEED = 10
MAX_SPREAD_TRIALS = 100
OUT_DIR = HERE / "results/r21_shorten_controlled"


def se2_dist(x1, y1, t1, x2, y2, t2):
    delta = (t1 - t2 + np.pi) % (2 * np.pi) - np.pi
    return float(np.sqrt(((x1-x2)/0.025)**2 + ((y1-y2)/0.025)**2 + (delta/(np.pi/6))**2))


def n1_queries(obj):
    queries = Q.load_queries(obj, 10**9)
    if len({pid for pid, _ in queries}) != len(queries):
        raise ValueError("Duplicate query IDs in source; reconcile before splitting")
    return queries


def split_queries(queries, n_calibration=5, n_pairs=10, seed=42, offset=0):
    if offset<0 or offset+n_calibration+n_pairs>len(queries):
        raise ValueError('Not enough independent queries for the requested split')
    indices = np.random.default_rng(seed).permutation(len(queries))
    picked = [queries[int(i)] for i in indices[offset:offset+n_calibration+n_pairs]]
    return {"calibration": picked[:n_calibration], "test": picked[n_calibration:]}


def candidates(i, j, labels, planar, stable):
    hit = np.flatnonzero((labels & labels[i]).any(1) & (labels & labels[j]).any(1))
    return [{"node": int(nid), "x": float(planar[nid, 0]), "y": float(planar[nid, 1]),
             "th": float(planar[nid, 2]), "stable": int(stable[nid]),
             "g1_idx": np.flatnonzero(labels[nid] & labels[i]).tolist(),
             "g2_idx": np.flatnonzero(labels[nid] & labels[j]).tolist()}
            for nid in hit if nid not in (i, j)]


def plan_at(scene, item, obj, pair_id, group, max_time, events):
    """A node attempt may call several grasp-pair plans. Validate before retaining it."""
    ctx, modes = scene["ctx"], scene["modes"]
    pos, rot = M.world_of(np.array([item["stable"]]), np.array([item["x"]]),
                          np.array([item["y"]]), np.array([item["th"]]), modes)
    started = time.perf_counter()
    S.PAIR_ID = pair_id
    for g1 in sorted(item["g1_idx"]):
        for g2 in sorted(item["g2_idx"]):
            try:
                seed = S.plan_seed(ctx, [g1], [g2], pos[0], rot[0], max_time)
            finally:
                M.drop(ctx["robot"], M.jaw_width(ctx["grasp_list"]._grasp_list[g1], ctx["robot"], False))
            event = {"pair_id": pair_id, "group": group, "node": item["node"], "g1": g1, "g2": g2,
                     "planner_returned": seed is not None}
            if seed is None:
                events.append(event)
                continue
            sample = {**item, "object": obj, "pair_id": pair_id, "group": group,
                      "tag": f"{group}_n{item['node']}",
                      "start_id": f"{obj}_q{pair_id}_{group}_n{item['node']}", "seed": seed,
                      "planner_seed": 42 + pair_id}
            check = R.final_check(R.ControlledPose(scene, sample), scene)
            event.update(initial_exec=check["exec"], reason=check["reason"])
            events.append(event)
            if check["exec"]:
                sample.update(initial_check=check, initialize_seconds=time.perf_counter()-started)
                return sample
    return None


def collect_warm(cands, scene, obj, pair_id, n=10, max_time=60, max_trials=100, events=None):
    events = [] if events is None else events
    out, mode, trials = [], None, 0
    for item in sorted(cands, key=lambda c: c["node"]):
        if mode is not None and item["stable"] != mode:
            continue
        if trials >= max_trials or len(out) >= n:
            break
        trials += 1
        sample = plan_at(scene, item, obj, pair_id, "warm", max_time, events)
        if sample is not None:
            mode = item["stable"]
            out.append(sample)
    return out, trials


def collect_spread(cands, warm, scene, obj, pair_id, n=10, max_time=60, max_trials=100, events=None):
    events = [] if events is None else events
    if not warm:
        return [], 0
    taken = {w["node"] for w in warm}
    pool = [c for c in cands if c["stable"] == warm[0]["stable"] and c["node"] not in taken]
    anchors, out, trials = list(warm), [], 0
    while pool and len(out) < n and trials < max_trials:
        def key(item):
            distance = min(se2_dist(item["x"], item["y"], item["th"], a["x"], a["y"], a["th"]) for a in anchors)
            return -distance, item["node"]
        item = min(pool, key=key)
        pool.remove(item)
        trials += 1
        sample = plan_at(scene, item, obj, pair_id, "spread", max_time, events)
        if sample is not None:
            out.append(sample)
            anchors.append(sample)
    return out, trials


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_pickle(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as stream:
        pickle.dump(value, stream, protocol=pickle.HIGHEST_PROTOCOL)
    tmp.replace(path)


def make_manifest(obj, config, folder):
    path = folder / f"{obj}_manifest.json"
    inputs = S.L.nll_paths(obj)
    hashes = {key: {"path": inputs[key], "sha256": sha256(inputs[key])}
              for key in ("flat", "ckpt", "csv", "pairs_json")}
    split = split_queries(n1_queries(obj), config["n_calibration"], config["n_pairs"], config["seed"],config.get('query_offset',0))
    manifest = {"object": obj, "inputs": hashes,"query_offset":config.get('query_offset',0),
                "queries": {key: [{"pair_id": pid, **q} for pid, q in rows] for key, rows in split.items()},
                "requested": {"calibration": config["n_calibration"], "test": config["n_pairs"]}}
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise ValueError("Manifest/input hash mismatch; use a new run directory")
    else:
        R.dump_json(path, manifest)
    return manifest


def prepare(obj, manifest, config, folder):
    path = folder / f"{obj}_starts.pickle"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite prepared starts: {path}")
    labels, pos, rot, stable, _ = Q.load_nodes(obj)
    if labels.shape[1] != 20:
        raise ValueError("Expected exactly 20 grasp labels")
    _, fs_ref = M.C.setup_object_env(obj)
    planar = Q.planar_of(pos, rot, stable, fs_ref)
    partial_path = folder / f"{obj}_starts.partial.pickle"
    records = []
    if partial_path.exists():
        with open(partial_path, "rb") as stream:
            records = pickle.load(stream)
    done = {(r["split"], r["pair_id"]) for r in records}
    for split, queries in manifest["queries"].items():
        for q in queries:
            pair_id, i, j = int(q["pair_id"]), int(q["i"]), int(q["j"])
            if (split, pair_id) in done:
                continue
            pair = {"init_pos": pos[i], "init_rotmat": rot[i], "goal_pos": pos[j], "goal_rotmat": rot[j]}
            scene = R.make_scene(obj, pair, config["device"])
            events, calls = [], {"rrt": 0, "ik": 0}
            pp, robot = scene["ctx"]["pp"], scene["ctx"]["robot"]
            original_plan, original_ik = pp.rrtc_planner.plan, robot.ik
            def plan(*args, **kwargs):
                calls["rrt"] += 1
                return original_plan(*args, **kwargs)
            def ik(*args, **kwargs):
                calls["ik"] += 1
                return original_ik(*args, **kwargs)
            pp.rrtc_planner.plan, robot.ik = plan, ik
            started = time.perf_counter()
            cands = candidates(i, j, labels, planar, stable)
            n = 1 if split == "calibration" else config["n_starts"]
            warm, wt = collect_warm(cands, scene, obj, pair_id, n=n, max_time=config["max_time"],
                                    max_trials=config["max_trials"], events=events)
            spread, st = ([], 0) if split == "calibration" else collect_spread(
                cands, warm, scene, obj, pair_id, n=n, max_time=config["max_time"],
                max_trials=config["max_trials"], events=events)
            record = {"object": obj, "split": split, "pair_id": pair_id, "pair": pair,
                      "samples": warm + spread, "warm_trials": wt, "spread_trials": st,
                      "planner_calls": calls, "seconds": time.perf_counter() - started,
                      "status": "initialized" if warm else "initialization_failed"}
            records.append(record)
            write_pickle(partial_path, records)
            R.dump_json(folder / f"{obj}_{split}_q{pair_id}_initialization.json", {**record, "samples": [
                {k: v for k, v in sample.items() if k != "seed"} for sample in record["samples"]], "attempts": events})
            R.dump_json(folder / f"{obj}_geometry.json", {"proxy": "verifier_collision_boxes_sat_segment_mean_midpoints_margin1mm",
                        "object_spheres": scene["object_model"], "env_boxes": S.D.ENV_BOXES,
                        "robot_spheres": S.D.SPHERES, "W_PEN": 50, "W_LIM": 1,
                        "pen_normalization": "sum over checked pairs; mean over points and interval midpoints per segment",
                        "box_states":{str(jaw):{k:getattr(model,k) for k in ('centers','rotations','half','frames','pairs','external','inner','env')}
                                      for jaw,model in scene.get('collision_box_cache',{}).items()},
                        "strict_environment": True,
                        "support_contact_policy": "held object vs table top only; actual mesh lowest z >= -1mm; primitive padding ignored for this contact only",
                        "grasp_source_indices": scene["data_meta"]["grasp_source_indices"],
                        "grasp_features": scene["feat"]})
            pp.rrtc_planner.plan, robot.ik = original_plan, original_ik
            print(obj, split, pair_id, record["status"], len(warm), len(spread), flush=True)
            del scene, pp, robot, plan, ik
            gc.collect()
    write_pickle(path, records)
    partial_path.unlink(missing_ok=True)
    return records


def calibration(obj, records, config, folder):
    path = folder / f"{obj}_calibration.json"
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite calibration: {path}")
    values = []
    for record in records:
        if record["split"] != "calibration" or not record["samples"]:
            continue
        scene = R.make_scene(obj, record["pair"], config["device"])
        values.append(R.calibrate(scene, record["samples"][0]))
        del scene
        gc.collect()
    ratios = [row["ratio"] for row in values if row["valid"]]
    result = {"object": obj, "records": values, "valid_queries": len(ratios),
              "lambda_J": float(np.median(ratios)) if ratios else None}
    R.dump_json(path, result)
    if not ratios:
        raise RuntimeError(f"{obj}: calibration failed; see {path}. No test run was started.")
    return result


def test(obj, records, calibration_result, config, folder):
    weight = calibration_result.get("lambda_J")
    if weight is None or not np.isfinite(weight) or weight < 0:
        raise ValueError("No valid frozen calibration weight; test stage was not started")
    path = folder / f"{obj}_results.json"
    log_path = folder / f"{obj}_steps.jsonl"
    if path.exists():
        raise FileExistsError("Final results already exist; use summarize or a new run directory")
    checkpoint = folder / f"{obj}_results.partial.json"
    trajectories = folder / f"{obj}_trajectories"
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text())
    else:
        if log_path.exists() or trajectories.exists():
            raise FileExistsError("Uncommitted output without a checkpoint; use a new directory")
        state = {"rows": [], "completed_queries": [], "log_offset": 0}
        R.dump_json(checkpoint, state)
    trajectories.mkdir(exist_ok=True)
    rows = state["rows"]
    completed = set(state["completed_queries"])
    with open(log_path, "r+" if log_path.exists() else "x") as log:
        log.seek(state["log_offset"])
        log.truncate()
        for record in records:
            if record["split"] != "test" or record["pair_id"] in completed:
                continue
            if record["samples"]:
                scene = R.make_scene(obj, record["pair"], config["device"])
                rows.extend(R.optimize_groups(scene, record["samples"], calibration_result["lambda_J"],
                             steps=config["steps"], step_log=log, trajectory_dir=trajectories))
                del scene
                gc.collect()
            completed.add(record["pair_id"])
            log.flush()
            R.dump_json(checkpoint, {"rows": rows, "completed_queries": sorted(completed), "log_offset": log.tell()})
    if rows:
        csv_path = folder / f"{obj}_results.csv"
        csv_temp = csv_path.with_suffix(".csv.tmp")
        with open(csv_temp, "w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        csv_temp.replace(csv_path)
    R.dump_json(path, rows)
    checkpoint.unlink()
    summarize_object(obj, records, rows, folder)


def summarize_object(obj, records, rows, folder):
    R.dump_json(folder / f"{obj}_summary.json", {
        "initialization": [{k: r[k] for k in ("split", "pair_id", "status", "warm_trials", "spread_trials", "planner_calls", "seconds")}
                           for r in records], "results": R.summarize(rows)})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obj", nargs="+", default=["bottle", "cracker_box"])
    parser.add_argument("--stage", choices=["manifest", "prepare", "calibrate", "test", "summarize", "all"], default="all")
    parser.add_argument("--run_dir", type=Path)
    parser.add_argument("--n_pairs", type=int, default=10)
    parser.add_argument("--n_calibration", type=int, default=5)
    parser.add_argument("--n_starts", type=int, default=10)
    parser.add_argument("--max_trials", type=int, default=100)
    parser.add_argument("--max_time", type=float, default=60)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--query_offset",type=int,default=0)
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = parser.parse_args(argv)
    if args.device == "cuda" and not S.torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu")
    for name in ("n_pairs", "n_calibration", "n_starts", "max_trials"):
        if getattr(args, name) <= 0:
            parser.error(f"{name} must be positive")
    if args.steps < 0 or args.max_time <= 0:
        parser.error("steps must be nonnegative and max_time positive")
    folder = args.run_dir or OUT_DIR / dt.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    source_hashes = {name: sha256(HERE/name) for name in (
        "run_r21_shorten_batch.py", "run_r21_shorten_onestep.py", "r21_shorten_controlled.py", "nova2_diff.py","r21_collision_boxes.py")}
    if (folder/"config.json").exists():
        config = json.loads((folder/"config.json").read_text())
        if config["source_hashes"] != source_hashes:
            raise ValueError("Code changed since this run; start a new run directory")
        supplied = sys.argv[1:] if argv is None else argv
        for key in ("obj", "n_pairs", "n_calibration", "n_starts", "max_trials", "max_time", "steps", "seed", "device","query_offset"):
            if any(a == f"--{key}" or a.startswith(f"--{key}=") for a in supplied):
                if getattr(args, key) != config[key]:
                    parser.error(f"--{key} differs from the frozen run configuration")
    else:
        config = {k: getattr(args, k) for k in ("obj", "n_pairs", "n_calibration", "n_starts", "max_trials", "max_time", "steps", "seed", "device","query_offset")}
        config.update(protocol="r21_controlled_v2",weight_rule="grad_B_over_J0",pose_backtracking=8,source_hashes=source_hashes,
                      imported_modules={"wrs": sys.modules["wrs"].__file__, "lib": S.L.__file__})
        R.dump_json(folder/"config.json", config)
    print("Run directory:", folder, flush=True)
    # Stored configuration is authoritative when continuing another stage.
    for obj in config["obj"]:
        manifest = make_manifest(obj, config, folder)
        if args.stage == "manifest":
            continue
        start_path = folder/f"{obj}_starts.pickle"
        if args.stage in ("prepare", "all"):
            records = prepare(obj, manifest, config, folder)
        else:
            with open(start_path, "rb") as stream:
                records = pickle.load(stream)
        if args.stage in ("calibrate", "all"):
            cal = calibration(obj, records, config, folder)
        elif args.stage == "test":
            cal = json.loads((folder/f"{obj}_calibration.json").read_text())
        if args.stage in ("test", "all"):
            test(obj, records, cal, config, folder)
        elif args.stage == "summarize":
            summarize_object(obj, records, json.loads((folder/f"{obj}_results.json").read_text()), folder)


if __name__ == "__main__":
    main()
