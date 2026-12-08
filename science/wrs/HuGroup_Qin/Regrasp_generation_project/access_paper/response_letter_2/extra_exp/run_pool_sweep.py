#!/usr/bin/env python3
"""R2-4 + R3-6: multi-step coverage at grasp pools 20 and 100.

One 200-grasp model. Pools are nested FPS subsets of the same 200 grasps
used by the cached 20k-node graph. Queries are fixed at m=100: both ends
have a feasible grasp and no direct shared grasp. m=20 uses the same queries.

S.H.(r) is analytical IK of the energy-returned sequence.
D.H. is a path on the sliced graph with 1..N_max intermediates.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROJ = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXTRA = os.path.join(PROJ, "extra_experimenets")
PLANNER = os.path.join(PROJ, "experiments", "exp2_transfer_pose", "mid_pose_traj_opt")
WRS_ROOT = "/home/lqin/Desktop/wrs"
for _p in (WRS_ROOT, EXTRA, PLANNER):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import _common as C
import wrs.basis.robot_math as rm

OBJS = [
    "bottle", "mug", "bunny_lowpoly", "big_screwer",
    "chips_can", "power_drill", "pitcher", "cracker_box",
]
POOLS = (20, 100)
N_PAIRS = 200
N_MAX = 5
K_TOP = 50
K_OPT = 10
BATCH = 1000
LR = 0.3
NOISE = 0.1
SEED = 42
X0, X1 = -0.45, 0.45
Y0, Y1 = 0.10, 0.60
WORK = [[X0, X1], [Y0, Y1], [0.0, 2 * np.pi]]
GRAPH_DIR = os.path.join(EXTRA, "results", "discrete_graph_cache")
OUT_ROOT = os.path.join(HERE, "results", "pool_sweep_v2")


def graph_path(obj):
    if obj == "pitcher":
        # The cache in discrete_graph_cache was built with 4 stables.
        # The EBM and current placements use 6, so use that 20k-node graph.
        return os.path.join(
            EXTRA, "results", "discrete_graph_cache_datascale",
            "pitcher_g200_target20000_theta60_stable6_v2.pickle",
        )
    # Use EXPECTED_N_STABLE to pick the correct stable count for each object.
    import _common as _C2
    n_stable = _C2.EXPECTED_N_STABLE[obj]
    path = os.path.join(
        GRAPH_DIR,
        f"{obj}_g200_target20000_theta60_stable{n_stable}_v2.pickle",
    )
    if os.path.isfile(path):
        return path
    # Fallback: scan for any matching graph
    hits = [
        os.path.join(GRAPH_DIR, name)
        for name in os.listdir(GRAPH_DIR)
        if name.startswith(f"{obj}_g200_target20000_theta60_") and name.endswith(".pickle")
    ]
    if len(hits) != 1:
        raise FileNotFoundError(f"{obj}: expected one g200 graph, found {hits}")
    return hits[0]


def grid_poses(fs_ref, resolution, theta_deg):
    xs = np.arange(X0, X1 + 1e-8, resolution)
    ys = np.arange(Y0, Y1 + 1e-8, resolution)
    thetas = np.arange(0, 2 * np.pi - 1e-8, np.radians(theta_deg))
    poses = []
    for base_pos, base_rot in fs_ref._poses:
        for x in xs:
            for y in ys:
                for theta in thetas:
                    pos = np.array([x, y, base_pos[2]], dtype=np.float64)
                    rot = rm.rotmat_from_euler(0.0, 0.0, float(theta)) @ base_rot
                    poses.append((pos, rot))
    return poses


def slice_graph(candidate_fg, n_nodes, pool):
    keep = set(int(g) for g in pool)
    feas = [set() for _ in range(n_nodes)]
    g2n = {g: [] for g in keep}
    for idx, gids in candidate_fg.items():
        hit = [int(g) for g in gids if int(g) in keep]
        if not hit:
            continue
        feas[int(idx)] = set(hit)
        for g in hit:
            g2n[g].append(int(idx))
    return feas, g2n


def sample_pairs(feas, feas_all, n_pairs, seed):
    # both ends feasible in `feas` (m=20); no shared grasp in `feas_all` (m=100)
    nodes = [i for i, s in enumerate(feas) if s]
    rng = np.random.RandomState(seed)
    pairs, seen = [], set()
    trials = 0
    while len(pairs) < n_pairs and trials < n_pairs * 50000:
        trials += 1
        i, j = rng.choice(nodes, 2, replace=False)
        a, b = (int(i), int(j)) if i < j else (int(j), int(i))
        if (a, b) in seen or not feas_all[a].isdisjoint(feas_all[b]):
            continue
        seen.add((a, b))
        pairs.append((a, b))
    if len(pairs) < n_pairs:
        raise RuntimeError(f"only {len(pairs)}/{n_pairs} pairs")
    return pairs


def graph_result(feas, g2n, src, dst, nmax):
    """Return (status, N). N is the number of intermediate poses."""
    if not feas[src] or not feas[dst]:
        return "endpoint", ""
    if not feas[src].isdisjoint(feas[dst]):
        return "direct", 0
    seen_pose = {src}
    seen_grasp = set()
    frontier = [src]
    for depth in range(1, nmax + 2):
        nxt = []
        for p in frontier:
            for g in feas[p]:
                if g in seen_grasp:
                    continue
                seen_grasp.add(g)
                for q in g2n[g]:
                    if q in seen_pose:
                        continue
                    if q == dst:
                        return "path", depth - 1
                    seen_pose.add(q)
                    nxt.append(q)
        frontier = nxt
        if not frontier:
            break
    return "none", ""


def max_f1_h(scores, labels):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=int)
    best_f1, best_h = -1.0, float(np.min(s))
    for t in np.unique(np.percentile(s, np.linspace(0, 100, 401))):
        pred = s <= t
        tp = int(np.sum(pred & (y == 1)))
        fp = int(np.sum(pred & (y == 0)))
        fn = int(np.sum(~pred & (y == 1)))
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best_f1:
            best_f1, best_h = f1, float(t)
    return best_h, best_f1


def calibrate_h(planner, poses, feas, seed, n_pairs=1000):
    nodes = [i for i, s in enumerate(feas) if s]
    rng = np.random.RandomState(seed)
    scores, labels = [], []
    seen = set()
    while len(scores) < n_pairs:
        i, j = rng.choice(nodes, 2, replace=False)
        key = (int(min(i, j)), int(max(i, j)))
        if key in seen:
            continue
        seen.add(key)
        pa, ra = poses[key[0]]
        pb, rb = poses[key[1]]
        energy = planner._compute_segment_energies(pa, ra, pb, rb)
        scores.append(float(np.min(energy)))
        labels.append(0 if feas[key[0]].isdisjoint(feas[key[1]]) else 1)
    return max_f1_h(scores, labels)


def energy_sequence(planner, pp, sk, losses, T_init, T_goal, h, ktop):
    order = np.argsort(losses)[:ktop]
    for idx in order:
        mids = planner._build_trajectory_from_params(pp[idx], np.asarray(sk[idx]))
        full = [T_init, *mids, T_goal]
        ok = True
        for a, b in zip(full, full[1:]):
            energy = planner._compute_segment_energies(
                a[:3, 3], a[:3, :3], b[:3, 3], b[:3, :3]
            )
            if not np.any(energy < h):
                ok = False
                break
        if ok:
            return full
    return None


def _ee(raw):
    if raw is None:
        return None
    if isinstance(raw, (list, np.ndarray)):
        return float(raw[0]) if len(raw) else None
    return float(raw)


def grasp_ok(reasoner, obj_cm, grasp, pos, rot):
    obj_cm.pos = pos
    obj_cm.rotmat = rot
    jvs = reasoner._robot.ik(
        rot @ np.asarray(grasp.ac_pos, dtype=np.float64) + pos,
        rot @ np.asarray(grasp.ac_rotmat, dtype=np.float64),
        option="multiple",
    )
    if jvs is None or len(jvs) == 0:
        return False
    ev = _ee(grasp.ee_values)
    for jv in jvs:
        reasoner._robot.goto_given_conf(jnt_values=jv, ee_values=ev)
        reasoner._robot.cc.cd_handler.clearEntries()
        collided = reasoner._robot.is_collided()
        reasoner._robot.cc.cd_handler.clearEntries()
        if not collided:
            return True
    return False


def pose_feas(pos, rot, grasp_list, reasoner, obj_cm, gids):
    out = set()
    for gid in gids:
        if grasp_ok(reasoner, obj_cm, grasp_list._grasp_list[int(gid)], pos, rot):
            out.add(int(gid))
    return out


def analytical_ok(full, feas_init, feas_goal, grasp_list, reasoner, obj_cm):
    feas = [None] * len(full)
    feas[0] = feas_init
    feas[-1] = feas_goal
    pool = list(range(len(grasp_list._grasp_list)))
    for i in range(1, len(full) - 1):
        feas[i] = pose_feas(
            full[i][:3, 3], full[i][:3, :3], grasp_list, reasoner, obj_cm, pool
        )
    return all(not feas[i].isdisjoint(feas[i + 1]) for i in range(len(full) - 1))


def subset_grasps(grasp_list, pool_idx):
    sub = copy.copy(grasp_list)
    sub._grasp_list = [grasp_list._grasp_list[int(i)] for i in pool_idx]
    return sub


def load_done(path):
    if not os.path.isfile(path):
        return {}
    with open(path, newline="") as f:
        return {int(r["pair_id"]): r for r in csv.DictReader(f)}


def write_summary(obj, m, rows, h, f1, out_dir):
    n = len(rows)
    shr = np.mean([int(r["shr"]) for r in rows])
    dh = np.mean([int(r["dh"]) for r in rows])
    te = float(np.mean([float(r["t_e"]) for r in rows]))
    tg = float(np.mean([float(r["t_g"]) for r in rows]))
    hist = {k: 0 for k in ("1", "2", "3", "4", "5", "none", "endpoint", "direct")}
    ebm_ns = []
    off = 0
    for r in rows:
        key = str(r["graph_status"])
        if key == "path":
            hist[str(int(r["graph_N"]))] += 1
        else:
            hist[key] += 1
        if int(r["shr"]) and not int(r["dh"]):
            off += 1
        if int(r["shr"]) and r["ebm_N"] != "":
            ebm_ns.append(int(r["ebm_N"]))
    summary = {
        "obj": obj, "m": m, "n": n, "h": h, "h_f1": f1,
        "shr": shr, "dh": dh, "t_e": te, "t_g": tg,
        "graph_hist": hist, "offgrid": off,
        "ebm_N_mean_on_shr": float(np.mean(ebm_ns)) if ebm_ns else None,
        "graph_N_mean_on_path": float(np.mean([
            int(r["graph_N"]) for r in rows if r["graph_status"] == "path"
        ])) if any(r["graph_status"] == "path" for r in rows) else None,
    }
    with open(os.path.join(out_dir, f"m{m}_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(
        f"  {obj} m={m}  S.H.(r)={100*shr:.1f}%  D.H.={100*dh:.1f}%  "
        f"t_E={te:.2f}s  t_G={tg:.4f}s  offgrid={off}  hist={hist}",
        flush=True,
    )
    return summary


def run_object(obj, n_pairs, graph_only, device_name):
    out_dir = os.path.join(OUT_ROOT, obj)
    os.makedirs(out_dir, exist_ok=True)
    with open(graph_path(obj), "rb") as f:
        graph = pickle.load(f)
    metrics = graph["metrics"]
    obj_cm, fs_ref = C.setup_object_env(obj)
    n_stable = len(fs_ref._poses)
    if n_stable != int(metrics["n_stable_poses"]):
        raise RuntimeError(
            f"{obj}: fs stables {n_stable} != graph {metrics['n_stable_poses']}"
        )
    poses = grid_poses(
        fs_ref, float(metrics["grid_xy_resolution"]),
        float(metrics["grid_theta_resolution_deg"]),
    )
    if len(poses) != int(metrics["n_grid_nodes"]):
        raise RuntimeError(
            f"{obj}: reconstructed {len(poses)} poses != graph {metrics['n_grid_nodes']}"
        )
    full = C.load_grasp_candidates(obj, top_n=200, sample="first")
    if len(full._grasp_list) < 100:
        raise RuntimeError(f"{obj}: grasp list shorter than 100")
    fps100 = C._fps_grasp_indices(full._grasp_list, 100, 0)
    pools = {100: fps100, 20: fps100[:20]}
    # Pairs: both ends feasible in m=20, no shared grasp in m=100.
    feas20, _ = slice_graph(graph["candidate_fg"], len(poses), pools[20])
    feas100, _ = slice_graph(graph["candidate_fg"], len(poses), pools[100])
    pairs_path = os.path.join(out_dir, "pairs.json")
    pairs = []
    if os.path.isfile(pairs_path):
        with open(pairs_path) as f:
            pairs = [(int(r["i"]), int(r["j"])) for r in json.load(f)]
    if len(pairs) < n_pairs:
        pairs = sample_pairs(feas20, feas100, n_pairs, SEED)
        with open(pairs_path, "w") as f:
            json.dump([{"i": a, "j": b} for a, b in pairs], f)
    else:
        pairs = pairs[:n_pairs]
    print(f"[{obj}] poses={len(poses)} pairs={len(pairs)}", flush=True)

    ckpt = os.path.join(PROJ, "model_checkpoint", f"best_energy_base_model_{obj}.pth")
    if not os.path.isfile(ckpt):
        ckpt = os.path.join(
            PROJ, "model_checkpoint",
            f"best_energy_base_model_{obj}_nll_g20_fps0_se2ik_10000.pth",
        )
    state = torch.load(ckpt, map_location="cpu", weights_only=False)["model_state_dict"]
    input_dim = int(state["model.0.weight"].shape[1])
    del state
    print(f"[{obj}] ckpt={os.path.basename(ckpt)} dim={input_dim}", flush=True)
    device = torch.device(device_name if torch.cuda.is_available() else "cpu")
    for m in POOLS:
        csv_path = os.path.join(out_dir, f"m{m}.csv")
        done = load_done(csv_path)
        feas, g2n = slice_graph(graph["candidate_fg"], len(poses), pools[m])
        local = {int(g): i for i, g in enumerate(pools[m])}
        fields = [
            "pair_id", "i", "j", "shr", "dh", "t_e", "t_g",
            "ebm_N", "graph_N", "graph_status", "endpoint_ok",
        ]
        if not done:
            with open(csv_path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writeheader()
        graph_rows = []
        for pid, (i, j) in enumerate(pairs):
            t0 = time.perf_counter()
            status, n_mid = graph_result(feas, g2n, i, j, N_MAX)
            dt = time.perf_counter() - t0
            graph_rows.append((status, n_mid, dt, bool(feas[i] and feas[j])))
        if graph_only or len(done) >= len(pairs):
            rows = list(done.values()) if len(done) >= len(pairs) else []
            if graph_only and len(done) < len(pairs):
                print(f"  {obj} m={m} graph-only, EBM not run", flush=True)
                continue
            if rows:
                write_summary(obj, m, rows, None, None, out_dir)
            continue

        sub = subset_grasps(full, pools[m])
        use_ee = input_dim == 19
        model = C.load_ebm_model(ckpt, device, input_dim=input_dim)
        CostModePlanner = C.get_cost_mode_planner_class()
        planner = CostModePlanner(
            ebm_model=model, shared_grasp_threshold=0.0,
            fs_reference_poses=fs_ref, grasp_list=sub,
            device=device, cost_mode="Jseq", use_ee_value=use_ee,
            path_loss_mode="pairwise_sum", skeleton_mode="random",
        )
        h, f1 = calibrate_h(planner, poses, feas, SEED + m)
        print(f"  {obj} m={m} h={h:.4f} val_f1={f1:.3f}", flush=True)
        _, reasoner = C.setup_robot_and_reasoner(sub)
        t_ebm0 = time.time()
        for pid, (i, j) in enumerate(pairs):
            if pid in done:
                continue
            status, n_mid, gt, end_ok = graph_rows[pid]
            pos_i, rot_i = poses[i]
            pos_j, rot_j = poses[j]
            T_init = C.make_T(pos_i, rot_i)
            T_goal = C.make_T(pos_j, rot_j)
            t0 = time.perf_counter()
            returned = None
            if end_ok:
                init_9 = planner._transform_to_9d(T_init)
                goal_9 = planner._transform_to_9d(T_goal)
                for n_step in range(1, N_MAX + 1):
                    opt = planner._optimize_N_steps(
                        init_9, goal_9, n_step, BATCH, K_OPT, LR,
                        WORK, NOISE, verbose=False,
                    )
                    hist = opt["history"]
                    returned = energy_sequence(
                        planner,
                        hist["planar_params"][-1],
                        np.asarray(hist["skeleton_indices"][-1]),
                        hist["losses"][-1],
                        T_init, T_goal, h, K_TOP,
                    )
                    del opt
                    if returned is not None:
                        break
            t_e = time.perf_counter() - t0
            shr = 0
            ebm_n = ""
            if returned is not None:
                ebm_n = len(returned) - 2
                fi = {local[g] for g in feas[i]}
                fj = {local[g] for g in feas[j]}
                if analytical_ok(returned, fi, fj, sub, reasoner, obj_cm):
                    shr = 1
            row = {
                "pair_id": pid, "i": i, "j": j,
                "shr": shr,
                # count "direct" (gained shared grasp under larger pool) as D.H.=1
                "dh": int(status in ("direct", "path") and (status == "direct" or (n_mid != "" and 1 <= int(n_mid) <= N_MAX))),
                "t_e": round(t_e, 4), "t_g": round(gt, 6),
                "ebm_N": ebm_n, "graph_N": n_mid, "graph_status": status,
                "endpoint_ok": int(end_ok),
            }
            with open(csv_path, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=fields).writerow(row)
            done[pid] = row
            if pid < 3 or (pid + 1) % 20 == 0:
                elapsed = time.time() - t_ebm0
                rate = (pid + 1 - 0) / max(elapsed, 1e-6)
                print(
                    f"    [{obj} m={m}] {pid+1}/{len(pairs)} "
                    f"shr={shr} N={ebm_n} t={t_e:.1f}s eta={(len(pairs)-pid-1)/max(rate,1e-6)/60:.1f}min",
                    flush=True,
                )
        C.cleanup(planner, model, reasoner)
        write_summary(obj, m, [done[i] for i in range(len(pairs))], h, f1, out_dir)
    C.cleanup(obj_cm, fs_ref)


def summarize():
    lines = ["obj,m,shr,dh,t_e,t_g,n1,n2,n3,nge4,none,endpoint,offgrid"]
    print(f"{'obj':<14} {'m':>4} {'S.H.(r)':>8} {'D.H.':>8} {'t_E':>8} {'t_G':>8}")
    for obj in OBJS:
        for m in POOLS:
            path = os.path.join(OUT_ROOT, obj, f"m{m}_summary.json")
            if not os.path.isfile(path):
                print(f"{obj:<14} {m:>4}  missing")
                continue
            with open(path) as f:
                s = json.load(f)
            h = s["graph_hist"]
            nge4 = h.get("4", 0) + h.get("5", 0)
            print(
                f"{obj:<14} {m:>4} {100*s['shr']:7.1f}% {100*s['dh']:7.1f}% "
                f"{s['t_e']:8.2f} {s['t_g']:8.4f}"
            )
            lines.append(
                f"{obj},{m},{s['shr']:.4f},{s['dh']:.4f},{s['t_e']:.4f},{s['t_g']:.6f},"
                f"{h.get('1',0)},{h.get('2',0)},{h.get('3',0)},{nge4},"
                f"{h.get('none',0)},{h.get('endpoint',0)},{s['offgrid']}"
            )
    out = os.path.join(OUT_ROOT, "summary.csv")
    with open(out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj", default="")
    p.add_argument("--n_pairs", type=int, default=N_PAIRS)
    p.add_argument("--graph_only", action="store_true")
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    if args.summarize:
        summarize()
        return
    objs = [args.obj] if args.obj else OBJS
    for obj in objs:
        run_object(obj, args.n_pairs, args.graph_only, args.device)


if __name__ == "__main__":
    main()
