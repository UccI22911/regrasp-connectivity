#!/usr/bin/env python3
"""Order Table-3 shortest paths at N=1,2,3, then plan until the first success.

One graph: the 10k-pose, 20-grasp labels and the matching energy model.
Each object keeps at most 100 queries at each graph-shortest N.
J^+ is the sum of adjacent Q_pair. J_seq adds the balance term with lambda_reg=0.5.
The other orders are the shared-grasp count and a random walk.
A path is planned in that order. The first executing path stops the order.
"""
from __future__ import annotations

import argparse
import csv
import gc
import os
import sys
from collections import deque

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_r21_rank_multistep as M
import run_r21_same as S

C = M.C
OUT = os.path.join(HERE, "results", "r21_rank_n123")
OBJS = (
    "bottle", "mug", "bunny_lowpoly", "big_screwer",
    "cracker_box", "pitcher", "chips_can", "power_drill",
)
KEEP = 20
LAM = 0.5
ORDERS = ("j", "jseq", "rand", "share")
FIELDS = [
    "object", "pair_id", "i", "j", "N",
    "j_ok1", "j_hit", "j_calls",
    "jseq_ok1", "jseq_hit", "jseq_calls",
    "rand_ok1", "rand_hit", "rand_calls",
    "share_ok1", "share_hit", "share_calls",
    "graph_ok1", "graph_hit", "graph_calls",
]


def load_queries(obj, cap):
    path = S.L.nll_paths(obj)["csv"]
    got = {1: [], 2: [], 3: []}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            text = str(row.get("graph_N", "")).strip()
            if text not in ("1", "2", "3"):
                continue
            n = int(text)
            if len(got[n]) >= cap:
                continue
            got[n].append((int(row["pair_id"]), int(row["i"]), int(row["j"])))
    return got


def build_graph(labels):
    bit = np.zeros(len(labels), np.int32)
    gids = []
    for i, row in enumerate(labels):
        ids = tuple(int(g) for g in np.flatnonzero(row))
        gids.append(ids)
        for g in ids:
            bit[i] |= 1 << g
    poses = {}
    for i, t in enumerate(bit):
        if t:
            poses.setdefault(int(t), []).append(i)
    by_g = {}
    for t in poses:
        x = t
        while x:
            g = (x & -x).bit_length() - 1
            by_g.setdefault(g, []).append(t)
            x &= x - 1
    nbrs = {}
    for t in poses:
        hit = set()
        x = t
        while x:
            g = (x & -x).bit_length() - 1
            hit.update(by_g[g])
            x &= x - 1
        if len(poses[t]) >= 2:
            hit.add(t)
        nbrs[t] = hit
    return bit, gids, poses, nbrs


def dist_to_goal(bit, poses, nbrs, goal):
    td = int(bit[goal])
    dist_t = {}
    q = deque()
    for t in poses:
        if t & td:
            dist_t[t] = 0
            q.append(t)
    while q:
        t = q.popleft()
        for u in nbrs[t]:
            nd = dist_t[t] + 1
            if nd < dist_t.get(u, 99):
                dist_t[u] = nd
                q.append(u)
    dist = np.full(len(bit), 99, np.int16)
    for t, ps in poses.items():
        d = dist_t.get(t, 99)
        for p in ps:
            dist[p] = d
    dist[goal] = 99
    return dist


def shortest_n(bit, dist, init):
    ti = int(bit[init])
    best = 99
    for p, t in enumerate(bit):
        if p == init or dist[p] >= 99:
            continue
        if t & ti:
            best = min(best, int(dist[p]))
    if best >= 99:
        return None
    return 1 + best


def q_matrix(a, b):
    x = -(a[:, None, :] + b[None, :, :])
    c = np.max(x, axis=-1, keepdims=True)
    lse = np.squeeze(c, -1) + np.log(np.exp(x - c).sum(-1))
    return -lse + np.log(a.shape[-1])


def share_matrix(bit_a, bit_b):
    out = np.zeros((len(bit_a), len(bit_b)), np.int16)
    for g in range(20):
        ha = (bit_a & (1 << g)) != 0
        hb = (bit_b & (1 << g)) != 0
        if ha.any() and hb.any():
            out += np.outer(ha, hb)
    return out


def take_best(cost, a_idx, b_idx, k):
    flat = cost.ravel()
    finite = np.isfinite(flat)
    if not finite.any():
        return []
    kk = min(k, int(finite.sum()))
    pick = np.argpartition(flat, kk - 1)[:kk]
    found = []
    width = cost.shape[1]
    for p in pick:
        if not np.isfinite(flat[p]):
            continue
        i, j = divmod(int(p), width)
        found.append((float(flat[p]), int(a_idx[i]), int(b_idx[j])))
    found.sort()
    return found[:k]


def end_cost(energy, bit, init, goal, idx, mode):
    if mode in ("j", "jseq"):
        left = q_matrix(energy[init][None], energy[idx])[0]
        right = q_matrix(energy[idx], energy[goal][None])[:, 0]
    else:
        left = -share_matrix(bit[init][None], bit[idx])[0].astype(np.float64)
        right = -share_matrix(bit[idx], bit[goal][None])[:, 0].astype(np.float64)
    return left, right


def jseq_cost(qs):
    total = qs[0]
    gaps = 0.0
    for i in range(1, len(qs)):
        total = total + qs[i]
        gaps = gaps + (qs[i - 1] - qs[i]) ** 2
    return total + (LAM / (len(qs) - 1)) * gaps


def paths_n1(energy, bit, init, goal, pool, mode):
    if len(pool) == 0:
        return []
    left, right = end_cost(energy, bit, init, goal, pool, mode)
    cost = left + right
    if mode == "jseq":
        cost = jseq_cost([left, right])
    order = np.argsort(cost)
    return [(int(pool[i]),) for i in order[:KEEP]]


def paths_n2(energy, bit, init, goal, first, second, mode):
    if len(first) == 0 or len(second) == 0:
        return []
    left, right = end_cost(energy, bit, init, goal, first, mode)
    # right here is Q(first, goal), not used. Recompute Q(second, goal).
    _, right = end_cost(energy, bit, init, goal, second, mode)
    step = max(1, 250000 // max(len(first), 1))
    found = []
    for s in range(0, len(second), step):
        sl = second[s:s + step]
        share = share_matrix(bit[first], bit[sl])
        if mode in ("j", "jseq"):
            mid = q_matrix(energy[first], energy[sl])
        else:
            mid = -share.astype(np.float64)
        edge = right[s:s + step][None, :]
        cost = left[:, None] + mid + edge
        if mode == "jseq":
            cost = jseq_cost([left[:, None], mid, edge])
        cost = np.where(share > 0, cost, np.inf)
        for i, a in enumerate(first):
            hit = sl == a
            if hit.any():
                cost[i, hit] = np.inf
        for value, a, b in take_best(cost, first, sl, KEEP):
            found.append((value, (a, b)))
    found.sort()
    return [seq for _, seq in found[:KEEP]]


def paths_n3(energy, bit, init, goal, layers, mode):
    a_idx, b_idx, c_idx = layers
    if min(len(a_idx), len(b_idx), len(c_idx)) == 0:
        return []
    left, _ = end_cost(energy, bit, init, goal, a_idx, mode)
    pred_cost = np.full((len(b_idx), KEEP), np.inf)
    pred_a = np.full((len(b_idx), KEEP), -1, np.int32)
    pred_sum = pred_gap = pred_last = None
    if mode == "jseq":
        pred_sum = np.full((len(b_idx), KEEP), np.inf)
        pred_gap = np.zeros((len(b_idx), KEEP))
        pred_last = np.zeros((len(b_idx), KEEP))
    step = max(1, 250000 // max(len(a_idx), 1))
    for s in range(0, len(b_idx), step):
        sl = b_idx[s:s + step]
        share = share_matrix(bit[a_idx], bit[sl])
        if mode in ("j", "jseq"):
            mid = q_matrix(energy[a_idx], energy[sl])
        else:
            mid = -share.astype(np.float64)
        base = left[:, None] + mid
        if mode == "jseq":
            gap = (left[:, None] - mid) ** 2
            cost = np.where(share > 0, base + (LAM / 3.0) * gap, np.inf)
        else:
            cost = np.where(share > 0, base, np.inf)
        for i, a in enumerate(a_idx):
            hit = sl == a
            if hit.any():
                cost[i, hit] = np.inf
        kk = min(KEEP, cost.shape[0])
        part = np.argpartition(cost, kk - 1, axis=0)[:kk]
        for j in range(len(sl)):
            col = part[:, j]
            order = np.argsort(cost[col, j])
            pred_cost[s + j, :kk] = cost[col[order], j]
            pred_a[s + j, :kk] = a_idx[col[order]]
            if mode == "jseq":
                pred_sum[s + j, :kk] = base[col[order], j]
                pred_gap[s + j, :kk] = gap[col[order], j]
                pred_last[s + j, :kk] = mid[col[order], j]
    _, right = end_cost(energy, bit, init, goal, c_idx, mode)
    b_pos = {int(b): k for k, b in enumerate(b_idx)}
    found = []
    step = max(1, 250000 // max(len(b_idx), 1))
    for s in range(0, len(c_idx), step):
        sl = c_idx[s:s + step]
        share = share_matrix(bit[b_idx], bit[sl])
        if mode in ("j", "jseq"):
            mid = q_matrix(energy[b_idx], energy[sl])
        else:
            mid = -share.astype(np.float64)
        mid = np.where(share > 0, mid, np.inf)
        edge = right[s:s + step][None, :]
        for t in range(KEEP):
            if mode == "jseq":
                last = pred_last[:, t:t + 1]
                cost = (pred_sum[:, t:t + 1] + mid + edge
                        + (LAM / 3.0) * (
                            pred_gap[:, t:t + 1]
                            + (last - mid) ** 2
                            + (mid - edge) ** 2))
                cost[~np.isfinite(mid)] = np.inf
            else:
                cost = pred_cost[:, t:t + 1] + mid + edge
            alive = pred_a[:, t] >= 0
            cost[~alive] = np.inf
            for j, c in enumerate(sl):
                cost[pred_a[:, t] == c, j] = np.inf
            block = take_best(cost, b_idx, sl, KEEP)
            for value, b, c in block:
                bi = b_pos[b]
                a = int(pred_a[bi, t])
                if a == b or a == c:
                    continue
                found.append((value, (a, b, c)))
    found.sort()
    uniq, seen = [], set()
    for _, seq in found:
        if seq not in seen:
            seen.add(seq)
            uniq.append(seq)
        if len(uniq) == KEEP:
            break
    return uniq


def first_layer(dist, bit, init, d):
    idx = np.flatnonzero((dist == d) & ((bit & int(bit[init])) != 0))
    idx = idx[idx != init]
    return idx


def sequences(energy, bit, dist, init, goal, n, mode):
    if n == 1:
        pool = first_layer(dist, bit, init, 0)
        return paths_n1(energy, bit, init, goal, pool, mode)
    if n == 2:
        return paths_n2(
            energy, bit, init, goal,
            first_layer(dist, bit, init, 1),
            np.flatnonzero(dist == 0),
            mode,
        )
    return paths_n3(
        energy, bit, init, goal,
        (
            first_layer(dist, bit, init, 2),
            np.flatnonzero(dist == 1),
            np.flatnonzero(dist == 0),
        ),
        mode,
    )


def lex_paths(bit, layers):
    found = []

    def walk(path):
        if len(found) >= KEEP:
            return
        level = len(path)
        if level == len(layers):
            found.append(tuple(path))
            return
        prev = int(bit[path[-1]]) if path else None
        for v in layers[level]:
            if v in path:
                continue
            if prev is not None and (int(bit[v]) & prev) == 0:
                continue
            path.append(int(v))
            walk(path)
            path.pop()
            if len(found) >= KEEP:
                return

    walk([])
    return found


def random_paths(bit, dist, init, goal, n, rng):
    found, seen = [], set()
    pools = [np.flatnonzero(dist == d) for d in range(n)]
    for _ in range(KEEP * 5):
        if len(found) >= KEEP:
            break
        seq, prev, used, ok = [], int(bit[init]), {init, goal}, True
        for d in range(n - 1, -1, -1):
            pool = [int(p) for p in pools[d] if p not in used and (int(bit[p]) & prev)]
            if not pool:
                ok = False
                break
            p = pool[int(rng.randint(0, len(pool)))]
            seq.append(p)
            used.add(p)
            prev = int(bit[p])
        seq = tuple(seq)
        if ok and seq not in seen and (prev & int(bit[goal])):
            seen.add(seq)
            found.append(seq)
    return found


def graph_paths(bit, dist, init, n):
    layers = []
    for d in range(n - 1, -1, -1):
        idx = first_layer(dist, bit, init, d) if d == n - 1 else np.flatnonzero(dist == d)
        layers.append(np.sort(idx))
    return lex_paths(bit, layers)


def rss_mb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    return 0.0


def plan_list(seqs, poses, fgs, ctx, seed):
    if not seqs:
        return 0, 0, 0
    calls, hit, ok1 = 0, 0, 0
    for i, seq in enumerate(seqs[:KEEP]):
        calls += 1
        nodes = [poses["init"]] + [poses[n] for n in seq] + [poses["goal"]]
        sets = [fgs["init"]] + [fgs[n] for n in seq] + [fgs["goal"]]
        ok = M.chain_ok(
            ctx["pp"], ctx["robot"], ctx["obj_cm"], ctx["grasp_list"],
            nodes, sets, seed)
        if i == 0:
            ok1 = int(ok)
        if ok:
            hit = 1
            break
    return ok1, hit, calls


def load_rows(path):
    rows = {}
    if not os.path.isfile(path):
        return rows
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            rows[int(row["pair_id"])] = row
    return rows


def finished(row):
    return row is not None and all(
        row.get(name + "_calls", "") != "" for name in ORDERS)


def save_row(path, row):
    rows = []
    if os.path.isfile(path):
        with open(path, newline="") as f:
            rows = [r for r in csv.DictReader(f) if int(r["pair_id"]) != int(row["pair_id"])]
    rows.append({k: row.get(k, "") for k in FIELDS})
    rows.sort(key=lambda r: (int(r["N"]), int(r["pair_id"])))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def energies_of(planner, pos, rot, bit):
    energy = np.zeros((len(pos), 20), np.float32)
    ids = np.flatnonzero(bit)
    for s in range(0, len(ids), 64):
        sl = ids[s:s + 64]
        energy[sl] = M.pose_energy(planner, pos[sl], rot[sl], 20)
    return energy


def run_object(obj, args, device):
    os.makedirs(args.out, exist_ok=True)
    csv_path = os.path.join(args.out, f"{obj}.csv")
    done_path = os.path.join(args.out, f"{obj}.done")
    if os.path.isfile(done_path):
        print(f"[n123 {obj}] already done", flush=True)
        return
    labels, pos, rot, stable, dim = S.load_nodes(obj)
    bit, gids, poses_of, nbrs = build_graph(labels)
    queries = load_queries(obj, args.n_cap)
    print(
        f"[n123 {obj}] queries "
        + " ".join(f"N{n}={len(queries[n])}" for n in (1, 2, 3)),
        flush=True,
    )
    for n, rows in queries.items():
        for pid, i, j in rows:
            dist = dist_to_goal(bit, poses_of, nbrs, j)
            got = shortest_n(bit, dist, i)
            if got != n:
                raise RuntimeError(f"{obj} pair {pid} csv N={n} graph N={got}")
    if args.check:
        print(f"[n123 {obj}] graph N matches the csv", flush=True)
        return
    if not args.check:
        obj_cm, fs_ref = C.setup_object_env(obj)
        if int(stable.max()) >= len(fs_ref._poses):
            raise RuntimeError(f"{obj}: stable {int(stable.max())} outside reference poses")
        grasp_list = C.load_plan_grasp_candidates(obj, top_n=20)
        robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
        ebm = C.load_ebm_model(S.L.nll_paths(obj)["ckpt"], device, input_dim=dim)
        planner = C.get_cost_mode_planner_class()(
            ebm_model=ebm, shared_grasp_threshold=0.0, fs_reference_poses=fs_ref,
            grasp_list=grasp_list, device=device, cost_mode="Jseq",
            use_ee_value=dim == 19, path_loss_mode="pairwise_sum", skeleton_mode="random",
        )
        energy = energies_of(planner, pos, rot, bit)
        one = np.flatnonzero(bit)[0]
        probe = abs(M.q_of(energy[one], energy[one]) - float(q_matrix(energy[one][None], energy[one][None])[0, 0]))
        if probe > 1e-4:
            raise RuntimeError(f"{obj}: Q mismatch {probe}")
        del planner, ebm
        gc.collect()
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        pose_of = {i: (pos[i], rot[i]) for i in np.flatnonzero(bit)}
        fg_of = {i: gids[i] for i in np.flatnonzero(bit)}
        ctx = {
            "pp": M.O.G.PickPlacePlanner(reasoner._robot),
            "robot": reasoner._robot,
            "obj_cm": obj_cm,
            "grasp_list": grasp_list,
        }
    saved = load_rows(csv_path)
    n_new = 0
    for n in (1, 2, 3):
        for pid, i, j in queries[n]:
            row = saved.get(pid)
            if finished(row):
                continue
            if row is None:
                row = {k: "" for k in FIELDS}
                row.update({"object": obj, "pair_id": pid, "i": i, "j": j, "N": n})
            dist = dist_to_goal(bit, poses_of, nbrs, j)
            pose_of["init"], pose_of["goal"] = pose_of[i], pose_of[j]
            fg_of["init"], fg_of["goal"] = fg_of[i], fg_of[j]
            orders = {}
            for name in ORDERS:
                if row.get(name + "_calls", "") != "":
                    continue
                if name == "rand":
                    orders[name] = random_paths(
                        bit, dist, i, j, n, np.random.RandomState(args.seed + pid))
                else:
                    orders[name] = sequences(energy, bit, dist, i, j, n, name)
            for name in ORDERS:
                if row.get(name + "_calls", "") != "":
                    continue
                ok1, hit, calls = plan_list(orders[name], pose_of, fg_of, ctx, args.seed + pid)
                row[name + "_ok1"] = ok1
                row[name + "_hit"] = hit
                row[name + "_calls"] = calls
                save_row(csv_path, row)
                print(
                    f"[n123 {obj}] pair {pid} N={n} {name} "
                    f"paths={len(orders[name])} ok1={ok1} hit={hit} calls={calls} "
                    f"rss={rss_mb():.0f}MB",
                    flush=True,
                )
                if rss_mb() > args.rss_mb:
                    C.cleanup(robot_s, reasoner, obj_cm, fs_ref, grasp_list)
                    print(f"[n123 {obj}] rss {rss_mb():.0f}MB > {args.rss_mb}MB, exit", flush=True)
                    sys.exit(0)
            n_new += 1
            if n_new >= args.max_new:
                C.cleanup(robot_s, reasoner, obj_cm, fs_ref, grasp_list)
                print(f"[n123 {obj}] recycle after {n_new}", flush=True)
                sys.exit(0)
    C.cleanup(robot_s, reasoner, obj_cm, fs_ref, grasp_list)
    open(done_path, "w").close()
    print(f"[n123 {obj}] done", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--objects", default=",".join(OBJS))
    parser.add_argument("--n_cap", type=int, default=100)
    parser.add_argument("--max_new", type=int, default=1)
    parser.add_argument("--rss-mb", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=OUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    import torch
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
    for obj in args.objects.split(","):
        if obj:
            run_object(obj, args, device)


if __name__ == "__main__":
    main()
