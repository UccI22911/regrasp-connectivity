#!/usr/bin/env python3
"""Multi-step ordering, planned with the same RRT and collision as one-step.

Approach and regrasp keep the object on the table as an obstacle.
Each carry holds the object on the TCP. The arm and the object both
collide with the table, whose top is lowered to z=-0.05 for that segment.
m=20, 50 and 100 are the first m grasps of the Table I 20k / 200 graph.
The energy model is the Table I model. Each pool samples its own endpoint
pairs. N is the graph-shortest number of intermediate nodes. Four orders
of 20 sequences are planned: J_seq dynamic programming, one random walk,
shared-grasp dynamic programming, and breadth-first shortest paths with
neighbors expanded in increasing node index.
"""
from __future__ import annotations

import argparse
import csv
import os
import pickle
import sys
from collections import defaultdict, deque

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_r21_rank_table1 as O
import run_r21_same as S

C, T, A = O.C, O.T, O.A
OUT = os.path.join(HERE, "results", "r21_rank_multistep")
POOLS = (20, 50, 100)
KEEP = 20
MAX_N = 4
MAX_CHAINS = 24
FIELDS = [
    "object", "m", "pair_id", "N",
    "j_ok1", "j_hit", "j_calls",
    "rand_ok1", "rand_hit", "rand_calls",
    "share_ok1", "share_hit", "share_calls",
    "graph_ok1", "graph_hit", "graph_calls",
]


def slice_fg(candidate_fg, m):
    out = {}
    for node, gids in candidate_fg.items():
        keep = tuple(int(g) for g in gids if int(g) < m)
        if keep:
            out[int(node)] = keep
    return out


def invert(fg):
    g2n = defaultdict(list)
    for node, gids in fg.items():
        for g in gids:
            g2n[g].append(node)
    return g2n


def neigh(node, fg, g2n):
    out = set()
    for g in fg[node]:
        out.update(g2n[g])
    out.discard(node)
    return out


def dist_from(seeds, fg, g2n, blocked):
    dist = {}
    q = deque()
    for node in seeds:
        if node in blocked or node in dist:
            continue
        dist[node] = 0
        q.append(node)
    while q:
        u = q.popleft()
        for v in neigh(u, fg, g2n):
            if v in blocked or v in dist:
                continue
            dist[v] = dist[u] + 1
            q.append(v)
    return dist


def shortest_n(init_node, goal_node, fg, g2n):
    if set(fg[init_node]) & set(fg[goal_node]):
        return None
    goals = neigh(goal_node, fg, g2n)
    goals.discard(init_node)
    if not goals:
        return None
    dist = dist_from(goals, fg, g2n, {init_node, goal_node})
    starts = neigh(init_node, fg, g2n)
    starts.discard(goal_node)
    vals = [dist[n] for n in starts if n in dist]
    if not vals:
        return None
    return 1 + min(vals)


def sample_pairs(fg, g2n, n_pairs, seed):
    rng = np.random.RandomState(seed)
    ids = np.array(sorted(fg), np.int64)
    found = []
    seen = set()
    tries = 0
    while len(found) < n_pairs and tries < 20000:
        tries += 1
        a, b = [int(x) for x in rng.choice(ids, 2, replace=False)]
        key = (min(a, b), max(a, b))
        if key in seen:
            continue
        seen.add(key)
        n = shortest_n(a, b, fg, g2n)
        if n is None or n > MAX_N:
            continue
        found.append((a, b, int(n)))
    return found


def q_of(ea, eb):
    x = -(ea + eb)
    c = np.max(x)
    return float(-(c + np.log(np.exp(x - c).sum())) + np.log(len(ea)))


def pose_energy(planner, pos, rot, m):
    from mid_pose_traj_optimization import rotmat_to_6d
    rot6 = rotmat_to_6d(torch.from_numpy(np.asarray(rot, np.float32))).to(planner.device)
    pose = torch.cat([
        torch.from_numpy(np.asarray(pos, np.float32)).to(planner.device),
        rot6,
    ], dim=-1)
    grasp = planner._grasp_feature_tensor()[:m]
    k = pose.shape[0]
    a = pose[:, None, :].expand(-1, m, -1)
    g = grasp[None, :, :].expand(k, -1, -1)
    x = torch.cat([a, g], dim=-1).reshape(k * m, -1)
    with torch.no_grad():
        e = planner.ebm_model(x).reshape(k, m)
    return e.detach().cpu().numpy()


def layer_paths(init_node, goal_node, n, fg, g2n, begin, link, finish):
    """Up to KEEP shortest sequences. begin/link/finish are costs."""
    goals = neigh(goal_node, fg, g2n)
    dist = dist_from(goals, fg, g2n, {init_node, goal_node})
    want = n - 1
    start = [u for u in neigh(init_node, fg, g2n) if dist.get(u) == want]
    paths = {u: [((u,), begin(u))] for u in start}
    for step in range(want):
        nxt = defaultdict(list)
        for u, items in paths.items():
            if dist.get(u) != want - step:
                continue
            for v in neigh(u, fg, g2n):
                if dist.get(v) != dist[u] - 1:
                    continue
                for seq, cost in items:
                    if v in seq:
                        continue
                    nxt[v].append((seq + (v,), cost + link(u, v)))
        paths = {}
        for v, items in nxt.items():
            items.sort(key=lambda it: (it[1], it[0]))
            paths[v] = items[:KEEP]
    out = []
    for u, items in paths.items():
        if dist.get(u) == 0:
            out.extend((seq, cost + finish(u)) for seq, cost in items)
    out.sort(key=lambda it: (it[1], it[0]))
    return [seq for seq, _ in out[:KEEP]]


def random_walks(init_node, goal_node, n, fg, g2n, rng):
    dist = dist_from(neigh(goal_node, fg, g2n), fg, g2n, {init_node, goal_node})
    walks = []
    for _ in range(KEEP * 5):
        if len(walks) >= KEEP:
            break
        left = n - 1
        opts = [u for u in neigh(init_node, fg, g2n) if dist.get(u, 99) <= left]
        if not opts:
            break
        seq = []
        used = {init_node, goal_node}
        ok = True
        for _step in range(n):
            u = int(opts[rng.randint(0, len(opts))])
            seq.append(u)
            used.add(u)
            left -= 1
            if left < 0:
                break
            opts = [v for v in neigh(u, fg, g2n) if v not in used and dist.get(v, 99) <= left]
            if left >= 0 and not opts:
                ok = False
                break
        if ok and len(seq) == n and seq[-1] in dist and dist[seq[-1]] == 0:
            walks.append(tuple(seq))
    uniq = []
    seen = set()
    for seq in walks:
        if seq not in seen:
            seen.add(seq)
            uniq.append(seq)
    return uniq[:KEEP]


def graph_paths(init_node, goal_node, n, fg, g2n):
    dist = dist_from(neigh(goal_node, fg, g2n), fg, g2n, {init_node, goal_node})
    found = []
    q = deque(
        (u,) for u in sorted(v for v in neigh(init_node, fg, g2n) if dist.get(v) == n - 1)
    )
    while q and len(found) < KEEP:
        seq = q.popleft()
        u = seq[-1]
        if len(seq) == n:
            if dist.get(u) == 0:
                found.append(seq)
            continue
        for v in sorted(
            v for v in neigh(u, fg, g2n) if v not in seq and dist.get(v) == dist[u] - 1
        ):
            q.append(seq + (v,))
    return found


def chain_ok(pp, robot, obj_cm, grasp_list, poses, fgs, seed):
    legs = [sorted(set(fgs[i]) & set(fgs[i + 1])) for i in range(len(fgs) - 1)]
    if any(not leg for leg in legs):
        return False
    open_jaw = O.jaw_width(grasp_list._grasp_list[legs[0][0]], robot, False)
    idx = [0] * len(legs)
    for _try in range(MAX_CHAINS):
        gs = [legs[i][idx[i]] for i in range(len(legs))]
        ok = one_chain(pp, robot, obj_cm, grasp_list, poses, gs, open_jaw, seed)
        O._trim(pp, collect=True)
        if ok:
            return True
        k = 0
        while k < len(legs):
            idx[k] += 1
            if idx[k] < len(legs[k]):
                break
            idx[k] = 0
            k += 1
        else:
            break
    return False


def one_chain(pp, robot, obj_cm, grasp_list, poses, gs, open_jaw, seed):
    points = []
    for i, g in enumerate(gs):
        a, jaw = first_ik(robot, grasp_list, g, poses[i], obj_cm, open_jaw, True)
        b, _ = first_ik(robot, grasp_list, g, poses[i + 1], obj_cm, open_jaw, i < len(gs) - 1)
        if a is None or b is None:
            return False
        points.append((a, b, jaw))
    start = O.READY
    for i, (a, b, jaw) in enumerate(points):
        if O.plan_approach(pp, obj_cm, poses[i], start, a, open_jaw, seed) is None:
            return False
        if not O.plan_carry(pp, obj_cm, poses[i], a, b, jaw, open_jaw, seed):
            return False
        O.plan_release(pp, b, open_jaw)
        if i + 1 < len(points):
            start = O.depart_after_release(pp, obj_cm, poses[i + 1], b, open_jaw)
            if start is None:
                return False
    return True


def first_ik(robot, grasp_list, g, pose, obj_cm, open_jaw, need_open):
    grasp = grasp_list._grasp_list[g]
    jaw = O.jaw_width(grasp, robot, True)
    found = O.free_iks(robot, grasp, pose[0], pose[1], obj_cm, jaw)
    if need_open:
        found = [j for j in found if O.conf_free(robot, j, pose[0], pose[1], obj_cm, open_jaw)]
    if not found:
        return None, jaw
    return found[0], jaw


def walk(seqs, poses, fgs, ctx, seed):
    calls, hit = 0, 0
    ok1 = 0
    for i, seq in enumerate(seqs[:KEEP]):
        calls += 1
        nodes = [poses["init"]] + [poses[n] for n in seq] + [poses["goal"]]
        sets = [fgs["init"]] + [fgs[n] for n in seq] + [fgs["goal"]]
        ok = chain_ok(ctx["pp"], ctx["robot"], ctx["obj_cm"], ctx["grasp_list"], nodes, sets, seed)
        if i == 0:
            ok1 = int(ok)
        if ok:
            hit = 1
            break
    if hit:
        return ok1, 1, calls
    return ok1, 0, KEEP


def load_rows(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save_row(row, path):
    rows = [r for r in load_rows(path) if int(r["pair_id"]) != int(row["pair_id"])]
    rows.append({k: row.get(k, "") for k in FIELDS})
    rows.sort(key=lambda r: int(r["pair_id"]))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def done_ids(path):
    done = set()
    for r in load_rows(path):
        if all(r.get(f"{name}_calls") for name in ("j", "rand", "share", "graph")):
            done.add(int(r["pair_id"]))
    return done


def run_pool(obj, m, args, device, graph_modes, fs_ref, obj_cm, grasp_list, robot_s, reasoner, ebm):
    csv_path = os.path.join(args.out, f"{obj}_m{m}.csv")
    if not os.path.isfile(csv_path):
        with open(csv_path, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writeheader()
    with open(O.graph_file(obj), "rb") as f:
        cache = pickle.load(f)
    fg = slice_fg(cache["candidate_fg"], m)
    g2n = invert(fg)
    pair_path = os.path.join(args.out, f"{obj}_m{m}_pairs.pickle")
    if os.path.isfile(pair_path):
        with open(pair_path, "rb") as f:
            pairs = pickle.load(f)
    else:
        pairs = sample_pairs(fg, g2n, args.n_pairs, args.seed + m)
        with open(pair_path, "wb") as f:
            pickle.dump(pairs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"[multi {obj} m={m}] pairs {len(pairs)}", flush=True)
    xs, ys, th = O.grid_axes(cache["metrics"])
    use = sorted(fg)
    stable, x, y, theta = O.decode(np.array(use), xs, ys, th)
    pos, rot = O.world_of(stable, x, y, theta, graph_modes)
    planner = C.get_cost_mode_planner_class()(
        ebm_model=ebm, shared_grasp_threshold=0.0, fs_reference_poses=fs_ref,
        grasp_list=grasp_list, device=device, cost_mode="Jseq",
        use_ee_value=C.use_ee_value_for_object(obj),
        path_loss_mode="pairwise_sum", skeleton_mode="random",
    )
    energy = {}
    for s in range(0, len(use), 64):
        sl = slice(s, s + 64)
        block = pose_energy(planner, pos[sl], rot[sl], m)
        for k, node in enumerate(use[sl]):
            energy[int(node)] = block[k]
    pose_of = {int(node): (pos[k], rot[k]) for k, node in enumerate(use)}
    ctx = {
        "pp": O.G.PickPlacePlanner(reasoner._robot),
        "robot": reasoner._robot, "obj_cm": obj_cm, "grasp_list": grasp_list,
    }
    finished = done_ids(csv_path)
    n_new = 0
    for pid, (a, b, n) in enumerate(pairs):
        if pid in finished:
            continue
        def link_j(u, v):
            return q_of(energy[u], energy[v])

        def link_s(u, v):
            return -float(len(set(fg[u]) & set(fg[v])))

        j_seqs = layer_paths(
            a, b, n, fg, g2n,
            lambda u: q_of(energy[a], energy[u]),
            link_j,
            lambda u: q_of(energy[u], energy[b]),
        )
        s_seqs = layer_paths(
            a, b, n, fg, g2n,
            lambda u: -float(len(set(fg[a]) & set(fg[u]))),
            link_s,
            lambda u: -float(len(set(fg[u]) & set(fg[b]))),
        )
        g_seqs = graph_paths(a, b, n, fg, g2n)
        r_seqs = random_walks(a, b, n, fg, g2n, np.random.RandomState(args.seed + m + pid))
        poses = {"init": pose_of[a], "goal": pose_of[b]}
        poses.update(pose_of)
        fgs = {"init": fg[a], "goal": fg[b]}
        fgs.update(fg)
        row = {"object": obj, "m": m, "pair_id": pid, "N": n}
        for name, seqs in (("j", j_seqs), ("rand", r_seqs), ("share", s_seqs), ("graph", g_seqs)):
            ok1, hit, calls = walk(seqs, poses, fgs, ctx, args.seed + pid)
            row[f"{name}_ok1"] = ok1
            row[f"{name}_hit"] = hit
            row[f"{name}_calls"] = calls
            save_row(row, csv_path)
            print(f"[multi {obj} m={m}] pair {pid} N={n} {name} {ok1}/{calls}", flush=True)
        finished.add(pid)
        n_new += 1
        if args.max_new and n_new >= args.max_new and any(k not in finished for k in range(len(pairs))):
            C.cleanup(planner, cache)
            return n_new, False
    C.cleanup(planner, cache)
    return n_new, True


def run_object(obj, args, device):
    os.makedirs(args.out, exist_ok=True)
    with open(O.graph_file(obj), "rb") as f:
        cache = pickle.load(f)
    obj_cm, fs_ref = C.setup_object_env(obj)
    graph_modes = [(np.array(p, np.float64).copy(), np.array(r, np.float64).copy()) for p, r in fs_ref._poses]
    if obj == "cracker_box":
        pos, rot, stable = S.load_nodes(obj)[1:4]
        fs_ref._poses = A.train_modes(pos, rot, stable)
    grasp_list = C.load_grasp_candidates(obj, top_n=200, grasp_role="table_I_known")
    robot_s, reasoner = C.setup_robot_and_reasoner(grasp_list)
    ebm = T._load_nll_ebm(T._nll_tableI_ckpt(obj), obj, device)
    del cache
    n_new = 0
    for m in POOLS:
        added, finished = run_pool(
            obj, m, args, device, graph_modes, fs_ref, obj_cm, grasp_list, robot_s, reasoner, ebm)
        n_new += added
        if not finished:
            print(f"[multi {obj}] recycle after {n_new} pairs", flush=True)
            C.cleanup(robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list)
            return
        if args.max_new and n_new >= args.max_new:
            rest = False
            for m2 in POOLS:
                path = os.path.join(args.out, f"{obj}_m{m2}.csv")
                pair_path = os.path.join(args.out, f"{obj}_m{m2}_pairs.pickle")
                if not os.path.isfile(pair_path):
                    rest = True
                    break
                with open(pair_path, "rb") as f:
                    n_pairs = len(pickle.load(f))
                if len(done_ids(path)) < n_pairs:
                    rest = True
                    break
            if rest:
                print(f"[multi {obj}] recycle after {n_new} pairs", flush=True)
                C.cleanup(robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list)
                return
    open(os.path.join(args.out, f"{obj}.done"), "w").close()
    C.cleanup(robot_s, reasoner, obj_cm, fs_ref, ebm, grasp_list)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--objects", default="bottle")
    p.add_argument("--n_pairs", type=int, default=100)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default=OUT)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max_new", type=int, default=4)
    args = p.parse_args()
    for obj in args.objects.split(","):
        if obj:
            run_object(obj, args, args.device)


if __name__ == "__main__":
    main()
