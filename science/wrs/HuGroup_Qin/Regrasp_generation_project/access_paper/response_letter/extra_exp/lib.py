"""Shared paths and helpers for revision extra experiments."""
from __future__ import annotations

import copy
import csv
import json
import math
import os
import pickle
import sys
import time

import numpy as np
import torch

class _NP2Unpickler(pickle.Unpickler):
    """Remap numpy 2 pickle modules onto numpy 1.26."""
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def load_pickle(path):
    with open(path, "rb") as f:
        return _NP2Unpickler(f).load()

PROJ = "/home/lqin/Desktop/qinl/wrs/wrs/HuGroup_Qin/Regrasp_generation_project"
EXTRA_OLD = os.path.join(PROJ, "extra_experimenets")
EXTRA_EXP = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(EXTRA_EXP, "results")
WRS_ROOT = "/home/lqin/Desktop/qinl/wrs"
PLANNER_DIR = os.path.join(PROJ, "experiments", "exp2_transfer_pose", "mid_pose_traj_opt")
for _p in (EXTRA_OLD, os.path.join(PROJ, "train"), PLANNER_DIR, WRS_ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _C():
    import _common as C
    return C


def _E():
    import energy_model_train as E
    return E

ALL_OBJS = [
    "bottle", "mug", "bunny_lowpoly", "big_screwer",
    "cracker_box", "pitcher", "chips_can", "power_drill",
]
E1B_OBJS = ["bottle", "mug", "power_drill"]
E2_OBJS = ["bottle", "mug", "big_screwer", "power_drill"]
E3_OBJS = ["bottle", "mug", "big_screwer"]
WORKSPACE = [[-0.45, 0.45], [0.1, 0.6], [0.0, 2 * np.pi]]
PLAN_SMALL = dict(batch_size=200, iterations=10, lr=0.3, noise_scale=0.1)
PLAN_PAPER = dict(batch_size=500, iterations=10, lr=0.3, noise_scale=0.1)
PLAN_MULTI = dict(batch_size=1000, iterations=20, lr=0.3, noise_scale=0.1)
K_LIST = (1, 10, 50)
TABLE1_CSV = os.path.join(
    EXTRA_OLD, "results", "extended_8object_tables_ranking_sh",
    "table_I_8objects_per_pair.csv",
)


def nll_paths(obj: str, k: int = 20, n_pose: int = 10000, fps: int = 0) -> dict:
    tag = f"n{n_pose}_g{k}_fps{fps}"
    if obj == "bottle":
        thr_dir = os.path.join(EXTRA_OLD, "results", f"g{k}_nll_pair_threshold")
        cmp_dir = os.path.join(
            EXTRA_OLD, "results", f"g{k}_nll_soft_multistep_pairh_n5000_pairwise"
        )
    else:
        thr_dir = os.path.join(EXTRA_OLD, "results", f"{obj}_g{k}_nll_pair_threshold")
        cmp_dir = os.path.join(
            EXTRA_OLD, "results", f"{obj}_g{k}_nll_soft_multistep_pairh_n1000_pairwise"
        )
    return {
        "flat": os.path.join(
            EXTRA_OLD, "results", "hardneg_data",
            f"{obj}_flat_{tag}_se2ik_nll.pickle",
        ),
        "ckpt": os.path.join(
            PROJ, "model_checkpoint",
            f"best_energy_base_model_{obj}_nll_g{k}_fps{fps}_se2ik_{n_pose}.pth",
        ),
        "thr": os.path.join(thr_dir, f"best_threshold_{obj}_g{k}_nll_pair.pickle"),
        "heldout": os.path.join(thr_dir, f"{obj}_g{k}_shared_pairs_heldout.pickle"),
        "compare": cmp_dir,
        "csv": os.path.join(cmp_dir, "per_pair_compare.csv"),
        "pairs_json": os.path.join(cmp_dir, "no_shared_pairs_1000.json")
        if obj != "bottle"
        else os.path.join(cmp_dir, "no_shared_pairs_5000.json"),
    }


def load_flat(obj: str) -> dict:
    return load_pickle(nll_paths(obj)["flat"])


def load_nll_ebm(obj: str, device):
    pack = load_flat(obj)
    dim = int(pack["meta"].get("feat_dim", pack["features"].shape[-1]))
    return _C().load_ebm_model(nll_paths(obj)["ckpt"], device, input_dim=dim), dim, pack


def load_h(obj: str) -> float:
    return float(load_pickle(nll_paths(obj)["thr"])["best_threshold"])


def load_ranking_ebm(obj: str, device):
    return _C().load_ebm_for_object(obj, device)


def load_ranking_h(obj: str, budget: int = 10000, num_grasps: int = 20) -> float:
    C = _C()
    for g in (num_grasps, 30):
        path = C.ranking_threshold_path(obj, budget, num_grasps=g)
        if os.path.isfile(path):
            return C.load_threshold_for_budget(obj, budget, num_grasps=g)
    return C.load_threshold(obj)


def pose_split(n: int, seed: int = 42, train: float = 0.7, val: float = 0.1):
    idx = np.random.RandomState(seed).permutation(n)
    n_tr, n_va = int(n * train), int(n * val)
    return idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]


def sample_pairs(pose_ids, n_pairs: int, seed: int):
    ids = np.asarray(pose_ids, dtype=int)
    rng = np.random.RandomState(seed)
    out, seen = [], set()
    while len(out) < n_pairs:
        a, b = rng.choice(ids, 2, replace=False)
        key = (int(min(a, b)), int(max(a, b)))
        if key in seen:
            continue
        seen.add(key)
        out.append(key)
    return out


def extract_shared_gids(item):
    if len(item) >= 6:
        return item[5]
    if len(item) >= 5:
        return item[4]
    return None


def wilson_ci(k: int, n: int, z: float = 1.96):
    if n <= 0:
        return 0.0, 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, center - half), min(1.0, center + half)


def metric_row(name: str, flags) -> dict:
    flags = np.asarray(flags, dtype=np.int32)
    n = int(flags.size)
    k = int(flags.sum())
    p, lo, hi = wilson_ci(k, n)
    return {"name": name, "k": k, "n": n, "rate": p, "ci_lo": lo, "ci_hi": hi}


def q_pair(e_sum, alpha: float = 1.0):
    e = np.asarray(e_sum, dtype=np.float64).reshape(-1)
    return float(-np.logaddexp.reduce(-e / alpha) + math.log(len(e)))


def max_f1_h(scores, labels):
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=int).reshape(-1)
    best, h = -1.0, float(s.min())
    for t in np.unique(np.percentile(s, np.linspace(0, 100, 401))):
        pred = (s <= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
        if f1 > best:
            best, h = f1, float(t)
    return h, best


def fpr_fnr(scores, labels, h):
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    y = np.asarray(labels, dtype=int).reshape(-1)
    pred = (s <= h).astype(int)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    tp = int(((pred == 1) & (y == 1)).sum())
    return {
        "h": float(h),
        "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
        "fnr": fn / (fn + tp) if (fn + tp) else 0.0,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def dump_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def forced():
    return os.environ.get("FORCE", "") == "1"


def done(path):
    return (not forced()) and os.path.isfile(path)


def load_json(path):
    with open(path) as f:
        return json.load(f)


def sk_get(row, k):
    sk = row["s_k"]
    if k in sk:
        return sk[k]
    return sk[str(k)]


def fail_query(qi=None, k_list=K_LIST):
    return {
        "query_id": qi, "r_ret": 0, "n_ret": None, "v_sel": 0,
        "s_k": {int(k): 0 for k in k_list},
        "c_k": {int(k): None for k in k_list},
        "sel_err": None, "batch_fail": None, "cmin_sel": 0,
        "hard_valid": 0, "Q_adj_mse": 0.0, "Q_range": 0.0,
        "gen_time": 0.0, "oom": True,
    }


def resume_json(path, make, fail=None):
    if done(path):
        print(f"  skip {path}", flush=True)
        return load_json(path)
    lock = path + ".lock"
    n = int(open(lock).read().strip() or "0") if os.path.isfile(lock) else 0
    if n >= 2:
        row = fail() if fail is not None else fail_query()
        dump_json(path, row)
        os.remove(lock)
        print(f"  fail-skip {path}", flush=True)
        return row
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(lock, "w") as f:
        f.write(str(n + 1))
    row = make()
    dump_json(path, row)
    if os.path.isfile(lock):
        os.remove(lock)
    return row


def empty_cuda():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def gpu_used_mib(device="cuda:0"):
    idx = str(device).split(":")[-1] if ":" in str(device) else "0"
    out = os.popen(
        f"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i {idx}"
    ).read().strip().splitlines()
    return int(out[0]) if out and out[0].isdigit() else 0


def watch_run(cmd, device="cuda:0", gpu_lim_mib=0, timeout_sec=1800, watch_sec=20):
    """Run cmd; kill the process group if GPU hits lim or the child times out."""
    import signal
    import subprocess
    print("WATCH", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, start_new_session=True)
    t0 = time.time()

    def _kill(rc):
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except OSError:
            p.kill()
        p.wait()
        return rc

    while p.poll() is None:
        time.sleep(watch_sec)
        if gpu_lim_mib and gpu_used_mib(device) >= gpu_lim_mib:
            print(f"WATCHDOG gpu>={gpu_lim_mib} MiB, kill {p.pid}", flush=True)
            return _kill(137)
        if time.time() - t0 >= timeout_sec:
            print(f"WATCHDOG timeout {timeout_sec}s, kill {p.pid}", flush=True)
            return _kill(124)
    return p.returncode


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def take_grasps(grasp_list, idx):
    g = copy.copy(grasp_list)
    src = list(grasp_list._grasp_list)
    g._grasp_list = [src[int(i)] for i in idx]
    if hasattr(grasp_list, "_source_indices"):
        g._source_indices = np.asarray(grasp_list._source_indices)[np.asarray(idx, int)]
    return g


def make_planner(ebm, h, fs_ref, grasp_list, device, obj,
                 cost_mode="Jseq", path_loss_mode="pairwise_sum",
                 lambda_reg=0.5, pair_model=None, reg_reduce="mean",
                 skeleton_mode="random", agg="sum", smooth_alpha=1.0):
    Base = _C().get_cost_mode_planner_class()
    use_ee = _C().use_ee_value_for_object(obj)

    class RevPlanner(Base):
        def _compute_batch_path_loss(self, init_pose_9d, goal_pose_9d, mid_poses_9d,
                                     test_mode=False, balance_loss_flag=False):
            if isinstance(init_pose_9d, np.ndarray):
                init_pose_9d = torch.from_numpy(init_pose_9d.astype(np.float32)).to(self.device)
            if isinstance(goal_pose_9d, np.ndarray):
                goal_pose_9d = torch.from_numpy(goal_pose_9d.astype(np.float32)).to(self.device)
            B, N, _ = mid_poses_9d.shape
            init_e = init_pose_9d.unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
            goal_e = goal_pose_9d.unsqueeze(0).unsqueeze(0).expand(B, 1, -1)
            full = torch.cat([init_e, mid_poses_9d, goal_e], dim=1)
            segs = [
                self._batch_pair_quantity_loss(full[:, i], full[:, i + 1])
                for i in range(N + 1)
            ]
            stack = torch.stack(segs, dim=1)
            if agg == "smoothmax":
                loss = smooth_alpha * torch.logsumexp(stack / smooth_alpha, dim=1)
            elif agg == "sum":
                loss = stack.sum(dim=1)
                if lambda_reg > 0 and stack.shape[1] >= 2:
                    terms = (stack[:, 1:] - stack[:, :-1]) ** 2
                    bal = terms.mean(dim=1) if reg_reduce == "mean" else terms.sum(dim=1)
                    loss = loss + lambda_reg * bal
            else:
                raise ValueError(agg)
            return loss

        def _batch_pair_quantity_loss(self, pose_a_9d, pose_b_9d):
            if pair_model is None:
                return super()._batch_pair_quantity_loss(pose_a_9d, pose_b_9d)
            g = self._grasp_feature_tensor()
            G, B = g.shape[0], pose_a_9d.shape[0]
            ae = pose_a_9d.unsqueeze(1).expand(-1, G, -1)
            be = pose_b_9d.unsqueeze(1).expand(-1, G, -1)
            ge = g.unsqueeze(0).expand(B, -1, -1)
            x = torch.cat([ae, be, ge], dim=2).reshape(B * G, -1)
            y = torch.cat([be, ae, ge], dim=2).reshape(B * G, -1)
            e = 0.5 * (pair_model(x) + pair_model(y)).squeeze(-1).reshape(B, G)
            lme = torch.logsumexp(-e, dim=1) - math.log(G)
            return -lme

        def _compute_segment_energies(self, a_pos, a_rotmat, b_pos, b_rotmat):
            if pair_model is None:
                return super()._compute_segment_energies(a_pos, a_rotmat, b_pos, b_rotmat)
            Ta = np.eye(4)
            Tb = np.eye(4)
            Ta[:3, :3], Ta[:3, 3] = a_rotmat, a_pos
            Tb[:3, :3], Tb[:3, 3] = b_rotmat, b_pos
            a9 = torch.from_numpy(self._transform_to_9d(Ta).astype(np.float32))[None].to(self.device)
            b9 = torch.from_numpy(self._transform_to_9d(Tb).astype(np.float32))[None].to(self.device)
            g = self._grasp_feature_tensor()
            G = g.shape[0]
            ae = a9.expand(G, -1)
            be = b9.expand(G, -1)
            x = torch.cat([ae, be, g], dim=1)
            y = torch.cat([be, ae, g], dim=1)
            with torch.no_grad():
                e = 0.5 * (pair_model(x) + pair_model(y))
            return e.squeeze(-1).cpu().numpy()

    return RevPlanner(
        ebm_model=ebm, shared_grasp_threshold=h,
        fs_reference_poses=fs_ref, grasp_list=grasp_list,
        device=device, cost_mode=cost_mode, use_ee_value=use_ee,
        path_loss_mode=path_loss_mode, skeleton_mode=skeleton_mode,
    )


def raw_poses(obj):
    pack = load_flat(obj)
    raw = _E().load_raw_data(
        pack["meta"]["data_path"], ratio=None,
        data_range=int(pack["meta"]["data_range"]),
    )
    return [
        (np.asarray(it[0][0], np.float64).reshape(3),
         np.asarray(it[0][1], np.float64).reshape(3, 3))
        for it in raw
    ]


def no_shared(obj, n):
    with open(nll_paths(obj)["pairs_json"]) as f:
        return json.load(f)[:n]


def graph_solvable_pairs(obj, n, k=10, seed=0):
    """Pairs whose shortest 20-grasp graph path has exactly n mid poses."""
    rows = []
    seen = set()
    for r in read_csv(nll_paths(obj)["csv"]):
        gn = str(r.get("graph_N", "")).strip()
        dh = str(r.get("dh_success", "")).strip()
        if gn != str(n) or dh not in ("1", "1.0"):
            continue
        a, b = int(r["i"]), int(r["j"])
        seen.add((min(a, b), max(a, b)))
        rows.append({
            "i": a, "j": b,
            "pair_id": int(r["pair_id"]), "graph_N": int(n),
        })
    if len(rows) < k:
        rows.extend(_sample_graph_n(obj, n, k - len(rows), seed, seen))
    if len(rows) <= k:
        return rows
    pick = np.random.RandomState(seed).choice(len(rows), k, replace=False)
    return [rows[int(i)] for i in np.sort(pick)]


def _type_mask(gs):
    m = 0
    for g in gs:
        m |= 1 << int(g)
    return int(m)


def _type_index(feas):
    type_of = [_type_mask(gs) for gs in feas]
    count = {}
    for m in type_of:
        if m:
            count[m] = count.get(m, 0) + 1
    types = list(count)
    by_g = {}
    for t in types:
        x = t
        while x:
            g = (x & -x).bit_length() - 1
            by_g.setdefault(g, []).append(t)
            x &= x - 1
    nbrs = {}
    for t in types:
        hit = set()
        x = t
        while x:
            g = (x & -x).bit_length() - 1
            hit.update(by_g[g])
            x &= x - 1
        hit.discard(t)
        nbrs[t] = list(hit)
    return {"type_of": type_of, "count": count, "type_nbrs": nbrs}


def _graph_n(feas, src, dst, tidx, nmax=5):
    if src == dst or not feas[src] or not feas[dst]:
        return None
    if not feas[src].isdisjoint(feas[dst]):
        return 0
    from collections import deque
    type_of, count, nbrs = tidx["type_of"], tidx["count"], tidx["type_nbrs"]
    ts, td = type_of[src], type_of[dst]
    if ts == 0 or td == 0:
        return None
    q = deque([(ts, 0)])
    best = {ts: 0}
    while q:
        t, depth = q.popleft()
        if depth >= 1 and (t & td) and depth <= nmax:
            return depth
        if depth >= nmax:
            continue
        cand = list(nbrs.get(t, []))
        if count.get(t, 0) >= 2:
            cand.append(t)
        for u in cand:
            need = 1 + int(u == ts) + int(u == td)
            if count.get(u, 0) < need:
                continue
            nd = depth + 1
            if nd < best.get(u, 1 << 30):
                best[u] = nd
                q.append((u, nd))
    return None


def _sample_graph_n(obj, n, k, seed, seen, max_trials=200000):
    """Search the 10k-pose G20 graph when the compare CSV has too few pairs."""
    from collections import deque
    pack = load_flat(obj)
    labs = np.asarray(pack["grouped_labels"])[:10000, :20]
    feas = [set(np.where(row > 0.5)[0].tolist()) for row in labs]
    print(f"  build type graph {obj} ...", flush=True)
    tidx = _type_index(feas)
    type_of, count, nbrs = tidx["type_of"], tidx["count"], tidx["type_nbrs"]
    types = list(count)
    poses_of = {}
    for i, t in enumerate(type_of):
        if t:
            poses_of.setdefault(t, []).append(i)
    print(f"  types={len(types)}", flush=True)
    hits = []
    for ts in types:
        q = deque([(ts, 0)])
        best = {ts: 0}
        while q:
            t, depth = q.popleft()
            if depth >= 5:
                continue
            cand = list(nbrs.get(t, []))
            if count.get(t, 0) >= 2:
                cand.append(t)
            for u in cand:
                nd = depth + 1
                if nd < best.get(u, 1 << 30):
                    best[u] = nd
                    q.append((u, nd))
        bit_d = [1 << 30] * 20
        for t, d in best.items():
            if d < 1:
                continue
            x = t
            while x:
                g = (x & -x).bit_length() - 1
                if d < bit_d[g]:
                    bit_d[g] = d
                x &= x - 1
        for td in types:
            if ts >= td or (ts & td):
                continue
            gn = min(bit_d[g] for g in range(20) if td & (1 << g))
            if gn == int(n):
                hits.append((ts, td))
    print(f"  type-pairs with N={n}: {len(hits)}", flush=True)
    rng = np.random.RandomState(seed + 17 * n)
    rng.shuffle(hits)
    out = []
    for ts, td in hits:
        ia, ib = poses_of[ts], poses_of[td]
        for _ in range(min(8, len(ia) * len(ib))):
            i = int(rng.choice(ia))
            j = int(rng.choice(ib))
            a, b = (i, j) if i < j else (j, i)
            if (a, b) in seen:
                continue
            gn = _graph_n(feas, a, b, tidx)
            if gn != int(n):
                continue
            seen.add((a, b))
            out.append({"i": a, "j": b, "pair_id": 10000 + len(out), "graph_N": int(n)})
            if len(out) >= k:
                print(f"  graph-search {obj} N={n}: {len(out)}/{k}", flush=True)
                return out
    print(f"  graph-search {obj} N={n}: {len(out)}/{k}", flush=True)
    return out


def setup_hard(obj, grasp):
    C = _C()
    obj_cm, fs = C.setup_object_env(obj)
    robot, reasoner = C.setup_robot_and_reasoner(grasp)
    return obj_cm, fs, robot, reasoner


def _seg_min_row(planner, planar_row, sk_row, T_init, T_goal):
    mid = planner._build_trajectory_from_params(planar_row, sk_row)
    traj = [T_init] + [mid[i] for i in range(len(mid))] + [T_goal]
    out = np.zeros(len(traj) - 1, dtype=np.float32)
    for s in range(len(out)):
        e = planner._compute_segment_energies(
            traj[s][:3, 3], traj[s][:3, :3],
            traj[s + 1][:3, 3], traj[s + 1][:3, :3],
        )
        out[s] = float(np.min(e))
    return out


def _running_best(hist):
    best, pp, sk = np.inf, None, None
    for losses, planar, skeleton in zip(
        hist["losses"], hist["planar_params"], hist["skeleton_indices"]
    ):
        i = int(np.argmin(losses))
        if losses[i] < best:
            best = float(losses[i])
            pp = np.asarray(planar[i]).copy()
            skn = np.asarray(skeleton)
            sk = (skn[i] if skn.ndim > 1 else skn).copy()
    return pp, np.asarray(sk, dtype=int).reshape(-1)


def _rank_history(hist, top_k):
    planar_rows, skeleton_rows, loss_rows = [], [], []
    for losses, planar, skeleton in zip(
        hist["losses"], hist["planar_params"], hist["skeleton_indices"]
    ):
        planar = np.asarray(planar)
        losses = np.asarray(losses).reshape(-1)
        skeleton = np.asarray(skeleton)
        if skeleton.ndim == 1:
            skeleton = np.broadcast_to(skeleton, (len(losses), skeleton.size))
        planar_rows.append(planar)
        skeleton_rows.append(skeleton)
        loss_rows.append(losses)
    planar = np.concatenate(planar_rows)
    skeleton = np.concatenate(skeleton_rows)
    losses = np.concatenate(loss_rows)
    order = np.argsort(losses)[:top_k]
    return planar[order], skeleton[order], losses[order]


def record_batch(planner, opt, T_init, T_goal, unified_metrics=False,
                 top_k=max(K_LIST)):
    hist = opt["history"]
    if unified_metrics:
        planar, skeleton, losses = _rank_history(hist, top_k)
        return {
            "best_pp": planar[0],
            "best_sk": skeleton[0],
            "best_seg_min": _seg_min_row(
                planner, planar[0], skeleton[0], T_init, T_goal
            ),
            "ranked_planar": planar,
            "ranked_skeleton": skeleton,
            "ranked_losses": losses,
        }
    best_pp, best_sk = _running_best(hist)
    return {
        "planar": hist["planar_params"][-1],
        "last_jseq": np.asarray(hist["losses"][-1]).reshape(-1),
        "last_sk": np.asarray(hist["skeleton_indices"][-1]),
        "best_pp": best_pp,
        "best_sk": best_sk,
        "best_seg_min": _seg_min_row(planner, best_pp, best_sk, T_init, T_goal),
    }


def hard_seq(planner, planar_row, sk_row, T_init, T_goal, reasoner, obj_cmodel):
    from trajectory_validator import _validate_segment
    mid = planner._build_trajectory_from_params(planar_row, sk_row)
    poses = [(T_init[:3, 3], T_init[:3, :3])]
    for i in range(len(mid)):
        poses.append((mid[i][:3, 3], mid[i][:3, :3]))
    poses.append((T_goal[:3, 3], T_goal[:3, :3]))
    counts = []
    for a, b in zip(poses, poses[1:]):
        r = _validate_segment(
            a[0], a[1], b[0], b[1],
            planner.grasp_list, reasoner, obj_cmodel,
            planner.ebm_model, planner.device,
            planner.ebm_model_shared_grasp_threshold,
            use_ee_value=planner.use_ee_value, energy_prefilter=False,
        )
        counts.append(int(r["shared_grasps"]))
        if not r["passed"]:
            return 0, int(min(counts))
    return 1, int(min(counts))


def alg2(planner, rec, T_init, T_goal, reasoner, obj_cmodel, k_list=K_LIST):
    if "ranked_planar" in rec:
        feasible, counts = [], []
        for planar, skeleton in zip(rec["ranked_planar"], rec["ranked_skeleton"]):
            ok, count = hard_seq(
                planner, planar, skeleton, T_init, T_goal, reasoner, obj_cmodel,
            )
            feasible.append(ok)
            counts.append(count)
        v_sel = feasible[0]
        s_k = {k: int(any(feasible[:k])) for k in k_list}
        n_pass = {k: int(sum(feasible[:k])) for k in k_list}
        return {
            "v_sel": int(v_sel), "cmin": int(counts[0]),
            "s_k": s_k, "n_pass": n_pass,
            "sv": {
                k: n_pass[k] / min(k, len(feasible)) if feasible else 0.0
                for k in k_list
            },
        }
    from trajectory_validator import validate_trajectory_candidates
    val = validate_trajectory_candidates(
        trajectories=[rec["planar"]],
        stable_indices=rec["last_sk"],
        grasp_list=planner.grasp_list,
        fs_reference_poses=planner.fs_reference_poses,
        grasp_reasoner=reasoner, obj_cmodel=obj_cmodel,
        energy_model=planner.ebm_model, device=planner.device,
        threshold=planner.ebm_model_shared_grasp_threshold,
        top_k=max(k_list),
        init_pos=T_init[:3, 3], init_rotmat=T_init[:3, :3],
        goal_pos=T_goal[:3, 3], goal_rotmat=T_goal[:3, :3],
        use_ee_value=planner.use_ee_value, energy_prefilter=False,
        ranking_scores=np.asarray(rec["last_jseq"]).reshape(-1),
    )
    v_sel, cmin = hard_seq(
        planner, rec["best_pp"], rec["best_sk"], T_init, T_goal, reasoner, obj_cmodel,
    )
    s_k = {k: int(any(r["feasible"] for r in val[:k])) for k in k_list}
    n_pass = {k: int(sum(1 for r in val[:k] if r["feasible"])) for k in k_list}
    return {
        "v_sel": int(v_sel), "cmin": int(cmin),
        "s_k": s_k, "n_pass": n_pass,
        "sv": {k: (n_pass[k] / min(k, len(val)) if val else 0.0) for k in k_list},
    }


def attach_hard(rec, planner, T_init, T_goal, reasoner, obj_cmodel, k_list=K_LIST):
    rec["hard"] = alg2(planner, rec, T_init, T_goal, reasoner, obj_cmodel, k_list)
    rec.pop("planar", None)
    return rec


def pair_score_stats(planner, planar_row, sk_row, T_init, T_goal):
    """Adjacent Q_pair dispersion on one optimized pose sequence."""
    mid = planner._build_trajectory_from_params(planar_row, sk_row)
    traj = [T_init] + [mid[i] for i in range(len(mid))] + [T_goal]
    scores = []
    with torch.no_grad():
        for a, b in zip(traj, traj[1:]):
            a9 = torch.as_tensor(
                planner._transform_to_9d(a), dtype=torch.float32, device=planner.device,
            ).reshape(1, -1)
            b9 = torch.as_tensor(
                planner._transform_to_9d(b), dtype=torch.float32, device=planner.device,
            ).reshape(1, -1)
            scores.append(float(planner._batch_pair_quantity_loss(a9, b9).item()))
    scores = np.asarray(scores)
    return {
        "Q_adj_mse": float(np.mean(np.diff(scores) ** 2)),
        "Q_range": float(np.ptp(scores)),
    }


def replay_h(recs_by_n, h, k_list=K_LIST):
    """Alg.1 on running-best seg_min; Alg.2 from cached hard of returned N."""
    n_ret = None
    for n in sorted(recs_by_n):
        if np.all(recs_by_n[n]["best_seg_min"] < h):
            n_ret = n
            break
    empty = {
        "r_ret": 0, "n_ret": None, "v_sel": 0,
        "s_k": {k: 0 for k in k_list},
        "c_k": {k: None for k in k_list},
        "sel_err": None, "batch_fail": None, "cmin_sel": None,
    }
    if n_ret is None:
        return empty
    hd = recs_by_n[n_ret]["hard"]
    skd = hd["s_k"]
    s_k = {k: int(skd[k] if k in skd else skd[str(k)]) for k in k_list}
    return {
        "r_ret": 1, "n_ret": int(n_ret), "v_sel": int(hd["v_sel"]),
        "s_k": s_k, "c_k": {k: s_k[k] for k in k_list},
        "sel_err": int(hd["v_sel"] == 0),
        "batch_fail": int(s_k[max(k_list)] == 0),
        "cmin_sel": int(hd["cmin"]),
    }


def plan_query(planner, T_init, T_goal, h, nmax, cfg, cache=False,
               reasoner=None, obj_cmodel=None, k_list=K_LIST, stop=True,
               unified_metrics=False):
    """Alg.1 running-best + h; Alg.2 last-iterate batch if reasoner is set."""
    init_9 = planner._transform_to_9d(T_init)
    goal_9 = planner._transform_to_9d(T_goal)
    recs = {}
    t0 = time.time()
    for n in range(1, nmax + 1):
        opt = planner._optimize_N_steps(
            init_9, goal_9, n,
            cfg["batch_size"], cfg["iterations"], cfg["lr"],
            WORKSPACE, cfg["noise_scale"], verbose=False,
        )
        rec = record_batch(
            planner, opt, T_init, T_goal,
            unified_metrics=unified_metrics, top_k=max(k_list),
        )
        del opt
        if reasoner is not None:
            attach_hard(rec, planner, T_init, T_goal, reasoner, obj_cmodel, k_list)
        recs[n] = rec
        print(f"    N={n} pass_h={int(np.all(rec['best_seg_min'] < h))}", flush=True)
        empty_cuda()
        if stop and np.all(rec["best_seg_min"] < h):
            break
    dt = time.time() - t0
    out = replay_h(recs, h, k_list)
    out["gen_time"] = dt
    if cache:
        out["recs"] = recs
    return out


def plan_fixed_n(planner, T_init, T_goal, h, n, cfg, reasoner, obj_cmodel, k_list=K_LIST):
    """Optimize only horizon n. C_min / V_sel are on T* even if h is not passed."""
    t0 = time.time()
    opt = planner._optimize_N_steps(
        planner._transform_to_9d(T_init), planner._transform_to_9d(T_goal), n,
        cfg["batch_size"], cfg["iterations"], cfg["lr"],
        WORKSPACE, cfg["noise_scale"], verbose=False,
    )
    rec = record_batch(planner, opt, T_init, T_goal)
    del opt
    score_stats = pair_score_stats(
        planner, rec["best_pp"], rec["best_sk"], T_init, T_goal,
    )
    attach_hard(rec, planner, T_init, T_goal, reasoner, obj_cmodel, k_list)
    out = replay_h({n: rec}, h, k_list)
    out["gen_time"] = time.time() - t0
    out["cmin_sel"] = rec["hard"]["cmin"]
    out["hard_valid"] = rec["hard"]["v_sel"]
    out.update(score_stats)
    empty_cuda()
    return out


def plan_fixed_n_top50(planner, T_init, T_goal, n, cfg, reasoner, obj_cmodel,
                       top_k=50):
    """Fixed-N optimize; C_min mean/zero on Alg.2 J_seq-ranked top-K."""
    t0 = time.time()
    opt = planner._optimize_N_steps(
        planner._transform_to_9d(T_init), planner._transform_to_9d(T_goal), n,
        cfg["batch_size"], cfg["iterations"], cfg["lr"],
        WORKSPACE, cfg["noise_scale"], verbose=False,
    )
    hist = opt["history"]
    planar = np.asarray(hist["planar_params"][-1])
    skeleton = np.asarray(hist["skeleton_indices"][-1])
    if skeleton.ndim == 1:
        skeleton = np.broadcast_to(skeleton, (len(planar), skeleton.size))
    jseq = np.asarray(hist["losses"][-1]).reshape(-1)
    del opt
    order = np.argsort(jseq)[: min(top_k, len(planar))]
    counts = []
    for i in order:
        _, cmin = hard_seq(
            planner, planar[i], skeleton[i], T_init, T_goal, reasoner, obj_cmodel,
        )
        counts.append(int(cmin))
    counts = np.asarray(counts, dtype=np.float64)
    i0 = int(order[0])
    score_stats = pair_score_stats(
        planner, planar[i0], skeleton[i0], T_init, T_goal,
    )
    empty_cuda()
    out = {
        "cmin_mean": float(counts.mean()) if counts.size else 0.0,
        "cmin_zero": float((counts == 0).mean()) if counts.size else 1.0,
        "cmin_sel": float(counts[0]) if counts.size else 0.0,
        "n_top": int(counts.size),
        "gen_time": time.time() - t0,
    }
    out.update(score_stats)
    return out


def composed_pair_scores(model, pack, pairs, device):
    feats = pack["grouped_features"]
    labs = pack["grouped_labels"]
    k = int(pack["meta"]["num_grasps"])
    pose_g = np.ascontiguousarray(feats[:, :k], dtype=np.float32)
    yk = labs[:, :k]
    n = pose_g.shape[0]
    e = np.zeros((n, k), dtype=np.float32)
    t = torch.from_numpy(pose_g.reshape(-1, pose_g.shape[-1])).to(device)
    with torch.no_grad():
        for s in range(0, t.shape[0], 4096):
            e.ravel()[s:s + 4096] = model(t[s:s + 4096]).squeeze(-1).cpu().numpy()
    grasp_s, grasp_y, pair_s, pair_y, q, cnt = [], [], [], [], [], []
    for i, j in pairs:
        es = e[i] + e[j]
        y = (yk[i] * yk[j]).astype(np.int32)
        grasp_s.append(es)
        grasp_y.append(y)
        pair_s.append(float(es.min()))
        pair_y.append(int(y.any()))
        q.append(q_pair(es))
        cnt.append(int(y.sum()))
    return {
        "grasp_s": np.concatenate(grasp_s),
        "grasp_y": np.concatenate(grasp_y),
        "pair_s": np.asarray(pair_s),
        "pair_y": np.asarray(pair_y, dtype=int),
        "q": np.asarray(q),
        "count": np.asarray(cnt),
    }


def summarize_queries(rows, k_list=(1, 10, 50)):
    r = np.array([x["r_ret"] for x in rows], dtype=int)
    out = {"Q": len(rows), "R_ret": metric_row("R_ret", r)}
    if "v_sel" in rows[0]:
        out["V_sel"] = metric_row("V_sel", [x["v_sel"] for x in rows])
    ret = [x for x in rows if x["r_ret"]]
    for k in k_list:
        sk = [sk_get(x, k) for x in rows]
        out[f"S_{k}"] = metric_row(f"S_{k}", sk)
        if ret:
            out[f"C_{k}"] = metric_row(f"C_{k}", [sk_get(x, k) for x in ret])
        else:
            out[f"C_{k}"] = {"name": f"C_{k}", "rate": None}
    if ret:
        out["N_ret_mean"] = float(np.mean([x["n_ret"] for x in ret]))
        out["sel_err"] = float(np.mean([x.get("sel_err", x.get("sel_err_soft", 0)) for x in ret]))
        out["batch_fail"] = float(np.mean([
            x.get("batch_fail", x.get("batch_fail_soft", 0)) for x in ret
        ]))
        out["gen_time_ret"] = float(np.mean([x["gen_time"] for x in ret]))
    out["gen_time_all"] = float(np.mean([x["gen_time"] for x in rows]))
    return out
