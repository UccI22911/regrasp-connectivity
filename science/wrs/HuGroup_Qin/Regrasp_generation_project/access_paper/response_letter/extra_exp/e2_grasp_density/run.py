#!/usr/bin/env python3
"""E2: grasp-pool size / sampling vs edge coverage, Q_pair, and hard S_K."""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import lib as L
import _common as C


def edge_retention(obj, ref_ids, m_ids, n_pairs=2000):
    data = L.load_pickle(C.get_shared_pose_data_path(obj))
    skip = 10000
    pool = data[skip:skip + n_pairs] if len(data) > skip else data[:n_pairs]
    ref, both = 0, 0
    rs, ms = set(int(i) for i in ref_ids), set(int(i) for i in m_ids)
    for item in pool:
        gids = L.extract_shared_gids(item) or []
        gids = set(int(g) for g in gids)
        if gids & rs:
            ref += 1
            if gids & ms:
                both += 1
    return {"n_ref_edges": ref, "n_kept": both, "coverage": (both / ref) if ref else 0.0}


def pose_energies(model, pose, gfeat, device):
    n, g = len(pose), len(gfeat)
    out = np.zeros((n, g), np.float32)
    gt = torch.from_numpy(np.asarray(gfeat, np.float32)).to(device)
    pt = torch.from_numpy(np.asarray(pose, np.float32)).to(device)
    step = max(1, 4096 // g)
    with torch.no_grad():
        for s in range(0, n, step):
            t = pt[s:s + step]
            b = t.shape[0]
            x = torch.cat(
                [t.unsqueeze(1).expand(b, g, -1), gt.unsqueeze(0).expand(b, g, -1)],
                -1,
            ).reshape(b * g, -1)
            out[s:s + b] = model(x).squeeze(-1).reshape(b, g).cpu().numpy()
    return out


def run_qpair(obj, m_list, modes, seeds, n_pairs, pair_seed, device):
    path = os.path.join(L.RESULTS, "e2", f"{obj}_qpair.json")
    if L.done(path):
        print("skip", path)
        return path
    ebm, dim, pack = L.load_nll_ebm(obj, device)
    pose = np.ascontiguousarray(pack["grouped_features"][:, 0, :9], np.float32)
    _, _, te = L.pose_split(len(pose))
    pairs = L.sample_pairs(te, n_pairs, pair_seed)
    g_ref = C.load_grasp_candidates(obj, top_n=200, seed=0, sample="fps")
    gfeat = C.build_grasp_features(
        g_ref, device, use_ee_value=C.use_ee_value_for_object(obj),
    ).detach().cpu().numpy()
    if pose.shape[1] + gfeat.shape[1] != dim:
        raise ValueError(f"{obj} feat {pose.shape[1]}+{gfeat.shape[1]} != {dim}")
    used = np.unique(np.asarray(pairs, int).ravel())
    e = pose_energies(ebm, pose[used], gfeat, device)
    imap = {int(p): i for i, p in enumerate(used)}
    q_ref = np.array([L.q_pair(e[imap[i]] + e[imap[j]]) for i, j in pairs])
    rows = []
    for m in m_list:
        for mode in modes:
            for seed in seeds:
                if m >= len(gfeat):
                    idx = np.arange(len(gfeat))
                elif mode == "fps":
                    idx = C._fps_grasp_indices(g_ref._grasp_list, m, seed)
                else:
                    idx = np.random.RandomState(seed).choice(len(gfeat), m, False)
                q = np.array([L.q_pair(e[imap[i], idx] + e[imap[j], idx]) for i, j in pairs])
                rho = spearmanr(q, q_ref)
                r = pearsonr(q, q_ref)
                row = {
                    "obj": obj, "m": int(m), "mode": mode, "seed": int(seed),
                    "mae": float(np.mean(np.abs(q - q_ref))),
                    "rmse": float(np.sqrt(np.mean((q - q_ref) ** 2))),
                    "spearman": float(getattr(rho, "statistic", rho[0])),
                    "pearson": float(getattr(r, "statistic", r[0])),
                    "n_pairs": len(pairs), "n_ref": int(len(gfeat)),
                }
                rows.append(row)
                print(
                    f"{obj} m={m} {mode} s={seed} "
                    f"mae={row['mae']:.4f} rho={row['spearman']:.3f}",
                    flush=True,
                )
    mean = []
    for m in m_list:
        for mode in modes:
            sub = [r for r in rows if r["m"] == m and r["mode"] == mode]
            mean.append({
                "obj": obj, "m": int(m), "mode": mode,
                "mae": float(np.mean([r["mae"] for r in sub])),
                "spearman": float(np.mean([r["spearman"] for r in sub])),
            })
    L.dump_json(path, {"q_ref_mean": float(q_ref.mean()), "mean": mean, "rows": rows})
    print(path)
    return path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj", default="bottle")
    p.add_argument("--m_list", default="25,50,100,200")
    p.add_argument("--modes", default="random,fps")
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--n_pairs", type=int, default=80)
    p.add_argument("--n_qpairs", type=int, default=2000)
    p.add_argument("--qpair_seed", type=int, default=123)
    p.add_argument("--nmax", type=int, default=5)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--skip_plan", action="store_true")
    p.add_argument("--qpair", action="store_true")
    args = p.parse_args()
    m_list = [int(x) for x in args.m_list.split(",")]
    modes = args.modes.split(",")
    seeds = [int(x) for x in args.seeds.split(",")]
    if args.qpair:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
        for obj in args.obj.split(","):
            run_qpair(obj, m_list, modes, seeds, args.n_qpairs, args.qpair_seed, device)
        return
    tag = "cov" if args.skip_plan else "plan"
    path = os.path.join(L.RESULTS, "e2", f"{args.obj}_{tag}.json")
    if L.done(path):
        print("skip", path)
        return
    g_ref = C.load_grasp_candidates(args.obj, top_n=200, seed=0, sample="fps")
    ref_src = np.asarray(g_ref._source_indices, dtype=int)
    table = []
    if args.skip_plan:
        for m in m_list:
            for mode in modes:
                for seed in seeds:
                    gm = C.load_grasp_candidates(
                        args.obj, top_n=m, seed=seed,
                        sample="fps" if mode == "fps" else "shuffle",
                    )
                    cov = edge_retention(args.obj, ref_src, gm._source_indices)
                    table.append({"obj": args.obj, "m": m, "mode": mode, "seed": seed, **cov})
                    print(f"m={m} {mode} seed={seed} cov={cov['coverage']:.3f}", flush=True)
        L.dump_json(path, table)
        print(path)
        return
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    ebm, _, _ = L.load_nll_ebm(args.obj, device)
    h = L.load_h(args.obj)
    raw = L.no_shared(args.obj, args.n_pairs)
    poses = L.raw_poses(args.obj)
    obj_cm, fs, robot, reasoner = L.setup_hard(args.obj, g_ref)
    for m in m_list:
        for mode in modes:
            for seed in seeds:
                gm = C.load_grasp_candidates(
                    args.obj, top_n=m, seed=seed,
                    sample="fps" if mode == "fps" else "shuffle",
                )
                cov = edge_retention(args.obj, ref_src, gm._source_indices)
                row = {"obj": args.obj, "m": m, "mode": mode, "seed": seed, **cov}
                planner = L.make_planner(ebm, h, fs, gm, device, args.obj)
                qrows = []
                for qi, rec in enumerate(raw):
                    qp = os.path.join(
                        L.RESULTS, "e2", args.obj, f"m{m}_{mode}_s{seed}", f"q{qi}.json",
                    )

                    def _do(rec=rec, qi=qi, planner=planner):
                        C.set_init_seed(0)
                        T0 = C.make_T(*poses[int(rec["i"])])
                        T1 = C.make_T(*poses[int(rec["j"])])
                        r = L.plan_query(
                            planner, T0, T1, h, args.nmax, L.PLAN_SMALL,
                            reasoner=reasoner, obj_cmodel=obj_cm,
                        )
                        r["query_id"] = qi
                        return r

                    qrows.append(L.resume_json(qp, _do, fail=lambda qi=qi: L.fail_query(qi)))
                row.update(L.summarize_queries(qrows))
                table.append(row)
                C.cleanup(planner)
                print(f"m={m} {mode} seed={seed} cov={cov['coverage']:.3f}", flush=True)
    L.dump_json(path, table)
    C.cleanup(obj_cm, fs, g_ref, robot, reasoner)
    print(path)


if __name__ == "__main__":
    main()
