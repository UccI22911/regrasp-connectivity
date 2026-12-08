#!/usr/bin/env python3
"""Collect bottle (T,g) data for contrastive_nll EBM: 5k poses × FPS-5 grasps + SE(2) hard-negs.

Protocol
--------
1) FPS-select 5 grasps from the full bottle pool (same spread method as
   Shared_grasp_project/.../grasp_candidate_data_generation.py).
2) Take data_range=5000 object poses from SharedGraspNetwork data; label each
   of the 5 grasps using stored available_gids  →  base size = 5000 × 5.
3) For each feasible (T, g) seed, mine SE(2) IK-verified hard-negs (T', g).
4) Save flat arrays for EnergyBasedLoss (nll + contrastive + L2 reg).

Memory-safe: no GraspReasoner; direct IK; backup/restore; periodic robot reset;
memmap streaming + resume.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
import time

import numpy as np
import torch

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_TRAIN_DIR = os.path.join(os.path.dirname(_SCRIPT_DIR), "train")
sys.path.insert(0, _SCRIPT_DIR)
sys.path.insert(0, _TRAIN_DIR)
import _common as C
import energy_model_train as E

def _grasp_feature_matrix(grasp_list, use_ee_value: bool = True) -> np.ndarray:
    rows = []
    for g in grasp_list:
        pos = np.array(g.ac_pos, dtype=np.float32).flatten()
        rot6 = E.rotmat_to_6d(
            torch.from_numpy(np.asarray(g.ac_rotmat, dtype=np.float32))
        ).numpy()
        if use_ee_value:
            raw_ee = g.ee_values
            if raw_ee is None:
                ee = 0.0
            elif isinstance(raw_ee, (list, np.ndarray)):
                ee = float(raw_ee[0]) if len(raw_ee) else 0.0
            else:
                ee = float(raw_ee)
            rows.append(np.concatenate([pos, rot6, np.array([ee], dtype=np.float32)]))
        else:
            rows.append(np.concatenate([pos, rot6]))
    return np.asarray(rows, dtype=np.float32)


def _obj_pose_to_feat(pos, rotmat) -> np.ndarray:
    pos = np.asarray(pos, dtype=np.float32).flatten()
    rot6 = E.rotmat_to_6d(
        torch.from_numpy(np.asarray(rotmat, dtype=np.float32))
    ).numpy()
    return np.concatenate([pos, rot6]).astype(np.float32)


def _rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _ee_width(grasp) -> float:
    raw = grasp.ee_values
    if raw is None:
        return 0.0
    if isinstance(raw, (list, np.ndarray)):
        return float(raw[0]) if len(raw) else 0.0
    return float(raw)


def _is_feasible(robot, grasp_list, obj_cmodel, pos, rotmat, local_gid: int) -> bool:
    pos = np.asarray(pos, dtype=float).reshape(3)
    rotmat = np.asarray(rotmat, dtype=float).reshape(3, 3)
    grasp = grasp_list[int(local_gid)]
    grasp_pos = pos + rotmat.dot(np.asarray(grasp.ac_pos, dtype=float).reshape(3))
    grasp_rot = rotmat.dot(np.asarray(grasp.ac_rotmat, dtype=float).reshape(3, 3))
    ee_w = _ee_width(grasp)
    obj_cmodel.pos = pos
    obj_cmodel.rotmat = rotmat
    robot.backup_state()
    try:
        robot.end_effector.grip_at_by_pose(
            jaw_center_pos=grasp_pos,
            jaw_center_rotmat=grasp_rot,
            jaw_width=ee_w,
        )
        if robot.end_effector.is_mesh_collided(cmodel_list=[obj_cmodel]):
            return False
        jnt_values = robot.ik(grasp_pos, grasp_rot, option="multiple")
        if jnt_values is None:
            return False
        for jnt in jnt_values:
            robot.goto_given_conf(jnt_values=jnt)
            if not robot.is_collided(obstacle_list=[obj_cmodel], toggle_dbg=False):
                return True
        return False
    finally:
        robot.restore_state()
        if hasattr(obj_cmodel, "detach"):
            try:
                obj_cmodel.detach()
            except Exception:
                pass


def mine_verified_hardneg(
    robot, grasp_list, obj_cmodel, pos, rotmat, local_gid, rng,
    max_scale=24, tries_per_scale=3, base_pos_std=0.005, base_ang_deg=5.0,
):
    pos = np.asarray(pos, dtype=np.float64).reshape(3)
    rotmat = np.asarray(rotmat, dtype=np.float64).reshape(3, 3)
    for scale in range(1, max_scale + 1):
        pos_std = base_pos_std * scale
        ang_std = np.deg2rad(base_ang_deg * scale)
        for _ in range(tries_per_scale):
            dxy = rng.normal(0.0, pos_std, size=2)
            dang = float(rng.normal(0.0, ang_std))
            pos2 = pos.copy()
            pos2[0] += dxy[0]
            pos2[1] += dxy[1]
            rot2 = _rot_z(dang) @ rotmat
            if not _is_feasible(robot, grasp_list, obj_cmodel, pos2, rot2, local_gid):
                return pos2.astype(np.float32), rot2.astype(np.float32), int(scale)
    return None


def _setup_env(obj_name: str):
    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3
    obj_cmodel, _fs = C.setup_object_env(obj_name)
    robot = nova2_gripper_v3(enable_cc=True)
    return obj_cmodel, robot


def _teardown_env(obj_cmodel, robot):
    if obj_cmodel is not None and hasattr(obj_cmodel, "detach"):
        try:
            obj_cmodel.detach()
        except Exception:
            pass
    for o in (robot, obj_cmodel):
        try:
            del o
        except Exception:
            pass
    gc.collect()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--obj_name", default="bottle")
    p.add_argument("--data_path", default="",
                   help="Default: shared pose data for --obj_name")
    p.add_argument("--data_range", type=int, default=5000)
    p.add_argument("--num_grasps", type=int, default=5)
    p.add_argument("--fps_seed", type=int, default=0,
                   help="FPS grasp selection seed (plan convention: 0)")
    p.add_argument("--n_hard", type=int, default=5,
                   help="Max verified hard-negs to mine per pose")
    p.add_argument("--max_scale", type=int, default=24)
    p.add_argument("--tries_per_scale", type=int, default=3)
    p.add_argument("--base_pos_std", type=float, default=0.005)
    p.add_argument("--base_ang_deg", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--flush_every", type=int, default=50)
    p.add_argument("--reset_env_every", type=int, default=100)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", default="",
                   help="Output pickle; default auto from n/g/fps tag")
    args = p.parse_args()
    obj_name = args.obj_name
    if obj_name not in C.OBJECT_REGISTRY:
        raise KeyError(f"Unknown object: {obj_name}")
    use_ee = C.use_ee_value_for_object(obj_name)
    if not args.data_path:
        args.data_path = C.get_shared_pose_data_path(obj_name)
    if not args.out:
        args.out = os.path.join(
            _SCRIPT_DIR, "results", "hardneg_data",
            f"{obj_name}_flat_n{args.data_range}_g{args.num_grasps}"
            f"_fps{args.fps_seed}_se2ik_nll.pickle",
        )

    fs_info = C.preflight_fs_reference(obj_name, strict=True)
    E.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    grasp_list = C.load_grasp_candidates(
        obj_name, top_n=args.num_grasps, seed=args.fps_seed, sample="fps",
    )
    src = np.asarray(grasp_list._source_indices, dtype=int)
    src_to_local = {int(g): j for j, g in enumerate(src)}
    grasp_np = _grasp_feature_matrix(grasp_list, use_ee_value=use_ee)
    k = int(grasp_np.shape[0])
    d = 9 + grasp_np.shape[1]
    assert k == args.num_grasps, (k, args.num_grasps)
    assert d == (19 if use_ee else 18), (d, use_ee)
    print(
        f"[grasp] {obj_name} FPS g{k} seed={args.fps_seed} src={src.tolist()} "
        f"mode={grasp_list._sample_mode} feat_dim={d}"
    )

    print(f"[data] loading poses from {args.data_path}")
    raw = E.load_raw_data(args.data_path, ratio=None, data_range=args.data_range)
    poses = []
    for item in raw:
        gids = item[1]
        local = []
        if gids is not None:
            local = [src_to_local[int(g)] for g in gids if int(g) in src_to_local]
        pos = np.asarray(item[0][0], dtype=np.float64).reshape(3).copy()
        rot = np.asarray(item[0][1], dtype=np.float64).reshape(3, 3).copy()
        poses.append((pos, rot, local))
    del raw
    gc.collect()
    n_pose = len(poses)
    print(f"[base] poses={n_pose}  base_(T,g)={n_pose * k}  "
          f"poses_with_any_pos={sum(1 for _, _, loc in poses if loc)}")

    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    wdir = out_abs + ".workdir"
    os.makedirs(wdir, exist_ok=True)
    # Per-pose: k pool + n_hard hardneg slots
    group_size = k + int(args.n_hard)
    feat_path = os.path.join(wdir, "features.memmap")
    lab_path = os.path.join(wdir, "labels.memmap")
    scale_path = os.path.join(wdir, "hard_scales.memmap")
    prog_path = os.path.join(wdir, "progress.json")

    start_i = 0
    if args.resume and os.path.isfile(prog_path) and os.path.isfile(feat_path):
        with open(prog_path) as f:
            prog = json.load(f)
        if (int(prog.get("n_total", -1)) == n_pose
                and int(prog.get("n_hard", -1)) == args.n_hard
                and int(prog.get("num_grasps", -1)) == k
                and int(prog.get("seed", -1)) == args.seed):
            start_i = int(prog.get("n_done", 0))
            print(f"[resume] from {start_i}/{n_pose}")
        else:
            print("[resume] mismatch → start fresh")

    mode = "r+" if start_i > 0 else "w+"
    feats_mm = np.memmap(
        feat_path, dtype=np.float32, mode=mode, shape=(n_pose, group_size, d)
    )
    labs_mm = np.memmap(
        lab_path, dtype=np.float32, mode=mode, shape=(n_pose, group_size)
    )
    scales_mm = np.memmap(
        scale_path, dtype=np.int16, mode=mode, shape=(n_pose, args.n_hard)
    )

    print("[env] setup robot (direct IK, no reasoner)...")
    obj_cmodel, robot = _setup_env(obj_name)

    n_verified = 0
    n_hard_fail = 0
    scale_sum = 0.0
    scale_cnt = 0
    if start_i > 0 and os.path.isfile(prog_path):
        with open(prog_path) as f:
            prog = json.load(f)
        n_verified = int(prog.get("n_verified_hard", 0))
        n_hard_fail = int(prog.get("n_hard_fail", 0))
        scale_sum = float(prog.get("scale_sum", 0.0))
        scale_cnt = int(prog.get("scale_cnt", 0))

    t0 = time.time()
    try:
        for gi in range(start_i, n_pose):
            pos, rot, local = poses[gi]
            obj = _obj_pose_to_feat(pos, rot)
            pool_feats = np.concatenate(
                [np.tile(obj[None, :], (k, 1)), grasp_np], axis=1
            ).astype(np.float32)
            pool_labels = np.zeros(k, dtype=np.float32)
            if local:
                pool_labels[np.asarray(local, dtype=int)] = 1.0

            hard_feats = np.zeros((args.n_hard, d), dtype=np.float32)
            scales = np.zeros(args.n_hard, dtype=np.int16)
            n_got = 0
            if local:
                for hi in range(args.n_hard):
                    gid = int(local[int(rng.integers(0, len(local)))])
                    mined = mine_verified_hardneg(
                        robot, grasp_list, obj_cmodel, pos, rot, gid, rng,
                        max_scale=args.max_scale,
                        tries_per_scale=args.tries_per_scale,
                        base_pos_std=args.base_pos_std,
                        base_ang_deg=args.base_ang_deg,
                    )
                    if mined is None:
                        break
                    pos2, rot2, scale = mined
                    obj2 = _obj_pose_to_feat(pos2, rot2)
                    hard_feats[hi] = np.concatenate([obj2, grasp_np[gid]], axis=0)
                    scales[hi] = np.int16(scale)
                    n_got += 1
                    n_verified += 1
                    scale_sum += float(scale)
                    scale_cnt += 1
            if n_got < args.n_hard:
                n_hard_fail += 1
                # pad unused hard slots with a random pool-negative (or zeros)
                neg_idx = np.where(pool_labels < 0.5)[0]
                for hi in range(n_got, args.n_hard):
                    if len(neg_idx):
                        j = int(neg_idx[int(rng.integers(0, len(neg_idx)))])
                        hard_feats[hi] = pool_feats[j]
                        scales[hi] = np.int16(0)  # pool-neg pad, not verified hard
                    else:
                        hard_feats[hi] = pool_feats[0]
                        scales[hi] = np.int16(-1)

            feats_mm[gi, :k, :] = pool_feats
            feats_mm[gi, k:, :] = hard_feats
            labs_mm[gi, :k] = pool_labels
            labs_mm[gi, k:] = 0.0
            scales_mm[gi, :] = scales

            done = gi + 1
            if done % args.flush_every == 0 or done == 1 or done == n_pose:
                feats_mm.flush()
                labs_mm.flush()
                scales_mm.flush()
                with open(prog_path, "w") as f:
                    json.dump({
                        "n_done": done, "n_total": n_pose,
                        "n_hard": int(args.n_hard), "num_grasps": k,
                        "seed": int(args.seed),
                        "n_verified_hard": n_verified,
                        "n_hard_fail": n_hard_fail,
                        "scale_sum": scale_sum, "scale_cnt": scale_cnt,
                    }, f)
                elapsed = time.time() - t0
                rate = (done - start_i) / max(elapsed, 1e-6)
                eta = (n_pose - done) / max(rate, 1e-6)
                print(
                    f"[{done}/{n_pose}] {rate:.2f} pose/s eta={eta/60:.1f}min "
                    f"verified_hard={n_verified} hard_fail_poses={n_hard_fail}",
                    flush=True,
                )

            if args.reset_env_every > 0 and done % args.reset_env_every == 0:
                print(f"[env] recreate robot at {done}", flush=True)
                _teardown_env(obj_cmodel, robot)
                obj_cmodel, robot = _setup_env(obj_name)
                gc.collect()
    finally:
        try:
            feats_mm.flush(); labs_mm.flush(); scales_mm.flush()
        except Exception:
            pass
        _teardown_env(obj_cmodel, robot)

    # Pack flat training arrays: base 5k×5 + verified hard-negs only
    print("[pack] building flat (feature, label) arrays...")
    feats = np.array(feats_mm, dtype=np.float32)
    labs = np.array(labs_mm, dtype=np.float32)
    scales = np.array(scales_mm, dtype=np.int16)
    del feats_mm, labs_mm, scales_mm
    gc.collect()

    base_f = feats[:, :k, :].reshape(-1, d)
    base_l = labs[:, :k].reshape(-1)
    hard_f = feats[:, k:, :].reshape(-1, d)
    hard_s = scales.reshape(-1)
    verified = hard_s > 0
    hard_f = hard_f[verified]
    hard_l = np.zeros(hard_f.shape[0], dtype=np.float32)

    features = np.concatenate([base_f, hard_f], axis=0)
    labels = np.concatenate([base_l, hard_l], axis=0)
    n_pos = int(labels.sum())
    meta = {
        "object": obj_name,
        "obj_name": obj_name,
        "data_path": os.path.abspath(args.data_path),
        "data_range": int(args.data_range),
        "num_grasps": k,
        "grasp_selection": f"fps:{int(args.fps_seed)}",
        "fps_seed": int(args.fps_seed),
        "grasp_source_indices": src.tolist(),
        "n_poses": n_pose,
        "n_base_tg": int(n_pose * k),
        "n_verified_hard": int(verified.sum()),
        "n_flat_total": int(labels.size),
        "n_pos": n_pos,
        "pos_rate": n_pos / max(int(labels.size), 1),
        "hardneg_mode": "object_se2_ik_verified",
        "ik_collision_verified": True,
        "loss_target": "contrastive_nll",
        "feat_dim": d,
        "use_ee_value": bool(use_ee),
        "n_stable": int(fs_info["n_stable"]),
        "expected_n_stable": fs_info.get("expected_n_stable"),
        "fs_poses_pickle": fs_info.get("fs_poses_pickle"),
        "seed": int(args.seed),
        "verified_hard_rate": float(verified.sum()) / max(n_pose * args.n_hard, 1),
        "hard_scale_mean": (scale_sum / scale_cnt) if scale_cnt else None,
    }
    payload = {
        "meta": meta,
        "features": features,
        "labels": labels,
        "hard_scales_flat": hard_s[verified],
        "grouped_features": feats,  # keep for debugging / plots
        "grouped_labels": labs,
        "hard_scales": scales,
    }
    tmp = out_abs + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, out_abs)
    print(f"[OK] wrote {out_abs}")
    print(
        f"[OK] base={meta['n_base_tg']} hard={meta['n_verified_hard']} "
        f"flat_total={meta['n_flat_total']} pos_rate={meta['pos_rate']:.3f}"
    )

    for fp in (feat_path, lab_path, scale_path, prog_path):
        try:
            os.remove(fp)
        except OSError:
            pass
    try:
        os.rmdir(wdir)
    except OSError:
        pass


if __name__ == "__main__":
    main()
