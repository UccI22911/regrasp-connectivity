#!/usr/bin/env python3
"""Offline-collect bottle groups with IK-verified SE(2) hard negatives.

Grasp pool = plan FPS top-30 (fixed candidates).
Hard-neg protocol:
  1) take feasible (T, g)
  2) perturb object pose in SE(2): (x, y, rz); keep z / stable face / grasp
  3) run IK + collision at (T', g)
  4) ONLY if infeasible → keep as hard-neg

Memory-safe:
  - compact pose list only (drop raw pickle early)
  - write each finished group into memmap immediately
  - NO GraspReasoner: direct robot.ik + collision (toggle_dbg=False)
  - backup/restore robot state + detach obj_cmodel around each check
  - recreate robot periodically + gc as a secondary leak guard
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

DEFAULT_DATA = os.path.join(
    os.path.dirname(_SCRIPT_DIR),
    "experiments", "exp1-grasp_pose", "grasp",
    "SharedGraspNetwork_bottle_experiment_data_final_352_with_goal.pickle",
)
DEFAULT_OUT = os.path.join(
    _SCRIPT_DIR, "results", "hardneg_data",
    "bottle_groups_n10000_g30_fps0_se2ik.pickle",
)


def _grasp_feature_matrix(grasp_list) -> np.ndarray:
    rows = []
    for g in grasp_list:
        pos = np.array(g.ac_pos, dtype=np.float32).flatten()
        rot6 = E.rotmat_to_6d(
            torch.from_numpy(np.asarray(g.ac_rotmat, dtype=np.float32))
        ).numpy()
        raw_ee = g.ee_values
        if raw_ee is None:
            ee = 0.0
        elif isinstance(raw_ee, (list, np.ndarray)):
            ee = float(raw_ee[0]) if len(raw_ee) else 0.0
        else:
            ee = float(raw_ee)
        rows.append(np.concatenate([pos, rot6, np.array([ee], dtype=np.float32)]))
    return np.asarray(rows, dtype=np.float32)


def _obj_pose_to_feat(pos: np.ndarray, rotmat: np.ndarray) -> np.ndarray:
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
    """Same checks as GraspReasoner, but no reasoner object / no toggle_dbg meshes.

    Protocol (aligned with reasoner.py + old feasible collectors):
      1) transform grasp to world
      2) set EE pose, reject EE-mesh collision
      3) IK (multiple); any collision-free solution ⇒ feasible
      4) always restore robot state afterwards
    """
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
            # IMPORTANT: toggle_dbg must stay False — True attaches meshmodels and leaks.
            if not robot.is_collided(obstacle_list=[obj_cmodel], toggle_dbg=False):
                return True
        return False
    finally:
        robot.restore_state()
        # Drop any temporary attach on the reused collision model.
        if hasattr(obj_cmodel, "detach"):
            try:
                obj_cmodel.detach()
            except Exception:
                pass


def mine_verified_hardneg(
    robot,
    grasp_list,
    obj_cmodel,
    pos,
    rotmat,
    local_gid: int,
    rng: np.random.Generator,
    max_scale: int = 24,
    tries_per_scale: int = 3,
    base_pos_std: float = 0.005,
    base_ang_deg: float = 5.0,
):
    """Grow SE(2) noise until (T', g) fails IK+collision. Return (pos', R', scale) or None."""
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


def _work_dir(out_path: str) -> str:
    return out_path + ".workdir"


def _setup_env():
    """Robot only — no GraspReasoner (avoids its toggle_dbg / decorator side paths)."""
    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3
    obj_cmodel, _fs = C.setup_object_env("bottle")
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
    p.add_argument("--data_path", default=DEFAULT_DATA)
    p.add_argument("--data_range", type=int, default=10000)
    p.add_argument("--num_grasps", type=int, default=30)
    p.add_argument("--n_hard", type=int, default=16)
    p.add_argument("--max_scale", type=int, default=24)
    p.add_argument("--tries_per_scale", type=int, default=3)
    p.add_argument("--base_pos_std", type=float, default=0.005)
    p.add_argument("--base_ang_deg", type=float, default=5.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_groups", type=int, default=None)
    p.add_argument("--flush_every", type=int, default=50,
                   help="Flush memmap + progress json every N groups")
    p.add_argument("--reset_env_every", type=int, default=100,
                   help="Recreate robot every N groups (leak guard)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from workdir memmap if present")
    p.add_argument("--out", default=DEFAULT_OUT)
    args = p.parse_args()

    E.set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    grasp_list = C.load_plan_grasp_candidates("bottle", top_n=args.num_grasps)
    src = np.asarray(grasp_list._source_indices, dtype=int)
    src_to_local = {int(g): j for j, g in enumerate(src)}
    grasp_np = _grasp_feature_matrix(grasp_list)  # (30, 10)
    k = int(grasp_np.shape[0])
    d = 9 + grasp_np.shape[1]
    group_size = k + int(args.n_hard)
    assert k == args.num_grasps, (k, args.num_grasps)
    print(
        f"[grasp] plan pool={C.plan_grasp_cache_tag(args.num_grasps)} "
        f"mode={grasp_list._sample_mode} seed={grasp_list._sample_seed} "
        f"src[:8]={src[:8].tolist()}"
    )

    # Compact pose list; drop raw pickle ASAP to free RAM.
    print("[data] loading and compacting poses...")
    raw = E.load_raw_data(args.data_path, ratio=None, data_range=args.data_range)
    poses = []  # list of (pos(3,), rot(3,3), local_gids list)
    n_skip_empty = 0
    for item in raw:
        gids = item[1]
        if gids is None:
            n_skip_empty += 1
            continue
        local = [src_to_local[int(g)] for g in gids if int(g) in src_to_local]
        if not local:
            n_skip_empty += 1
            continue
        pos = np.asarray(item[0][0], dtype=np.float64).reshape(3).copy()
        rot = np.asarray(item[0][1], dtype=np.float64).reshape(3, 3).copy()
        poses.append((pos, rot, local))
    del raw
    gc.collect()
    if args.max_groups is not None:
        poses = poses[: int(args.max_groups)]
    n_total = len(poses)
    print(f"[base] groups={n_total} skipped_no_pos_in_g30={n_skip_empty}")

    out_abs = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    wdir = _work_dir(out_abs)
    os.makedirs(wdir, exist_ok=True)
    feat_path = os.path.join(wdir, "features.memmap")
    lab_path = os.path.join(wdir, "labels.memmap")
    scale_path = os.path.join(wdir, "hard_scales.memmap")
    prog_path = os.path.join(wdir, "progress.json")

    start_i = 0
    if args.resume and os.path.isfile(prog_path) and os.path.isfile(feat_path):
        with open(prog_path, "r") as f:
            prog = json.load(f)
        if (int(prog.get("n_total", -1)) == n_total
                and int(prog.get("n_hard", -1)) == args.n_hard
                and int(prog.get("seed", -1)) == args.seed):
            start_i = int(prog.get("n_done", 0))
            print(f"[resume] continue from group {start_i}/{n_total}")
        else:
            print("[resume] progress mismatch → start fresh")
            start_i = 0

    # Preallocate on-disk memmaps (constant RAM).
    mode = "r+" if start_i > 0 else "w+"
    feats_mm = np.memmap(
        feat_path, dtype=np.float32, mode=mode, shape=(n_total, group_size, d)
    )
    labs_mm = np.memmap(
        lab_path, dtype=np.float32, mode=mode, shape=(n_total, group_size)
    )
    scales_mm = np.memmap(
        scale_path, dtype=np.int16, mode=mode, shape=(n_total, args.n_hard)
    )

    print("[env] setup robot (no reasoner; direct IK+collision)...")
    obj_cmodel, robot = _setup_env()

    n_hard_fail_group = 0
    n_verified = 0
    n_pad_pool = 0
    scale_sum = 0.0
    scale_cnt = 0
    # restore counters if resuming
    if start_i > 0 and os.path.isfile(prog_path):
        with open(prog_path, "r") as f:
            prog = json.load(f)
        n_hard_fail_group = int(prog.get("n_hard_fail_group", 0))
        n_verified = int(prog.get("n_verified_hard", 0))
        n_pad_pool = int(prog.get("n_pad_pool_neg", 0))
        scale_sum = float(prog.get("scale_sum", 0.0))
        scale_cnt = int(prog.get("scale_cnt", 0))

    t0 = time.time()
    spot_ok = 0

    try:
        for gi in range(start_i, n_total):
            pos, rot, local = poses[gi]
            obj = _obj_pose_to_feat(pos, rot)
            pool_feats = np.concatenate(
                [np.tile(obj[None, :], (k, 1)), grasp_np], axis=1
            ).astype(np.float32)
            pool_labels = np.zeros(k, dtype=np.float32)
            pool_labels[np.asarray(local, dtype=int)] = 1.0

            hard_feats = np.zeros((args.n_hard, d), dtype=np.float32)
            scales = np.zeros(args.n_hard, dtype=np.int16)
            n_got = 0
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
                # cheap spot-check first few
                if spot_ok < 8:
                    assert not _is_feasible(
                        robot, grasp_list, obj_cmodel, pos2, rot2, gid
                    )
                    spot_ok += 1

            if n_got < args.n_hard:
                n_hard_fail_group += 1
                neg_idx = np.where(pool_labels < 0.5)[0]
                for hi in range(n_got, args.n_hard):
                    if len(neg_idx) == 0:
                        hard_feats[hi] = (
                            hard_feats[n_got - 1] if n_got > 0 else pool_feats[0]
                        )
                        scales[hi] = np.int16(-1 if n_got > 0 else -2)
                    else:
                        j = int(neg_idx[int(rng.integers(0, len(neg_idx)))])
                        hard_feats[hi] = pool_feats[j]
                        scales[hi] = np.int16(0)
                        n_pad_pool += 1

            # Write this group immediately to disk-backed memmap.
            feats_mm[gi, :k, :] = pool_feats
            feats_mm[gi, k:, :] = hard_feats
            labs_mm[gi, :k] = pool_labels
            labs_mm[gi, k:] = 0.0
            scales_mm[gi, :] = scales

            done = gi + 1
            if done % args.flush_every == 0 or done == 1 or done == n_total:
                feats_mm.flush()
                labs_mm.flush()
                scales_mm.flush()
                prog = {
                    "n_done": done,
                    "n_total": n_total,
                    "n_hard": int(args.n_hard),
                    "seed": int(args.seed),
                    "n_hard_fail_group": n_hard_fail_group,
                    "n_verified_hard": n_verified,
                    "n_pad_pool_neg": n_pad_pool,
                    "scale_sum": scale_sum,
                    "scale_cnt": scale_cnt,
                }
                with open(prog_path, "w") as f:
                    json.dump(prog, f)
                elapsed = time.time() - t0
                # rate relative to this run's processed count
                processed = done - start_i
                rate = processed / max(elapsed, 1e-6)
                eta = (n_total - done) / max(rate, 1e-6)
                print(
                    f"[{done}/{n_total}] {rate:.2f} grp/s eta={eta/60:.1f}min "
                    f"last_verified={int((scales > 0).sum())}/{args.n_hard} "
                    f"fail_groups={n_hard_fail_group} "
                    f"verified_total={n_verified}",
                    flush=True,
                )

            if args.reset_env_every > 0 and done % args.reset_env_every == 0:
                print(f"[env] recreate robot at {done}", flush=True)
                _teardown_env(obj_cmodel, robot)
                obj_cmodel, robot = _setup_env()
                gc.collect()

    finally:
        try:
            feats_mm.flush()
            labs_mm.flush()
            scales_mm.flush()
        except Exception:
            pass
        _teardown_env(obj_cmodel, robot)

    print(f"[check] spot-verified infeasible hard-negs: {spot_ok}")

    # Assemble final pickle from memmap (streaming copy, then free).
    print("[pack] building final pickle from memmap...")
    features = np.array(feats_mm, dtype=np.float32)
    labels = np.array(labs_mm, dtype=np.float32)
    hard_scales = np.array(scales_mm, dtype=np.int16)
    del feats_mm, labs_mm, scales_mm
    gc.collect()

    n_pos = int(labels.sum())
    n_tot = int(labels.size)
    meta = {
        "object": "bottle",
        "data_path": os.path.abspath(args.data_path),
        "data_range": int(args.data_range),
        "grasp_selection": f"{C.PLAN_GRASP_SAMPLE}:{C.PLAN_GRASP_SEED}",
        "grasp_tag": C.plan_grasp_cache_tag(args.num_grasps),
        "source_indices": src.tolist(),
        "n_groups": n_total,
        "n_pool_grasps": int(k),
        "n_hard": int(args.n_hard),
        "group_size": int(group_size),
        "feat_dim": int(d),
        "hardneg_mode": "object_se2_ik_verified",
        "jaw_perturbed": False,
        "grasp_perturbed": False,
        "obj_z_perturbed": False,
        "ik_collision_verified": True,
        "base_pos_std": float(args.base_pos_std),
        "base_ang_deg": float(args.base_ang_deg),
        "max_scale": int(args.max_scale),
        "tries_per_scale": int(args.tries_per_scale),
        "seed": int(args.seed),
        "n_pos": n_pos,
        "n_tot": n_tot,
        "pos_rate": n_pos / max(n_tot, 1),
        "skipped_no_pos_in_pool": int(n_skip_empty),
        "n_hard_fail_group": int(n_hard_fail_group),
        "n_verified_hard": int(n_verified),
        "n_pad_pool_neg": int(n_pad_pool),
        "verified_hard_rate": n_verified / max(n_total * args.n_hard, 1),
        "hard_scale_mean": (scale_sum / scale_cnt) if scale_cnt else None,
        "streamed_memmap": True,
    }
    payload = {
        "meta": meta,
        "features": features,
        "labels": labels,
        "hard_scales": hard_scales,
    }
    tmp_out = out_abs + ".tmp"
    with open(tmp_out, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp_out, out_abs)

    # Cleanup workdir after successful pack.
    for fp in (feat_path, lab_path, scale_path, prog_path):
        try:
            os.remove(fp)
        except OSError:
            pass
    try:
        os.rmdir(wdir)
    except OSError:
        pass
    # Remove stale OOM partial if any
    stale = out_abs + ".partial.pkl"
    if os.path.isfile(stale):
        try:
            os.remove(stale)
        except OSError:
            pass

    print(f"[OK] wrote {out_abs}  elapsed={(time.time()-t0)/60:.1f}min")
    for kk, vv in meta.items():
        if kk == "source_indices":
            print(f"  {kk}: {vv[:10]}... ({len(vv)} ids)")
        else:
            print(f"  {kk}: {vv}")


if __name__ == "__main__":
    main()
