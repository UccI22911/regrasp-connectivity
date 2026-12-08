#!/usr/bin/env python3
"""Recover FSReferencePoses from an EBM shared-grasp training pickle.

Training samples store
    [init_pose, init_gids, stable_idx, goal_pose, ...]
with
    init_rotmat = Rz(theta) @ base_rotmat
    init_pos    = [x, y, base_z]

For each stable_idx we remove world-yaw, average the resulting rotations, and
keep z = mean(base_z). Output is consumed by extra_experimenets/_common.py via
OBJECT_REGISTRY['...']['fs_poses_pickle'].
"""

from __future__ import annotations

import argparse
import os
import pickle
from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation


def remove_yaw(R: np.ndarray) -> np.ndarray:
    yaw, pitch, roll = Rotation.from_matrix(R).as_euler("ZYX")
    return Rotation.from_euler("ZYX", [0.0, pitch, roll]).as_matrix()


def average_rotations(rots: np.ndarray) -> np.ndarray:
    M = rots.mean(axis=0)
    U, _, Vt = np.linalg.svd(M)
    R_avg = U @ Vt
    if np.linalg.det(R_avg) < 0:
        U[:, -1] *= -1
        R_avg = U @ Vt
    return R_avg


def extract_poses(train_pickle: str, data_range: int | None = 20000):
    with open(train_pickle, "rb") as f:
        data = pickle.load(f)
    if data_range is not None:
        data = data[:data_range]

    by = defaultdict(list)
    for item in data:
        sid = int(item[2])
        pos = np.asarray(item[0][0], dtype=float).reshape(3)
        R = np.asarray(item[0][1], dtype=float).reshape(3, 3)
        by[sid].append((pos, R))

    poses = []
    meta = []
    for sid in sorted(by):
        z = float(np.mean([p[0][2] for p in by[sid]]))
        Rbases = np.stack([remove_yaw(R) for _, R in by[sid]])
        R_avg = average_rotations(Rbases)
        poses.append((np.array([0.0, 0.0, z], dtype=float), R_avg.astype(float)))
        meta.append({"stable_idx": sid, "z": z, "n_samples": len(by[sid])})
    return poses, meta


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_train = os.path.normpath(
        os.path.join(
            here,
            "..",
            "shared_grasp_related",
            "shared_grasp_data",
            "shared_pitcher_wrs3gripper.pickle",
        )
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("--obj_name", default="pitcher")
    parser.add_argument("--train_pickle", default=default_train)
    parser.add_argument("--data_range", type=int, default=20000)
    parser.add_argument(
        "--output",
        default=os.path.join(here, "pitcher_from_ebm_train.pickle"),
    )
    args = parser.parse_args()

    poses, meta = extract_poses(args.train_pickle, args.data_range)
    payload = {
        "object": args.obj_name,
        "source": os.path.abspath(args.train_pickle),
        "data_range": args.data_range,
        "method": "remove_yaw_ZYX + SVD polar average",
        "meta": meta,
        "poses": poses,
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"saved {args.output}  n_stables={len(poses)}")
    for m in meta:
        print(f"  sid={m['stable_idx']} z={m['z']:.6f} n={m['n_samples']}")


if __name__ == "__main__":
    main()
