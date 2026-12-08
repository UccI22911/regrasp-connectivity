"""Differentiable Nova2 flange FK and a sphere collision proxy.

Joint origins, axes and the TCP offset match
wrs.robot_sim.manipulators.dobot_nova2.nova2 and WRSGripper3
(loc_acting_center_pos = [0, 0, 0.16]). Spheres are a coarse stand-in for
the STL collision meshes. The table top is z = 0.
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch

import wrs.basis.robot_math as rm

TCP_LOCAL = (0.0, 0.0, 0.16)
# CollisionBox(center, half extents) from nova2_gripper_v3._base_cdprim.
# Planning checks the arm against these through setup_cc, even when the
# motion call passes an empty obstacle list. The wall.stl in that file's
# __main__ is not one of them.
ENV_BOXES = (
    (0.0, 0.5, -0.22, 1.0, 1.0, 0.22),
    (-0.79, 0.5, 0.0, 0.5, 1.0, 1.0),
)

# loc_pos, loc_rotmat. Motion axis is +z in the joint frame for every joint.
_JOINTS = [
    (np.array([0.0, 0.0, 0.2234]), np.eye(3)),
    (np.array([0.0, 0.0, 0.0]), rm.rotmat_from_euler(1.5708, 1.5708, 0.0)),
    (np.array([-0.28, 0.0, 0.0]), np.eye(3)),
    (np.array([-0.22501, 0.0, 0.1175]), rm.rotmat_from_euler(0.0, 0.0, -1.5708)),
    (np.array([0.0, -0.12, 0.0]), rm.rotmat_from_euler(1.5708, 0.0, 0.0)),
    (np.array([0.0, 0.088004, 0.0]), rm.rotmat_from_euler(-1.5708, -np.pi, 0.0)),
]
JOINT_LIMITS = np.array([
    [-2 * np.pi, 2 * np.pi],
    [-np.pi, np.pi],
    [-2.72, 2.72],
    [-2 * np.pi, 2 * np.pi],
    [-2 * np.pi, 2 * np.pi],
    [-2 * np.pi, 2 * np.pi],
], dtype=np.float64)

# Spheres fit to each collision-mesh AABB, in that link's frame.
# Radius is half the shortest box side. Centers run along the long side.
# link id: 0 base, 1..6 joints j1..j6, 7 gripper parts in the flange frame.
_SPHERE_PATH = os.path.join(os.path.dirname(__file__), "nova2_spheres.json")
with open(_SPHERE_PATH) as _f:
    SPHERES = np.asarray(json.load(_f)["spheres"], dtype=np.float64)
# setup_cc: j5, j6 and the gripper against the shoulder, j1 and j2.
# Link 4 is the elbow. Its spheres meet link 2 in a normal bend, so it is
# not a self-collision pair. Adjacent links are not paired.
SELF_LINKS = ((5, 0), (5, 1), (5, 2), (6, 0), (6, 1), (6, 2), (7, 0), (7, 1), (7, 2))


def _loc_homomats():
    out = []
    for pos, rot in _JOINTS:
        H = np.eye(4)
        H[:3, :3] = rot
        H[:3, 3] = pos
        out.append(H)
    return torch.tensor(np.stack(out), dtype=torch.float32)


LOC_H = _loc_homomats()


def _rotz(q):
    # q: (...,)
    c, s = torch.cos(q), torch.sin(q)
    z = torch.zeros_like(c)
    o = torch.ones_like(c)
    row0 = torch.stack([c, -s, z, z], dim=-1)
    row1 = torch.stack([s, c, z, z], dim=-1)
    row2 = torch.stack([z, z, o, z], dim=-1)
    row3 = torch.stack([z, z, z, o], dim=-1)
    return torch.stack([row0, row1, row2, row3], dim=-2)


def fk_chain(q):
    """q: (..., 6) -> flange (..., 4, 4) and per-link frames (..., 6, 4, 4)."""
    H = torch.eye(4, device=q.device, dtype=q.dtype).expand(q.shape[:-1] + (4, 4)).clone()
    frames = []
    loc = LOC_H.to(device=q.device, dtype=q.dtype)
    for i in range(6):
        motion = _rotz(q[..., i])
        H = H @ loc[i] @ motion
        frames.append(H)
    return frames[-1], torch.stack(frames, dim=-3)


def tcp_pose(q):
    """TCP position (..., 3) and rotation (..., 3, 3)."""
    flange, frames = fk_chain(q)
    pos = flange[..., :3, 3] + flange[..., :3, :3] @ flange.new_tensor(TCP_LOCAL)
    return pos, flange[..., :3, :3], frames


def _link_frame(frames, link_id):
    if int(link_id) == 0:
        eye = torch.eye(4, device=frames.device, dtype=frames.dtype)
        return eye.expand(frames.shape[:-3] + (4, 4))
    index = 5 if int(link_id) == 7 else int(link_id) - 1
    return frames[..., index, :, :]


def world_spheres(frames):
    """Sphere centers (..., S, 3), radii (S,), link ids (S,)."""
    spheres = frames.new_tensor(SPHERES)
    link_ids = spheres[:, 0].long()
    centers = []
    for link_id in range(8):
        local = spheres[link_ids == link_id, 1:4]
        if local.shape[0] == 0:
            continue
        H = _link_frame(frames, link_id)
        rot, trans = H[..., :3, :3], H[..., :3, 3]
        centers.append(torch.einsum("...ij,sj->...si", rot, local) + trans.unsqueeze(-2))
    return torch.cat(centers, dim=-2), spheres[:, 4], link_ids


def _box_penetration(centers, radii):
    """Sphere penetration into the env boxes. centers (..., S, 3), radii (S,)."""
    pen = centers.new_zeros(centers.shape[:-1])
    for box in ENV_BOXES:
        center = centers.new_tensor(box[:3])
        half = centers.new_tensor(box[3:])
        delta = (centers - center).abs() - half
        outside = delta.clamp(min=0).norm(dim=-1)
        inside = (delta < 0).all(dim=-1)
        gap = (half - (centers - center).abs()).amin(dim=-1)
        pen = pen + torch.where(inside, radii + gap, (radii - outside).clamp(min=0))
    return pen.sum(dim=-1)


def _link_span():
    """centers from world_spheres are stacked by link id 0..7."""
    spans = {}
    start = 0
    for link_id in range(8):
        n = int((SPHERES[:, 0] == link_id).sum())
        spans[link_id] = (start, start + n)
        start += n
    return spans


_SPAN = _link_span()


def self_penetration(q):
    """Wrist and gripper penetration into the shoulder and the first two links."""
    _, _, frames = tcp_pose(q)
    centers, radii, _ = world_spheres(frames)
    radii = radii[torch.as_tensor(_grouped_order(), device=radii.device)]
    pen = centers.new_zeros(centers.shape[:-2])
    for a, b in SELF_LINKS:
        a0, a1 = _SPAN[a]
        b0, b1 = _SPAN[b]
        ca = centers[..., a0:a1, :]
        cb = centers[..., b0:b1, :]
        dist = torch.linalg.norm(ca.unsqueeze(-2) - cb.unsqueeze(-3), dim=-1)
        ra = radii[a0:a1]
        rb = radii[b0:b1]
        pen = pen + torch.relu(ra[:, None] + rb[None, :] - dist).sum(dim=(-2, -1))
    return pen


_BOTTLE_PATH = os.path.join(os.path.dirname(__file__), "bottle_spheres.json")
with open(_BOTTLE_PATH) as _f:
    BOTTLE_SPHERES = np.asarray(json.load(_f)["spheres"], dtype=np.float64)


def bottle_spheres(pos, rot):
    """Spheres in the world. pos (..., 3), rot (..., 3, 3) -> centers (..., 12, 3), radii (12,)."""
    local = pos.new_tensor(BOTTLE_SPHERES[:, :3])
    radii = pos.new_tensor(BOTTLE_SPHERES[:, 3])
    centers = torch.einsum("...ij,sj->...si", rot, local) + pos.unsqueeze(-2)
    return centers, radii


def _grouped_order():
    return np.concatenate([np.where(SPHERES[:, 0] == i)[0] for i in range(8)])


def collision_cost(q):
    """Env-box and self-collision penetration, summed over waypoints."""
    _, _, frames = tcp_pose(q)
    centers, radii, _ = world_spheres(frames)
    radii = radii[torch.as_tensor(_grouped_order(), device=radii.device)]
    table = _box_penetration(centers, radii)
    return (table + self_penetration(q)).sum()


def ee_length(q_seq):
    """q_seq: (T, 6) or (B, T, 6). Sum of TCP segment lengths over T."""
    pos, _, _ = tcp_pose(q_seq)
    return torch.linalg.norm(pos[..., 1:, :] - pos[..., :-1, :], dim=-1).sum(dim=-1)


def pose_error(q, tgt_pos, tgt_rot):
    pos, rot, _ = tcp_pose(q)
    pos_err = ((pos - tgt_pos) ** 2).sum(dim=-1)
    rot_err = ((rot - tgt_rot) ** 2).sum(dim=(-2, -1))
    return pos_err + 0.05 * rot_err


def limit_cost(q):
    limits = q.new_tensor(JOINT_LIMITS)
    low = torch.relu(limits[:, 0] - q).sum(dim=-1)
    high = torch.relu(q - limits[:, 1]).sum(dim=-1)
    return (low + high).sum(dim=tuple(range(q.ndim - 1))) if q.ndim > 1 else low + high


def check_fk(n=5, seed=0):
    from wrs.robot_sim.manipulators.dobot_nova2.nova2 import Nova2

    arm = Nova2(enable_cc=False)
    arm.loc_tcp_pos = np.array(TCP_LOCAL)
    arm.loc_tcp_rotmat = np.eye(3)
    rng = np.random.RandomState(seed)
    qs = [np.zeros(6)]
    for _ in range(n - 1):
        qs.append(rng.uniform(JOINT_LIMITS[:, 0], JOINT_LIMITS[:, 1]))
    err = []
    for q in qs:
        ref_pos, _ = arm.fk(q, update=False)
        pos, _, _ = tcp_pose(torch.tensor(q, dtype=torch.float32).unsqueeze(0))
        err.append(float(np.linalg.norm(ref_pos - pos[0].detach().numpy())))
    print("fk tcp error m", [round(e, 6) for e in err], flush=True)
    if max(err) > 1e-4:
        raise RuntimeError(f"FK mismatch {max(err)}")


if __name__ == "__main__":
    check_fk()
