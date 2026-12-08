"""Lazy bridge to the existing v4 physical planner; no import-time experiment."""
from __future__ import annotations

import contextlib
import sys
import time

from .protocol import EXTRA, SCIENCE, seed_for


def dependencies():
    if str(EXTRA) not in sys.path:
        sys.path.insert(0, str(EXTRA))
    # This immutable compatibility module avoids the edited legacy rank wrapper.
    import r21_bottle_g200_bootstrap
    r21_bottle_g200_bootstrap.install()
    import run_r21_allmode_g20_v2 as G
    import r21_direct_grasp_experiment as V
    import r21_fixed_endpoint_screen as E
    from r21_headless_motion import headless_motion_data
    return G, V, E, headless_motion_data


@contextlib.contextmanager
def physical_context():
    _, v, _, headless = dependencies()
    with v.direct_experiment(), v.canonical_motion_data(), headless():
        yield


def scene_for(spec, device):
    import numpy as np
    G, _, _, _ = dependencies()
    pair = {k: np.asarray(v, dtype=np.float64) for k, v in spec["pair"].items()}
    return G.R.make_scene(spec["object"], pair, device=device)


def close_scene(scene):
    G, _, _, _ = dependencies()
    G.reset_robot(scene)
    G.S.M._trim(scene["ctx"]["pp"], collect=True)


def endpoint_screen(scene):
    import numpy as np
    G, _, screen, _ = dependencies()
    robot, obj = scene["ctx"]["robot"], scene["ctx"]["obj_cm"]
    audit = screen.check_pair(obj, robot.body.lnk_list[0].cmodel, scene["pair"])
    if not audit["valid"]:
        return dict(eligible=False, reason="fixed_endpoint_object_environment_collision", audit=audit)
    masks, counts = [], []
    for endpoint in ("init", "goal"):
        G.reset_robot(scene)
        mask = G.grasp_mask(scene, scene["pair"][endpoint + "_pos"],
                            scene["pair"][endpoint + "_rotmat"])
        masks.append(np.asarray(mask, dtype=bool))
        counts.append(int(mask.sum()))
    reason = ("no_endpoint_grasp" if min(counts) == 0 else
              "direct_shared" if (masks[0] & masks[1]).any() else "")
    return dict(eligible=not reason, reason=reason, audit=audit,
                masks=[m.astype(int).tolist() for m in masks], counts=counts,
                direct_shared=int((masks[0] & masks[1]).sum()))


def geometry(scene, planar, stable, endpoint_masks, *, exact_pose=None):
    import numpy as np
    G, _, screen, _ = dependencies()
    G.reset_robot(scene)
    if exact_pose is None:
        pos, rot = G.S.M.world_of(np.array([stable]), np.array([planar[0]]),
                                 np.array([planar[1]]), np.array([planar[2]]), scene["modes"])
        pos, rot = pos[0], rot[0]
    else:
        pos, rot = map(np.asarray, exact_pose)
    audit = screen.check_endpoint(scene["ctx"]["obj_cm"],
                                  scene["ctx"]["robot"].body.lnk_list[0].cmodel, pos, rot)
    robot = scene["ctx"]["robot"]
    count, old_ik = 0, robot.ik
    def ik(*args, **kwargs):
        nonlocal count
        count += 1
        return old_ik(*args, **kwargs)
    robot.ik = ik
    started = time.perf_counter()
    try:
        mask = G.grasp_mask(scene, pos, rot) if audit["valid"] else np.zeros(20, dtype=bool)
    finally:
        robot.ik = old_ik
    left, right = [np.flatnonzero(mask & np.asarray(e, dtype=bool)).tolist() for e in endpoint_masks]
    return dict(pos=pos.tolist(), rot=rot.tolist(), stable=int(stable), audit=audit,
                mask=mask.astype(int).tolist(), A=left, D=right,
                connected=bool(audit["valid"] and left and right),
                geometry_ik=count, geometry_seconds=time.perf_counter()-started)


def cost_function(scene, stable):
    import torch
    from .optimize import objective
    planner, model, feat = scene["planner"], scene["planner"].ebm_model, scene["feat"]
    if len(feat) != 20:
        raise ValueError("Wrong grasp feature pool")
    def endpoint(name):
        p = planner._transform_to_9d(planner_pose(scene["pair"], name))
        p = torch.as_tensor(p, dtype=feat.dtype, device=feat.device)
        return model(torch.cat([p[None].expand(20, -1), feat], -1)).reshape(20).detach()
    with torch.no_grad():
        ei, eg = endpoint("init"), endpoint("goal")
    def costs(p, reg):
        mid = planner._assemble_poses(p[:, None], stable[:, None])[:, 0]
        b = len(mid)
        inputs = torch.cat([mid[:, None].expand(-1, 20, -1),
                            feat[None].expand(b, -1, -1)], -1)
        em = model(inputs.reshape(b * 20, -1)).reshape(b, 20)
        return objective(torch.stack([ei.expand(b, -1), em, eg.expand(b, -1)], 1), reg)
    return costs


def planner_pose(pair, name):
    import numpy as np
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = pair[name + "_rotmat"], pair[name + "_pos"]
    return t


def attempt_pair(scene, spec, candidate, geom, g1, g2, repeat):
    """No energy-based grasp choice. Each returned path passes dense v4 validation."""
    import numpy as np
    G, _, _, _ = dependencies()
    robot, pp = scene["ctx"]["robot"], scene["ctx"]["pp"]
    calls = dict(ik=0, rrt=0)
    old_ik, old_rrt, old_seed = robot.ik, pp.rrtc_planner.plan, G.S.M.C.set_seed
    index = 0
    def ik(*args, **kwargs):
        calls["ik"] += 1
        return old_ik(*args, **kwargs)
    def rrt(*args, **kwargs):
        calls["rrt"] += 1
        return old_rrt(*args, **kwargs)
    def seeded(_ignored):
        nonlocal index
        old_seed(seed_for(spec["object"], spec["pair_id"], candidate["candidate"],
                          g1, g2, repeat, "motion", index))
        index += 1
    started = time.perf_counter()
    G.reset_robot(scene)
    robot.ik, pp.rrtc_planner.plan, G.S.M.C.set_seed = ik, rrt, seeded
    sample, check = None, None
    try:
        old_seed(seed_for(spec["object"], spec["pair_id"], candidate["candidate"],
                          g1, g2, repeat, "before_ik"))
        G.S.PAIR_ID = spec["pair_id"]
        seed = G.S.plan_seed(scene["ctx"], [g1], [g2], np.asarray(geom["pos"]),
                            np.asarray(geom["rot"]), SCIENCE["rrt_seconds"])
        if seed is not None:
            G.S.M.drop(robot, float(robot.end_effector.jaw_range[1]))
            x, y, th = candidate["planar"]
            sample = dict(object=spec["object"], pair_id=spec["pair_id"],
                          node=candidate["candidate"], stable=candidate["stable"],
                          x=x, y=y, th=th, g1_idx=[g1], g2_idx=[g2], seed=seed)
            pose = G.R.ControlledPose(scene, sample)
            check = G.R.final_check(pose, scene)
            if check["exec"]:
                sample["initial_check"] = check
            else:
                sample = None
    finally:
        robot.ik, pp.rrtc_planner.plan, G.S.M.C.set_seed = old_ik, old_rrt, old_seed
        G.reset_robot(scene)
        G.S.M._trim(pp, collect=False)
    event = dict(g1=g1, g2=g2, repeat=repeat, success=sample is not None,
                 reason="planner_no_path" if check is None else check["reason"],
                 length=None if sample is None else check["length_raw"],
                 calls=calls, seconds=time.perf_counter()-started)
    return sample, event

