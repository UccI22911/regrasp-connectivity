"""One-step full shared counts with exact endpoint and within-mid reuse.

No grasp filtering, pose rounding, first-success counting or EBM changes.
Cache lifetime is a single query/robot/object/grasp-pool context.
"""
from contextlib import contextmanager
import numpy as np

VERSION = 'exact-full-count-endpoint-mid-v1'


class ExactCountCache:
    def __init__(self, original):
        self.original = original
        self.context = None
        self.endpoint_masks = None
        self.pose_checks = 0
        self.calls = 0

    def feasible(self, pos, rot, grasps, reasoner, obj):
        from trajectory_validator import _feasible_gids_at_pose
        ids = _feasible_gids_at_pose(pos, rot, grasps, reasoner, obj, {})
        mask = np.zeros(len(grasps._grasp_list), dtype=bool)
        mask[ids] = True
        self.pose_checks += 1
        return mask

    def __call__(self, planner, planar, skeleton, init, goal, reasoner, obj):
        mid = planner._build_trajectory_from_params(planar, skeleton)
        if len(mid) != 1:
            return self.original(planner, planar, skeleton, init, goal, reasoner, obj)
        # Keep strong references: object-id reuse must never reuse another pool.
        refs = (planner.grasp_list, reasoner, obj)
        endpoints = (np.ascontiguousarray(init).tobytes(),
                     np.ascontiguousarray(goal).tobytes())
        changed = (self.context is None or
                   any(a is not b for a, b in zip(refs, self.context[0])) or
                   endpoints != self.context[1])
        if changed:
            self.context = (refs, endpoints)
            self.endpoint_masks = (
                self.feasible(init[:3, 3], init[:3, :3], *refs),
                self.feasible(goal[:3, 3], goal[:3, :3], *refs))
        fm = self.feasible(mid[0][:3, 3], mid[0][:3, :3], *refs)
        left, right = self.endpoint_masks
        count = min(int(np.count_nonzero(left & fm)),
                    int(np.count_nonzero(fm & right)))
        self.calls += 1
        return int(count > 0), count


@contextmanager
def install_one_step_cache(lib):
    original = lib.hard_seq
    cache = ExactCountCache(original)
    lib.hard_seq = cache
    try:
        yield cache
    finally:
        lib.hard_seq = original
