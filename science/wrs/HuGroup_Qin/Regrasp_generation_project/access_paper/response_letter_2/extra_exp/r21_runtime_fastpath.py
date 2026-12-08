"""Result-preserving verification and cache-I/O overlays for the frozen runner.

Never cache random planning across attempts or change its wall-clock budget.
The original final verifier still performs every dense geometric acceptance test.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import inspect
import json
import pickle
import textwrap

import numpy as np
import run_r21_shorten_onestep as S
from run_r21_shorten_onestep import object_pose, stitch, blend

VERSION = 'verification_and_cache_io_v1'


def trajectory_pieces(self):
    """The exact trajectory-construction statements from PoseOpt.loss, sans costs."""
    pos_m, rot_m = object_pose(self.xyth, self.z, self.base_rot)
    p_g1, r_g1, p_up, p_out, p_g2, r_g2, p_app, p_dep = self.targets(pos_m, rot_m)
    q_up1 = self.place_line[0].at(p_up, r_g1)
    q_jb = self.place_line[-1].at(p_g1, r_g1)
    q_exit = self.exit_line[-1].at(p_out, r_g1)
    q_up2 = self.re_line[0].at(p_app, r_g2)
    q_dep = self.dep_line[-1].at(p_dep, r_g2)
    go1 = stitch(self.go1_a, self.go1_mid + self.deltas[0], self.go1_b)
    carry1 = stitch(self.carry1_a, blend(
        self.carry1_mid, self.deltas[1], self.carry1_a, q_up1, self.carry1_a, self.place_line[0].q0), q_up1)
    go2 = stitch(q_exit, blend(
        self.go2_mid, self.deltas[2], q_exit, q_up2, self.exit_line[-1].q0, self.re_line[0].q0), q_up2)
    carry2 = stitch(q_dep, blend(
        self.carry2_mid, self.deltas[3], q_dep, self.carry2_b, self.dep_line[-1].q0, self.carry2_b), self.carry2_b)
    place_q = self.line_q(self.place_line, p_up, p_g1, r_g1)
    exit_q = self.line_q(self.exit_line, p_g1, p_out, r_g1)
    re_q = self.line_q(self.re_line, p_app, p_g2, r_g2)
    dep_q = self.line_q(self.dep_line, p_g2, p_dep, r_g2)
    return (go1, self.line_go1, self.dep1, carry1, place_q, exit_q, go2, re_q, dep_q, carry2, self.place2)


def assert_frozen_path_formula():
    """Refuse to install if the shared path-construction expressions have drifted."""
    original = ast.parse(textwrap.dedent(inspect.getsource(S.PoseOpt.loss))).body[0].body
    fast = ast.parse(textwrap.dedent(inspect.getsource(trajectory_pieces))).body[0].body[1:]
    def assigned(statement, name):
        return isinstance(statement, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in statement.targets)
    start = next(i for i, statement in enumerate(original)
                 if isinstance(statement, ast.Assign) and isinstance(statement.value, ast.Call)
                 and isinstance(statement.value.func, ast.Attribute) and statement.value.func.attr == 'targets')
    end = next(i for i, statement in enumerate(original) if assigned(statement, 'length'))
    pieces = next(statement.value for statement in original if assigned(statement, 'pieces'))
    expected = [original[0], *original[start:end], ast.Return(value=pieces)]
    assert ast.dump(ast.Module(body=expected, type_ignores=[])) == ast.dump(
        ast.Module(body=fast, type_ignores=[])), 'Frozen trajectory formula differs from fast verification'


class _VerificationView:
    """Forward physical attributes; provide only the pieces consumed by final_check."""
    def __init__(self, pose):
        self._pose = pose

    def __getattr__(self, name):
        return getattr(self._pose, name)

    def loss(self, weight_j, *, need_j):
        assert weight_j == 0.0 and need_j is False
        return None, None, None, None, (), trajectory_pieces(self._pose)


def verification_only(original, pose, scene, collision=True):
    # Unknown loss overrides and no-trajectory cases retain their original semantics.
    if not pose.traj_ok or type(pose).loss is not S.PoseOpt.loss:
        return original(pose, scene, collision=collision)
    return original(_VerificationView(pose), scene, collision=collision)


def _load_sample(path):
    return pickle.loads(path.read_bytes())


def exhaustive_cached(runner, scene, planar, stable, endpoints, obj, pid, cid, step, cfg, folder):
    """Same complete pair traversal and rank; deserialize only the selected path."""
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(planar=np.asarray(planar).tolist(), stable=int(stable),
                    object=obj, pair_id=pid, candidate=cid, step=step)
    identity_path = folder / 'identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, 'Pose changed in a planning cache'
    else:
        runner.dump(identity_path, identity)
    gpath = folder / 'geometry.json'
    if gpath.exists():
        geom = json.loads(gpath.read_text())
    else:
        geom = runner.geometry(scene, planar, stable, endpoints)
        runner.dump(gpath, geom)
    best, attempts = None, []
    for g1 in geom['A']:
        for g2 in geom['D']:
            base = folder / f'g{g1}_{g2}'
            target = base.with_suffix('.json')
            sample_path = base.with_suffix('.pickle')
            if target.exists():
                event = json.loads(target.read_text())
            else:
                sample, event = runner.one_pair(scene, planar, stable, obj, pid, cid, step, g1, g2, cfg)
                # Preserve the original durable-trajectory-before-success-JSON order.
                if sample is not None:
                    assert event['success'] and event['length'] == sample['initial_check']['length_raw']
                    runner.B.write_pickle(sample_path, sample)
                del sample
                runner.dump(target, event)
                print('PAIR', obj, pid, cid, step, g1, g2, event['success'], flush=True)
            attempts.append(event)
            if event['success']:
                assert sample_path.is_file(), f'Missing committed trajectory: {sample_path}'
                rank = (event['length'], g1, g2)
                if best is None or rank < best[0]:
                    best = (rank, sample_path)
    assert len(attempts) == len(geom['A'])*len(geom['D'])
    report = dict(**identity, **geom, expected_pairs=len(attempts), attempted_pairs=len(attempts),
                  success=best is not None,
                  seconds=geom.get('geometry_seconds', 0.)+sum(e['seconds'] for e in attempts),
                  calls={k: sum(e['calls'][k] for e in attempts)+(geom.get('geometry_ik', 0) if k=='ik' else 0)
                         for k in ('ik', 'rrt')},
                  selected_pair=None if best is None else list(best[0][1:]),
                  selected_length=None if best is None else best[0][0])
    sample = None if best is None else _load_sample(best[1])
    if sample is not None:
        assert sample['initial_check']['length_raw'] == best[0][0], 'Cache length mismatch'
        runner.B.write_pickle(folder / 'best.pickle', sample)
    runner.dump(folder / 'complete.json', report)
    return sample, report


@contextmanager
def runtime_fastpaths(runner):
    assert_frozen_path_formula()
    original_check, original_exhaustive = runner.R.final_check, runner.exhaustive
    def final_check(pose, scene, collision=True):
        return verification_only(original_check, pose, scene, collision=collision)
    def exhaustive(*args, **kwargs):
        return exhaustive_cached(runner, *args, **kwargs)
    runner.R.final_check, runner.exhaustive = final_check, exhaustive
    try:
        yield
    finally:
        runner.R.final_check, runner.exhaustive = original_check, original_exhaustive
