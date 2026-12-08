#!/usr/bin/env python3
"""All stable modes, Cold/Warm x C/R/J0/J, exhaustive checkpoint replanning.

This runner never modifies the historical four-seed runner or its results.
See R21_G20_COLD_WARM_8GROUP_SETUP.md for the user-confirmed protocol.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import gc
import hashlib
import json
import math
import os
import pickle
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import run_r21_cold_warm_g20 as H

B, R, S, Q, D = H.B, H.R, H.S, H.Q, H.D
HERE, REFERENCE, OBJECTS, ARMS = H.HERE, H.REFERENCE, H.OBJECTS, H.ARMS
DOCUMENT = HERE / 'R21_G20_COLLISION_STATE_V2.md'
BOUNDS = ((-.5, .5), (.1, .6), (0., 2*math.pi))
dump = R.dump_json


def seed_of(*parts):
    data = json.dumps(parts, ensure_ascii=True, separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:4], 'little')


def tensors_to(value, device):
    if torch.is_tensor(value):
        return value.detach().to(device).clone()
    if isinstance(value, dict):
        return {k: tensors_to(v, device) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(tensors_to(v, device) for v in value)
    return copy.deepcopy(value)


def freeze(root, per_mode=20, steps=20, smoke=False):
    import trajectory_validator
    files = [Path(__file__), DOCUMENT, HERE / 'test_r21_allmode_g20.py',
             HERE / 'analyze_r21_allmode_g20.py', HERE / 'test_r21_collision_state_v2.py',
             HERE / 'R21_G20_COLD_WARM_8GROUP_SETUP.md', Path(H.__file__), Path(B.__file__),
             Path(R.__file__), Path(S.__file__), Path(D.__file__), Path(Q.__file__),
             Path(S.M.__file__), Path(S.M.C.__file__), Path(S.L.__file__),
             Path(trajectory_validator.__file__), HERE / 'nova2_diff.py',
             HERE / 'r21_collision_boxes.py', HERE / 'run_r21_shorten_g200.py']
    # The native optimizer is an input too, not just its cost-mode wrapper.
    import inspect
    for cls in S.M.C.get_cost_mode_planner_class().__mro__:
        if cls.__module__ != 'builtins':
            files.append(Path(inspect.getfile(cls)))
    files = sorted(set(p.resolve() for p in files))
    cfg = dict(version='r21_allmode_g20_collision_state_v2', objects=list(OBJECTS), arms=list(ARMS),
               conditions=['Cold', 'Warm'], reference=str(REFERENCE), seed=20261115,
               per_mode=per_mode, steps=steps, smoke=smoke, grasp_count=20,
               checkpoints=sorted(set(range(5, steps+1, 5)) | {steps}),
               geometry_only_at_zero=True, workspace=BOUNDS, cold_lr=.3,
               cold_noise=.1, cold_reduction='mean_over_full_pool',
               rrt_seconds=3., pair_cap=None, mid_cap=None, active_cap=None,
               reference_config_sha256=B.sha256(REFERENCE / 'config.json'),
               sources={str(p): B.sha256(p) for p in files})
    cfg = json.loads(json.dumps(cfg))
    root.mkdir(parents=True, exist_ok=True)
    target = root / 'config.json'
    if target.exists():
        assert json.loads(target.read_text()) == cfg, 'Frozen source/config changed; use a new root'
    else:
        dump(target, cfg)
        shutil.copy2(DOCUMENT, root / 'PROTOCOL.md')
        (root / 'source').mkdir()
        for i, path in enumerate(files):
            shutil.copy2(path, root / 'source' / f'{i:02d}_{path.name}')
    return cfg


def manifests(root):
    result = {}
    for obj in OBJECTS:
        source = REFERENCE / 'confirmation' / obj
        old_path = source / f'{obj}_manifest.json'
        old = json.loads(old_path.read_text())
        assert all(B.sha256(v['path']) == v['sha256'] for v in old['inputs'].values())
        with open(old['inputs']['flat']['path'], 'rb') as stream:
            raw = Path(pickle.load(stream)['meta']['data_path'])
        actual = dict(B.n1_queries(obj))
        for q in old['queries']['test']:
            assert all(int(q[k]) == int(actual[q['pair_id']][k]) for k in ('i', 'j'))
        cal = source / 'calibration.json'
        man = dict(object=obj, queries=old['queries'], inputs=old['inputs'],
                   raw=dict(path=str(raw), sha256=B.sha256(raw)),
                   reference_manifest=dict(path=str(old_path), sha256=B.sha256(old_path)),
                   calibration=dict(path=str(cal), sha256=B.sha256(cal),
                                    lambda_ext=json.loads(cal.read_text())['lambda0']))
        folder = root / obj
        folder.mkdir(exist_ok=True)
        target = folder / 'manifest.json'
        if target.exists():
            assert json.loads(target.read_text()) == man
        else:
            dump(target, man)
        result[obj] = man
    return result


def initial_pool(scene, obj, pid, cfg):
    planner = scene['planner']
    old_mode, rng_state = planner.skeleton_mode, np.random.get_state()
    try:
        planner.skeleton_mode = 'enumerate'
        np.random.seed(seed_of(cfg['seed'], obj, pid, 'initial_pool'))
        stable, planar = planner._initialize_trajectories(
            1, len(scene['modes'])*cfg['per_mode'], BOUNDS)
    finally:
        planner.skeleton_mode = old_mode
        np.random.set_state(rng_state)
    # Each round contains every mode once; independent permutations within rounds.
    rng = np.random.default_rng(seed_of(cfg['seed'], obj, pid, 'pool_order'))
    order = np.concatenate([r[rng.permutation(len(r))]
                            for r in np.arange(len(stable)).reshape(-1, len(scene['modes']))])
    stable, planar = stable[order, 0], planar[order, 0]
    assert np.array_equal(np.bincount(stable, minlength=len(scene['modes'])),
                          np.full(len(scene['modes']), cfg['per_mode']))
    return stable, planar


def full_scores(scene, planar, stable, reg):
    """B independent N=1 costs, all 20 grasps, same Q as native pairwise_sum."""
    mid = scene['planner']._assemble_poses(planar[:, None, :], stable[:, None])[:, 0]
    feat, model = scene['feat'], scene['planner'].ebm_model
    batch, grasps = len(planar), len(feat)
    assert grasps == 20
    def energies(poses):
        return model(torch.cat([poses[:, None, :].expand(-1, grasps, -1),
                                feat[None].expand(len(poses), -1, -1)], -1)
                     .reshape(-1, 9+feat.shape[1])).reshape(len(poses), grasps)
    terminals = []
    for prefix in ('init', 'goal'):
        p = planar.new_tensor(scene['pair'][prefix+'_pos'])
        r = planar.new_tensor(scene['pair'][prefix+'_rotmat'])
        terminals.append(S.to_9d(p, r))
    ei, eg = energies(torch.stack(terminals))
    em = energies(mid)
    qa = -torch.logsumexp(-(ei[None]+em), 1) + math.log(grasps)
    qb = -torch.logsumexp(-(em+eg[None]), 1) + math.log(grasps)
    return qa+qb+reg*(qa-qb).square(), torch.stack([qa, qb], -1)


def cold_update(scene, planar, stable, inactive, arm, k, obj, pid, cfg):
    p = torch.tensor(planar, device=scene['device'], requires_grad=True)
    gradient = torch.zeros_like(p)
    values = quantities = None
    if arm in ('J0', 'J'):
        values, quantities = full_scores(scene, p, stable, 0. if arm == 'J0' else .5)
        # Preserve native losses.mean() scaling even as trajectories are acquired.
        gradient, = torch.autograd.grad((values*p.new_tensor(inactive)).sum()/len(p), p)
        assert torch.isfinite(values).all() and torch.isfinite(gradient).all()
    rng = np.random.default_rng(seed_of(cfg['seed'], obj, pid, 'cold_noise', k))
    epsilon = p.new_tensor(rng.standard_normal(planar.shape).astype(np.float32))
    sigma = cfg['cold_noise']*(1-k/cfg['steps'])
    with torch.no_grad():
        delta = cfg['cold_lr']*gradient + sigma*epsilon if arm != 'C' else torch.zeros_like(p)
        p -= delta*p.new_tensor(inactive)[:, None]
        for axis, (low, high) in enumerate(BOUNDS[:2]):
            p[:, axis].clamp_(low, high)
        p[:, 2].remainder_(2*math.pi)
    rows = dict(step=k+1, sigma=sigma, gradient=gradient.detach().cpu().tolist(),
                planar_before=planar.tolist(), planar_after=p.cpu().tolist(),
                inactive=np.asarray(inactive).tolist(),
                values=None if values is None else values.detach().cpu().tolist(),
                Q=None if quantities is None else quantities.detach().cpu().tolist())
    return p.detach().cpu().numpy(), rows


def reset_robot(scene):
    ctx = scene['ctx']
    robot = ctx['robot']
    S.M.drop(robot, float(robot.end_effector.jaw_range[1]))
    robot.goto_given_conf(jnt_values=np.asarray(robot.home_conf, dtype=float),
                         ee_values=float(robot.end_effector.jaw_range[1]))
    ctx['obj_cm'].pos = scene['pair']['init_pos']
    ctx['obj_cm'].rotmat = scene['pair']['init_rotmat']
    ctx['ik_init'].clear()
    ctx['ik_goal'].clear()


@contextlib.contextmanager
def permitted_grasp_contact(robot):
    """Ignore intended finger/object contact only for closed-grasp IK tests.

    Keep all original internal/self collision masks; restore exact prior from
    masks in finally, whether the preceding planner left external fingers on
    or off. Free-motion/open-jaw planning retains its original collision rules.
    """
    ids = list(robot.cc.dynamic_ext_list)
    saved = []
    for uid in ids:
        for child in robot.cc.cce_dict[uid].tfd_cdprim.getChildren():
            node = child.node()
            if node.isCollisionNode():
                saved.append((node, node.getFromCollideMask()))
    try:
        robot.cc.disable_extcd_by_id_list(id_list=ids, type='from')
        yield
    finally:
        for node, mask in saved:
            node.setFromCollideMask(mask)


def grasp_mask(scene, pos, rot):
    robot = scene['ctx']['robot']
    assert not robot.oiee_list, 'Closed-grasp classification must have no attached object'
    with permitted_grasp_contact(robot):
        return H.grasp_mask(scene, pos, rot)


def geometry(scene, planar, stable, endpoints):
    reset_robot(scene)
    pos, rot = S.M.world_of(np.array([stable]), *[np.array([v]) for v in planar], scene['modes'])
    robot = scene['ctx']['robot']
    old_ik, calls, started = robot.ik, 0, time.perf_counter()
    def counted(*args, **kwargs):
        nonlocal calls
        calls += 1
        return old_ik(*args, **kwargs)
    robot.ik = counted
    try:
        mask = grasp_mask(scene, pos[0], rot[0])
    finally:
        robot.ik = old_ik
    a, d = [np.flatnonzero(mask & e).tolist() for e in endpoints]
    return dict(mask=mask.astype(int).tolist(), A=a, D=d, counts=[len(a), len(d)],
                geometry_seconds=time.perf_counter()-started, geometry_ik=calls)


@contextlib.contextmanager
def planner_context(scene, key, calls):
    """No total timeout; deterministic per-motion random streams; count true calls."""
    reset_robot(scene)
    robot, pp = scene['ctx']['robot'], scene['ctx']['pp']
    old_ik, old_rrt, old_seed = robot.ik, pp.rrtc_planner.plan, S.M.C.set_seed
    counter = 0
    def seeded(_seed):
        nonlocal counter
        old_seed(seed_of(*key, 'motion', counter))
        counter += 1
    def ik(*args, **kwargs):
        calls['ik'] += 1
        return old_ik(*args, **kwargs)
    def rrt(*args, **kwargs):
        calls['rrt'] += 1
        return old_rrt(*args, **kwargs)
    robot.ik, pp.rrtc_planner.plan, S.M.C.set_seed = ik, rrt, seeded
    old_seed(seed_of(*key, 'before_ik'))
    try:
        yield
    finally:
        robot.ik, pp.rrtc_planner.plan, S.M.C.set_seed = old_ik, old_rrt, old_seed


def one_pair(scene, planar, stable, obj, pid, cid, step, g1, g2, cfg):
    calls, events = dict(ik=0, rrt=0), []
    started = time.perf_counter()
    item = dict(node=cid, stable=int(stable), x=float(planar[0]), y=float(planar[1]),
                th=float(planar[2]), g1_idx=[g1], g2_idx=[g2])
    key = (cfg['seed'], obj, pid, cid, step, g1, g2)
    with planner_context(scene, key, calls), H.optimizer_arm('C'):
        sample = B.plan_at(scene, item, obj, pid, 'allmode', cfg['rrt_seconds'], events)
    if sample:
        sample['planner_key'] = key
    return sample, dict(g1=g1, g2=g2, success=sample is not None,
                        length=None if sample is None else sample['initial_check']['length_raw'],
                        calls=calls, seconds=time.perf_counter()-started, events=events)


def exhaustive(scene, planar, stable, endpoints, obj, pid, cid, step, cfg, folder):
    """Attempt EVERY Cartesian pair, commit each one, select shortest validated path."""
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(planar=np.asarray(planar).tolist(), stable=int(stable),
                    object=obj, pair_id=pid, candidate=cid, step=step)
    identity_path = folder / 'identity.json'
    if identity_path.exists():
        assert json.loads(identity_path.read_text()) == identity, 'Pose changed in a planning cache'
    else:
        dump(identity_path, identity)
    gpath = folder / 'geometry.json'
    if gpath.exists():
        geom = json.loads(gpath.read_text())
    else:
        geom = geometry(scene, planar, stable, endpoints)
        dump(gpath, geom)
    best, attempts = None, []
    for g1 in geom['A']:
        for g2 in geom['D']:
            base = folder / f'g{g1}_{g2}'
            target = base.with_suffix('.json')
            if target.exists():
                event = json.loads(target.read_text())
                sample = pickle.loads(base.with_suffix('.pickle').read_bytes()) if event['success'] else None
            else:
                sample, event = one_pair(scene, planar, stable, obj, pid, cid, step, g1, g2, cfg)
                # A success event is only committed after its trajectory is durable.
                if sample is not None:
                    B.write_pickle(base.with_suffix('.pickle'), sample)
                dump(target, event)
                print('PAIR', obj, pid, cid, step, g1, g2, event['success'], flush=True)
            attempts.append(event)
            if sample is not None:
                length = sample['initial_check']['length_raw']
                rank = (length, g1, g2)
                if best is None or rank < best[0]:
                    best = (rank, sample)
    assert len(attempts) == len(geom['A'])*len(geom['D'])
    report = dict(**identity, **geom, expected_pairs=len(attempts), attempted_pairs=len(attempts),
                  success=best is not None,
                  seconds=geom.get('geometry_seconds', 0.)+sum(e['seconds'] for e in attempts),
                  calls={k: sum(e['calls'][k] for e in attempts)+(geom.get('geometry_ik', 0) if k=='ik' else 0)
                         for k in ('ik', 'rrt')},
                  selected_pair=None if best is None else list(best[0][1:]),
                  selected_length=None if best is None else best[0][0])
    if best:
        B.write_pickle(folder / 'best.pickle', best[1])
    dump(folder / 'complete.json', report)
    return None if best is None else best[1], report


class Active:
    def __init__(self, scene, sample, arm, packed=None):
        self.sample = sample
        self.pose = D.DensePose(scene, sample, arm if arm in ('J0', 'J') else 'C')
        self.opt = self.pose.optimizer()
        if packed:
            self.pose.restore(tensors_to(packed['snapshot'], scene['device']), self.opt)
            for name, val in packed['attributes'].items():
                setattr(self.pose, name, val)

    def pack(self):
        return dict(sample=self.sample, snapshot=tensors_to(self.pose.snapshot(self.opt), 'cpu'),
                    attributes={k: getattr(self.pose, k) for k in
                                ('ik_calls', 'max_position_error', 'max_rotation_error', 'step_scale')
                                if hasattr(self.pose, k)})


def active_update(active, arm, weight, obj, pid, cid, k, cfg):
    if weight is None:
        return dict(step=k+1, status='missing_independent_calibration')
    pose, opt = active.pose, active.opt
    opt.zero_grad(set_to_none=True)
    use_j = arm in ('J0', 'J')
    result = pose.loss(weight if use_j else 0., reg=0. if arm == 'J0' else .5, need_j=use_j)
    loss = result[0]
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite active loss')
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in pose.deltas+[pose.u])
    old_step = opt.step
    if arm == 'R':
        rng = np.random.default_rng(seed_of(cfg['seed'], obj, pid, cid, 'active_random', k))
        du = pose.u.new_tensor(rng.uniform(-.02, .02, 3))
        def random_step():
            old_u = pose.u.detach().clone()
            pose.u.grad = None  # Only joint variables receive a B-gradient step.
            old_step()
            with torch.no_grad():
                pose.u.copy_(old_u+du)
        opt.step = random_step
    try:
        record = R.adaptive_step(pose, opt)
    finally:
        opt.step = old_step
    return dict(step=k+1, loss_before=float(loss.detach()),
                Q=None if not use_j else [float(v.detach()) for v in pose.last_q],
                planar_after=pose.xyth.detach().cpu().tolist(), **record)


def save_state(path, state, active):
    B.write_pickle(path, dict(**state, active={cid: a.pack() for cid, a in active.items()}))


def choose_replan(pre, fresh):
    """Tie retains the current path/Adam; no J score participates."""
    if fresh is not None and (not pre['exec'] or
            fresh['initial_check']['length_raw'] < pre['length_raw']-1e-8):
        return 'replace'
    return 'retain' if pre['exec'] else 'no_valid_path'


def checkpoint(scene, state, active, stable, endpoints, obj, pid, arm, step, cfg, folder):
    result = []
    earlier = [k for k in cfg.get('checkpoints', []) if k < step]
    previous = {}
    if earlier:
        p = folder / f'checkpoint_{max(earlier):02d}' / 'complete.json'
        previous = {r['candidate']: r['post'] for r in json.loads(p.read_text())}
    for cid in range(len(stable)):
        cf = folder / f'checkpoint_{step:02d}' / f'mid_{cid:03d}'
        cf.mkdir(parents=True, exist_ok=True)
        target = cf / 'selection.json'
        old = active.get(cid)
        if target.exists():
            row = json.loads(target.read_text())
            if row['decision'] == 'replace':
                sample = pickle.loads((cf / 'selected.pickle').read_bytes())
                active[cid] = Active(scene, sample, arm)
        else:
            pre = R.final_check(old.pose, scene) if old else dict(exec=False, reason='no_trajectory', length_raw=None)
            sample, probe = exhaustive(scene, state['planar'][cid], stable[cid], endpoints,
                                        obj, pid, cid, step, cfg, cf / 'replan')
            if arm == 'C' and step == cfg['checkpoints'][0] and not state.get('warm_provided'):
                initial_geometry = json.loads((folder.parent / 'initial_geometry' / f'mid_{cid:03d}.json').read_text())
                assert probe['counts'] == initial_geometry['counts'], 'Stationary Cold-C geometry changed'
            decision = choose_replan(pre, sample)
            old_pair = None if old is None else list(old.pose.pair_g)
            if decision == 'replace':
                B.write_pickle(cf / 'selected.pickle', sample)
                active[cid] = Active(scene, sample, arm)
                post = sample['initial_check']
            else:
                post = pre
            now = active.get(cid)
            new_pair = None if now is None else list(now.pose.pair_g)
            baseline = previous.get(cid)
            if baseline is None and state.get('warm_provided') and old is not None:
                baseline = old.sample['initial_check']
            row = dict(candidate=cid, stable=int(stable[cid]), step=step,
                       planar=state['planar'][cid].tolist(), counts=probe['counts'],
                       expected_pairs=probe['expected_pairs'], attempted_pairs=probe['attempted_pairs'],
                       pre=pre, post=post, old_pair=old_pair, new_pair=new_pair,
                       decision=decision, adam_reset=decision == 'replace',
                       grasp_switch=bool(old_pair and decision == 'replace' and old_pair != new_pair),
                       continuous_gain=(baseline['length_raw']-pre['length_raw'])
                           if baseline and baseline['exec'] and pre['exec'] else None,
                       replan_gain=(pre['length_raw']-post['length_raw']) if pre['exec'] and post['exec'] else None,
                       planning_seconds=probe['seconds'], calls=probe['calls'])
            dump(target, row)
        if row['post']['exec'] and state['first_step'][cid] is None:
            state['first_step'][cid] = step
        result.append(row)
        print('MID', obj, pid, arm, folder.name, step, cid+1, '/', len(stable),
              row['post']['exec'], row['attempted_pairs'], flush=True)
    assert len(result) == len(stable)
    dump(folder / f'checkpoint_{step:02d}' / 'complete.json', result)


def run_cell(scene, stable, initial, endpoints, warm, condition, arm, weight, obj, pid, cfg, folder):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / 'result.json').exists():
        return
    reset_robot(scene)
    path = folder / 'state.pickle'
    if path.exists():
        packed = pickle.loads(path.read_bytes())
        active = {cid: Active(scene, data['sample'], arm, data) for cid, data in packed.pop('active').items()}
        state = packed
    else:
        active = {}
        state = dict(planar=initial.copy(), step=0, action='update', first_step=[None]*len(stable),
                     seconds=0., warm_provided=False)
        if condition == 'Warm':
            assert warm is not None
            cid = warm['node']
            active[cid] = Active(scene, warm, arm)
            initial_check = R.final_check(active[cid].pose, scene)
            assert initial_check['exec'], initial_check
            assert math.isclose(initial_check['length_raw'], warm['initial_check']['length_raw'],
                                rel_tol=0., abs_tol=1e-8), 'Warm arms differ at initialization'
            state['first_step'][cid] = 0
            state['warm_provided'] = True
        assert condition != 'Cold' or not active
        dump(folder / 'initialization.json', dict(condition=condition, arm=arm,
             initial_planar=initial.tolist(), initial_stable=stable.tolist(),
             provided_candidate=None if condition == 'Cold' else warm['node'],
             provided_length=None if condition == 'Cold' else warm['initial_check']['length_raw'],
             initial_active=len(active)))
        save_state(path, state, active)
    started = time.perf_counter()
    try:
        while state['action'] != 'finish':
            k = state['step']
            if state['action'] == 'checkpoint':
                checkpoint(scene, state, active, stable, endpoints, obj, pid, arm, k, cfg, folder)
                state['action'] = 'finish' if k == cfg['steps'] else 'update'
            else:
                assert k < cfg['steps']
                inactive = np.array([cid not in active for cid in range(len(stable))])
                state['planar'], log = cold_update(scene, state['planar'], stable, inactive,
                                                   arm, k, obj, pid, cfg)
                log['active'] = {}
                for cid, member in active.items():
                    log['active'][cid] = active_update(member, arm, weight, obj, pid, cid, k, cfg)
                    state['planar'][cid] = member.pose.xyth.detach().cpu().numpy()
                state['step'] = k+1
                state['action'] = 'checkpoint' if k+1 in cfg['checkpoints'] else 'update'
                dump(folder / f'update_{k+1:02d}.json', log)
            state['seconds'] += time.perf_counter()-started
            save_state(path, state, active)
            started = time.perf_counter()
    finally:
        # Persisted state precedes any incomplete update/checkpoint. Completed pair
        # records remain durable and are replayed without rerunning their planners.
        del active
    final = json.loads((folder / f"checkpoint_{cfg['steps']:02d}" / 'complete.json').read_text())
    valid = [r for r in final if r['post']['exec']]
    pre_valid = [r for r in final if r['pre']['exec']]
    best = min(valid, key=lambda r: (r['post']['length_raw'], r['candidate'])) if valid else None
    pre_best = min(pre_valid, key=lambda r: (r['pre']['length_raw'], r['candidate'])) if pre_valid else None
    row = dict(object=obj, pair_id=pid, condition=condition, arm=arm,
               final_exec=best is not None, final_length=None if best is None else best['post']['length_raw'],
               final_candidate=None if best is None else best['candidate'],
               final_mode=None if best is None else best['stable'],
               final_pair=None if best is None else best['new_pair'],
               pre_replan_exec=pre_best is not None,
               pre_replan_length=None if pre_best is None else pre_best['pre']['length_raw'],
               first_found=any(k is not None for k in state['first_step']),
               first_step=min((k for k in state['first_step'] if k is not None), default=None),
               candidate_first_steps=state['first_step'], lambda_ext=weight,
               refinement_available=weight is not None, seconds=state['seconds'],
               warm_initial_length=None if condition == 'Cold' else warm['initial_check']['length_raw'])
    if condition == 'Warm' and best and weight is not None:
        row['shortening'] = row['warm_initial_length']-row['final_length']
    else:
        row['shortening'] = None
    dump(folder / 'result.json', row)
    print('CELL', obj, pid, condition, arm, row['first_found'], row['final_exec'], flush=True)


def audit_query(folder, stable, initial, warm, cfg):
    """Commit the query only after every expected cell and full checkpoint exists."""
    total = 0
    for condition in ('Cold', 'Warm'):
        if condition == 'Warm' and warm is None:
            continue
        for arm in ARMS:
            cell = folder / f'{condition}_{arm}'
            assert (cell / 'result.json').exists()
            initialization = json.loads((cell / 'initialization.json').read_text())
            np.testing.assert_array_equal(initialization['initial_planar'], initial)
            np.testing.assert_array_equal(initialization['initial_stable'], stable)
            assert initialization['initial_active'] == (1 if condition == 'Warm' else 0)
            if condition == 'Warm':
                assert initialization['provided_length'] == warm['initial_check']['length_raw']
            for k in cfg['checkpoints']:
                mids = json.loads((cell / f'checkpoint_{k:02d}' / 'complete.json').read_text())
                assert {r['candidate'] for r in mids} == set(range(len(stable)))
                assert all(r['attempted_pairs'] == r['expected_pairs'] for r in mids)
                total += len(mids)
    dump(folder / 'completion_audit.json', dict(passed=True, checked_mid_checkpoints=total,
         expected_cells=8 if warm is not None else 4, pool_size=len(stable)))


def prepare_query(root, scene, obj, q, cfg):
    pid = q['pair_id']
    folder = root / obj / f'q{pid}'
    folder.mkdir(exist_ok=True)
    stable, planar = initial_pool(scene, obj, pid, cfg)
    pool = dict(stable=stable.tolist(), planar=planar.tolist())
    pp = folder / 'pool.json'
    if pp.exists():
        assert json.loads(pp.read_text()) == pool
    else:
        dump(pp, pool)
    qualification = folder / 'qualification.json'
    if qualification.exists():
        qual = json.loads(qualification.read_text())
        endpoints = [np.array(m, dtype=bool) for m in qual['endpoint_masks']]
    else:
        endpoints = []
        for name in ('init', 'goal'):
            reset_robot(scene)
            endpoints.append(grasp_mask(scene, scene['pair'][name+'_pos'], scene['pair'][name+'_rotmat']))
        qual = dict(qualified=bool(all(e.any() for e in endpoints) and not (endpoints[0]&endpoints[1]).any()),
                    endpoint_masks=[e.astype(int).tolist() for e in endpoints],
                    endpoint_counts=[int(e.sum()) for e in endpoints],
                    direct_shared=int((endpoints[0]&endpoints[1]).sum()))
        dump(qualification, qual)
    if qual['qualified']:
        geom = []
        for cid in range(len(stable)):
            target = folder / 'initial_geometry' / f'mid_{cid:03d}.json'
            target.parent.mkdir(exist_ok=True)
            if target.exists():
                row = json.loads(target.read_text())
            else:
                row = dict(candidate=cid, stable=int(stable[cid]),
                           **geometry(scene, planar[cid], stable[cid], endpoints))
                dump(target, row)
            geom.append(row)
        dump(folder / 'initial_geometry.json', geom)
    return folder, stable, planar, endpoints, qual


def prepare_warm(scene, stable, planar, endpoints, obj, pid, cfg, folder):
    target = folder / 'warm_preparation' / 'complete.json'
    if target.exists():
        report = json.loads(target.read_text())
        sample = pickle.loads((target.parent / 'provided.pickle').read_bytes()) if report['success'] else None
        return sample
    visited, warm = [], None
    for cid in range(len(stable)):
        sample, report = exhaustive(scene, planar[cid], stable[cid], endpoints, obj, pid, cid,
                                    0, cfg, target.parent / f'mid_{cid:03d}')
        visited.append(report)
        if sample is not None:
            warm = sample
            break  # All pairs of this mid were completed, not just its first success.
    target.parent.mkdir(parents=True, exist_ok=True)
    if warm:
        B.write_pickle(target.parent / 'provided.pickle', warm)
    dump(target, dict(success=warm is not None, visited=len(visited),
                      candidate=None if warm is None else warm['node'],
                      planning_seconds=sum(r['seconds'] for r in visited),
                      calls={k: sum(r['calls'][k] for r in visited) for k in ('ik', 'rrt')}))
    return warm


def validate_scene(scene, obj, pid, cfg):
    stable, planar = initial_pool(scene, obj, pid, cfg)
    out = dict(objective=H.audit_objective(scene), mode_count=len(scene['modes']),
               per_mode=np.bincount(stable).tolist(), grasp_count=len(scene['feat']))
    p = torch.tensor(planar, device=scene['device'], requires_grad=True)
    native = scene['planner']
    terms = [S.to_9d(p.new_tensor(scene['pair'][n+'_pos']), p.new_tensor(scene['pair'][n+'_rotmat']))
             for n in ('init', 'goal')]
    for reg in (0., .5):
        actual, _ = full_scores(scene, p, stable, reg)
        # Call the native base implementation explicitly; cost-mode wrappers may
        # otherwise override the balance flag based on their own stored mode.
        from mid_pose_traj_optimization import ParallelRegraspPlanner
        expected = ParallelRegraspPlanner._compute_batch_path_loss(
            native, *terms, native._assemble_poses(p[:, None], stable[:, None]),
            test_mode=False, balance_loss_flag=bool(reg))
        ga, = torch.autograd.grad(actual.mean(), p, retain_graph=True)
        ge, = torch.autograd.grad(expected.mean(), p, retain_graph=True)
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-5)
        torch.testing.assert_close(ga, ge, atol=1e-4, rtol=1e-4)
        # A candidate's gradient equals its unbatched gradient divided by full B.
        single, _ = full_scores(scene, p[:1], stable[:1], reg)
        gs, = torch.autograd.grad(single.sum(), p, retain_graph=True)
        torch.testing.assert_close(ga[0]*len(p), gs[0], atol=1e-3, rtol=1e-4)
        out[str(reg)] = dict(value_error=float((actual-expected).abs().max()),
                              gradient_error=float((ga-ge).abs().max()))
    moved, _ = cold_update(scene, planar, stable, np.ones(len(stable), bool), 'J',
                           0, obj, pid, cfg)
    assert np.isfinite(moved).all() and not np.array_equal(planar, moved)
    out['cold_pose_only_step'] = True
    robot = scene['ctx']['robot']
    reset_robot(scene)
    endpoints = [grasp_mask(scene, scene['pair'][name+'_pos'], scene['pair'][name+'_rotmat'])
                 for name in ('init', 'goal')]
    comparisons = []
    for cid in range(len(stable)):
        reset_robot(scene)
        pos, rot = S.M.world_of(np.array([stable[cid]]),
            *[np.array([v]) for v in planar[cid]], scene['modes'])
        robot.cc.disable_extcd_by_id_list(list(robot.cc.dynamic_ext_list), type='from')
        fresh = H.grasp_mask(scene, pos[0], rot[0])
        corrected_off = grasp_mask(scene, pos[0], rot[0])
        robot.cc.enable_extcd_by_id_list(list(robot.cc.dynamic_ext_list), type='from')
        before = [(node.node(), node.node().getFromCollideMask())
                  for uid in robot.cc.dynamic_ext_list
                  for node in robot.cc.cce_dict[uid].tfd_cdprim.getChildren()]
        corrected_on = grasp_mask(scene, pos[0], rot[0])
        assert all(node.getFromCollideMask()==mask for node, mask in before), 'Mask not restored'
        np.testing.assert_array_equal(fresh, corrected_off)
        np.testing.assert_array_equal(fresh, corrected_on)
        comparisons.append(dict(candidate=cid, grasp_count=int(fresh.sum()),
            counts=[int((fresh & e).sum()) for e in endpoints]))
    out['collision_state_invariance'] = dict(passed=True, tested_mids=len(stable),
        both_valid=sum(min(c['counts'])>0 for c in comparisons), candidates=comparisons)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--stage', choices=['freeze', 'validate', 'run'], required=True)
    ap.add_argument('--smoke', action='store_true', help='Separate engineering run; 2 mids/mode, 2 steps')
    a = ap.parse_args()
    root = a.root.resolve()
    cfg = freeze(root, 2 if a.smoke else 20, 2 if a.smoke else 20, a.smoke)
    man = manifests(root)
    if a.stage == 'freeze':
        return
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), 'CUDA required for energy/gradient computation'
    dump(root / 'runtime.json', dict(python=platform.python_version(), torch=torch.__version__,
                                   cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)))
    checks = {}
    if a.stage == 'validate':
        for obj in OBJECTS:
            _, pos, rot, _, _ = Q.load_nodes(obj)
            q = man[obj]['queries']['test'][0]
            i, j = int(q['i']), int(q['j'])
            scene = R.make_scene(obj, dict(init_pos=pos[i], init_rotmat=rot[i],
                                           goal_pos=pos[j], goal_rotmat=rot[j]), 'cuda')
            checks[obj] = validate_scene(scene, obj, q['pair_id'], cfg)
            dump(root / 'preflight_progress.json', checks)
            print('VALIDATED', obj, checks[obj]['mode_count'], flush=True)
            del scene
            gc.collect()
            torch.cuda.empty_cache()
        dump(root / 'preflight_validation.json', dict(passed=True, objects=checks))
        return
    preflight = json.loads((root / 'preflight_validation.json').read_text())
    assert preflight['passed'] and set(preflight['objects']) == set(OBJECTS)
    status = dict(state='running', pid=os.getpid(), smoke=a.smoke, current=None)
    def save_status():
        status['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        dump(root / 'job_status.json', status)
    try:
        # Round-robin objects rather than finishing Bottle before seeing others.
        for query_index in range(1 if a.smoke else 5):
            for obj in OBJECTS:
                q = man[obj]['queries']['test'][query_index]
                pid = q['pair_id']
                query_dir = root / obj / f'q{pid}'
                if (query_dir / 'complete.json').exists():
                    continue
                _, pos, rot, _, _ = Q.load_nodes(obj)
                i, j = int(q['i']), int(q['j'])
                pair = dict(init_pos=pos[i], init_rotmat=rot[i], goal_pos=pos[j], goal_rotmat=rot[j])
                scene = R.make_scene(obj, pair, 'cuda')
                status['current'] = dict(object=obj, pair_id=pid, stage='geometry')
                save_status()
                folder, stable, planar, endpoints, qual = prepare_query(root, scene, obj, q, cfg)
                if qual['qualified']:
                    status['current']['stage'] = 'warm_preparation'
                    save_status()
                    warm = prepare_warm(scene, stable, planar, endpoints, obj, pid, cfg, folder)
                    weight = man[obj]['calibration']['lambda_ext']
                    for condition in ('Cold', 'Warm'):
                        if condition == 'Warm' and warm is None:
                            dump(folder / 'warm_initialization_failed.json', dict(reason='no_path_in_initial_pool'))
                            continue
                        for arm in ARMS:
                            status['current'].update(stage='cell', condition=condition, arm=arm)
                            save_status()
                            run_cell(scene, stable, planar, endpoints, warm if condition == 'Warm' else None,
                                     condition, arm, weight, obj, pid, cfg, folder / f'{condition}_{arm}')
                            gc.collect()
                            torch.cuda.empty_cache()
                    audit_query(folder, stable, planar, warm, cfg)
                dump(folder / 'complete.json', dict(complete=True, qualified=qual['qualified']))
                del scene
                gc.collect()
                torch.cuda.empty_cache()
                from analyze_r21_allmode_g20 import analyze
                analyze(root)
        status.update(state='complete', current=None)
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        raise
    finally:
        save_status()


if __name__ == '__main__':
    main()
