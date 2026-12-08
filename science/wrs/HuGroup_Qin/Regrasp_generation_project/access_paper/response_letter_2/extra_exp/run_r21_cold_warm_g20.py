#!/usr/bin/env python3
"""Matched cold recovery + historical warm reference on multi-step N=1 pairs."""
from __future__ import annotations

import argparse
import contextlib
import datetime
import gc
import json
import math
import os
import pickle
import platform
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import run_r21_shorten_batch as B
import run_r21_mechanism as D
from run_r21_shorten_g200 import audit_objective
from trajectory_validator import _check_grasp_at_pose

R, S, Q = B.R, B.S, B.Q
HERE = Path(__file__).resolve().parent
REFERENCE = HERE / 'results/r21_jscale_eight_object_20261114'
OBJECTS = ('bottle', 'mug', 'cracker_box', 'power_drill', 'pitcher',
           'chips_can', 'bunny_lowpoly', 'big_screwer')
ARMS = ('C', 'R', 'J0', 'J')
METRIC = (.1, .1, math.pi / 2)
WORKSPACE = ((-.5, .5), (.1, .6))

PROTOCOL = '''# Multi-step N=1 / 20 grasp 冷热启动配对探索

主问题：无完整轨迹、至少一条换抓边没有shared grasp时，正文Jseq能否比J0更容易恢复完整可执行轨迹，并保留后续可执行性？

八物体、multi-step对应10k位姿模型、指定FPS20抓取及graph_N=1查询。复用此前r21_jscale_eight_object_20261114 confirmation每物体5个测试查询、10个独立校准查询，全部40个测试查询均登记，不按旧结果换查询。这是已见查询上的配对探索，不是新的独立确认实验。热启动F/C/J0/J的原始37个可执行起点结果显式复用，不重复计样、不复用Jm。

每查询预选最多4个冷seed：缓存标签双边均空、仅一边空各最多2个。仅在缓存存在单次换抓见证的稳定模式中、按固定种子20261115随机选节点，不使用模型分数或方法结果；模式覆盖和节点数记录。真实20抓取解析重检重新分类，重分类不补抽。端点不可行/存在直接shared grasp单列。无热启动轨迹及无有效B校准的物体仍保留冷恢复实验。

冷阶段C无能量位移、R在相同稳定模式内均匀随机搜索、J0/J为全池Q1+Q2及Q1+Q2+0.5*(Q1-Q2)^2。无轨迹时不虚构长度、关节路点或执行抓取对，J项外部尺度两组均为1。不使用硬能量门控。

每成员最多20次更新，检查轮次0/5/10/15/20。J0/J使用同一Adam，u物理尺度(0.1m,0.1m,pi/2)、学习率0.1、无噪声；投影工作空间x[-0.5,0.5],y[0.1,0.6]，yaw卷绕，不套用热启动±25mm局部限制。R在每次后续检查前重新均匀采样；C重复检查原位置。方法相同的检查机会、每次规划15秒预算、按编号最多4个真实shared抓取对、每RRT最多3秒；预算为协作式，记录实际耗时/IK/RRT次数，不能把相同轮数当成相同运行时间。规划随机种子42+pair_id，方法之间一致。

只有完整11段路径及任务/碰撞/限位验证通过才算首次获得轨迹。此后固定执行抓取对、不重规划，用原DensePose受控优化器完成剩余20-k次更新；不是获得轨迹后再加20步。lambda_ext使用旧独立校准的lambda0，J/J0共用；校准缺失仍记录冷恢复成功，但后续轨迹保持不动，缩短/优化后保留率单独列为不适用，不将缺少校准当作恢复失败。

后续沿用Adam u=0.02/关节=0.005、原局部范围、回溯与关节回退、真实网格桌面支撑1mm规则、最终加密检查。0仅可作未定义轨迹项的实现占位，失败长度必须缺失。主要读数为全部合格冷seed中的首次完整恢复率、最终可执行率和首次成功轮次/时间；shared进入率只是诊断。后续缩短量以各成员首次轨迹为参照，不能说各方法起始轨迹相同；最终长度在共同成功seed上比较。先查询内平均再物体等权，双空/单空分层，热启动W/S单列；不把热启动预筛成功率与冷启动恢复率当作同分母比较。

所有旧代码/结果/论文保持原样。独立目录保存冻结代码/输入哈希、种子、显式复用结果、逐成员断点、规划事件、首次路径、剩余优化轨迹及失败原因。首个工程检查覆盖八物体，完整结果前不因方法胜负调参。
'''


def dump(path, value):
    R.dump_json(path, value)


def freeze(root):
    paths = [Path(__file__), HERE / 'analyze_r21_cold_warm_g20.py',
             HERE / 'test_r21_cold_warm_g20.py', Path(B.__file__), Path(S.__file__),
             Path(R.__file__), Path(D.__file__), Path(Q.__file__), Path(Q.C.__file__),
             Path(S.L.__file__), HERE / 'r21_collision_boxes.py', HERE / 'nova2_diff.py',
             HERE / 'run_r21_shorten_g200.py', Path(S.M.__file__)]
    import trajectory_validator
    paths.append(Path(trajectory_validator.__file__))
    cfg = dict(version='r21_cold_warm_g20_v1', objects=list(OBJECTS), arms=list(ARMS),
               reference=str(REFERENCE), seed=20261115, n_test=5, cold_per_stratum=2,
               reference_config_sha256=B.sha256(REFERENCE / 'config.json'),
               steps=20, checkpoints=[0, 5, 10, 15, 20], metric=list(METRIC),
               cold_lr=.1, workspace=WORKSPACE, probe_seconds=15., rrt_seconds=3.,
               pair_attempts=4, grasp_count=20,
               sources={str(p.resolve()): B.sha256(p) for p in paths},
               protocol_sha256=__import__('hashlib').sha256(PROTOCOL.encode()).hexdigest())
    cfg = json.loads(json.dumps(cfg))
    root.mkdir(parents=True, exist_ok=True)
    out = root / 'config.json'
    if out.exists():
        assert json.loads(out.read_text()) == cfg, 'Frozen cold/warm protocol changed'
    else:
        dump(out, cfg)
        (root / 'PROTOCOL.md').write_text(PROTOCOL)
        (root / 'source').mkdir()
        for p in paths:
            shutil.copy2(p, root / 'source' / p.name)
    return cfg


def manifest(root, obj, cfg):
    source = REFERENCE / 'confirmation' / obj
    old = json.loads((source / f'{obj}_manifest.json').read_text())
    assert all(B.sha256(v['path']) == v['sha256'] for v in old['inputs'].values())
    old_cfg = json.loads((REFERENCE / 'config.json').read_text())
    for path in (Path(R.__file__), Path(S.__file__), Path(D.__file__)):
        assert B.sha256(path) == old_cfg['source_hashes'][path.name], 'Warm optimizer changed'
    with open(old['inputs']['flat']['path'], 'rb') as stream:
        raw = Path(pickle.load(stream)['meta']['data_path'])
    eligible = {pid: q for pid, q in B.n1_queries(obj)}
    assert len(old['queries']['test']) == cfg['n_test']
    assert all(q['pair_id'] in eligible and int(q['i']) == int(eligible[q['pair_id']]['i'])
               and int(q['j']) == int(eligible[q['pair_id']]['j']) for q in old['queries']['test'])
    files = [source / f'{obj}_starts.pickle', source / 'calibration.json',
             source / f'{obj}_manifest.json']
    files += sorted(source.glob('q*_baseline.json'))
    man = dict(object=obj, queries=old['queries'], inputs={**old['inputs'],
               'raw': dict(path=str(raw), sha256=B.sha256(raw))},
               reference_files={str(p): B.sha256(p) for p in files})
    target = root / obj / 'manifest.json'
    target.parent.mkdir(exist_ok=True)
    if target.exists():
        assert json.loads(target.read_text()) == man
    else:
        dump(target, man)
    warm = []
    for q in old['queries']['test']:
        p = source / f"q{q['pair_id']}_baseline.json"
        if p.exists():
            warm += [dict(r, reused_from=str(p)) for r in json.loads(p.read_text())]
    dump(root / obj / 'warm_reference.json', warm)
    return man


def select_seeds(labels, planar, stable, query, cfg, obj):
    i, j, pid = int(query['i']), int(query['j']), query['pair_id']
    n1 = (labels & labels[i]).sum(1)
    n2 = (labels & labels[j]).sum(1)
    witness = (n1 > 0) & (n2 > 0)
    witness[[i, j]] = False
    modes = np.unique(stable[witness])
    out = []
    for si, (name, status) in enumerate([('both_empty', (n1 == 0) & (n2 == 0)),
                                        ('one_empty', (n1 == 0) ^ (n2 == 0))]):
        pool = np.flatnonzero(status & np.isin(stable, modes))
        pool = pool[(pool != i) & (pool != j)]
        rng = np.random.default_rng(np.random.SeedSequence([cfg['seed'], OBJECTS.index(obj), pid, si]))
        picked = rng.permutation(pool)[:cfg['cold_per_stratum']]
        for nid in picked:
            out.append(dict(seed_id=f'{name}_n{nid}', node=int(nid), stable=int(stable[nid]),
                            planar=planar[nid].tolist(), stored_stratum=name,
                            stored_counts=[int(n1[nid]), int(n2[nid])]))
    return dict(seeds=out, cached_witness_modes=modes.tolist(),
                cached_witness_count=int(witness.sum()))


def grasp_mask(scene, pos, rot):
    ctx = scene['ctx']
    cache = {}
    reasoner = SimpleNamespace(_robot=ctx['robot'])
    return np.array([_check_grasp_at_pose(g, pos, rot, scene['grasp_list'], reasoner,
                                        ctx['obj_cm'], cache)[0] for g in range(20)], dtype=bool)


def shared_counts(mask, endpoints):
    return [int((mask & e).sum()) for e in endpoints]


class ColdPose:
    """A pose-only variable: no fake execution grasp or joint trajectory."""
    def __init__(self, scene, seed):
        self.scene, self.stable = scene, seed['stable']
        dev = scene['device']
        self.p0 = torch.tensor(seed['planar'], device=dev, dtype=torch.float32)
        self.scale = self.p0.new_tensor(METRIC)
        self.u = torch.zeros(3, device=dev, requires_grad=True)
        self.optimizer = torch.optim.Adam([self.u], lr=.1)
        self.score = S.PoseOpt.__new__(S.PoseOpt)
        self.score.controlled = True
        self.score.feat, self.score.planner = scene['feat'], scene['planner']
        pair = scene['pair']
        for attr, name in [('ti', 'init'), ('tg', 'goal')]:
            p = torch.as_tensor(pair[name + '_pos'], device=dev, dtype=torch.float32)
            r = torch.as_tensor(pair[name + '_rotmat'], device=dev, dtype=torch.float32)
            setattr(self.score, attr, S.to_9d(p, r))

    def planar(self):
        p = self.p0 + self.scale * self.u
        return torch.stack([p[0], p[1], torch.remainder(p[2], 2 * math.pi)])

    def value(self, reg):
        xy = self.planar()
        z = self.scene['modes'][self.stable][0][2]
        base = self.scene['modes'][self.stable][1]
        p, r = S.object_pose(xy, xy.new_tensor(z), xy.new_tensor(base))
        return self.score.j_seq(S.to_9d(p, r), reg)

    def step(self, reg):
        self.optimizer.zero_grad(set_to_none=True)
        value = self.value(reg)
        if not torch.isfinite(value):
            raise ValueError('Nonfinite cold score')
        value.backward()
        if not torch.isfinite(self.u.grad).all():
            raise ValueError('Nonfinite cold gradient')
        row = dict(value=float(value.detach()), Q=[float(q.detach()) for q in self.score.last_q],
                   gradient=self.u.grad.detach().cpu().tolist())
        self.optimizer.step()
        with torch.no_grad():
            for k, (low, high) in enumerate(WORKSPACE):
                self.u[k].clamp_((low - self.p0[k]) / self.scale[k],
                                 (high - self.p0[k]) / self.scale[k])
        return row


@contextlib.contextmanager
def optimizer_arm(arm):
    old_cls, old_arms = R.ControlledPose, R.ARMS
    R.ControlledPose, R.ARMS = D.DensePose, (arm,)
    try:
        yield
    finally:
        R.ControlledPose, R.ARMS = old_cls, old_arms


class ProbeBudget(TimeoutError):
    pass


def plan_probe(scene, seed, planar, endpoints, obj, pid, cfg):
    pos, rot = S.M.world_of(np.array([seed['stable']]), np.array([planar[0]]),
                            np.array([planar[1]]), np.array([planar[2]]), scene['modes'])
    start = time.perf_counter()
    mask = grasp_mask(scene, pos[0], rot[0])
    gids = [np.flatnonzero(mask & e).tolist() for e in endpoints]
    events, calls = [], dict(ik=0, rrt=0)
    ctx = scene['ctx']
    robot, pp = ctx['robot'], ctx['pp']
    old_ik, old_rrt = robot.ik, pp.rrtc_planner.plan

    def remaining():
        left = cfg['probe_seconds'] - (time.perf_counter() - start)
        if left <= 0:
            raise ProbeBudget('Pose planning probe budget exhausted')
        return left

    def ik(*args, **kwargs):
        remaining()
        calls['ik'] += 1
        return old_ik(*args, **kwargs)

    def rrt(*args, **kwargs):
        left = remaining()
        calls['rrt'] += 1
        kwargs['max_time'] = min(kwargs.get('max_time', cfg['rrt_seconds']), left)
        return old_rrt(*args, **kwargs)

    robot.ik, pp.rrtc_planner.plan = ik, rrt
    sample, exhausted, tried = None, False, 0
    try:
        with optimizer_arm('C'):
            for g1 in gids[0]:
                for g2 in gids[1]:
                    if tried >= cfg['pair_attempts']:
                        break
                    remaining()
                    tried += 1
                    item = dict(node=seed['node'], stable=seed['stable'], x=float(planar[0]),
                                y=float(planar[1]), th=float(planar[2]), g1_idx=[g1], g2_idx=[g2])
                    sample = B.plan_at(scene, item, obj, pid, 'cold', cfg['rrt_seconds'], events)
                    if sample:
                        break
                if sample or tried >= cfg['pair_attempts']:
                    break
    except ProbeBudget:
        exhausted = True
    finally:
        robot.ik, pp.rrtc_planner.plan = old_ik, old_rrt
    return sample, dict(counts=list(map(len, gids)), mask=mask.astype(int).tolist(),
                        pair_attempts=tried, calls=calls, seconds=time.perf_counter()-start,
                        budget_exhausted=exhausted, attempts=events)


def refine(scene, sample, arm, weight, steps, folder):
    native = arm if arm in ('J0', 'J') else 'C'
    folder.mkdir(exist_ok=True)
    with optimizer_arm(native), (folder / 'steps.jsonl').open('w') as log:
        rows = R.optimize_groups(scene, [sample], weight, steps, log, folder)
    result = rows[0]
    trajectory = folder / f"{sample['start_id']}_{native}.npz"
    result['final_planar'] = np.load(trajectory)['xi'].tolist()
    return result


def run_member(scene, seed, initial, endpoints, obj, pid, arm, weight, cfg, folder):
    folder.mkdir(exist_ok=True)
    start = time.perf_counter()
    cold = ColdPose(scene, seed)
    planar = np.asarray(seed['planar'], dtype=np.float32)
    checkpoints, updates = [], []
    result = dict(object=obj, pair_id=pid, seed_id=seed['seed_id'], arm=arm,
                  initial_planar=planar.tolist(), stable=seed['stable'],
                  initial_counts=initial, true_stratum='both_empty' if initial == [0, 0] else 'one_empty',
                  first_found=False, first_step=None, first_seconds=None,
                  first_length=None, final_length=None, final_exec=False,
                  refinement_available=weight is not None, refinement=None)
    for k in range(cfg['steps'] + 1):
        if k in cfg['checkpoints']:
            sample, probe = plan_probe(scene, seed, planar, endpoints, obj, pid, cfg)
            checkpoints.append(dict(step=k, planar=planar.tolist(), **probe))
            if sample:
                B.write_pickle(folder / 'first_trajectory.pickle', sample)
                result.update(first_found=True, first_step=k, first_seconds=time.perf_counter()-start,
                              first_length=sample['initial_check']['length_raw'])
                if weight is None:
                    result.update(final_exec=True, final_length=result['first_length'],
                                  refinement_status='missing_independent_calibration',
                                  final_planar=planar.tolist())
                else:
                    rr = refine(scene, sample, arm, weight, cfg['steps']-k, folder / 'refinement')
                    result.update(final_exec=bool(rr['exec']), final_length=rr['C_total_K'],
                                  refinement_status='completed', refinement=rr,
                                  final_planar=rr['final_planar'])
                break
        if k == cfg['steps']:
            result['final_planar'] = planar.tolist()
            break
        if arm in ('J0', 'J'):
            updates.append(dict(step=k+1, **cold.step(0. if arm == 'J0' else .5)))
            planar = cold.planar().detach().cpu().numpy()
        elif arm == 'R' and k+1 in cfg['checkpoints']:
            rng = np.random.default_rng(np.random.SeedSequence(
                [cfg['seed'], OBJECTS.index(obj), pid, seed['node'], k+1]))
            planar = np.array([rng.uniform(*WORKSPACE[0]), rng.uniform(*WORKSPACE[1]),
                               rng.uniform(0, 2*math.pi)], dtype=np.float32)
    fp, fr = S.M.world_of(np.array([seed['stable']]), *[np.array([v]) for v in result['final_planar']], scene['modes'])
    result['final_counts'] = shared_counts(grasp_mask(scene, fp[0], fr[0]), endpoints)
    result['checks'] = checkpoints
    result['updates'] = updates
    result['seconds'] = time.perf_counter()-start
    result['calls'] = {key: sum(p['calls'][key] for p in checkpoints) for key in ('ik', 'rrt')}
    result['observed_entered_shared'] = any(min(p['counts']) > 0 for p in checkpoints)
    assert not result['final_exec'] or result['first_found']
    assert result['first_found'] or (result['first_length'] is None and result['final_length'] is None)
    return result


def run_object(root, obj, cfg):
    man = manifest(root, obj, cfg)
    labels, pos, rot, stable, _ = Q.load_nodes(obj)
    assert labels.shape == (10000, 20)
    cm, fs = S.M.C.setup_object_env(obj)
    planar_nodes = Q.planar_of(pos, rot, stable, fs)
    del cm, fs
    source = REFERENCE / 'confirmation' / obj
    warm = []
    for q in man['queries']['test']:
        p = source / f"q{q['pair_id']}_baseline.json"
        if p.exists():
            warm += [dict(r, reused_from=str(p)) for r in json.loads(p.read_text())]
    assert all(r['arm'] in ('F', 'C', 'J0', 'J') for r in warm)
    dump(root / obj / 'warm_reference.json', warm)
    weight = json.loads((source / 'calibration.json').read_text())['lambda0']
    for q in man['queries']['test']:
        pid, i, j = q['pair_id'], int(q['i']), int(q['j'])
        folder = root / obj / f'q{pid}'
        folder.mkdir(exist_ok=True)
        pair = dict(init_pos=pos[i], init_rotmat=rot[i], goal_pos=pos[j], goal_rotmat=rot[j])
        chosen = select_seeds(labels, planar_nodes, stable, q, cfg, obj)
        selected = folder / 'seeds.json'
        if selected.exists():
            assert json.loads(selected.read_text()) == chosen
        else:
            dump(selected, chosen)
        if (folder / 'complete.json').exists():
            continue
        scene = R.make_scene(obj, pair, 'cuda')
        dump(folder / 'objective_validation.json', audit_objective(scene))
        endpoints = [grasp_mask(scene, pos[n], rot[n]) for n in (i, j)]
        qualified = all(e.any() for e in endpoints) and not (endpoints[0] & endpoints[1]).any()
        dump(folder / 'qualification.json', dict(qualified=bool(qualified), endpoint_counts=[int(e.sum()) for e in endpoints],
             direct_shared=int((endpoints[0] & endpoints[1]).sum()), lambda_ext=weight))
        if qualified:
            for seed in chosen['seeds']:
                sf = folder / seed['seed_id']
                sf.mkdir(exist_ok=True)
                # Classify the exact float32 pose used by every optimizer arm.
                initial_planar = np.asarray(seed['planar'], dtype=np.float32)
                p, r = S.M.world_of(np.array([seed['stable']]), *[np.array([v]) for v in initial_planar], scene['modes'])
                mask = grasp_mask(scene, p[0], r[0])
                initial = shared_counts(mask, endpoints)
                dump(sf / 'initial.json', dict(counts=initial, mask=mask.astype(int).tolist(),
                     primary_cold=min(initial)==0, stored_stratum=seed['stored_stratum']))
                if min(initial)>0:
                    continue  # Record reclassification, never replace a preselected seed.
                for arm in ARMS:
                    out = sf / f'{arm}.json'
                    if out.exists():
                        continue
                    artifact = sf / arm
                    if artifact.exists():
                        artifact.rename(sf / f'{arm}_interrupted_{time.time_ns()}')
                    rr = run_member(scene, seed, initial, endpoints, obj, pid, arm, weight, cfg, artifact)
                    dump(out, rr)
                    print('MEMBER', obj, pid, seed['seed_id'], arm,
                          rr['first_found'], rr['final_exec'], rr['first_step'], flush=True)
        dump(folder / 'complete.json', dict(complete=True, qualified=bool(qualified)))
        del scene
        gc.collect()
        torch.cuda.empty_cache()
        from analyze_r21_cold_warm_g20 import analyze
        analyze(root)
    dump(root / obj / 'complete.json', dict(complete=True))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--stage', choices=['freeze', 'validate', 'run'], required=True)
    a = ap.parse_args()
    root = a.root.resolve()
    cfg = freeze(root)
    for obj in cfg['objects']:
        manifest(root, obj, cfg)
    if a.stage == 'freeze':
        for obj in cfg['objects']:
            man = json.loads((root / obj / 'manifest.json').read_text())
            labels, pos, rot, stable, _ = Q.load_nodes(obj)
            cm, fs = S.M.C.setup_object_env(obj)
            nodes = Q.planar_of(pos, rot, stable, fs)
            for q in man['queries']['test']:
                folder = root / obj / f"q{q['pair_id']}"
                folder.mkdir(exist_ok=True)
                selected = select_seeds(labels, nodes, stable, q, cfg, obj)
                out = folder / 'seeds.json'
                if out.exists():
                    assert json.loads(out.read_text()) == selected
                else:
                    dump(out, selected)
            del cm, fs
            print('REGISTERED', obj, flush=True)
        print('FROZEN', root)
        return
    torch.set_num_threads(1)
    assert torch.cuda.is_available(), 'CUDA required'
    dump(root / 'runtime.json', dict(python=platform.python_version(), torch=torch.__version__,
         cuda=torch.version.cuda, gpu=torch.cuda.get_device_name(0)))
    if a.stage == 'validate':
        checks = {}
        for obj in cfg['objects']:
            man = json.loads((root / obj / 'manifest.json').read_text())
            q = man['queries']['test'][0]
            _, pos, rot, stable, _ = Q.load_nodes(obj)
            i, j = int(q['i']), int(q['j'])
            pair = dict(init_pos=pos[i], init_rotmat=rot[i], goal_pos=pos[j], goal_rotmat=rot[j])
            scene = R.make_scene(obj, pair, 'cuda')
            audit = audit_objective(scene)
            pose = ColdPose(scene, dict(stable=0, planar=[0., .35, .5]))
            before = pose.planar().detach().clone()
            step = pose.step(.5)
            checks[obj] = dict(objective=audit, pose_only_step=step,
                               initial_planar=before.cpu().tolist(),
                               final_planar=pose.planar().detach().cpu().tolist(),
                               no_trajectory_variables=not hasattr(pose, 'deltas'))
            assert checks[obj]['no_trajectory_variables']
            print('VALIDATED', obj, flush=True)
            del scene, pose
            gc.collect()
            torch.cuda.empty_cache()
        dump(root / 'preflight_validation.json', dict(passed=True, objects=checks))
        return
    preflight = json.loads((root / 'preflight_validation.json').read_text())
    assert preflight['passed'] and set(preflight['objects']) == set(cfg['objects'])
    status = dict(state='running', pid=os.getpid(), current=None, completed=[])
    def save():
        status['updated_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        dump(root / 'job_status.json', status)
    try:
        for obj in cfg['objects']:
            status['current'] = obj
            save()
            run_object(root, obj, cfg)
            status['completed'].append(obj)
            save()
        status.update(state='complete', current=None)
    except BaseException as exc:
        status.update(state='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=repr(exc))
        raise
    finally:
        save()
    from analyze_r21_cold_warm_g20 import analyze
    analyze(root)


if __name__ == '__main__':
    main()
