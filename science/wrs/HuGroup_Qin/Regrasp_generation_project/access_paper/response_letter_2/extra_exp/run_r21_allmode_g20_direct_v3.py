#!/usr/bin/env python3
"""Frozen 40-query Cold/Warm x four-arm rerun with direct empty-hand RRT."""
import datetime
import gc
import json
import os
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_r21_allmode_g20_v2 as G
from r21_direct_grasp_experiment import direct_experiment, canonical_motion_data
from r21_headless_motion import headless_motion_data

HERE = Path(__file__).resolve().parent
LEGACY = HERE/'results/r21_allmode_g20_collision_v2_20261115'
VERSION = 'r21_allmode_g20_direct_mesh_v3'


def freeze(root, per_mode=20, steps=20, smoke=False):
    old = json.loads((LEGACY/'config.json').read_text())
    assert all(G.B.sha256(p) == digest for p, digest in old['sources'].items()), 'Legacy inputs changed'
    extra = [Path(__file__), HERE/'r21_direct_grasp_experiment.py', HERE/'r21_direct_grasp_rrt.py',
             HERE/'r21_headless_motion.py', HERE/'r21_runtime_fastpath.py',
             HERE/'validate_r21_direct_v3.py', HERE/'test_r21_direct_grasp_rrt.py',
             HERE/'test_r21_direct_v3.py', HERE/'R21_G20_DIRECT_MESH_V3.md',
             HERE/'watchdog_r21_memory_resume.py', HERE/'test_r21_memory_watchdog.py',
             HERE/'analyze_r21_shared_counts.py']
    import wrs.motion.motion_data as md
    extra.append(Path(md.__file__))
    cfg = dict(old, version=VERSION, per_mode=per_mode, steps=steps, smoke=smoke,
               checkpoints=sorted(set(range(5, steps+1, 5)) | {steps}),
               legacy_config_sha256=G.B.sha256(LEGACY/'config.json'),
               motion='direct open-hand RRT; held 7cm lift/RRT/7cm place',
               jaw_changes='instantaneous; no open/close swept collision test',
               mesh_pairs='all gripper links and last wrist versus manipulated object',
               physical_segments=8, zero_motion_compatibility_slots=[1,5,7],
               soft_collision='unchanged differentiable SAT proxy on eight physical segments',
               lambda_policy='retain pre-existing independent calibration, shared by J0/Jseq; no test tuning',
               reuse='models, registered queries, exact initial pools and seeds only; no old paths or planning caches',
               sources={**old['sources'], **{str(p.resolve()):G.B.sha256(p) for p in extra}})
    root.mkdir(parents=True, exist_ok=True)
    target = root/'config.json'
    if target.exists():
        assert json.loads(target.read_text()) == cfg, 'Frozen direct-v3 sources/config changed'
    else:
        G.dump(target, cfg)
        shutil.copy2(HERE/'R21_G20_DIRECT_MESH_V3.md', root/'PROTOCOL.md')
        (root/'source').mkdir()
        for index, source in enumerate(sorted(cfg['sources'])):
            shutil.copy2(source, root/'source'/f'{index:02d}_{Path(source).name}')
    return cfg


def checked_preflight(root):
    report = json.loads((root/'direct_v3_validation.json').read_text())
    assert report['passed'] and report['version'] == VERSION
    assert report['config_sha256'] == G.B.sha256(root/'config.json')
    assert report['device'] == 'cuda' and set(report['objects']) == set(G.OBJECTS)
    assert json.loads((root/'headless_equivalence_validation.json').read_text())['passed']
    return report


def main():
    root = Path(sys.argv[sys.argv.index('--root')+1]).resolve()
    stage = sys.argv[sys.argv.index('--stage')+1]
    if stage == 'run':
        checked_preflight(root)
    original_pair = G.one_pair
    def pair(scene, planar, stable, obj, pid, cid, step, g1, g2, cfg):
        current = json.loads((root/'job_status.json').read_text()).get('current') or {}
        progress = dict(object=obj,pair_id=pid,candidate=cid,step=step,g1=g1,g2=g2,
                        key_schema=2,stage=current.get('stage'),
                        condition=current.get('condition') if current.get('stage')=='cell' else None,
                        arm=current.get('arm') if current.get('stage')=='cell' else None,
                        phase='planning',pid=os.getpid(),
                        started_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        G.dump(root/'resource_worker_progress.json', progress)
        try:
            result = original_pair(scene,planar,stable,obj,pid,cid,step,g1,g2,cfg)
        finally:
            G.S.M._trim(scene['ctx']['pp'],collect=True)
        result[1]['planning_protocol'] = VERSION
        progress.update(phase='returned')
        G.dump(root/'resource_worker_progress.json',progress)
        return result
    with patch.object(G,'freeze',freeze), patch.object(G,'one_pair',pair), \
         direct_experiment(), canonical_motion_data(), headless_motion_data():
        G.main()


if __name__=='__main__':main()
