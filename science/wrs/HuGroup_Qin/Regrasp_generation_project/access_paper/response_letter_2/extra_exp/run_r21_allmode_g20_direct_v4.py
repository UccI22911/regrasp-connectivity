#!/usr/bin/env python3
"""V3 experiment with method-independent fixed endpoint eligibility screening."""
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch

import run_r21_allmode_g20_direct_v3 as V3
from r21_fixed_endpoint_screen import endpoint_gate

G, HERE = V3.G, V3.HERE
VERSION = 'r21_allmode_g20_direct_mesh_v4_endpoint_gate'
PREVIOUS = HERE/'results/r21_allmode_g20_direct_mesh_v3_20261116'


def freeze(root, per_mode=20, steps=20, smoke=False):
    assert (per_mode, steps, smoke) == (20, 20, False)
    old = json.loads((PREVIOUS/'config.json').read_text())
    assert all(G.B.sha256(p) == h for p, h in old['sources'].items()), 'V3 sources changed'
    extra = [Path(__file__), HERE/'r21_fixed_endpoint_screen.py', HERE/'validate_r21_direct_v4.py',
             HERE/'test_r21_fixed_endpoint_screen.py', HERE/'R21_G20_DIRECT_MESH_V4.md']
    import inspect
    import wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env as environment
    import wrs.modeling._panda_cdhelper as mph
    import wrs.modeling.collision_model as cm
    extra.extend([Path(inspect.getfile(environment)), Path(inspect.getfile(mph)),
                  Path(inspect.getfile(cm)), Path(inspect.getfile(environment)).parent/'meshes/regrasp_table_env.stl'])
    cfg = dict(old, version=VERSION, previous_config_sha256=G.B.sha256(PREVIOUS/'config.json'),
               endpoint_eligibility='Before methods: actual fixed object/environment primitives; existing mesh-based 1mm support exception; reject entire query uniformly; no replacement queries',
               exclusions='Report endpoint-ineligible queries separately from method failure; retain all 40 in screening denominator',
               sources={**old['sources'], **{str(p.resolve()): G.B.sha256(p) for p in extra}})
    root.mkdir(parents=True, exist_ok=True)
    target = root/'config.json'
    if target.exists():
        assert json.loads(target.read_text()) == cfg, 'Frozen v4 sources/config changed'
    else:
        G.dump(target, cfg)
        shutil.copy2(HERE/'R21_G20_DIRECT_MESH_V4.md', root/'PROTOCOL.md')
        (root/'source').mkdir()
        for index, source in enumerate(sorted(cfg['sources'])):
            shutil.copy2(source, root/'source'/f'{index:02d}_{Path(source).name}')
    return cfg


def checked_preflight(root):
    report = json.loads((root/'direct_v3_validation.json').read_text())
    assert report['passed'] and report['version'] == VERSION
    assert report['config_sha256'] == G.B.sha256(root/'config.json')
    assert report['device'] == 'cuda' and set(report['objects']) == set(G.OBJECTS)
    audit = json.loads((root/'endpoint_screening.json').read_text())
    assert audit['passed'] and audit['registered_queries'] == 40
    assert audit['config_sha256'] == report['config_sha256']
    assert json.loads((root/'headless_equivalence_validation.json').read_text())['passed']


def main():
    root = Path(sys.argv[sys.argv.index('--root')+1]).resolve()
    if sys.argv[sys.argv.index('--stage')+1] == 'run':
        checked_preflight(root)
    # Reuse the unchanged V3 physical planner, progress markers and resume logic.
    with patch.object(V3, 'freeze', freeze), patch.object(V3, 'checked_preflight', checked_preflight), \
         patch.object(V3, 'VERSION', VERSION), endpoint_gate():
        V3.main()


if __name__ == '__main__':
    main()
