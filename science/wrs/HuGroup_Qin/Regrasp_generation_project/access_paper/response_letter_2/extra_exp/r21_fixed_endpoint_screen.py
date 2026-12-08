"""Query-level object/environment gate, using the verifier's actual primitives.

No robot, grasp, J score, or IK branch participates in this necessary condition.
Copy primitives into a private tree: never change the live checker's masks/state.
"""
from contextlib import contextmanager
import json
from unittest.mock import patch

import numpy as np
import run_r21_allmode_g20_v2 as G
from panda3d.core import (BitMask32, CollisionBox, CollisionHandlerQueue,
                          CollisionTraverser, NodePath)
import wrs.basis.robot_math as rm
import wrs.modeling._panda_cdhelper as mph

POLICY = 'fixed_object_environment_primitives_with_existing_1mm_mesh_support'


def check_endpoint(obj, environment, pos, rot):
    """Same padded object/environment primitives and table exception as v3."""
    pos, rot = np.asarray(pos), np.asarray(rot)
    mesh_min_z = float((np.asarray(obj.trm_mesh.vertices) @ rot.T + pos)[:, 2].min())
    tree = NodePath('fixed_endpoint_check')
    queue, traverser = CollisionHandlerQueue(), CollisionTraverser()
    blocked, support = [], []
    try:
        a = mph.copy_cdprim_attach_to(obj, tree, rm.homomat_from_posrot(pos, rot), clear_mask=True)
        b = mph.copy_cdprim_attach_to(environment, tree, environment.homomat, clear_mask=True)
        mph.change_cdmask(a, BitMask32.bit(0), type='from')
        mph.change_cdmask(b, BitMask32.bit(0), type='into')
        for child in a.getChildren():
            traverser.addCollider(child, queue)
        traverser.traverse(tree)
        for entry in queue.getEntries():
            assert a.isAncestorOf(entry.getFromNodePath()) and b.isAncestorOf(entry.getIntoNodePath())
            solid = entry.getInto()
            point = list(entry.getSurfacePoint(tree)) if entry.hasSurfacePoint() else None
            # Match MeshObjectPairs.support_contact exactly, in world coordinates.
            allowed = (isinstance(solid, CollisionBox) and solid.getCenter().getZ() < -.1
                       and point is not None and abs(point[2]) <= .001 and mesh_min_z >= -.001)
            row = dict(from_name=entry.getFromNodePath().getName(),
                       into_name=entry.getIntoNodePath().getName(),
                       environment_solid_center=list(solid.getCenter()) if isinstance(solid, CollisionBox) else None,
                       surface_point=point)
            (support if allowed else blocked).append(row)
    finally:
        traverser.clearColliders()
        queue.clearEntries()
        tree.removeNode()
    return dict(valid=not blocked, pos=pos.tolist(), rotmat=rot.tolist(),
                mesh_min_z=mesh_min_z, collisions=blocked, allowed_support_contacts=support)


def check_pair(obj, environment, pair):
    endpoints = {name: check_endpoint(obj, environment, pair[name+'_pos'], pair[name+'_rotmat'])
                 for name in ('init', 'goal')}
    return dict(policy=POLICY, valid=all(x['valid'] for x in endpoints.values()), endpoints=endpoints)


def screen_all(root):
    """Audit all 40 registered pairs before any method runs; do not replace any."""
    manifests = G.manifests(root)
    rows = []
    for name in G.OBJECTS:
        obj, _ = G.S.M.C.setup_object_env(name)
        robot, _ = G.S.M.C.setup_robot_and_reasoner([])
        environment = robot.body.lnk_list[0].cmodel
        _, positions, rotations, _, _ = G.Q.load_nodes(name)
        for query in manifests[name]['queries']['test']:
            i, j = int(query['i']), int(query['j'])
            pair = dict(init_pos=positions[i], init_rotmat=rotations[i],
                        goal_pos=positions[j], goal_rotmat=rotations[j])
            row = dict(object=name, pair_id=query['pair_id'], **check_pair(obj, environment, pair))
            folder = root/name/f"q{query['pair_id']}"
            folder.mkdir(parents=True, exist_ok=True)
            G.dump(folder/'endpoint_validity.json', row)
            rows.append(row)
        del robot, obj
    report = dict(passed=True, policy=POLICY, config_sha256=G.B.sha256(root/'config.json'),
                  registered_queries=len(rows), endpoint_valid_queries=sum(r['valid'] for r in rows),
                  excluded_queries=sum(not r['valid'] for r in rows), queries=rows)
    assert len(rows) == 40
    G.dump(root/'endpoint_screening.json', report)
    return report


@contextmanager
def endpoint_gate():
    original = G.prepare_query

    def prepare(root, scene, obj, q, cfg):
        folder = root/obj/f"q{q['pair_id']}"
        audit = json.loads((folder/'endpoint_validity.json').read_text())
        # Recheck cheaply against the actual live scene; stale audit cannot skip a query.
        actual = check_pair(scene['ctx']['obj_cm'], scene['ctx']['robot'].body.lnk_list[0].cmodel,
                            scene['pair'])
        assert {k: audit[k] for k in actual} == actual, 'Endpoint audit differs from live scene'
        if audit['valid']:
            result = original(root, scene, obj, q, cfg)
            result[-1]['endpoint_valid'] = True
            G.dump(folder/'qualification.json', result[-1])
            return result
        stable, planar = G.initial_pool(scene, obj, q['pair_id'], cfg)
        G.dump(folder/'pool.json', dict(stable=stable.tolist(), planar=planar.tolist()))
        qual = dict(qualified=False, endpoint_valid=False,
                    reason='fixed_endpoint_object_environment_collision',
                    invalid_endpoints=[n for n, e in actual['endpoints'].items() if not e['valid']],
                    grasp_checks_performed=False, endpoint_masks=None, endpoint_counts=None,
                    direct_shared=None, endpoint_audit='endpoint_validity.json')
        G.dump(folder/'qualification.json', qual)
        # Unused for rejected queries. None in the durable record means not measured.
        return folder, stable, planar, [], qual

    with patch.object(G, 'prepare_query', prepare):
        yield
