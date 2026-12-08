import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import r21_fixed_endpoint_screen as E
from panda3d.core import BitMask32
from wrs.modeling import collision_model as cm
import wrs.modeling._panda_cdhelper as mph

class FixedEndpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.robot, _ = E.G.S.M.C.setup_robot_and_reasoner([])
        cls.environment = cls.robot.body.lnk_list[0].cmodel

    def setUp(self):
        mesh = cm.gen_box(xyz_lengths=np.array([.02, .02, .02])).trm_mesh
        self.obj = cm.CollisionModel(initor=mesh, ex_radius=.002)

    def check(self, pos):
        return E.check_endpoint(self.obj, self.environment, np.asarray(pos), np.eye(3))

    def test_clear_object_is_valid(self):
        self.assertTrue(self.check([0, .5, .1])['valid'])

    def test_padded_table_contact_uses_real_mesh_tolerance(self):
        result = self.check([0, .5, .01])
        self.assertTrue(result['valid'])
        self.assertTrue(result['allowed_support_contacts'])
        self.assertFalse(self.check([0, .5, .008])['valid'])

    def test_camera_collision_rejected_even_when_table_support_allowed(self):
        result = self.check([-.30, .5, .01])
        self.assertFalse(result['valid'])
        self.assertTrue(result['allowed_support_contacts'])
        self.assertTrue(any(abs(r['environment_solid_center'][2]) < 1e-8 for r in result['collisions']))

    def test_checker_is_independent_of_live_masks_and_restores_pose(self):
        before = self.obj.homomat.copy()
        expected = self.check([-.30, .5, .01])
        primitives = [self.obj.cdprim, self.environment.cdprim]
        masks = [(mph.get_cdmask(x, 'from'), mph.get_cdmask(x, 'into')) for x in primitives]
        try:
            for primitive in primitives:
                mph.change_cdmask(primitive, BitMask32.allOff())
            self.assertEqual(expected, self.check([-.30, .5, .01]))
            np.testing.assert_array_equal(before, self.obj.homomat)
            for primitive in primitives:
                self.assertEqual(mph.get_cdmask(primitive, 'from'), BitMask32.allOff())
        finally:
            for primitive, (f, t) in zip(primitives, masks):
                mph.change_cdmask(primitive, f, type='from')
                mph.change_cdmask(primitive, t, type='into')

    def test_known_mug_and_cracker_endpoint_failures_and_bottle_control(self):
        previous = E.G.HERE/'results/r21_allmode_g20_direct_mesh_v3_20261116'
        for name, endpoint in [('mug', 'init'), ('cracker_box', 'goal'), ('bottle', None)]:
            obj, _ = E.G.S.M.C.setup_object_env(name)
            manifest = json.loads((previous/name/'manifest.json').read_text())
            q = manifest['queries']['test'][0]
            _, pos, rot, _, _ = E.G.Q.load_nodes(name)
            pair = dict(init_pos=pos[q['i']], init_rotmat=rot[q['i']],
                        goal_pos=pos[q['j']], goal_rotmat=rot[q['j']])
            result = E.check_pair(obj, self.environment, pair)
            self.assertEqual(result['valid'], endpoint is None)
            if endpoint:
                self.assertFalse(result['endpoints'][endpoint]['valid'])

    def test_ineligible_query_never_enters_geometry_or_grasp_planning(self):
        pair = dict(init_pos=np.array([0, .5, .01]), init_rotmat=np.eye(3),
                    goal_pos=np.array([-.30, .5, .01]), goal_rotmat=np.eye(3))
        scene = dict(ctx=dict(obj_cm=self.obj, robot=self.robot), pair=pair)
        audit = E.check_pair(self.obj, self.environment, pair)
        original = E.G.prepare_query
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(E.G, 'initial_pool', return_value=(np.array([0]), np.array([[0., .5, 0.]]))), \
             patch.object(E.G, 'geometry', side_effect=AssertionError('must not check mids')), \
             patch.object(E.G, 'grasp_mask', side_effect=AssertionError('must not check grasps')):
            root = Path(temp)
            (root/'bottle/q1').mkdir(parents=True)
            E.G.dump(root/'bottle/q1/endpoint_validity.json', audit)
            with E.endpoint_gate():
                result = E.G.prepare_query(root, scene, 'bottle', dict(pair_id=1), {})
            self.assertFalse(result[-1]['qualified'])
            self.assertEqual(result[-1]['invalid_endpoints'], ['goal'])
            self.assertIsNone(result[-1]['endpoint_masks'])
            self.assertIs(E.G.prepare_query, original)

    def test_eligible_query_delegates_unchanged_and_stale_audit_is_rejected(self):
        pair = dict(init_pos=np.array([0, .5, .01]), init_rotmat=np.eye(3),
                    goal_pos=np.array([.1, .5, .01]), goal_rotmat=np.eye(3))
        scene = dict(ctx=dict(obj_cm=self.obj, robot=self.robot), pair=pair)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            folder = root/'bottle/q1'
            folder.mkdir(parents=True)
            audit = E.check_pair(self.obj, self.environment, pair)
            E.G.dump(folder/'endpoint_validity.json', audit)
            result = (folder, object(), object(), object(), dict(qualified=True))
            with patch.object(E.G, 'prepare_query', return_value=result) as original:
                with E.endpoint_gate():
                    self.assertIs(E.G.prepare_query(root, scene, 'bottle', dict(pair_id=1), {}), result)
                    original.assert_called_once_with(root, scene, 'bottle', dict(pair_id=1), {})
                    audit['valid'] = False
                    E.G.dump(folder/'endpoint_validity.json', audit)
                    with self.assertRaisesRegex(AssertionError, 'audit differs'):
                        E.G.prepare_query(root, scene, 'bottle', dict(pair_id=1), {})


if __name__ == '__main__':
    unittest.main()
