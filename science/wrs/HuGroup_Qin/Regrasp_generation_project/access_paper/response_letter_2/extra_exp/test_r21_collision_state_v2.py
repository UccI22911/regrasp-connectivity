import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import run_r21_allmode_g20_v2 as G
import test_r21_allmode_g20 as old


class Node:
    def __init__(self, mask):self.mask=mask
    def isCollisionNode(self):return True
    def getFromCollideMask(self):return self.mask
    def setFromCollideMask(self,mask):self.mask=mask


def robot_fixture(mask):
    node=Node(mask)
    child=SimpleNamespace(node=lambda:node)
    cc=SimpleNamespace(dynamic_ext_list=['finger'],cce_dict={
        'finger':SimpleNamespace(tfd_cdprim=SimpleNamespace(getChildren=lambda:[child]))})
    def disable(id_list,type):node.mask &= ~1
    cc.disable_extcd_by_id_list=disable
    return SimpleNamespace(cc=cc,oiee_list=[]),node


class MaskTests(unittest.TestCase):
    def test_allowed_contact_keeps_internal_bits_and_restores_both_states(self):
        for mask in [0b110,0b111]:
            robot,node=robot_fixture(mask)
            with G.permitted_grasp_contact(robot):
                self.assertEqual(node.mask,0b110)
            self.assertEqual(node.mask,mask)

    def test_exception_restores_exact_mask(self):
        robot,node=robot_fixture(0b111)
        with self.assertRaises(RuntimeError):
            with G.permitted_grasp_contact(robot):raise RuntimeError('IK failure')
        self.assertEqual(node.mask,0b111)

    def test_oracle_is_independent_of_prior_planning_state(self):
        for mask in [0b110,0b111]:
            robot,node=robot_fixture(mask)
            def classify(*args):return node.mask
            with patch.object(G.H,'grasp_mask',side_effect=classify):
                self.assertEqual(G.grasp_mask(dict(ctx=dict(robot=robot)),None,None),0b110)
            self.assertEqual(node.mask,mask)


def load_tests(loader, tests, pattern):
    old.G=G
    tests.addTests(loader.loadTestsFromTestCase(old.AllModeTests))
    return tests


if __name__=='__main__':unittest.main()
