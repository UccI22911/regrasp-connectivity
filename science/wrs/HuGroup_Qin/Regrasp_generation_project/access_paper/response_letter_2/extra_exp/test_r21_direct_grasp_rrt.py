"""Real primitive/mesh regression checks for pair-specific collision replacement."""
import unittest
from types import SimpleNamespace as NS
import numpy as np

import r21_direct_grasp_rrt as P
from wrs.modeling import collision_model as cm
from wrs.robot_sim._kinematics.collision_checker import CollisionChecker
from wrs.robot_sim._kinematics.jl import Link


class MixedPairs(unittest.TestCase):
    def setUp(self):
        self.cc = CollisionChecker()
        def link(name, x, padding=0.):
            mesh = cm.gen_box(xyz_lengths=np.array([.02,.02,.02])).trm_mesh
            model = cm.CollisionModel(initor=mesh, name=name, ex_radius=padding)
            result = Link(name=name, cmodel=model)
            result.root_pose = (np.array([x,0.,0.]),np.eye(3))
            self.cc.add_cce(result)
            return result
        self.hand=link('hand',0.,.1)
        self.wrist=link('wrist',-1.)
        self.arm=link('arm',2.)
        self.body=link('environment',3.)
        self.cc.enable_extcd_by_id_list([self.hand.uuid,self.wrist.uuid,self.arm.uuid], type='from')
        self.obj=cm.gen_box(xyz_lengths=np.array([.02,.02,.02]),pos=np.array([.08,0.,0.]))
        self.robot=NS(cc=self.cc, oiee_list=[], body=NS(lnk_list=[self.body]),
                      end_effector=NS(cdelements=[self.hand]),
                      manipulator=NS(jlc=NS(jnts=[NS(lnk=self.wrist)])))
        self.policy=P.MeshObjectPairs(self.robot,self.obj)

    def test_only_padded_hand_overlap_is_cleared(self):
        self.assertTrue(self.cc.is_collided(obstacle_list=[self.obj]))
        self.assertFalse(self.policy.check(obstacle_list=[self.obj]))
        self.assertGreater(self.policy.stats['replaced_primitive_entries'],0)

    def test_real_hand_mesh_collision_is_retained(self):
        self.obj.pos=np.array([.005,0.,0.])
        self.assertTrue(self.policy.check(obstacle_list=[self.obj]))
        self.assertTrue(any('[mesh]' in x for x in self.policy.last_collisions))

    def test_unselected_arm_collision_is_not_erased(self):
        self.arm.root_pose=(np.array([.08,0.,0.]),np.eye(3))
        self.assertTrue(self.policy.check(obstacle_list=[self.obj]))
        self.assertTrue(any('arm' in x for x in self.policy.last_collisions))

    def test_hand_environment_pair_stays_primitive(self):
        self.body.root_pose=(np.array([.08,0.,0.]),np.eye(3))
        self.cc.set_cdpair([self.hand],[self.body])
        self.assertTrue(self.policy.check())
        self.assertTrue(any('environment' in x for x in self.policy.last_collisions))


if __name__=='__main__':unittest.main()
