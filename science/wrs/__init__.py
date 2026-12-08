# Lightweight package init. Robot/motion modules load on first access so
# `import wrs.basis.robot_math` works on Python 3.9 (WRS decorator factories
# use @staticmethod, which is not callable until 3.10).
from .modeling import mesh_tools as mt
from .basis import robot_math as rm
from .modeling import collision_model as mcm
from .modeling import geometric_model as mgm

_LAZY = {
    "wd": (".visualization.panda.world", None),
    "cbt": (".robot_sim.robots.cobotta.cobotta", None),
    "x6wg2": (".robot_sim.robots.xarmlite6_wg.x6wg2", None),
    "ur3d": (".robot_sim.robots.ur3_dual.ur3_dual", None),
    "ur3ed": (".robot_sim.robots.ur3e_dual.ur3e_dual", None),
    "ko2fg": (".robot_sim.robots.khi.khi_or2fg7", None),
    "ym": (".robot_sim.robots.yumi.yumi", None),
    "fr3": (".robot_sim.robots.franka_research_3.franka_research_3", None),
    "rtq85": (".robot_sim.end_effectors.grippers.robotiq85.robotiq85", None),
    "rtqhe": (".robot_sim.end_effectors.grippers.robotiqhe.robotiqhe", None),
    "yumi_g": (".robot_sim.end_effectors.grippers.yumi_gripper.yumi_gripper", None),
    "cbt_g": (".robot_sim.end_effectors.grippers.cobotta_gripper.cobotta_gripper", None),
    "gg": (".grasping.grasp", None),
    "gpa": (".grasping.planning.antipodal", None),
    "gag": (".grasping.annotation.gripping", None),
    "mmd": (".motion.motion_data", None),
    "rrtc": (".motion.probabilistic.rrt_connect", None),
    "mip": (".motion.primitives.interpolated", None),
    "adp": (".motion.primitives.approach_depart_planner", None),
    "ppp": (".manipulation.pick_place", None),
    "toppra": (".motion.trajectory.totg", None),
    "fsp": (".manipulation.placement.flatsurface", None),
    "hop": (".manipulation.placement.handover", None),
    "fsreg": (".manipulation.flatsurface_regrasp", None),
    "horeg": (".manipulation.handover_regrasp", None),
}


def __getattr__(name):
    spec = _LAZY.get(name)
    if spec is None:
        raise AttributeError("module {!r} has no attribute {!r}".format(__name__, name))
    from importlib import import_module
    mod = import_module(spec[0], __name__)
    globals()[name] = mod
    return mod


__all__ = [
    "mt", "rm", "mcm", "mgm", "wd",
    "cbt", "x6wg2", "ur3d", "ur3ed", "ko2fg", "ym", "fr3",
    "rtq85", "rtqhe", "yumi_g",
    "gg", "gpa", "gag",
    "rrtc", "mip", "ppp", "toppra",
    "fsp", "fsreg",
]
