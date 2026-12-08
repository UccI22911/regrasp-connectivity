"""Avoid unused rendering meshes while preserving MotionData's state bookkeeping."""
from contextlib import contextmanager


@contextmanager
def without_render_mesh(robot):
    missing=object()
    previous=vars(robot).get('gen_meshmodel',missing)
    robot.gen_meshmodel=lambda *args,**kwargs:None
    try:
        yield
    finally:
        if previous is missing:
            delattr(robot,'gen_meshmodel')
        else:
            robot.gen_meshmodel=previous


@contextmanager
def headless_motion_data():
    from r21_native_memory import configure_headless_memory
    configure_headless_memory()
    from wrs.motion.motion_data import MotionData
    original=MotionData.extend
    def extend(self,*args,**kwargs):
        # Retain joint/EE/held-object arrays and the exact backup/restore sequence.
        # Only the visualization mesh result is replaced with None.
        with without_render_mesh(self.robot):
            return original(self,*args,**kwargs)
    MotionData.extend=extend
    try:
        yield
    finally:
        MotionData.extend=original
