"""Isolate the v4 planner's compatibility dependency from ongoing ranking edits."""
import importlib.util
from pathlib import Path
import sys


def install():
    target = Path(__file__).with_name('r21_bottle_g200_rank_base.py')
    name = 'run_r21_rank_table1'
    if name in sys.modules:
        assert Path(sys.modules[name].__file__).resolve() == target.resolve(), 'Import bootstrap must run first'
        return
    spec = importlib.util.spec_from_file_location(name, target)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
