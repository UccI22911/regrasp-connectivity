#!/usr/bin/env python3
"""Dispatch revision extra experiments."""
from __future__ import annotations

import argparse
import subprocess
import sys
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
SCRIPTS = {
    "e1b": os.path.join(HERE, "e1b_pairwise", "run.py"),
    "e1c": os.path.join(HERE, "e1c_qpair", "run.py"),
    "e1d": os.path.join(HERE, "e1d_threshold", "run.py"),
    "e2": os.path.join(HERE, "e2_grasp_density", "run.py"),
    "e2os": os.path.join(HERE, "e2_onestep_density", "run.py"),
    "e3": os.path.join(HERE, "e3_regularizer", "run.py"),
    "e4a": os.path.join(HERE, "e4a_query_metrics", "run.py"),
    "e4b": os.path.join(HERE, "e4b_failures", "run.py"),
    "t3": os.path.join(HERE, "e4_table3", "run.py"),
    "t3off": os.path.join(HERE, "e4_t3off", "run.py"),
    "density": os.path.join(HERE, "e4_density", "run.py"),
    "e4d": os.path.join(HERE, "e4d_mode_init", "run.py"),
    "e5sum": os.path.join(HERE, "e5_cross_ee", "summarize.py"),
    "e5train": os.path.join(HERE, "e5_cross_ee", "train_19d.py"),
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("exp", choices=list(SCRIPTS) + ["e4a_all", "e4b_all", "e1c_all"])
    p.add_argument("rest", nargs=argparse.REMAINDER)
    args = p.parse_args()
    extra = args.rest[1:] if args.rest[:1] == ["--"] else args.rest
    if args.exp == "e4a_all":
        cmd = [PY, SCRIPTS["e4a"]] + extra
    elif args.exp == "e4b_all":
        cmd = [PY, SCRIPTS["e4b"]] + extra
    elif args.exp == "e1c_all":
        from lib import ALL_OBJS
        for obj in ALL_OBJS:
            subprocess.check_call([PY, SCRIPTS["e1c"], "--obj", obj] + extra)
        return
    else:
        cmd = [PY, SCRIPTS[args.exp]] + extra
    print(" ".join(cmd), flush=True)
    subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
