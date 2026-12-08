"""Native-memory policy for offline R21 workers (no planning changes).

Panda normally defers TransformState/RenderState destruction until a render
frame. These workers do not run ShowBase.taskMgr, so that queue must not grow
between millions of FK/collision operations. Python gc and malloc_trim do not
collect Panda's state cache.
"""
from __future__ import annotations

import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

VERSION = "r21-native-memory-v1"
_diagnostic_root = None
_last_snapshot = 0.


def validate_frozen_sources(root, config):
    """Accept only the exact, recorded engineering patch over a frozen run.

    The original config and source snapshots stay immutable. Any unlisted
    change, or any further edit after the patch was validated, still fails.
    """
    root = Path(root)
    patch_path = root / "native_memory_patch.json"
    patch = json.loads(patch_path.read_text()) if patch_path.exists() else None
    allowed = {}
    if patch is not None:
        here = Path(__file__).resolve().parent
        public = here.parents[4]
        permitted = {str(p.resolve()) for p in (
            here / "r21_headless_motion.py", here / "run_r21_bottle_g200_latest.py",
            here / "watchdog_r21_memory_resume.py", public / "modeling/collision_model.py",
            public / "motion/motion_data.py")}
        assert patch["version"] == VERSION
        assert patch["config_sha256"] == hashlib.sha256((root / "config.json").read_bytes()).hexdigest()
        allowed = patch["frozen_source_changes"]
        assert set(allowed) <= permitted, "Patch includes a scientific dependency"
        for path, record in allowed.items():
            assert path in config["sources"], path
            assert record["before_sha256"] == config["sources"][path], path
            assert record["after_sha256"] == hashlib.sha256(Path(path).read_bytes()).hexdigest(), path
        for path, record in patch["engineering_sources"].items():
            assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == record["sha256"], path
    for path, digest in config["sources"].items():
        current = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if current != digest:
            record = allowed.get(path, {})
            assert record.get("before_sha256") == digest and record.get("after_sha256") == current, path
    return patch


def resume_frozen(root, version):
    """Resume saved scientific settings after validating the memory-only patch."""
    root = Path(root)
    config = json.loads((root / "config.json").read_text())
    assert config["version"] == version
    assert validate_frozen_sources(root, config), "Explicit engineering patch required"
    manifest = json.loads((root / "bottle/manifest.json").read_text())
    for group in ("inputs", "pose_inputs"):
        assert all(hashlib.sha256(Path(x["path"]).read_bytes()).hexdigest() == x["sha256"]
                   for x in manifest[group].values())
    return config, manifest


def configure_headless_memory():
    """Use reference-counted native state destruction in this worker only."""
    from panda3d.core import loadPrcFileData, TransformState, RenderState
    loadPrcFileData(VERSION, "garbage-collect-states false")
    # Release states allocated during imports before the policy was installed.
    TransformState.garbage_collect()
    RenderState.garbage_collect()


def memory_snapshot():
    from panda3d.core import TransformState, RenderState
    status = {}
    for line in Path("/proc/self/status").read_text().splitlines():
        key, _, value = line.partition(":")
        if key in ("VmRSS", "RssAnon", "RssFile", "VmHWM", "Threads"):
            status[key] = value.strip()
    return dict(pid=os.getpid(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                transform_states=TransformState.get_num_states(),
                render_states=RenderState.get_num_states(), **status)


def record_runtime(root):
    """Record engineering provenance separately from frozen scientific config."""
    import wrs.modeling._ode_cdhelper as ode
    import wrs.modeling.collision_model as cm
    import wrs.motion.primitives.interpolated as interpolated
    import wrs.motion.probabilistic.rrt as rrt
    import wrs.motion.motion_data as md
    global _diagnostic_root
    _diagnostic_root = Path(root)
    sources = [Path(__file__), Path(ode.__file__), Path(cm.__file__),
               Path(interpolated.__file__), Path(rrt.__file__), Path(md.__file__)]
    if sys.argv and Path(sys.argv[0]).is_file():
        sources.append(Path(sys.argv[0]))
    records = {str(p.resolve()): dict(sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                                    text=p.read_text()) for p in sources}
    patch_id = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()[:16]
    history = Path(root) / "native_memory_runtime"
    history.mkdir(parents=True, exist_ok=True)
    path = history / (patch_id + ".json")
    if not path.exists():
        path.write_text(json.dumps(dict(version=VERSION, patch_id=patch_id,
            scientific_parameters_changed=False, note="Native resource ownership and offline state cleanup only",
            sources=records), indent=2) + "\n")
    snapshot = memory_snapshot()
    with (history / "worker_starts.jsonl").open("a") as stream:
        stream.write(json.dumps(dict(version=VERSION, patch_id=patch_id, **snapshot)) + "\n")
    return dict(version=VERSION, patch_id=patch_id, **snapshot)


def checkpoint_memory(force=False):
    """Sample native cache size and RSS at safe main-thread checkpoints."""
    global _last_snapshot
    now = time.monotonic()
    if _diagnostic_root is not None and (force or now - _last_snapshot >= 30.):
        with (_diagnostic_root / "native_memory_runtime/memory.jsonl").open("a") as stream:
            stream.write(json.dumps(memory_snapshot()) + "\n")
        _last_snapshot = now


def collect_native_memory():
    """Optional checkpoint cleanup; does not discard live scene/robot objects."""
    from panda3d.core import TransformState, RenderState
    gc.collect()
    TransformState.garbage_collect()
    RenderState.garbage_collect()
    return memory_snapshot()
