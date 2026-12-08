"""Frozen protocol, durable identities and deferred-start checks (stdlib only)."""
from __future__ import annotations

import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

from . import VERSION

EXTRA = Path(__file__).resolve().parents[1]
PROJECT = EXTRA.parents[2]
PREREQUISITE = EXTRA / "results/non_r21_paper_20261117"
DEFAULT_ROOT = EXTRA / "results/r21_graph_refine_checkpoint20_v2"
OBJECTIVE = "paper-pairwise-qsum-v1"
OBJECTS = ("bottle", "mug", "bunny_lowpoly", "big_screwer", "cracker_box",
           "pitcher", "chips_can", "power_drill")
ARMS = ("node", "random", "J0", "Jseq", "reseed")
STAGES = ("geometry", "generate", "verify")
SCIENCE = dict(
    version=VERSION, objective_version=OBJECTIVE, objects=list(OBJECTS),
    arms=list(ARMS), queries_per_object=30, max_candidates=20,
    horizon=1, graph_poses=10000, grasp_count=20, alpha=1.0, lambda_reg=0.5,
    steps=20, checkpoints=[0, 5, 10, 15, 20], primary_step=20,
    gradient_noise=0.0, seed=42,
    step=[0.0025, 0.0025, 0.05], bounds=[0.025, 0.025, 0.5235987755982988],
    workspace=[[-0.5, 0.5], [0.1, 0.6]], selection="current_at_checkpoints_primary_step_20",
    incumbent="first densely verified path retained across checkpoints; not shortest",
    checkpoint_feedback="diagnostics only; verified paths do not change pose updates",
    baseline_reuse="step0 Node shared by all arms; unchanged pose and planning stream cached",
    reseed="one additional planning stream from step5; no new stream at later checkpoints",
    candidate_selection="exact saved r21_same node IDs; no replacement",
    candidate_order="saved candidate index, identical across arms",
    grasp_order="ascending local grasp IDs, lexicographic Cartesian pairs",
    stop="first densely verified success per mid; evaluate every mid",
    pair_cap=None, rrt_seconds=3.0, rrt_ext_dist=0.1, rrt_smoothing=20,
    held_line_m=0.07, physical_segments=8,
    collision="v4 direct empty-hand RRT, named gripper/wrist-object mesh pairs",
    support_tolerance_m=0.001, task_position_tolerance_m=0.001,
    task_rotation_tolerance_rad=0.017453292519943295,
    dense_joint_step_rad=0.01, dense_tcp_step_m=0.002,
    jaw_changes="instantaneous; no opening/closing sweep",
    count_failure="no verified motion found under the frozen planning policy",
    bootstrap_unit="query", bootstrap_repetitions=2000,
    endpoint_exclusions="object/environment collision; no endpoint grasp; direct shared",
    length_claim="descriptive first-found length only; no shortest-path claim",
)
HOSTS = {
    "local": dict(ssh=None, reserve_cpus=2, max_workers=22, gpu_slots=1,
                  reserve_ram_mib=12288, reserve_gpu_mib=3072),
    "remote": dict(ssh="lqin@wrs-a6000", reserve_cpus=1, max_workers=19, gpu_slots=3,
                   reserve_ram_mib=12288, reserve_gpu_mib=4096),
}


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def immutable(path, value):
    path = Path(path)
    if path.exists():
        if read(path) != value:
            raise RuntimeError(f"Frozen input changed: {path}")
    else:
        atomic(path, value)


@contextlib.contextmanager
def locked(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def seed_for(obj, query, candidate, *parts):
    # Method is intentionally absent. Reseed passes an explicit repeat index.
    return int(identity([SCIENCE["seed"], obj, query, candidate, *parts])[:8], 16)


def assert_prerequisite(root=PREREQUISITE):
    """Never queue work before the current two-host rerun has finished its audit."""
    root = Path(root)
    s = read(root / "paper_summary.json")
    if not (s.get("final_audit_pass") is True
            and s.get("objective_version") == OBJECTIVE
            and s.get("manifest_sha256") == digest(root / "manifest.json")
            and s.get("expected_method_cells") == 39532
            and sum(s.get("committed_method_cells", {}).values()) == 39532
            and s.get("complete_tasks") == s.get("total_tasks") == 8466
            and not s.get("rejected")):
        raise RuntimeError("Deferred: current non-R2-1 rerun has not passed final audit")
    for host in HOSTS:
        status = read(root / f"dispatch_{host}/status.json")
        if status.get("state") != "complete" or status.get("active_workers") != 0:
            raise RuntimeError(f"Deferred: {host} current queue still has active work")
    return dict(root=str(root.resolve()), manifest_sha256=s["manifest_sha256"],
                summary_sha256=digest(root / "paper_summary.json"))


def allowed_cpus(host, available):
    if host not in HOSTS:
        raise ValueError(host)
    cpus = sorted(c for c in available if c >= HOSTS[host]["reserve_cpus"])
    if not cpus:
        raise RuntimeError("No unreserved CPUs available")
    return cpus


def assert_run_allowed(root, host):
    """Portable final-audit snapshot plus a live check on this host's old queue."""
    m = read(Path(root) / "manifest.json")
    audited = assert_prerequisite(Path(root) / "prerequisite_snapshot")
    if any(audited[k] != m["prerequisite"][k] for k in ("manifest_sha256", "summary_sha256")):
        raise RuntimeError("Prerequisite audit snapshot changed")
    live = read(Path(m["prerequisite"]["root"]) / f"dispatch_{host}/status.json")
    if live.get("active_workers") != 0 or live.get("state") != "complete":
        raise RuntimeError("Current host still has non-R2-1 work")


def validate_manifest(root, *, files=True):
    root = Path(root)
    m = read(root / "manifest.json")
    if m.get("science") != SCIENCE or m.get("hosts") != HOSTS:
        raise RuntimeError("Wrong or modified scientific protocol / host reservations")
    if m.get("manifest_id") != identity({k: v for k, v in m.items() if k != "manifest_id"}):
        raise RuntimeError("Manifest identity mismatch")
    if files:
        for path, sha in {**m["sources"], **m["inputs"]}.items():
            if digest(path) != sha:
                raise RuntimeError(f"Input/source checksum mismatch: {path}")
        for task in m["tasks"]:
            if digest(root / task["spec"]) != task["spec_sha256"]:
                raise RuntimeError(f"Query spec changed: {task['id']}")
    return m


def artifact(root, task, name):
    return Path(root) / "tasks" / task["id"] / name


def file_stamp(path):
    st = Path(path).stat()
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def host_preflight(root, host):
    """Full SHA verification once per dispatch; workers refuse changed inputs."""
    m = validate_manifest(root)
    paths = {**m["sources"], **m["inputs"]}
    atomic(Path(root) / f"dispatch_{host}/preflight.json",
           dict(manifest_id=m["manifest_id"], files={p: file_stamp(p) for p in paths}, utc=utc()))
    return m


def worker_manifest(root, host):
    m = validate_manifest(root, files=False)
    gate = read(Path(root) / f"dispatch_{host}/preflight.json")
    if gate["manifest_id"] != m["manifest_id"]:
        raise RuntimeError("Missing current host input preflight")
    paths = {**m["sources"], **m["inputs"]}
    if set(gate["files"]) != set(paths):
        raise RuntimeError("Incomplete host input preflight")
    for p in paths:
        if file_stamp(p) != gate["files"][p]:
            raise RuntimeError(f"Input changed after full SHA preflight: {p}")
    for task in m["tasks"]:
        if digest(Path(root) / task["spec"]) != task["spec_sha256"]:
            raise RuntimeError("Changed query spec")
    return m


def envelope(m, task, **kw):
    return dict(version=VERSION, manifest_id=m["manifest_id"], task_id=task["id"],
                spec_sha256=task["spec_sha256"], **kw)


def checked_artifact(path, m, task):
    x = read(path)
    for k, v in envelope(m, task).items():
        if x.get(k) != v:
            raise RuntimeError(f"Stale or mixed result: {path}: {k}")
    return x
