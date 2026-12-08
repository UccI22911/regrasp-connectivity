"""Common utilities shared by all revision experiments.

Provides:
  - Path constants and OBJECT_REGISTRY / END_EFFECTOR_REGISTRY
  - GraspEnergyNetwork + EBM loading
  - Grasp / threshold / pose-pair loaders
  - preflight_check() with verbose missing-path reporting
  - setup_object_env() / setup_robot_and_reasoner()
  - CostModePlanner subclass factory (Jseq / Jseq_plus / Jseq_h)
  - compute_sv(), build_grasp_features()
  - set_seed(), ensure_dir(), save_csv(), load_object_list()
  - parse_comma_list(), latex_safe()
"""
from __future__ import annotations

import os
import sys
import gc
import csv
import copy
import glob as _glob
import importlib
import pickle
import random
import time

import numpy as np
import torch
import torch.nn as nn


class _NP2Unpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            module = "numpy.core" + module[len("numpy._core"):]
        return super().find_class(module, name)


def _pickle_load(file, *args, **kwargs):
    return _NP2Unpickler(file).load()


pickle.load = _pickle_load

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR       = "/home/lqin/Desktop/qinl/wrs/wrs/HuGroup_Qin/Regrasp_generation_project"
MESH_DIR       = "/home/lqin/Desktop/qinl/wrs/wrs/HuGroup_Qin/objects/meshes"
GRASP_DIR      = os.path.join(BASE_DIR, "experiments/exp1-grasp_pose/grasp")
MODEL_DIR      = os.path.join(BASE_DIR, "model_checkpoint")
THRESHOLD_DIR  = os.path.join(BASE_DIR, "experiments/exp2_transfer_pose/mid_pose_traj_opt/data")
POSE_PAIRS_DIR = os.path.join(BASE_DIR, "experiments/exp1-measurement_test/data")
EXP4_DIR       = os.path.join(BASE_DIR, "experiments/exp4_unseen_test")
EE_MODEL_DIR   = os.path.join(EXP4_DIR, "ebm_checkpoints")
EE_THRESHOLD_DIR = os.path.join(EXP4_DIR, "threshold_results")
EE_POSE_PAIRS_DIR = os.path.join(EXP4_DIR, "data")

# Extra object paths (pitcher, cracker_box, chips_can, power_drill)
EXTRA_OBJECT_DIR     = os.path.join(BASE_DIR, "extra_experimenets/extra_object_related")
EXTRA_MESH_DIR       = os.path.join(EXTRA_OBJECT_DIR, "mesh")
EXTRA_GRASP_DIR      = os.path.join(EXTRA_OBJECT_DIR, "grasp/data")
EXTRA_EE_MODEL_DIR   = os.path.join(EXTRA_OBJECT_DIR, "model_checkpoint")
EXTRA_EE_THRESHOLD_DIR = os.path.join(EXTRA_OBJECT_DIR, "best_threshold")
EXTRA_ONE_STEP_DIR   = os.path.join(EXTRA_OBJECT_DIR, "one_step_pairs")
EXTRA_MULTI_STEP_DIR = os.path.join(EXTRA_OBJECT_DIR, "multi_step_pairs")
EXTRA_SHARED_GRASP_DIR = os.path.join(
    EXTRA_OBJECT_DIR, "shared_grasp_related", "shared_grasp_data"
)

# Expected FSReferencePoses counts (must match EBM training stable sets).
EXPECTED_N_STABLE = {
    "bottle": 5,
    "bunny_lowpoly": 7,
    "mug": 2,
    "big_screwer": 7,
    "pitcher": 6,
    "cracker_box": 6,
    "chips_can": 2,
    "power_drill": 3,
}

# Add WRS root and planner directory to sys.path (safe to call multiple times)
_WRS_ROOT    = "/home/lqin/Desktop/qinl/wrs"
_PLANNER_DIR = os.path.join(BASE_DIR, "experiments", "exp2_transfer_pose", "mid_pose_traj_opt")
for _p in [_WRS_ROOT, _PLANNER_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------
# Object registry
# ---------------------------------------------------------------------------
OBJECT_REGISTRY: dict = {
    # Original 4 objects – resources in exp1/exp2 directories (19D EBM, use_ee_value=True)
    # gravity_ray_mode aligns FSReferencePoses count with EBM training stable_index set.
    "bottle": {
        "grasp_id": 352,
        "gravity_ray_mode": "com_to_normal",
        "fs_poses_pickle": os.path.join(
            EXTRA_OBJECT_DIR, "fs_reference_poses", "bottle_from_ebm_train.pickle"
        ),
    },
    "bunny_lowpoly": {"grasp_id": 217, "gravity_ray_mode": "com_to_normal"},       # EBM stables=7
    "mug":           {"grasp_id": 195, "gravity_ray_mode": "com_to_normal"},       # EBM stables=2
    "big_screwer":   {"grasp_id": 236, "gravity_ray_mode": "com_to_normal"},       # EBM stables=7
    # Extra 4 objects – resources in extra_object_related (18D wrs3gripper no-eevalue EBM)
    # pitcher: current FSReferencePoses cannot hit exactly 6; inject poses recovered from
    # EBM training pickle (see extra_object_related/fs_reference_poses/).
    "pitcher": {
        "resource_group": "extra",
        "gravity_ray_mode": "com_to_normal",
        "fs_poses_pickle": os.path.join(
            EXTRA_OBJECT_DIR, "fs_reference_poses", "pitcher_from_ebm_train.pickle"
        ),
    },
    "cracker_box":   {"resource_group": "extra", "gravity_ray_mode": "ray_start_to_com"},   # EBM stables=6
    "chips_can":     {"resource_group": "extra", "gravity_ray_mode": "com_to_normal"},       # EBM stables=2
    "power_drill":   {"resource_group": "extra", "gravity_ray_mode": "com_to_normal"},       # EBM stables=3
}

# End-effector registry for Table II cross-EE evaluation.
# Names follow the paper table: W/R1/R2/S1/S2/S3.
END_EFFECTOR_CODES = ["W", "R1", "R2", "S1", "S2", "S3"]
EE_CODE_TO_GRIPPER = {
    "W":  "wrs3gripper",
    "R1": "robotiq140",
    "R2": "robotiq85",
    "S1": "suction_005",
    "S2": "suction_big",
    "S3": "suction_small",
}
EE_GRIPPER_TO_CODE = {v: k for k, v in EE_CODE_TO_GRIPPER.items()}
EE_VALUE_RANGES = {
    "wrs3gripper": (0.0, 0.104),
    "robotiq140":  (0.0, 0.140),
    "robotiq85":   (0.0, 0.085),
    "suction_005": None,
    "suction_big": None,
    "suction_small": None,
}
EE_ROBOT_MODULES = {
    "wrs3gripper": "wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env",
    "robotiq140":  "wrs.HuGroup_Qin.robot_sim.nova2_roboti140_regrasp_env",
    "robotiq85":   "wrs.HuGroup_Qin.robot_sim.nova2_roboti85_regrasp_env",
    "suction_005": "wrs.HuGroup_Qin.robot_sim.nova2_suction_005_regrasp_env",
    "suction_big": "wrs.HuGroup_Qin.robot_sim.nova2_suction_big_regrasp_env",
    "suction_small": "wrs.HuGroup_Qin.robot_sim.nova2_suction_small_regrasp_env",
}
_EE_GRASP_PATTERNS = {
    "W":  lambda obj, gid: f"{obj}_grasp_{gid}.pickle",
    "R1": lambda obj, gid: f"{obj}_grasp_robotiq140_*.pickle",
    "R2": lambda obj, gid: f"{obj}_grasp_robotiq85_*.pickle",
    "S1": lambda obj, gid: f"{obj}_suction_005_grasps_200.pickle",
    "S2": lambda obj, gid: f"{obj}_suction_big_grasps_200.pickle",
    "S3": lambda obj, gid: f"{obj}_suction_small_grasps_200.pickle",
}

# EE grasp patterns for extra objects in EXTRA_GRASP_DIR
_EXTRA_EE_GRASP_PATTERNS = {
    "W":  ["{obj}_grasp_wrs3gripper_*.pickle", "{obj}_wrs3gripper_grasp_*.pickle"],
    "R1": ["{obj}_robotiq140_grasps_*.pickle"],
    "R2": ["{obj}_robotiq85_grasps_*.pickle"],
    "S1": ["{obj}_suction_005_grasps_*.pickle"],
    "S2": ["{obj}_suction_big_grasps_*.pickle"],
    "S3": ["{obj}_suction_small_grasps_*.pickle"],
}

# Default planner hyper-parameters (match the main paper experiments)
DEFAULT_PLANNER_CFG = dict(
    batch_size  = 1000,
    iterations  = 20,
    lr          = 0.3,
    noise_scale = 0.1,
    verbose     = False,
)


POSE_PAIR_SUFFIX = {
    "one_step":   "_pose_pairs.pickle",
    "multi_step": "_pose_pairs_diffstable.pickle",
}


# ---------------------------------------------------------------------------
# Extra-object helpers
# ---------------------------------------------------------------------------
def is_extra_object(obj_name: str) -> bool:
    """True for objects whose resources live in extra_object_related."""
    return OBJECT_REGISTRY.get(obj_name, {}).get("resource_group") == "extra"


def use_ee_value_for_object(obj_name: str) -> bool:
    """Old objects use 19D EBM (use_ee_value=True); extra objects use 18D (False)."""
    return not is_extra_object(obj_name)


def _first_match(directory: str, patterns: list[str], exclude_unseen: bool = True):
    """Return the first sorted path matching any pattern, or None."""
    for pattern in patterns:
        matches = _glob.glob(os.path.join(directory, pattern))
        if exclude_unseen:
            matches = [m for m in matches if "unseen" not in os.path.basename(m)]
        if matches:
            return sorted(matches)[0]
    return None


def _get_extra_object_paths(obj_name: str, pose_pair_type: str = "one_step") -> dict:
    """Return file paths for extra objects.

    Extra objects use the wrs3gripper no-eevalue EBM as their object-specific
    model for Table I, Table III, cross-object transfer, and threshold
    sensitivity.
    """
    known_grasp = _first_match(
        EXTRA_GRASP_DIR,
        [
            f"{obj_name}_grasp_wrs3gripper_*.pickle",
            f"{obj_name}_wrs3gripper_grasp_*.pickle",
        ],
    )
    if known_grasp is None:
        known_grasp = os.path.join(EXTRA_GRASP_DIR, f"{obj_name}_wrs3gripper_grasp_MISSING.pickle")

    if pose_pair_type == "one_step":
        pose_pairs = os.path.join(EXTRA_ONE_STEP_DIR, f"{obj_name}_wrs3gripper_pose_pairs.pickle")
    else:
        pose_pairs = os.path.join(EXTRA_MULTI_STEP_DIR, f"{obj_name}_pose_pairs_diffstable.pickle")

    return {
        "mesh":       os.path.join(EXTRA_MESH_DIR, f"{obj_name}.stl"),
        "grasp":      known_grasp,
        "model":      os.path.join(EXTRA_EE_MODEL_DIR, f"ebm_{obj_name}_wrs3gripper_no_eevalue.pth"),
        "threshold":  os.path.join(EXTRA_EE_THRESHOLD_DIR, f"best_threshold_{obj_name}_wrs3gripper_no_eevalue.pickle"),
        "pose_pairs": pose_pairs,
        "shared_val": os.path.join(
            EXTRA_SHARED_GRASP_DIR, f"shared_{obj_name}_wrs3gripper.pickle"
        ),
    }


def get_tableI_unseen_grasp_path(obj_name: str):
    """Return held-out wrs3gripper grasp path for the Table I Usn column."""
    directory = EXTRA_GRASP_DIR if is_extra_object(obj_name) else GRASP_DIR
    matches = _glob.glob(os.path.join(directory, f"{obj_name}_grasp_unseen_*.pickle"))
    return sorted(matches)[0] if matches else None


def get_object_paths(obj_name: str, pose_pair_type: str = "one_step") -> dict:
    """Return expected file paths for a given object."""
    if pose_pair_type not in POSE_PAIR_SUFFIX:
        raise ValueError(f"pose_pair_type must be one of {list(POSE_PAIR_SUFFIX)}")
    if is_extra_object(obj_name):
        return _get_extra_object_paths(obj_name, pose_pair_type)
    gid = OBJECT_REGISTRY[obj_name]["grasp_id"]
    return {
        "mesh":       os.path.join(MESH_DIR,       f"{obj_name}.stl"),
        "grasp":      os.path.join(GRASP_DIR,      f"{obj_name}_grasp_{gid}.pickle"),
        "model":      os.path.join(MODEL_DIR,       f"best_energy_base_model_{obj_name}.pth"),
        "threshold":  os.path.join(THRESHOLD_DIR,   f"best_threshold_results_{obj_name}.pickle"),
        "pose_pairs": os.path.join(POSE_PAIRS_DIR,  f"{obj_name}{POSE_PAIR_SUFFIX[pose_pair_type]}"),
        "shared_val": os.path.join(
            GRASP_DIR,
            f"SharedGraspNetwork_{obj_name}_experiment_data_final_{gid}_with_goal.pickle",
        ),
    }


def preflight_check(object_list: list, pose_pair_type: str = "one_step") -> tuple:
    """
    Check required resources exist for each object.
    Returns (available_objects, missing_summary_rows).
    Missing summary rows: [{"object": str, "missing": str, "paths": str}]
    """
    required = ["mesh", "grasp", "model", "threshold", "pose_pairs"]
    available, missing_summary = [], []
    for obj in object_list:
        if obj not in OBJECT_REGISTRY:
            print(f"[WARNING] {obj}: not in OBJECT_REGISTRY – skipping.")
            missing_summary.append({"object": obj, "missing": "not_in_registry", "paths": ""})
            continue
        paths = get_object_paths(obj, pose_pair_type=pose_pair_type)
        missing = [k for k in required if not os.path.exists(paths[k])]
        if missing:
            missing_paths = "; ".join(paths[k] for k in missing)
            print(f"[WARNING] {obj}: missing {missing}.")
            for k in missing:
                print(f"  {k}: {paths[k]}")
            missing_summary.append({"object": obj, "missing": ";".join(missing),
                                    "paths": missing_paths})
        else:
            available.append(obj)
    return available, missing_summary


def preflight_check_tableI_usn(object_list: list) -> tuple:
    """Check which objects have an unseen grasp file for the Table I Usn column.
    Returns (usn_available, usn_missing) as object-name lists.
    """
    usn_available, usn_missing = [], []
    for obj in object_list:
        p = get_tableI_unseen_grasp_path(obj)
        if p is None:
            print(f"[INFO] Table I Usn: {obj} has no unseen grasp file – Usn column will be '--'.")
            usn_missing.append(obj)
        else:
            usn_available.append(obj)
    return usn_available, usn_missing


# ---------------------------------------------------------------------------
# EBM model
# ---------------------------------------------------------------------------
class GraspEnergyNetwork(nn.Module):
    def __init__(self, input_dim: int = 19, hidden_dims=None,
                 num_layers: int = 3, dropout_rate: float = 0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 512, 512]
        if len(hidden_dims) != num_layers:
            hidden_dims = [hidden_dims[0]] * num_layers
        layers = [nn.Linear(input_dim, hidden_dims[0]), nn.SELU(), nn.Dropout(dropout_rate)]
        for i in range(1, num_layers):
            layers += [nn.Linear(hidden_dims[i-1], hidden_dims[i]),
                       nn.SELU(), nn.Dropout(dropout_rate)]
        layers.append(nn.Linear(hidden_dims[-1], 1))
        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="linear")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)


def load_ebm_model(model_path: str, device, input_dim: int = 19):
    ckpt = torch.load(model_path, map_location=device, weights_only=False)
    model = GraspEnergyNetwork(input_dim=input_dim)
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(device).eval()
    model.requires_grad_(False)
    return model


def load_ebm_for_object(obj_name: str, device):
    paths = get_object_paths(obj_name)
    input_dim = 18 if is_extra_object(obj_name) else 19
    return load_ebm_model(paths["model"], device, input_dim=input_dim)


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------
# Default grasp pool for Multi-Step / graph / ranking-h calibration.
# FPS spreads contact points + approach dirs; seed keeps pools reproducible.
PLAN_GRASP_SAMPLE = "fps"
PLAN_GRASP_SEED = 0


def _fps_grasp_indices(grasp_objs, k: int, seed: int) -> np.ndarray:
    """Farthest-point sample on (position, approach*scale)."""
    n = len(grasp_objs)
    k = int(min(k, n))
    if k <= 0:
        return np.zeros(0, dtype=int)
    if k >= n:
        return np.arange(n, dtype=int)
    pos = np.asarray(
        [np.asarray(g.ac_pos, dtype=np.float64).reshape(3) for g in grasp_objs]
    )
    appr = np.asarray(
        [np.asarray(g.ac_rotmat, dtype=np.float64)[:, 2] for g in grasp_objs]
    )
    # ~5cm scales approach direction into position units
    feats = np.concatenate([pos, appr * 0.05], axis=1)
    rng = np.random.RandomState(int(seed))
    selected = [int(rng.randint(0, n))]
    min_dist = np.full(n, np.inf, dtype=np.float64)
    for _ in range(1, k):
        last = feats[selected[-1]]
        d = np.linalg.norm(feats - last, axis=1)
        min_dist = np.minimum(min_dist, d)
        min_dist[selected] = -1.0
        selected.append(int(np.argmax(min_dist)))
    return np.asarray(selected, dtype=int)


def load_grasp_candidates(obj_name: str, top_n: int = 200, seed: int = None,
                           grasp_role: str = None, sample: str = None):
    """Load grasp candidate list.

    sample:
      None/"first" → first top_n (legacy; used when seed is None and sample unset)
      "shuffle"    → random subset with `seed` (required)
      "fps"        → farthest-point on pose+approach with `seed` (required)
    grasp_role: None/'table_I_known'/'table_III' → known wrs3gripper grasp (default)
                'table_I_unseen' → held-out unseen wrs3gripper grasp (Usn column)
                Returns None when Usn file is missing.

    Attaches grasp_list._source_indices (original full-list ids) for label remap.
    """
    if grasp_role == "table_I_unseen":
        path = get_tableI_unseen_grasp_path(obj_name)
        if path is None:
            return None
    else:
        paths = get_object_paths(obj_name)
        path = paths["grasp"]

    with open(path, "rb") as f:
        grasp_list = pickle.load(f)
    total = len(grasp_list._grasp_list)
    mode = (sample or ("shuffle" if seed is not None else "first")).lower()
    k = min(int(top_n), total)
    if mode in ("first", "prefix"):
        idx = np.arange(k, dtype=int)
        mode = "first"
    elif mode == "shuffle":
        if seed is None:
            raise ValueError("sample='shuffle' requires seed")
        rng = np.random.RandomState(int(seed))
        idx = rng.choice(total, k, replace=False).astype(int)
    elif mode == "fps":
        if seed is None:
            raise ValueError("sample='fps' requires seed")
        idx = _fps_grasp_indices(grasp_list._grasp_list, k, int(seed))
    else:
        raise ValueError(f"Unknown grasp sample mode: {sample!r}")
    grasp_list._grasp_list = [grasp_list._grasp_list[int(i)] for i in idx]
    grasp_list._source_indices = np.asarray(idx, dtype=int)
    grasp_list._sample_mode = mode
    grasp_list._sample_seed = None if mode == "first" else int(seed)
    return grasp_list


def load_plan_grasp_candidates(obj_name: str, top_n: int = 30,
                               grasp_role: str = None):
    """Canonical grasp pool for Multi-Step / graph / ranking-h (FPS, fixed seed)."""
    return load_grasp_candidates(
        obj_name,
        top_n=top_n,
        seed=PLAN_GRASP_SEED,
        sample=PLAN_GRASP_SAMPLE,
        grasp_role=grasp_role,
    )


def plan_grasp_cache_tag(num_grasps: int = 30) -> str:
    """Suffix for graph/threshold artifacts that depend on the grasp pool."""
    return f"g{int(num_grasps)}_{PLAN_GRASP_SAMPLE}{int(PLAN_GRASP_SEED)}"


def load_full_grasp_candidates(obj_name: str):
    """Load the full grasp list without sub-sampling (for classification metrics)."""
    paths = get_object_paths(obj_name)
    with open(paths["grasp"], "rb") as f:
        return pickle.load(f)


def load_threshold(obj_name: str) -> float:
    """Legacy helper: load the historical (pre-ranking) shared-grasp F1 threshold."""
    paths = get_object_paths(obj_name)
    with open(paths["threshold"], "rb") as f:
        data = pickle.load(f)
    return float(data["best_threshold"])


RANKING_THRESHOLD_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "results", "ranking_thresholds"
)


BALANCED_SELECTION = "balanced_pair_rec020_max_prec"
BALANCED_PROTOCOL_PREFIX = "shared_pair_min_energy_rec020_max_prec"


def ranking_threshold_path(obj_name: str, budget: int,
                           num_grasps: int = 30) -> str:
    """Path to shared-grasp threshold for ranking EBM @ budget + plan grasp pool.

    Grasp pool must match graph build / planning (FPS seed0 by default).
    """
    tag = plan_grasp_cache_tag(num_grasps)
    return os.path.join(
        RANKING_THRESHOLD_DIR,
        f"best_threshold_{obj_name}_ranking_{int(budget)}_{tag}.pickle",
    )


def load_threshold_for_budget(obj_name: str, budget: int,
                              model_path: str | None = None,
                              num_grasps: int = 30) -> float:
    """Load balanced pair-level shared-grasp threshold for ranking EBM deepen.

    Expects protocol from run_calibrate_ranking_thresholds.py:
    shared_pair_min_energy_rec020_max_prec_* .

    Raises FileNotFoundError / ValueError if missing or mismatched.
    """
    path = ranking_threshold_path(obj_name, budget, num_grasps=num_grasps)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"Missing ranking threshold for {obj_name}@{budget} "
            f"{plan_grasp_cache_tag(num_grasps)}: {path}. "
            f"Run run_calibrate_ranking_thresholds.py --num_grasps "
            f"{num_grasps} --force first."
        )
    with open(path, "rb") as f:
        data = pickle.load(f)
    protocol = str(data.get("protocol", ""))
    selection = str(data.get("selection", ""))
    if (not protocol.startswith(BALANCED_PROTOCOL_PREFIX)
            or selection != BALANCED_SELECTION):
        raise ValueError(
            f"Stale threshold for {obj_name}@{budget} "
            f"{plan_grasp_cache_tag(num_grasps)}:\n"
            f"  protocol={protocol!r} selection={selection!r}\n"
            f"  Re-run: python run_calibrate_ranking_thresholds.py "
            f"--num_grasps {num_grasps} --force"
        )
    thr_model = os.path.abspath(data.get("model_path", ""))
    if model_path is not None:
        want = os.path.abspath(model_path)
        if thr_model and thr_model != want:
            raise ValueError(
                f"Threshold/model mismatch for {obj_name}@{budget}:\n"
                f"  threshold calibrated on: {thr_model}\n"
                f"  evaluating model:        {want}"
            )
    thr_g = int(data.get("n_grasps", data.get("num_grasps_requested", -1)))
    if thr_g != int(num_grasps):
        raise ValueError(
            f"Threshold/grasp-pool mismatch for {obj_name}@{budget}:\n"
            f"  threshold n_grasps={thr_g}\n"
            f"  evaluating num_grasps={num_grasps}"
        )
    want_sample = f"{PLAN_GRASP_SAMPLE}:{PLAN_GRASP_SEED}"
    got_sample = str(data.get("grasp_selection", ""))
    if got_sample and got_sample != want_sample:
        raise ValueError(
            f"Threshold/grasp-sample mismatch for {obj_name}@{budget}:\n"
            f"  threshold grasp_selection={got_sample!r}\n"
            f"  evaluating {want_sample!r}"
        )
    return float(data["best_threshold"])


def load_pose_pairs(obj_name: str, pose_pair_type: str = "one_step") -> list:
    paths = get_object_paths(obj_name, pose_pair_type=pose_pair_type)
    with open(paths["pose_pairs"], "rb") as f:
        return pickle.load(f)


# ---------------------------------------------------------------------------
# WRS environment setup (deferred imports to avoid early Panda3D init)
# ---------------------------------------------------------------------------
def get_shared_pose_data_path(obj_name: str) -> str:
    """Pose×gid SharedGrasp / shared_* data used by NLL collect + pair calibrate."""
    if obj_name not in OBJECT_REGISTRY:
        raise KeyError(f"Unknown object: {obj_name}")
    path = get_object_paths(obj_name).get("shared_val") or ""
    if not path:
        raise FileNotFoundError(f"No shared pose data path for {obj_name}")
    return path


def preflight_fs_reference(obj_name: str, strict: bool = True) -> dict:
    """Build FSReferencePoses via setup_object_env and validate stable count.

    pitcher must use the injected EBM-train pickle (never recompute).
    """
    if obj_name not in OBJECT_REGISTRY:
        raise KeyError(f"Unknown object: {obj_name}")
    cfg = OBJECT_REGISTRY[obj_name]
    fs_pickle = cfg.get("fs_poses_pickle")
    if obj_name == "pitcher":
        if not fs_pickle:
            raise RuntimeError("pitcher requires fs_poses_pickle in OBJECT_REGISTRY")
        if not os.path.isabs(fs_pickle):
            fs_pickle = os.path.join(BASE_DIR, fs_pickle)
        if not os.path.isfile(fs_pickle):
            raise FileNotFoundError(
                f"pitcher FS pickle missing (must match EBM train): {fs_pickle}"
            )
    obj_cmodel, fs_ref = setup_object_env(obj_name)
    n_stable = int(len(fs_ref._poses))
    expected = EXPECTED_N_STABLE.get(obj_name)
    info = {
        "obj_name": obj_name,
        "n_stable": n_stable,
        "expected_n_stable": expected,
        "gravity_ray_mode": cfg.get("gravity_ray_mode"),
        "fs_poses_pickle": fs_pickle if fs_pickle else None,
        "use_ee_value": bool(use_ee_value_for_object(obj_name)),
        "resource_group": cfg.get("resource_group", "original"),
        "shared_data_path": get_shared_pose_data_path(obj_name),
    }
    print(
        f"[fs-preflight] {obj_name}: n_stable={n_stable} "
        f"expected={expected} ee={info['use_ee_value']} "
        f"mode={info['gravity_ray_mode']} pickle={bool(fs_pickle)}",
        flush=True,
    )
    if expected is not None and n_stable != expected:
        msg = (
            f"[fs-preflight] {obj_name}: n_stable={n_stable} != expected={expected}"
        )
        if strict and obj_name == "pitcher":
            cleanup(obj_cmodel, fs_ref)
            raise RuntimeError(msg)
        print(f"[WARNING] {msg}", flush=True)
    cleanup(obj_cmodel, fs_ref)
    return info


def setup_object_env(obj_name: str):
    """Create CollisionModel and FSReferencePoses for obj_name.

    Aligns stable placements with the EBM training data via:
      - per-object gravity_ray_mode, and/or
      - optional fs_poses_pickle (explicit poses recovered from training data).
    """
    import wrs.modeling.collision_model as mcm
    from wrs.manipulation.placement.flatsurface import FSReferencePoses
    paths = get_object_paths(obj_name)
    obj_cmodel = mcm.CollisionModel(initor=paths["mesh"])
    cfg = OBJECT_REGISTRY.get(obj_name, {})
    fs_poses_pickle = cfg.get("fs_poses_pickle")
    if fs_poses_pickle:
        if not os.path.isabs(fs_poses_pickle):
            fs_poses_pickle = os.path.join(BASE_DIR, fs_poses_pickle)
        if not os.path.isfile(fs_poses_pickle):
            raise FileNotFoundError(
                f"{obj_name}: fs_poses_pickle not found: {fs_poses_pickle}"
            )
        with open(fs_poses_pickle, "rb") as f:
            blob = pickle.load(f)
        poses = blob["poses"] if isinstance(blob, dict) and "poses" in blob else blob
        fs_ref = FSReferencePoses(obj_cmodel=obj_cmodel, poses=poses)
    else:
        fs_ref = FSReferencePoses(
            obj_cmodel=obj_cmodel,
            gravity_ray_mode=cfg.get("gravity_ray_mode", "com_to_normal"),
            stability_threshhold=cfg.get("stability_threshhold", 0.1),
        )
    return obj_cmodel, fs_ref


def setup_robot_and_reasoner(grasp_list):
    """Create nova2 robot env (wrs3gripper) and GraspReasoner."""
    from wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env import nova2_gripper_v3
    from wrs.grasping.reasoner import GraspReasoner
    robot_s = nova2_gripper_v3(enable_cc=True)
    reasoner = GraspReasoner(robot_s, grasp_list)
    return robot_s, reasoner


def cleanup(*objs):
    """Delete objects and free GPU/CPU memory."""
    for o in objs:
        del o
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_ebm_size_info(model_path: str) -> dict:
    """Return EBM parameter count and storage size without loading to GPU.

    Fields
    ------
    ebm_num_params       – total parameter count
    ebm_trainable_params – trainable parameter count (0 after requires_grad_(False))
    ebm_param_memory_mb  – float32 weight memory estimate (num_params × 4 / 1e6)
    ebm_checkpoint_mb    – actual .pth file size on disk
    """
    ckpt_mb = round(os.path.getsize(model_path) / 1e6, 3) if os.path.exists(model_path) else 0.0
    ckpt = torch.load(model_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model_state_dict", ckpt)
    num_params  = sum(t.numel() for t in state.values() if isinstance(t, torch.Tensor))
    param_mb    = round(num_params * 4 / 1e6, 3)
    return {
        "ebm_num_params":       num_params,
        "ebm_trainable_params": 0,
        "ebm_param_memory_mb":  param_mb,
        "ebm_checkpoint_mb":    ckpt_mb,
    }


# ---------------------------------------------------------------------------
# CostModePlanner subclass (lazy factory – imports ParallelRegraspPlanner once)
# ---------------------------------------------------------------------------
_CostModePlannerClass = None


def get_cost_mode_planner_class():
    """
    Return CostModePlanner class (built once via lazy import).

    cost_mode options
      'Jseq'      -> proposed  (test_mode=False, balance_loss_flag=True)
      'Jseq_plus' -> naive     (test_mode=False, balance_loss_flag=False)
      'Jseq_h'    -> truncated (test_mode=True,  balance_loss_flag=False)
    """
    global _CostModePlannerClass
    if _CostModePlannerClass is not None:
        return _CostModePlannerClass

    from mid_pose_traj_optimization import ParallelRegraspPlanner

    class CostModePlanner(ParallelRegraspPlanner):
        _MODE_FLAGS = {
            "Jseq":      (False, True),   # (test_mode, balance_loss_flag)
            "Jseq_plus": (False, False),
            "Jseq_h":    (True,  False),
        }

        def __init__(self, *args, cost_mode: str = "Jseq",
                     skeleton_mode: str = "random",
                     path_loss_mode: str = "pairwise_sum", **kwargs):
            kwargs.setdefault("skeleton_mode", skeleton_mode)
            kwargs.setdefault("path_loss_mode", path_loss_mode)
            super().__init__(*args, **kwargs)
            assert cost_mode in self._MODE_FLAGS, f"Unknown cost_mode: {cost_mode}"
            self.cost_mode = cost_mode

        def _compute_batch_path_loss(self, init_pose_9d, goal_pose_9d,
                                     mid_poses_9d, test_mode=False,
                                     balance_loss_flag=False):
            tm, bl = self._MODE_FLAGS[self.cost_mode]
            return super()._compute_batch_path_loss(
                init_pose_9d, goal_pose_9d, mid_poses_9d,
                test_mode=tm, balance_loss_flag=bl,
            )

    _CostModePlannerClass = CostModePlanner
    return CostModePlanner


# ---------------------------------------------------------------------------
# Grasp feature builder (batched, for energy computation)
# ---------------------------------------------------------------------------
def build_grasp_features(grasp_list, device, use_ee_value: bool = True):
    """
    Pre-build a (n_grasps, 9 or 10) tensor of grasp features.
    Each row: [ac_pos(3), rot_6d(6)] or [ac_pos(3), rot_6d(6), ee_value(1)].
    """
    from mid_pose_traj_optimization import rotmat_to_6d
    feats = []
    for g in grasp_list._grasp_list:
        rot6d = rotmat_to_6d(torch.from_numpy(g.ac_rotmat.astype(np.float32))).numpy()
        if use_ee_value:
            ee = np.array([float(g.ee_values) if g.ee_values is not None else 0.0],
                          dtype=np.float32)
            feats.append(np.concatenate([g.ac_pos, rot6d, ee]))
        else:
            feats.append(np.concatenate([g.ac_pos, rot6d]))
    return torch.from_numpy(np.array(feats, dtype=np.float32)).to(device)


def compute_pose_feature(pos, rotmat, device):
    """Return a (9,) tensor: [pos(3), rot_6d(6)]."""
    from mid_pose_traj_optimization import rotmat_to_6d
    rot6d = rotmat_to_6d(torch.from_numpy(rotmat.astype(np.float32))).numpy()
    feat = np.concatenate([pos, rot6d]).astype(np.float32)
    return torch.from_numpy(feat).to(device)


def compute_energies_for_pose(ebm_model, pose_feat_9d, grasp_feats, device):
    """
    Compute E(T, g) for all grasps in one batched forward pass.
    pose_feat_9d : (9,) tensor
    grasp_feats  : (n_grasps, 9 or 10) tensor
    Returns      : (n_grasps,) numpy array
    """
    n = grasp_feats.shape[0]
    pose_exp = pose_feat_9d.unsqueeze(0).expand(n, -1)   # (n_grasps, 9)
    full_feat = torch.cat([pose_exp, grasp_feats], dim=1) # (n_grasps, 19)
    with torch.no_grad():
        energies = ebm_model(full_feat).squeeze()         # (n_grasps,)
    return energies.cpu().numpy()


# ---------------------------------------------------------------------------
# S.V. calculation
# ---------------------------------------------------------------------------
def compute_sv(val_results: list, k: int) -> float:
    """
    Fraction (%) of the first k validation results that are feasible.
    val_results is already sorted by last-iterate J_seq (best first).
    """
    subset = val_results[:k]
    if not subset:
        return 0.0
    return sum(1 for r in subset if r["feasible"]) / len(subset) * 100.0


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------
def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_init_seed(seed: int, langevin_seed: int = 42):
    """
    仅改变轨迹初始化的随机性，Langevin 噪声保持固定。

    初始化用 np.random（skeleton_indices, planar_params），
    Langevin 用 torch.randn，故分开设 seed。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(langevin_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(langevin_seed)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def save_csv(rows: list, fieldnames: list, path: str):
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[INFO] Saved: {path}")


def append_csv_row(row: dict, fieldnames: list, path: str):
    """Append a single row to a CSV. Creates header if the file does not exist."""
    ensure_dir(os.path.dirname(os.path.abspath(path)))
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_partial_csv(path: str) -> list:
    """Load rows from an existing partial CSV; return [] if file absent."""
    if not os.path.exists(path):
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def gpu_used_mib(index=0):
    import subprocess
    out = subprocess.check_output(
        ["nvidia-smi", "-i", str(index),
         "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
    )
    return int(out.decode().strip().splitlines()[0].split()[0])


def ram_avail_mib():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) // 1024
    return 0


def release_memory():
    """Force GC and CUDA cache flush without needing object references."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        ipc = getattr(torch.cuda, "ipc_collect", None)
        if ipc is not None:
            ipc()


def load_object_list(path: str) -> list:
    """Load object names from text file (one per line; # for comments)."""
    objs = []
    with open(path) as f:
        for line in f:
            s = line.strip()
            if s and not s.startswith("#"):
                objs.append(s)
    return objs


def make_T(pos, rotmat) -> np.ndarray:
    """Build 4×4 homogeneous transform from pos and rotmat."""
    T = np.eye(4)
    T[:3, :3] = rotmat
    T[:3, 3]  = pos
    return T


# ---------------------------------------------------------------------------
# End-effector helpers (Table II)
# ---------------------------------------------------------------------------

def get_ee_grasp_path(obj_name: str, ee_code: str):
    """Return grasp file path for (object, end-effector), or None if not found."""
    if obj_name not in OBJECT_REGISTRY:
        return None
    if is_extra_object(obj_name):
        patterns = _EXTRA_EE_GRASP_PATTERNS.get(ee_code, [])
        for pat in patterns:
            matches = _glob.glob(os.path.join(EXTRA_GRASP_DIR, pat.format(obj=obj_name)))
            matches = [m for m in matches if "unseen" not in os.path.basename(m)]
            if matches:
                return sorted(matches)[0]
        return None
    gid = OBJECT_REGISTRY[obj_name]["grasp_id"]
    pattern = _EE_GRASP_PATTERNS.get(ee_code)
    if pattern is None:
        return None
    fname = pattern(obj_name, gid)
    if "*" in fname:
        matches = _glob.glob(os.path.join(GRASP_DIR, fname))
        return matches[0] if matches else None
    full = os.path.join(GRASP_DIR, fname)
    return full if os.path.exists(full) else None


def get_ee_ebm_path(obj_name: str, ee_code: str, use_no_eevalue: bool = True):
    """Return EBM checkpoint path for (object, end-effector), or None if not found."""
    gripper = EE_CODE_TO_GRIPPER.get(ee_code)
    if gripper is None:
        return None
    suffix = "_no_eevalue" if use_no_eevalue else ""
    if use_no_eevalue and ee_code == "W" and is_extra_object(obj_name) and os.environ.get("W18_NCE"):
        suffix += "_nce"  # R3-10: W 18D retrained with nce loss
    base = EXTRA_EE_MODEL_DIR if is_extra_object(obj_name) else EE_MODEL_DIR
    p = os.path.join(base, f"ebm_{obj_name}_{gripper}{suffix}.pth")
    return p if os.path.exists(p) else None


def get_ee_threshold_path(obj_name: str, ee_code: str, use_no_eevalue: bool = True):
    """Return threshold path calibrated for an EE-specific EBM."""
    gripper = EE_CODE_TO_GRIPPER.get(ee_code)
    if gripper is None:
        return None
    suffix = "_no_eevalue" if use_no_eevalue else ""
    if use_no_eevalue and ee_code == "W" and is_extra_object(obj_name) and os.environ.get("W18_NCE"):
        suffix += "_nce"  # R3-10: W 18D retrained with nce loss
    base = EXTRA_EE_THRESHOLD_DIR if is_extra_object(obj_name) else EE_THRESHOLD_DIR
    p = os.path.join(base, f"best_threshold_{obj_name}_{gripper}{suffix}.pickle")
    return p if os.path.exists(p) else None


def load_ee_threshold(obj_name: str, ee_code: str, use_no_eevalue: bool = True,
                      default: float = 0.0) -> float:
    """Load the threshold calibrated for (object, training EE)."""
    path = get_ee_threshold_path(obj_name, ee_code, use_no_eevalue=use_no_eevalue)
    if path is None:
        print(f"[WARNING] {obj_name} {ee_code}: no EE threshold; using {default}.")
        return default
    with open(path, "rb") as f:
        result = pickle.load(f)
    return float(result["best_threshold"])


def get_ee_pose_pairs_path(obj_name: str, ee_code: str):
    """Return per-testing-EE pose-pair file path used by Table II."""
    gripper = EE_CODE_TO_GRIPPER.get(ee_code)
    if gripper is None:
        return None
    if is_extra_object(obj_name):
        p = os.path.join(EXTRA_ONE_STEP_DIR, f"{obj_name}_{gripper}_pose_pairs.pickle")
    else:
        p = os.path.join(EE_POSE_PAIRS_DIR, f"{obj_name}_{gripper}_pose_pairs.pickle")
    return p if os.path.exists(p) else None


def load_ee_pose_pairs(obj_name: str, ee_code: str, n: int = 10) -> list:
    path = get_ee_pose_pairs_path(obj_name, ee_code)
    if path is None:
        return []
    with open(path, "rb") as f:
        return pickle.load(f)[:n]


def load_ee_grasp_candidates(obj_name: str, ee_code: str, top_n: int = 200,
                             normalize_ee_values: bool = True):
    """Load grasp list for given end-effector. Raises if path not found."""
    path = get_ee_grasp_path(obj_name, ee_code)
    if path is None:
        raise FileNotFoundError(
            f"Grasp file for object='{obj_name}' ee='{ee_code}' not found in {GRASP_DIR}")
    with open(path, "rb") as f:
        grasp_list = pickle.load(f)
    total = len(grasp_list._grasp_list)
    idx = np.arange(min(top_n, total))
    grasp_list._grasp_list = [grasp_list._grasp_list[i] for i in idx]
    if normalize_ee_values:
        normalize_grasp_ee_values(grasp_list, ee_code)
    return grasp_list


def normalize_grasp_ee_values(grasp_list, ee_code: str):
    """Convert ee_values to scalars and clip gripper jaw widths."""
    gripper = EE_CODE_TO_GRIPPER[ee_code]
    ee_range = EE_VALUE_RANGES[gripper]
    for grasp in grasp_list._grasp_list:
        raw = grasp.ee_values
        if isinstance(raw, (list, np.ndarray)):
            ee_val = float(raw[0]) if len(raw) > 0 and raw[0] is not None else 0.0
        elif isinstance(raw, (int, float, np.number)):
            ee_val = float(raw)
        else:
            ee_val = 0.0
        if ee_range is not None:
            ee_val = float(np.clip(ee_val, ee_range[0], ee_range[1]))
        grasp.ee_values = ee_val


def make_ebm_grasp_list_for_cross_ee(grasp_list, train_ee: str, test_ee: str):
    """Copy testing grasps and adapt ee_value to the training EBM convention."""
    ebm_grasp_list = copy.deepcopy(grasp_list)
    train_gripper = EE_CODE_TO_GRIPPER[train_ee]
    test_gripper = EE_CODE_TO_GRIPPER[test_ee]
    test_range = EE_VALUE_RANGES[test_gripper]
    train_is_suction = train_gripper in ("suction_005", "suction_big", "suction_small")
    for grasp in ebm_grasp_list._grasp_list:
        raw = grasp.ee_values
        if train_is_suction:
            ee_val = 0.0
        elif isinstance(raw, (list, np.ndarray)):
            ee_val = float(raw[0]) if len(raw) > 0 and raw[0] is not None else 0.0
        elif isinstance(raw, (int, float, np.number)):
            ee_val = float(raw)
        else:
            ee_val = 0.0
        if test_range is not None:
            ee_val = float(np.clip(ee_val, test_range[0], test_range[1]))
        grasp.ee_values = ee_val
    return ebm_grasp_list


def setup_ee_robot_and_reasoner(ee_code: str, grasp_list):
    """Create the robot/reasoner for the testing end-effector."""
    from wrs.grasping.reasoner import GraspReasoner
    gripper = EE_CODE_TO_GRIPPER[ee_code]
    module = importlib.import_module(EE_ROBOT_MODULES[gripper])
    robot_s = module.nova2_gripper_v3(enable_cc=True)
    return robot_s, GraspReasoner(robot_s, grasp_list)


def load_ee_ebm(obj_name: str, ee_code: str, device, use_no_eevalue: bool = True):
    """Load EBM for given end-effector. Raises if path not found."""
    path = get_ee_ebm_path(obj_name, ee_code, use_no_eevalue=use_no_eevalue)
    if path is None:
        raise FileNotFoundError(
            f"EBM for object='{obj_name}' ee='{ee_code}' not found in {EE_MODEL_DIR}")
    input_dim = 18 if use_no_eevalue else 19
    return load_ebm_model(path, device, input_dim=input_dim)


# ---------------------------------------------------------------------------
# String / aggregation utilities
# ---------------------------------------------------------------------------

def parse_comma_list(s: str, cast=str) -> list:
    """Parse a comma-separated string into a typed list."""
    return [cast(x.strip()) for x in s.split(",") if x.strip()]


def latex_safe(s: str) -> str:
    """Escape underscores for LaTeX labels."""
    return s.replace("_", r"\_")
