"""
为 extra 物体实验预生成 one-step pose pairs

针对每个 (物体, end-effector) 组合，直接采样生成 10 个满足条件的 pose pair：
- init 有可行抓取（IK+collision）
- goal 有可行抓取（IK+collision）
- init 与 goal 无 shared grasp

生成完毕后保存到 one_step_pairs/{obj}_{gripper}_pose_pairs.pickle
"""

import os
import sys

# 限制CPU核心数量，避免占用所有CPU
# 必须在导入 torch 和 numpy 之前设置环境变量
MAX_CPU_CORES = 20  # 可以根据需要调整这个值

os.environ["OMP_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["MKL_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["OPENBLAS_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["VECLIB_MAXIMUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["NUMEXPR_NUM_THREADS"] = str(MAX_CPU_CORES)
os.environ["NUMBA_NUM_THREADS"] = str(MAX_CPU_CORES)

# 现在才导入 torch 和 numpy
import json
import torch
import pickle
import numpy as np
import csv
from pathlib import Path

# 设置 PyTorch 线程数（在导入后立即设置）
torch.set_num_threads(MAX_CPU_CORES)
torch.set_num_interop_threads(MAX_CPU_CORES)

import pickle
import numpy as np
from tqdm import tqdm

sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.modeling.collision_model as mcm
from wrs.manipulation.placement.flatsurface import FSReferencePoses
from wrs.grasping.reasoner import GraspReasoner

# current_dir = os.path.dirname(os.path.abspath(__file__))

GRIPPER_CONFIG = {
    'wrs3gripper': {'env_module': 'wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env'},
    'robotiq140': {'env_module': 'wrs.HuGroup_Qin.robot_sim.nova2_roboti140_regrasp_env'},
    'robotiq85': {'env_module': 'wrs.HuGroup_Qin.robot_sim.nova2_roboti85_regrasp_env'},
    'suction_005': {'env_module': 'wrs.HuGroup_Qin.robot_sim.nova2_suction_005_regrasp_env'},
    'suction_big': {'env_module': 'wrs.HuGroup_Qin.robot_sim.nova2_suction_big_regrasp_env'},
    'suction_small': {'env_module': 'wrs.HuGroup_Qin.robot_sim.nova2_suction_small_regrasp_env'},
}

GRASP_SUFFIXES = {
    'wrs3gripper': ['_wrs3gripper_grasp', '_grasp_wrs3gripper'],
    'robotiq140': ['_robotiq140_grasps'],
    'robotiq85': ['_robotiq85_grasps'],
    'suction_005': ['_suction_005_grasps'],
    'suction_big': ['_suction_big_grasps'],
    'suction_small': ['_suction_small_grasps'],
}

BASE_PATHS = {
    'grasp_base': "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/extra_experimenets/extra_object_related/grasp/data",
    'mesh_base': "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/extra_experimenets/extra_object_related/mesh",
    'output': "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/extra_experimenets/extra_object_related/one_step_pairs",
}

os.makedirs(BASE_PATHS['output'], exist_ok=True)

# 采样范围（与 flink_test 等一致）
X_RANGE = (-0.45, 0.45)
Y_RANGE = (0.1, 0.6)


def load_robot_env(gripper_name):
    import importlib
    config = GRIPPER_CONFIG[gripper_name]
    module = importlib.import_module(config['env_module'])
    return module.nova2_gripper_v3(enable_cc=True)


def load_grasp_candidates(obj_name, gripper_name, top_n=200):
    import glob
    import re
    matches = []
    for suffix in GRASP_SUFFIXES[gripper_name]:
        pattern = os.path.join(BASE_PATHS['grasp_base'], f"{obj_name}{suffix}_[0-9]*.pickle")
        matches.extend(glob.glob(pattern))
    matches = [m for m in matches if 'unseen' not in os.path.basename(m)]
    if not matches:
        raise FileNotFoundError(f"找不到 {obj_name} 的 {gripper_name} 抓取文件")
    matches.sort(key=lambda p: int(re.search(r'_(\d+)\.pickle$', p).group(1)))
    with open(matches[-1], 'rb') as f:
        grasp_list = pickle.load(f)
    grasp_list._grasp_list = grasp_list._grasp_list[:top_n]
    ee_value_ranges = {
        'robotiq85': (0.0, 0.085), 'robotiq140': (0.0, 0.140),
        'wrs3gripper': (0.0, 0.104), 'suction_005': None, 'suction_big': None, 'suction_small': None
    }
    ee_range = ee_value_ranges.get(gripper_name)
    for grasp in grasp_list._grasp_list:
        if isinstance(grasp.ee_values, (list, np.ndarray)):
            ee_val = float(grasp.ee_values[0]) if len(grasp.ee_values) > 0 else 0.0
        elif isinstance(grasp.ee_values, (int, float, np.number)):
            ee_val = float(grasp.ee_values)
        else:
            ee_val = 0.0
        if ee_range is not None:
            ee_val = float(np.clip(ee_val, ee_range[0], ee_range[1]))
        grasp.ee_values = ee_val
    return grasp_list


def generate_pose_pairs_for_gripper(obj_name, gripper_name, n=10, max_trials=20000, seed=42):
    """
    直接采样生成 n 个 pose pair（init/goal 可行且无 shared grasp）
    
    Returns:
        list of dict: [{'init_pos': ..., 'init_rotmat': ..., 'goal_pos': ..., 'goal_rotmat': ..., 
                       'init_count': ..., 'goal_count': ...}, ...]
    """
    np.random.seed(seed)
    obj_mesh_path = os.path.join(BASE_PATHS['mesh_base'], f"{obj_name}.stl")
    obj_cmodel = mcm.CollisionModel(initor=obj_mesh_path)
    fs_reference_poses = FSReferencePoses(obj_cmodel=obj_cmodel)
    
    grasp_list = load_grasp_candidates(obj_name, gripper_name, top_n=200)
    robot = load_robot_env(gripper_name)
    reasoner = GraspReasoner(robot, grasp_list)
    
    pose_pairs = []
    trials = 0
    
    pbar = tqdm(total=n, desc=f"{obj_name} {gripper_name}", leave=True)
    
    while len(pose_pairs) < n and trials < max_trials:
        trials += 1
        
        # 采样 init pose
        stable_idx_init = np.random.randint(0, len(fs_reference_poses))
        base_pos, base_rotmat = fs_reference_poses._poses[stable_idx_init]
        obj_pos_init = base_pos.copy()
        obj_rotmat_init = base_rotmat.copy()
        obj_pos_init[0] = np.random.uniform(*X_RANGE)
        obj_pos_init[1] = np.random.uniform(*Y_RANGE)
        theta_init = np.random.uniform(0, 2 * np.pi)
        obj_rotmat_init = rm.rotmat_from_euler(0, 0, theta_init) @ base_rotmat
        
        init_obj = obj_cmodel.copy()
        init_obj.pos = obj_pos_init
        init_obj.rotmat = obj_rotmat_init
        
        init_gids, _, _ = reasoner.find_feasible_gids(
            goal_pose=[obj_pos_init, obj_rotmat_init], obstacle_list=[init_obj]
        )
        if init_gids is None or len(init_gids) == 0:
            continue
        
        # stable_idx_goal = np.random.randint(0, len(fs_reference_poses))
        # 采样 goal pose 相同stable placement
        base_pos_g, base_rotmat_g = fs_reference_poses._poses[stable_idx_init]
        obj_pos_goal = base_pos_g.copy()
        obj_rotmat_goal = base_rotmat_g.copy()
        obj_pos_goal[0] = np.random.uniform(*X_RANGE)
        obj_pos_goal[1] = np.random.uniform(*Y_RANGE)
        theta_goal = np.random.uniform(0, 2 * np.pi)
        obj_rotmat_goal = rm.rotmat_from_euler(0, 0, theta_goal) @ base_rotmat_g
        
        goal_obj = obj_cmodel.copy()
        goal_obj.pos = obj_pos_goal
        goal_obj.rotmat = obj_rotmat_goal
        
        goal_gids, _, _ = reasoner.find_feasible_gids(
            goal_pose=[obj_pos_goal, obj_rotmat_goal], obstacle_list=[goal_obj]
        )
        if goal_gids is None or len(goal_gids) == 0:
            continue
        
        shared = set(init_gids) & set(goal_gids)
        if len(shared) > 0:
            continue
        
        pose_pairs.append({
            'init_pos': obj_pos_init.copy(),
            'init_rotmat': obj_rotmat_init.copy(),
            'goal_pos': obj_pos_goal.copy(),
            'goal_rotmat': obj_rotmat_goal.copy(),
            'init_count': len(init_gids),
            'goal_count': len(goal_gids),
        })
        pbar.update(1)
    
    pbar.close()
    del grasp_list, robot, reasoner
    import gc
    gc.collect()
    
    return pose_pairs


def main():
    gripper_names = ['wrs3gripper', 'robotiq140', 'robotiq85', 'suction_005', 'suction_big', 'suction_small']
    objects = ['chips_can', 'cracker_box', 'pitcher', 'power_drill']  # 可按需修改
    print("=" * 60)
    print("预生成 pose pairs（每个 物体×末端执行器 10 个）")
    print("=" * 60)
    
    for obj_name in objects:
        obj_mesh = os.path.join(BASE_PATHS['mesh_base'], f"{obj_name}.stl")
        if not os.path.exists(obj_mesh):
            print(f"跳过 {obj_name}（mesh 不存在）")
            continue
        for gripper_name in gripper_names:
            out_path = os.path.join(BASE_PATHS['output'], f"{obj_name}_{gripper_name}_pose_pairs.pickle")
            if os.path.exists(out_path):
                with open(out_path, 'rb') as f:
                    existing = pickle.load(f)
                if len(existing) >= 10:
                    print(f"  已有 {obj_name} {gripper_name}: {len(existing)} 个，跳过")
                    continue
            print(f"\n生成 {obj_name} {gripper_name}...")
            pairs = generate_pose_pairs_for_gripper(obj_name, gripper_name, n=10)
            if len(pairs) < 10:
                print(f"  ⚠ 只生成 {len(pairs)} 个（目标 10）")
            with open(out_path, 'wb') as f:
                pickle.dump(pairs, f)
            print(f"  ✓ 保存到 {out_path}")
    
    print("\n完成。")


if __name__ == "__main__":
    main()
