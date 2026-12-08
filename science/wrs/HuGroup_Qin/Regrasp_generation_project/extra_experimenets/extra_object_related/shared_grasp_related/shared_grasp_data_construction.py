""" 
Author: Liang Qin (qinl.drlrobot@gmail.com)
Created: 20251207
Description: 为 feasible grasp 数据集添加 goal pose 和 shared grasp IDs
从 feasible_grasp_data 读取各 (物体, end-effector) 的数据，构造 shared grasp 数据集，保存到 shared_grasp_data
"""

import os
import sys
import pickle
import numpy as np
from tqdm import tqdm
import random

sys.path.append("/home/lqin/Desktop/wrs")

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FEASIBLE_DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "grasp", "feasible_grasp"))
SHARED_GRASP_DATA_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "shared_grasp_data"))


EFFECTORS = [
    'suction_005', 'suction_big', 'suction_small',
    'robotiq140', 'robotiq85', 'wrs3gripper',
]


def discover_feasible_files(feasible_dir):
    """发现 feasible_{obj}_{effector}.pickle 文件，返回 [(obj, effector, path), ...]"""
    files = []
    for fname in os.listdir(feasible_dir):
        if not fname.startswith('feasible_') or not fname.endswith('.pickle'):
            continue
        inner = fname[len('feasible_'):-len('.pickle')]
        obj, effector = None, None
        for eff in EFFECTORS:
            suffix = f"_{eff}"
            if inner.endswith(suffix):
                obj = inner[:-len(suffix)]
                effector = eff
                break
        if obj is None:
            continue
        files.append((obj, effector, os.path.join(feasible_dir, fname)))
    return sorted(files)


def load_data(path):
    """加载 pickle 数据"""
    print(f"📂 加载数据: {path}")
    with open(path, 'rb') as f:
        data = pickle.load(f)
    print(f"✅ 加载完成: {len(data)} 个样本")
    return data


def save_data(data, path):
    """保存数据到 pickle 文件"""
    print(f"💾 保存数据到: {path}")
    with open(path, 'wb') as f:
        pickle.dump(data, f)
    print(f"✅ 保存完成: {len(data)} 个样本")


def compute_shared_grasp_ids(init_gids, goal_gids):
    """计算共享抓取 ID（交集）
    
    Args:
        init_gids: Init pose 的可行抓取 ID 列表
        goal_gids: Goal pose 的可行抓取 ID 列表
    
    Returns:
        shared_gids: 共享抓取 ID 列表（如果为空则返回 None）
    """
    if init_gids is None or goal_gids is None:
        return None
    
    shared = list(set(init_gids) & set(goal_gids))
    
    return shared if len(shared) > 0 else None


def add_goal_pose_and_shared_grasps(data):
    """为每个样本添加 goal pose 和 shared grasp IDs
    
    原始数据格式:
        [
            [init_pos, init_rotmat],
            [init_available_gids],
            stable_index
        ]
    
    新数据格式:
        [
            [init_pos, init_rotmat],
            [init_available_gids],
            stable_index,
            [goal_pos, goal_rotmat],
            [goal_available_gids],
            [shared_grasp_ids]
        ]
    
    Args:
        data: 原始数据列表
    
    Returns:
        new_data: 添加了 goal pose 和 shared grasp IDs 的新数据列表
    """
    new_data = []
    num_samples = len(data)
    
    print(f"\n{'='*60}")
    print(f"🔄 开始处理数据...")
    print(f"  总样本数: {num_samples}")
    print(f"{'='*60}\n")
    
    # 统计信息
    stats = {
        'total': 0,
        'with_shared_grasps': 0,
        'without_shared_grasps': 0,
        'init_none': 0,
        'goal_none': 0,
        'both_none': 0
    }
    
    for i in tqdm(range(num_samples), desc="处理样本"):
        # 获取当前样本作为 init pose
        init_pose = data[i][0]  # [pos, rotmat]
        init_gids = data[i][1]  # 可行抓取 ID 列表
        stable_idx = data[i][2]  # 稳定姿态索引
        
        # 随机选择另一个样本作为 goal pose
        goal_idx = random.randint(0, num_samples - 1)
        goal_pose = data[goal_idx][0]  # [pos, rotmat]
        goal_gids = data[goal_idx][1]  # 可行抓取 ID 列表
        
        # 计算共享抓取 IDs
        shared_gids = compute_shared_grasp_ids(init_gids, goal_gids)
        
        # 构建新样本
        new_sample = [
            init_pose,      # [init_pos, init_rotmat]
            init_gids,      # init 可行抓取
            stable_idx,     # 稳定姿态索引
            goal_pose,      # [goal_pos, goal_rotmat]
            goal_gids,      # goal 可行抓取
            shared_gids     # 共享抓取（可能为 None）
        ]
        
        new_data.append(new_sample)
        
        # 更新统计
        stats['total'] += 1
        if init_gids is None and goal_gids is None:
            stats['both_none'] += 1
        elif init_gids is None:
            stats['init_none'] += 1
        elif goal_gids is None:
            stats['goal_none'] += 1
        
        if shared_gids is not None:
            stats['with_shared_grasps'] += 1
        else:
            stats['without_shared_grasps'] += 1
    
    # 打印统计信息
    print(f"\n{'='*60}")
    print(f"📊 处理完成统计:")
    print(f"  总样本数: {stats['total']}")
    print(f"  有共享抓取: {stats['with_shared_grasps']} ({stats['with_shared_grasps']/stats['total']*100:.2f}%)")
    print(f"  无共享抓取: {stats['without_shared_grasps']} ({stats['without_shared_grasps']/stats['total']*100:.2f}%)")
    print(f"  Init gids 为 None: {stats['init_none']}")
    print(f"  Goal gids 为 None: {stats['goal_none']}")
    print(f"  两者都为 None: {stats['both_none']}")
    print(f"{'='*60}\n")
    
    return new_data


def main():
    os.makedirs(SHARED_GRASP_DATA_DIR, exist_ok=True)
    files = discover_feasible_files(FEASIBLE_DATA_DIR)
    
    print(f"\n{'='*60}")
    print(f"🚀 共享抓取数据集生成")
    print(f"{'='*60}")
    print(f"输入目录: {FEASIBLE_DATA_DIR}")
    print(f"输出目录: {SHARED_GRASP_DATA_DIR}")
    print(f"发现 {len(files)} 个 feasible 文件")
    print(f"{'='*60}\n")
    
    if not files:
        print(f"❌ 错误: 未找到 feasible_*.pickle 文件")
        return
    
    for obj, effector, input_path in files:
        output_path = os.path.join(SHARED_GRASP_DATA_DIR, f"shared_{obj}_{effector}.pickle")
        print(f"\n--- {obj} / {effector} ---")
        if not os.path.exists(input_path):
            print(f"  ⚠ 跳过: 文件不存在 {input_path}")
            continue
        data = load_data(input_path)
        new_data = add_goal_pose_and_shared_grasps(data)
        save_data(new_data, output_path)
    
    print(f"\n{'='*60}")
    print(f"✅ 全部处理完成！结果在 {SHARED_GRASP_DATA_DIR}")
    print(f"{'='*60}\n")


if __name__ == '__main__':
    main()

