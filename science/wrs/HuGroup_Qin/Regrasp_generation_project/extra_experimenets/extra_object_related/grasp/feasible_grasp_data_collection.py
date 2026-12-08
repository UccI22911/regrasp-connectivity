""" 
Author: Liang Qin (qinl.drlrobot@gmail.com)
Created: 20241202 Osaka Univ.

"""

import os
import numpy as np
import pickle
import sys
import random
import importlib

sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm
import wrs.basis.constant as ct
import wrs.modeling.collision_model as mcm
import wrs.visualization.panda.world as wd
import wrs.modeling.geometric_model as mgm
from wrs.grasping.reasoner import GraspReasoner
from wrs.manipulation.placement.flatsurface import FSReferencePoses
import wrs.robot_sim.end_effectors.grippers.gripper_interface as gpi
import wrs.robot_sim.end_effectors.single_contact.single_contact_interface as si
from tqdm import tqdm
from scipy.stats import qmc
import gc
import argparse
import torch
import re

# world configuration - 延迟初始化，避免在无头环境下出错
# 注意：数据收集时应该禁用可视化以避免内存泄漏和崩溃
base = None  # 将在需要可视化时才初始化
# base = wd.World(cam_pos=[2, -2, 2], lookat_pos=[0, .4, .3])
# mgm.gen_frame().attach_to(base)


def grasp_load(path):
    with open(path, 'rb') as f:
        data = pickle.load(f)
    return data


def load_robot_env_and_gripper(robot_env_type):
    """根据环境类型动态加载机器人环境和夹爪"""
    # 环境类型到模块路径的映射
    env_to_module = {
        "nova2_roboti85_regrasp_env": "wrs.HuGroup_Qin.robot_sim.nova2_roboti85_regrasp_env",
        "nova2_roboti140_regrasp_env": "wrs.HuGroup_Qin.robot_sim.nova2_roboti140_regrasp_env",
        "nova2_suction_005_regrasp_env": "wrs.HuGroup_Qin.robot_sim.nova2_suction_005_regrasp_env",
        "nova2_suction_big_regrasp_env": "wrs.HuGroup_Qin.robot_sim.nova2_suction_big_regrasp_env",
        "nova2_suction_small_regrasp_env": "wrs.HuGroup_Qin.robot_sim.nova2_suction_small_regrasp_env",
        "nova2_wrsv3gripper_regrasp_env": "wrs.HuGroup_Qin.robot_sim.nova2_wrsv3gripper_regrasp_env",
    }
    
    # 环境类型到夹爪模块的映射
    env_to_gripper = {
        "nova2_roboti85_regrasp_env": "wrs.robot_sim.end_effectors.grippers.robotiq85.robotiq85",
        "nova2_roboti140_regrasp_env": "wrs.robot_sim.end_effectors.grippers.robotiq140.robotiq140",
        "nova2_suction_005_regrasp_env": "wrs.robot_sim.end_effectors.single_contact.suction.suction_cap.suction_cup_005",
        "nova2_suction_big_regrasp_env": "wrs.robot_sim.end_effectors.single_contact.suction.suction_cap.suction_cup_big",
        "nova2_suction_small_regrasp_env": "wrs.robot_sim.end_effectors.single_contact.suction.suction_cap.suction_cup_small",
        "nova2_wrsv3gripper_regrasp_env": "wrs.robot_sim.end_effectors.grippers.wrs_gripper.wrs_gripper_v3",
    }
    
    # 夹爪类名映射
    gripper_class_names = {
        "nova2_roboti85_regrasp_env": "Robotiq85",
        "nova2_roboti140_regrasp_env": "Robotiq140",
        "nova2_suction_005_regrasp_env": "SuctionCup005",
        "nova2_suction_big_regrasp_env": "SuctionCupBig",
        "nova2_suction_small_regrasp_env": "SuctionCupSmall",
        "nova2_wrsv3gripper_regrasp_env": "WRSGripper3",
    }
    
    # 动态导入机器人环境模块
    robot_module = importlib.import_module(env_to_module[robot_env_type])
    robot_class = getattr(robot_module, "nova2_gripper_v3")
    
    # 动态导入夹爪模块
    gripper_module = importlib.import_module(env_to_gripper[robot_env_type])
    gripper_class = getattr(gripper_module, gripper_class_names[robot_env_type])
    
    return robot_class, gripper_class


def robot_env_setup(robot_class):
    # robot configuration
    robot = robot_class(enable_cc=True)
    init_jnv = np.array([-90, -18.1839, 136.3675, -28.1078, -90.09, -350.7043]) * np.pi / 180
    robot.goto_given_conf(jnt_values=init_jnv)
    
    # 设置初始夹爪宽度，避免状态恢复时出错
    # 必须在任何状态保存之前设置
    if hasattr(robot.end_effector, 'change_jaw_width'):
        try:
            robot.end_effector.change_jaw_width(0.04)  # 设置为40mm，中间值
        except Exception as e:
            print(f"⚠️  设置夹爪宽度失败: {e}")
            # 如果失败，尝试设置为最大值的一半
            try:
                jaw_range = robot.end_effector.jaw_range
                robot.end_effector.change_jaw_width(jaw_range[1] / 2)
            except:
                pass
    
    return robot


def obj_setup(name, pos, rotmat, rgb=None, alpha=None, path=None):
    # we only consider SE(2) DOF for the object
    obj_cmodel = mcm.CollisionModel(name=name, rgb=rgb, alpha=alpha, initor=path)
    obj_cmodel.pos = pos
    obj_cmodel.rotmat = rotmat
    # obj_cmodel.show_local_frame()
    # obj_cmodel.attach_to(base)
    return obj_cmodel


# Function to find common IDs and remove duplicates
def find_common_id(ref_graspid, given_graspid):
    if not given_graspid or not ref_graspid:
        return None
    common_id = set(ref_graspid) & set(given_graspid)
    return list(common_id) if common_id else None


def append_save(data, path):
    """使用追加模式写入数据，避免读取整个文件"""
    try:
        # 如果文件不存在，直接写入
        if not os.path.exists(path):
            with open(path, 'wb') as f:
                pickle.dump(data, f)
            return
        
        # 如果文件存在，使用临时文件
        temp_path = path + '.temp'
        
        # 复制原文件到临时文件
        import shutil
        shutil.copy2(path, temp_path)
        
        # 读取原有数据并追加新数据
        with open(temp_path, 'rb') as f:
            existing_data = pickle.load(f)
        
        existing_data.extend(data)
        
        # 写入合并后的数据到临时文件
        with open(temp_path, 'wb') as f:
            pickle.dump(existing_data, f)
        
        # 替换原文件
        os.replace(temp_path, path)
        
        # 清理内存
        del existing_data
        gc.collect()
        
    except Exception as e:
        print(f"Error saving data: {str(e)}")
        # 清理临时文件
        if os.path.exists(temp_path):
            os.remove(temp_path)
        if 'existing_data' in locals():
            del existing_data
        gc.collect()


def show_common_grasp(obj_init_pos, obj_init_rotmat, obj_goal_pos, obj_goal_rotmat,
                      common_id, object_feasible_grasps, gripper, robot_class, supporter=None, supporter2=None):
    robot = robot_env_setup(robot_class)
    # robot.gen_meshmodel(alpha=1, toggle_tcp_frame=True, toggle_jnt_frames=True).attach_to(base)
    obj_init_pos = obj_init_pos.copy()
    obj_goal_pos = obj_goal_pos.copy()
    obj_init_rotmat = obj_init_rotmat.copy()
    obj_goal_rotmat = obj_goal_rotmat.copy()

    init_obj = obj_setup(name="init_obj", pos=obj_init_pos, rotmat=obj_init_rotmat, alpha=0.5, path=OBJECT_MESH_PATH)
    goal_obj = obj_setup(name="goal_obj", pos=obj_goal_pos, rotmat=obj_goal_rotmat, alpha=0.5, path=OBJECT_MESH_PATH)
    if supporter is not None:
        supporter.attach_to(base)
    if supporter2 is not None:
        supporter2.attach_to(base)

    if common_id is None:
        return None
        
    # show common grasp
    for index in range(len(common_id)):
        init_grasp_pos = obj_init_rotmat @ object_feasible_grasps._grasp_list[common_id[index]].ac_pos + obj_init_pos
        init_grasp_rotmat = obj_init_rotmat @ object_feasible_grasps._grasp_list[common_id[index]].ac_rotmat
        
        goal_grasp_pos = obj_goal_rotmat @ object_feasible_grasps._grasp_list[common_id[index]].ac_pos + obj_goal_pos
        goal_grasp_rotmat = obj_goal_rotmat @ object_feasible_grasps._grasp_list[common_id[index]].ac_rotmat
        
        gripper.grip_at_by_pose(
            jaw_center_pos=init_grasp_pos,
            jaw_center_rotmat=init_grasp_rotmat,
            jaw_width=object_feasible_grasps._grasp_list[index].ee_values
        )
        gripper.gen_meshmodel(rgb=rm.const.hug_blue, alpha=1).attach_to(base)
        jnv_values = robot.ik(init_grasp_pos, init_grasp_rotmat, option='multiple')
        for jnv_value in jnv_values:
            robot.goto_given_conf(jnt_values=jnv_value)
            if not robot.is_collided(obstacle_list = [init_obj, supporter]):
                robot.gen_meshmodel(alpha=0.8).attach_to(base)

        gripper.grip_at_by_pose(
            jaw_center_pos=goal_grasp_pos,
            jaw_center_rotmat=goal_grasp_rotmat,
            jaw_width=object_feasible_grasps._grasp_list[index].ee_values
        )
        gripper.gen_meshmodel(rgb=rm.const.hug_blue, alpha=1).attach_to(base)
        jnv_values = robot.ik(goal_grasp_pos, goal_grasp_rotmat, option='multiple')
        for jnv_value in jnv_values:
            robot.goto_given_conf(jnt_values=jnv_value)
            if not robot.is_collided(obstacle_list = [goal_obj, supporter]):
             robot.gen_meshmodel(alpha=0.8).attach_to(base)

    init_obj.show_local_frame()
    init_obj.attach_to(base)
    goal_obj.show_local_frame()
    goal_obj.attach_to(base)
    base.run()


def show_grasp(robot_env, obj_cmodel, obj_pos, obj_rotmat, grasp_id, object_feasible_grasps, gripper, supporter=None):
    # robot_env.gen_meshmodel(alpha=1, toggle_tcp_frame=False, toggle_jnt_frames=False).attach_to(base)
    # robot_env.show_cdprim()
    obj_cmodel.show_local_frame()
    obj_cmodel.attach_to(base)

    if grasp_id is None:
        return None

    for index in grasp_id:
        grasp_pos = obj_rotmat @ object_feasible_grasps._grasp_list[index].ac_pos + obj_pos
        grasp_rotmat = obj_rotmat @ object_feasible_grasps._grasp_list[index].ac_rotmat

        # 根据 gripper 类型选择不同的方法
        if isinstance(gripper, gpi.GripperInterface):
            # 夹爪使用 grip_at_by_pose
            gripper.grip_at_by_pose(
                jaw_center_pos=grasp_pos,
                jaw_center_rotmat=grasp_rotmat,
                jaw_width=object_feasible_grasps._grasp_list[index].ee_values
            )
        elif isinstance(gripper, si.SCTInterface):
            # 吸盘使用 act_to_by_pose
            gripper.act_to_by_pose(
                acting_center_pos=grasp_pos,
                acting_center_rotmat=grasp_rotmat,
                ee_values=object_feasible_grasps._grasp_list[index].ee_values
            )
        else:
            # 默认使用 grip_at_by_pose（向后兼容）
            gripper.grip_at_by_pose(
                jaw_center_pos=grasp_pos,
                jaw_center_rotmat=grasp_rotmat,
                jaw_width=object_feasible_grasps._grasp_list[index].ee_values
            )
        
        gripper.gen_meshmodel(toggle_cdprim=False, alpha=0.5).attach_to(base)
        jnv_values = robot_env.ik(grasp_pos, grasp_rotmat, option='single')
        if jnv_values is not None:
            robot_env.goto_given_conf(jnt_values=jnv_values)
            if not robot_env.is_collided(obstacle_list = [obj_cmodel]):
                robot_env.gen_meshmodel(alpha=.8).attach_to(base)
        # robot_env.show_cdprim()
    if supporter is not None:
        supporter.attach_to(base)
    base.run()


def find_grasp_file():
    """查找匹配的抓取数据文件"""
    import glob
    pattern = os.path.join(BASE_PATH, f"{GRASP_DATA_PREFIX}_*.pickle")
    matching_files = glob.glob(pattern)
    
    if not matching_files:
        raise FileNotFoundError(f"未找到匹配的文件: {pattern}")
    
    if len(matching_files) > 1:
        print(f"⚠️  找到多个匹配文件，使用第一个: {matching_files[0]}")
    
    grasp_data_path = matching_files[0]
    os.makedirs(SAVE_PATH, exist_ok=True)
    save_path = os.path.join(SAVE_PATH, f"{SAVE_PREFIX}.pickle")
    
    return grasp_data_path, save_path


def process_batch(batch_data, save_path):
    """单独处理每个批次的数据"""
    try:
        append_save(batch_data, save_path)
    finally:
        # 更彻底的清理
        for item in batch_data:
            for subitem in item:
                if isinstance(subitem, list):
                    subitem.clear()
        batch_data.clear()
        gc.collect()
    return []


def are_lists_identical(list1, list2):
    # 如果两个都是None，返回True
    if list1 is None and list2 is None:
        return True

    # 如果只有一个是None，返回False
    if list1 is None or list2 is None:
        return False

    # 两个都不是None，比较它们的元素
    return set(list1) == set(list2)



def parse_args():
    parser = argparse.ArgumentParser(description='可行抓取数据收集')
    parser.add_argument('--total_iterations', type=int, default=int(1e4),
                        help='总迭代次数')
    parser.add_argument('--save_batch_size', type=int, default=1000,
                        help='每批保存的数据大小')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--base_path', type=str, required=True, help="候选抓取数据目录")
    parser.add_argument('--save_path', type=str, required=True, help="可行抓取数据保存目录")
    parser.add_argument('--grasp_data_perfix', type=str, required=True, help="抓取数据文件前缀")                    
    parser.add_argument('--save_perfix', type=str, required=True, help='保存文件前缀')
    parser.add_argument('--object_mesh_path', type=str, required=True, help='物体mesh文件路径')
    parser.add_argument('--max_grasps', type=int, default=200, help='使用的候选抓取数量上限')
    parser.add_argument('--robot_env_type', type=str, required=True, 
                        choices=['nova2_roboti85_regrasp_env', 'nova2_roboti140_regrasp_env',
                                'nova2_suction_005_regrasp_env', 'nova2_suction_big_regrasp_env',
                                'nova2_suction_small_regrasp_env', 'nova2_wrsv3gripper_regrasp_env'],
                        help='机器人环境类型')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    
    # 设置所有随机种子以确保可重复性
    SEED = args.seed
    random.seed(SEED)
    np.random.seed(SEED)

    # 如果使用PyTorch，也设置其随机种子
    if torch.cuda.is_available():
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # 更新全局配置
    TOTAL_ITERATIONS = args.total_iterations
    SAVE_BATCH_SIZE = args.save_batch_size
    BASE_PATH = args.base_path
    SAVE_PATH = args.save_path
    GRASP_DATA_PREFIX = args.grasp_data_perfix
    SAVE_PREFIX = args.save_perfix
    MAX_GRASPS = args.max_grasps
    OBJECT_MESH_PATH = args.object_mesh_path
    ROBOT_ENV_TYPE = args.robot_env_type
    
    # 动态加载机器人环境和夹爪类
    print(f"🤖 加载机器人环境: {ROBOT_ENV_TYPE}")
    robot_class, gripper_class = load_robot_env_and_gripper(ROBOT_ENV_TYPE)
    print(f"✅ 机器人环境加载成功")

    # 使用LHS采样器
    init_sampler = qmc.LatinHypercube(d=3, seed=SEED)  # 添加种子
    init_samples = init_sampler.random(n=TOTAL_ITERATIONS)

    goal_sampler = qmc.LatinHypercube(d=3, seed=SEED+1)  # 使用不同的种子
    goal_samples = goal_sampler.random(n=TOTAL_ITERATIONS)

    ranges = np.array([
        [-0.45, .45],         # pos_x
        [0.1, .6],            # pos_y
        [0, 2 * np.pi],       # theta
    ])
    # ranges = np.array([
    #     [-0.25, .25],         # pos_x
    #     [0.35, .55],            # pos_y 0.35-0.55
    #     [0, 2 * np.pi],       # theta
    # ])

    init_scaled_samples = qmc.scale(init_samples, ranges[:, 0], ranges[:, 1])
    goal_scaled_samples = qmc.scale(goal_samples, ranges[:, 0], ranges[:, 1])
    
    init_pos_x = np.round(init_scaled_samples[:, 0], decimals=3)
    init_pos_y = np.round(init_scaled_samples[:, 1], decimals=3)
    init_theta = np.round(init_scaled_samples[:, 2], decimals=2)

    goal_pos_x = np.round(goal_scaled_samples[:, 0], decimals=3)
    goal_pos_y = np.round(goal_scaled_samples[:, 1], decimals=3)
    goal_theta = np.round(goal_scaled_samples[:, 2], decimals=2)


    # world configuration
    robot = robot_env_setup(robot_class)
    gripper = gripper_class()
    
    # 在创建GraspReasoner之前，确保机器人状态正确
    # 保存当前状态，避免后续restore_state时出错
    robot.backup_state()
    
    collect_data = []

    # object configuration
    obj_cmodel = mcm.CollisionModel(initor=OBJECT_MESH_PATH)
    obj_init_pos = np.array([-0.424  ,0.156  ,0.   ])
    obj_init_rotmat = rm.rotmat_from_euler(0, 0, 0)

    obj_goal_pos = obj_init_pos.copy()
    obj_goal_rotmat = obj_init_rotmat.copy()
    obj_cmodel_copy = obj_cmodel.copy()
    
    #stable placement generation
    fs_reference_poses = FSReferencePoses(obj_cmodel=obj_cmodel)

    # 生成所有可能的组合
    all_combinations = np.array(np.meshgrid(
        np.arange(len(fs_reference_poses)),  # init姿态的所有可能（0-4）
        np.arange(len(fs_reference_poses))   # goal姿态的所有可能（0-4）
    )).T.reshape(-1, 2)  # 形状为 (25, 2)

    # 计算每种组合需要重复的次数
    repeats = TOTAL_ITERATIONS // len(all_combinations) + 1

    # 重复组合以达到所需的迭代次数
    repeated_combinations = np.tile(all_combinations, (repeats, 1))

    # 随机打乱顺序
    np.random.shuffle(repeated_combinations)

    # 截取需要的数量
    init_stable_random_indices = repeated_combinations[:TOTAL_ITERATIONS, 0]
    goal_stable_random_indices = repeated_combinations[:TOTAL_ITERATIONS, 1]
    

    # 查找并加载抓取数据文件
    print(f"🔍 查找抓取数据文件: {GRASP_DATA_PREFIX}")
    grasp_data_path, common_id_save_path = find_grasp_file()
    print(f"📁 抓取数据文件: {grasp_data_path}")
    print(f"💾 保存路径: {common_id_save_path}")
    
    # grasp planning
    object_feasible_grasps = grasp_load(grasp_data_path)
    object_feasible_grasps._grasp_list = object_feasible_grasps._grasp_list[:MAX_GRASPS]
    print(f"🤏 使用候选抓取数: {len(object_feasible_grasps._grasp_list)}")
    RegraspReasoner = GraspReasoner(robot, object_feasible_grasps)

    # 添加内存监控
    import psutil
    process = psutil.Process()
    
    with tqdm(total=TOTAL_ITERATIONS, desc=f"Processing {GRASP_DATA_PREFIX}") as pbar:
        collect_data = []

        for sample_idx in range(TOTAL_ITERATIONS):
            # 每50个样本监控一次内存
            if sample_idx % 50 == 0:
                mem_info = process.memory_info()
                mem_mb = mem_info.rss / 1024 / 1024
                if mem_mb > 4000:  # 超过4GB警告
                    print(f"\n⚠️  内存使用过高: {mem_mb:.1f} MB")
                    gc.collect()  # 强制垃圾回收
            # 保存原始采样位置
            original_init_pos = np.array([init_pos_x[sample_idx], init_pos_y[sample_idx], 0])
            original_goal_pos = np.array([goal_pos_x[sample_idx], goal_pos_y[sample_idx], 0])
            
            # 设置初始位置和目标位置
            obj_init_pos = fs_reference_poses._poses[init_stable_random_indices[sample_idx]][0].copy()
            obj_init_rotmat = fs_reference_poses._poses[init_stable_random_indices[sample_idx]][1].copy()
            obj_init_pos[0:2] = original_init_pos[0:2]  # x,y,z偏移坐标
            obj_init_rotmat = rm.rotmat_from_euler(0, 0, init_theta[sample_idx]) @ obj_init_rotmat

            # 保存用于计算可行抓取的位置深拷贝
            init_pos_for_feasible = obj_init_pos
            init_rotmat_for_feasible = obj_init_rotmat


            # 在init_pos_for_feasible, init_rotmat_for_feasible处计算可行抓取
            # 计算可行抓取 - robot_table_obj
            init_obj = obj_setup(name="init_obj", pos=init_pos_for_feasible,
                                 rotmat=init_rotmat_for_feasible, alpha=0.3, path=OBJECT_MESH_PATH)
                                 
            # goal_obj = obj_setup(name="goal_obj", pos=goal_pos_for_feasible,
            #                      rotmat=goal_rotmat_for_feasible, alpha=0.3, path=OBJECT_MESH_PATH)

            try:
                init_available_gids_robot_table_obj_collision, _ , _ = RegraspReasoner.find_feasible_gids(
                    goal_pose=[init_pos_for_feasible, init_rotmat_for_feasible],
                    obstacle_list=[init_obj],
                    toggle_dbg=False
                )
            except Exception as e:
                print(f"⚠️  Sample {sample_idx} find_feasible_gids 失败: {e}")
                init_available_gids_robot_table_obj_collision = None
            
            # if init_available_gids_robot_table_obj_collision:
            #     show_grasp(robot, init_obj, init_pos_for_feasible, init_rotmat_for_feasible,
            #                init_available_gids_robot_table_obj_collision, object_feasible_grasps, gripper)

            collect_data.append([[init_pos_for_feasible, init_rotmat_for_feasible],
                    list(set(init_available_gids_robot_table_obj_collision)) if init_available_gids_robot_table_obj_collision is not None else None,
                    # list(set(init_available_gids_robot)) if init_available_gids_robot is not None else None,
                    init_stable_random_indices[sample_idx].copy()])

            # 清理碰撞模型
            if hasattr(init_obj, 'detach'):
                init_obj.detach()
            del init_obj
            
            # 清理临时变量
            if 'init_available_gids_robot_table_obj_collision' in locals():
                del init_available_gids_robot_table_obj_collision
            
            if (sample_idx + 1) % SAVE_BATCH_SIZE == 0:
                process_batch(collect_data, common_id_save_path)
                collect_data.clear()
                collect_data = []
                gc.collect()
                
            # 每100个样本强制垃圾回收一次
            if (sample_idx + 1) % 100 == 0:
                gc.collect()

            pbar.update(1)

        # 处理最后一个不完整的批次
        if collect_data:
            process_batch(collect_data, common_id_save_path)
            gc.collect()



