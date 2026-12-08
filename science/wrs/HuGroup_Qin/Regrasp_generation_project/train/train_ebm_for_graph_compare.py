import os
import sys
sys.path.append("/home/lqin/Desktop/wrs")

import pickle
import numpy as np
import torch
import gc
from tqdm import tqdm
import argparse

# 导入训练相关模块
from energy_model_train import (
    EnergyModelDataset,
    train_model,
    evaluate_model,
    set_seed,
    create_data_loaders,
    setup_training,
    split_data_indices
)
import wandb


def extract_training_data_from_graph(graph_path, mesh_name, grasp_id, base_dir):
    """
    从图文件中提取训练数据
    
    :param graph_path: 图文件路径
    :param mesh_name: 物体名称
    :param grasp_id: 抓取ID
    :param base_dir: 基础目录
    :return: 训练数据列表，每个元素为 ((pos, rotmat), feasible_grasps)
             其中 feasible_grasps 是抓取对象列表
    """
    print(f"\n{'='*80}")
    print(f"从图中提取训练数据: {mesh_name}")
    print(f"图文件: {os.path.basename(graph_path)}")
    print(f"{'='*80}")
    
    # 加载图
    with open(graph_path, 'rb') as f:
        graph = pickle.load(f)
    
    print(f"图节点数: {graph.number_of_nodes()}")
    print(f"图边数: {graph.number_of_edges()}")
    
    # 按物体位姿分组节点，存储完整的抓取对象
    pose_to_grasps = {}  # key: (pos_tuple, rotmat_tuple), value: list of grasp objects
    
    for node_id, node_data in tqdm(graph.nodes(data=True), desc="处理图节点"):
        obj_pose = node_data['obj_pose']
        pos = obj_pose[0]
        rotmat = obj_pose[1]
        
        # 获取抓取对象
        grasp = node_data['grasp']
        
        # 创建位姿的可哈希表示
        pos_tuple = tuple(np.round(pos, decimals=6))
        rotmat_tuple = tuple(np.round(rotmat.flatten(), decimals=6))
        pose_key = (pos_tuple, rotmat_tuple)
        
        if pose_key not in pose_to_grasps:
            pose_to_grasps[pose_key] = []
        
        # 存储抓取对象（去重：通过比较抓取位姿）
        # 检查是否已存在相同的抓取
        is_duplicate = False
        for existing_grasp in pose_to_grasps[pose_key]:
            if np.allclose(grasp.ac_pos, existing_grasp.ac_pos, atol=1e-6) and \
               np.allclose(grasp.ac_rotmat, existing_grasp.ac_rotmat, atol=1e-6):
                is_duplicate = True
                break
        
        if not is_duplicate:
            pose_to_grasps[pose_key].append(grasp)
    
    print(f"唯一物体位姿数量: {len(pose_to_grasps)}")
    
    # 转换为训练数据格式
    training_data = []
    for pose_key, grasp_list in tqdm(pose_to_grasps.items(), desc="构建训练数据"):
        pos_tuple, rotmat_tuple = pose_key
        pos = np.array(pos_tuple, dtype=np.float32)
        rotmat = np.array(rotmat_tuple, dtype=np.float32).reshape(3, 3)
        
        # 存储完整的抓取对象列表
        feasible_grasps = grasp_list
        
        training_data.append(((pos, rotmat), feasible_grasps))
    
    print(f"训练样本数量: {len(training_data)}")
    print(f"平均每个位姿的可行抓取数: {np.mean([len(grasps) for _, grasps in training_data]):.2f}")
    
    # 清理内存
    del graph, pose_to_grasps
    gc.collect()
    
    return training_data


def convert_grasps_to_indices(training_data, reference_grasps_list):
    """
    将训练数据中的抓取对象列表转换为索引列表
    
    :param training_data: 训练数据列表，每个元素为 ((pos, rotmat), feasible_grasps)
    :param reference_grasps_list: 参考抓取列表（list[Grasp]），应与训练时的候选抓取一致
    :return: 转换后的训练数据，每个元素为 ((pos, rotmat), feasible_gids)
    """
    converted_data = []
    match_count = 0
    total_grasps = 0
    
    # 调试：检查第一个样本和候选抓取
    if len(training_data) > 0 and len(reference_grasps_list) > 0:
        first_item = training_data[0]
        first_grasps = first_item[1]
        if len(first_grasps) > 0:
            print(f"\n调试信息 - 第一个样本的第一个抓取:")
            print(f"  抓取位置: {first_grasps[0].ac_pos}")
            print(f"  抓取旋转矩阵前3个元素: {first_grasps[0].ac_rotmat.flatten()[:3]}")
            print(f"\n候选抓取列表前3个抓取的位置:")
            for i in range(min(3, len(reference_grasps_list))):
                print(f"  [{i}] {reference_grasps_list[i].ac_pos}")
    
    for item in tqdm(training_data, desc="转换抓取对象为索引"):
        obj_pose, feasible_grasps = item
        obj_pos, obj_rotmat = obj_pose
        feasible_gids = []
        
        # 对于每个可行抓取，找到它在reference_grasps中的索引
        for grasp in feasible_grasps:
            total_grasps += 1
            gid = None

            # 将图中的抓取从世界坐标系转换回物体坐标系
            # graph 中存的是 transform_grasp(goal_pose, ref_grasp) 的结果
            # ac_pos_world = obj_pos + obj_rotmat @ ac_pos_obj
            # ac_rot_world = obj_rotmat @ ac_rot_obj
            # 反推：ac_pos_obj = obj_rotmat.T @ (ac_pos_world - obj_pos)
            #      ac_rot_obj = obj_rotmat.T @ ac_rot_world
            local_pos = obj_rotmat.T.dot(grasp.ac_pos - obj_pos)
            local_rot = obj_rotmat.T.dot(grasp.ac_rotmat)

            min_pos_diff = float('inf')
            min_rot_diff = float('inf')

            for i, ref_grasp in enumerate(reference_grasps_list):
                pos_diff = np.linalg.norm(local_pos - ref_grasp.ac_pos)
                rot_diff = np.linalg.norm(local_rot - ref_grasp.ac_rotmat)

                if pos_diff < min_pos_diff:
                    min_pos_diff = pos_diff
                if rot_diff < min_rot_diff:
                    min_rot_diff = rot_diff

                # 在物体坐标系下对比，放宽容差
                if np.allclose(local_pos, ref_grasp.ac_pos, atol=1e-4) and \
                   np.allclose(local_rot, ref_grasp.ac_rotmat, atol=1e-4):
                    gid = i
                    match_count += 1
                    break
            
            if gid is not None:
                feasible_gids.append(gid)
            elif total_grasps <= 3:  # 只打印前3个失败的匹配
                print(f"\n警告: 无法匹配抓取 (最小位置差: {min_pos_diff:.6f}, 最小旋转差: {min_rot_diff:.6f})")
        
        # 去重并排序
        feasible_gids = sorted(list(set(feasible_gids)))
        # 即使没有可行抓取也保留（提供负样本训练数据）
        converted_data.append((obj_pose, feasible_gids))
    
    print(f"\n抓取匹配统计:")
    print(f"  总抓取数: {total_grasps}")
    print(f"  成功匹配: {match_count}")
    print(f"  匹配率: {match_count/total_grasps*100:.2f}%" if total_grasps > 0 else "  匹配率: 0%")
    
    return converted_data


def train_ebm_for_single_config(mesh_name, grasp_id, num_samples, seed, 
                                 base_dir, checkpoint_dir, args):
    """
    为单个配置（物体+采样密度）训练EBM模型
    
    :param mesh_name: 物体名称
    :param grasp_id: 抓取ID
    :param num_samples: 采样数量
    :param seed: 随机种子
    :param base_dir: 基础目录
    :param checkpoint_dir: 模型保存目录
    :param args: 训练参数
    :return: 训练好的模型和测试指标
    """
    print(f"\n{'#'*100}")
    print(f"训练配置: {mesh_name}, 采样数={num_samples}, 种子={seed}")
    print(f"{'#'*100}")
    
    # 设置随机种子
    set_seed(seed)
    
    # 构建图文件路径
    graph_path = os.path.join(
        base_dir, 
        "pickles", 
        f"{mesh_name}_graph_n{num_samples}_seed{seed}.pickle"
    )
    
    if not os.path.exists(graph_path):
        print(f"错误: 图文件不存在: {graph_path}")
        return None
    
    # 从图中提取训练数据
    training_data = extract_training_data_from_graph(
        graph_path=graph_path,
        mesh_name=mesh_name,
        grasp_id=grasp_id,
        base_dir=base_dir
    )
    
    if len(training_data) == 0:
        print(f"错误: 没有提取到训练数据")
        return None
    
    # 加载参考抓取列表（用于转换抓取对象为索引）
    grasp_file_path = os.path.join(
        base_dir, 
        "grasps", 
        f"{mesh_name}_grasp_{grasp_id}.pickle"
    )
    
    import wrs.grasping.grasp as gg
    reference_grasps = gg.GraspCollection.load_from_disk(file_name=grasp_file_path)

    # 为图构建时使用的抓取范围创建同样的子集 [10:30]
    # 注意：这里与 run_regrasp_graph_construction_chunked.py 的 grasp_candidiate_num 保持一致
    grasp_start, grasp_end = 10, 30
    candidate_grasps = reference_grasps._grasp_list[grasp_start:grasp_end]
    print(f"\n训练用抓取子集范围: [{grasp_start}:{grasp_end}], 数量: {len(candidate_grasps)}")

    # 将抓取对象列表转换为索引列表（索引基于 candidate_grasps）
    print(f"\n转换抓取对象为索引...")
    training_data = convert_grasps_to_indices(training_data, candidate_grasps)
    
    # 调试信息：检查转换后的数据
    print(f"\n转换后数据检查:")
    print(f"  数据条目数: {len(training_data)}")
    if len(training_data) > 0:
        sample = training_data[0]
        print(f"  第一条数据格式: (pose, gids)")
        print(f"    pose类型: {type(sample[0])}")
        print(f"    gids类型: {type(sample[1])}, 长度: {len(sample[1]) if sample[1] is not None else 'None'}")
        print(f"  前3条的可行抓取数: {[len(item[1]) if item[1] is not None else 'None' for item in training_data[:3]]}")
    
    # 清理参考抓取列表
    del reference_grasps
    gc.collect()
    
    # 划分数据集
    indices = split_data_indices(
        len(training_data), 
        args.train_split, 
        args.val_split
    )
    
    # 为子集抓取创建一个临时pickle文件，供 EnergyModelDataset 使用
    grasp_subset_path = os.path.join(
        base_dir,
        "grasps",
        f"{mesh_name}_grasp_{grasp_id}_subset_{grasp_start}_{grasp_end}.pickle"
    )
    if not os.path.exists(grasp_subset_path):
        with open(grasp_subset_path, 'wb') as f:
            pickle.dump(candidate_grasps, f)
        print(f"已保存训练用抓取子集到: {grasp_subset_path}")

    # 创建数据集（只在这20个抓取子集上生成正负样本）
    print(f"\n创建训练数据集...")
    train_dataset = EnergyModelDataset(
        [training_data[i] for i in indices['train']],
        [grasp_subset_path],
        use_6d_rotation=args.use_6d_rotation,
    )
    
    print(f"\n创建验证数据集...")
    val_dataset = EnergyModelDataset(
        [training_data[i] for i in indices['val']],
        [grasp_subset_path],
        use_6d_rotation=args.use_6d_rotation,
    )
    
    print(f"\n创建测试数据集...")
    test_dataset = EnergyModelDataset(
        [training_data[i] for i in indices['test']],
        [grasp_subset_path],
        use_6d_rotation=args.use_6d_rotation,
    )
    
    # 清理训练数据
    del training_data, indices
    gc.collect()
    
    # 创建数据加载器
    train_loader, val_loader, test_loader = create_data_loaders(
        train_dataset, val_dataset, test_dataset, args
    )
    
    # 设置训练组件
    model, criterion, optimizer, scheduler, device = setup_training(args)
    
    # 构建模型保存路径
    model_save_path = os.path.join(
        checkpoint_dir,
        f"ebm_{mesh_name}_n{num_samples}_seed{seed}.pth"
    )
    
    # 初始化wandb
    wandb_name = f"ebm_{mesh_name}_n{num_samples}_seed{seed}"
    wandb.init(
        project=args.wandb_project, 
        name=wandb_name, 
        config={
            'mesh_name': mesh_name,
            'grasp_id': grasp_id,
            'num_samples': num_samples,
            'seed': seed,
            **vars(args)
        }
    )
    
    # 训练模型
    print(f"\n开始训练模型...")
    trained_model, best_threshold = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        num_epochs=args.num_epochs,
        save_path=model_save_path,
        early_stop_patience=args.early_stop_patience
    )
    
    # 评估模型
    print(f"\n开始评估模型...")
    
    # 创建临时args对象用于评估
    class EvalArgs:
        def __init__(self, model_save_path, obj_name):
            self.model_save_path = model_save_path
            self.obj_name = obj_name
    
    eval_args = EvalArgs(model_save_path, mesh_name)
    test_metrics = evaluate_model(trained_model, test_loader, device, eval_args)
    
    # 关闭wandb
    wandb.finish()
    
    # 清理内存
    del train_dataset, val_dataset, test_dataset
    del train_loader, val_loader, test_loader
    del model, criterion, optimizer, scheduler
    gc.collect()
    torch.cuda.empty_cache()
    
    return test_metrics


def train_all_configurations(experiments, base_dir, checkpoint_dir, args):
    """
    训练所有配置的EBM模型
    
    :param experiments: 实验配置列表
    :param base_dir: 基础目录
    :param checkpoint_dir: 模型保存目录
    :param args: 训练参数
    :return: 所有实验的结果字典
    """
    all_results = {}
    
    for exp in experiments:
        exp_name = exp['name']
        print(f"\n{'='*100}")
        print(f"开始实验: {exp_name}")
        print(f"{'='*100}")
        
        exp_results = {}
        
        for mesh_name, grasp_id in zip(exp['mesh_names'], exp['grasp_ids']):
            config_key = f"{mesh_name}_n{exp['num_samples']}_seed{exp['seed']}"
            
            print(f"\n{'*'*100}")
            print(f"训练: {config_key}")
            print(f"{'*'*100}")
            
            test_metrics = train_ebm_for_single_config(
                mesh_name=mesh_name,
                grasp_id=grasp_id,
                num_samples=exp['num_samples'],
                seed=exp['seed'],
                base_dir=base_dir,
                checkpoint_dir=checkpoint_dir,
                args=args
            )
            
            if test_metrics is not None:
                exp_results[config_key] = test_metrics
                print(f"\n✓ {config_key} 训练完成")
                print(f"  测试集F1: {test_metrics['f1']:.4f}")
                print(f"  测试集精度: {test_metrics['precision']:.4f}")
                print(f"  测试集召回: {test_metrics['recall']:.4f}")
            else:
                print(f"\n✗ {config_key} 训练失败")
        
        all_results[exp_name] = exp_results
    
    return all_results


def print_summary(all_results):
    """打印所有实验的汇总结果"""
    print(f"\n{'='*100}")
    print("所有实验结果汇总")
    print(f"{'='*100}")
    
    for exp_name, exp_results in all_results.items():
        print(f"\n实验: {exp_name}")
        print(f"{'-'*100}")
        print(f"{'配置':<40} {'F1':<10} {'精度':<10} {'召回':<10} {'准确率':<10}")
        print(f"{'-'*100}")
        
        for config_key, metrics in exp_results.items():
            print(f"{config_key:<40} "
                  f"{metrics['f1']:<10.4f} "
                  f"{metrics['precision']:<10.4f} "
                  f"{metrics['recall']:<10.4f} "
                  f"{metrics['accuracy']:<10.4f}")
    
    print(f"\n{'='*100}")


def parse_args():
    parser = argparse.ArgumentParser(description='训练EBM模型用于图比较实验')
    
    # 数据加载参数
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pin_memory', type=bool, default=True)
    
    # 旋转表示参数
    parser.add_argument('--use_6d_rotation', type=bool, default=True, 
                       help='使用6D旋转表示 (Zhou et al. 2019)')
    
    # 模型结构参数
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[512, 512, 512])
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--dropout_rate', type=float, default=0.1)
    
    # 训练超参数
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--early_stop_patience', type=int, default=20)
    
    # 损失函数参数
    parser.add_argument('--temperature', type=float, default=0.5)
    
    # 学习率调度器参数
    parser.add_argument('--lr_factor', type=float, default=0.5)
    parser.add_argument('--lr_patience', type=int, default=10)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    
    # 数据集划分参数
    parser.add_argument('--train_split', type=float, default=0.7)
    parser.add_argument('--val_split', type=float, default=0.1)
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--wandb_project', type=str, default='Graph_Compare_EBM')
    
    args = parser.parse_args()
    return args


def main():
    # 解析参数
    args = parse_args()
    
    # 设置路径
    base_dir = "/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/experiments/exp3_graph_compare_test"
    checkpoint_dir = os.path.join(base_dir, "ebm_checkpoint_for_compare")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 实验配置（与run_regrasp_graph_construction_chunked.py保持一致）
    experiments = [
        {
            'name': '大规模测试',
            'mesh_names': ['big_screwer'], #'bottle', 'mug', bunny_lowpoly
            'grasp_ids': [236], # 352, 195, 217],
            'num_samples': 1500,
            'seed': 42
        },
        {
            'name': '中规模测试',
            'mesh_names': ['big_screwer'], #'bottle', 'mug',  'bunny_lowpoly'],
            'grasp_ids': [236], # 352, 195, 217],
            'num_samples': 1150,
            'seed': 62
        },
        {
            'name': '小规模测试',
            'mesh_names': ['big_screwer'], #'bottle', 'mug',  'bunny_lowpoly'],
            'grasp_ids': [236], # 352, 195, 217],
            'num_samples': 715,
            'seed': 32
        }
    ]
    
    print(f"\n{'='*100}")
    print("EBM模型训练 - 图比较实验")
    print(f"基础目录: {base_dir}")
    print(f"模型保存目录: {checkpoint_dir}")
    print(f"实验数量: {len(experiments)}")
    print(f"{'='*100}")
    
    # 训练所有配置
    all_results = train_all_configurations(
        experiments=experiments,
        base_dir=base_dir,
        checkpoint_dir=checkpoint_dir,
        args=args
    )
    
    # 打印汇总结果
    print_summary(all_results)
    
    print(f"\n{'='*100}")
    print("所有训练完成！")
    print(f"{'='*100}\n")


if __name__ == '__main__':
    main()

