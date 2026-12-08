import os
import sys
import glob
import re
sys.path.append("/home/lqin/Desktop/wrs")

import pickle
import numpy as np
import torch
import gc
from tqdm import tqdm
import argparse
import random

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
GRASP_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "grasp", "data"))
FEASIBLE_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "grasp", "feasible_grasp"))

GRIPPER_GRASP_PATTERNS = {
    'wrs3gripper': [
        '{obj}_grasp_wrs3gripper_*.pickle',
        '{obj}_wrs3gripper_grasp_*.pickle',
    ],
    'robotiq140': ['{obj}_robotiq140_grasps_*.pickle'],
    'robotiq85': ['{obj}_robotiq85_grasps_*.pickle'],
    'suction_005': ['{obj}_suction_005_grasps_*.pickle'],
    'suction_big': ['{obj}_suction_big_grasps_*.pickle'],
    'suction_small': ['{obj}_suction_small_grasps_*.pickle'],
}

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


def load_feasible_data(feasible_file_path, max_samples=None):
    """
    加载单个feasible数据文件
    
    :param feasible_file_path: feasible pickle文件路径
    :param max_samples: 最大样本数，None表示加载全部
    :return: 数据列表 [((pos, rotmat), feasible_gids), ...]
    """
    with open(feasible_file_path, 'rb') as f:
        data = pickle.load(f)
    
    original_len = len(data)
    if max_samples is not None and len(data) > max_samples:
        data = data[:max_samples]
        print(f"从 {os.path.basename(feasible_file_path)} 加载了 {len(data)} 个样本 (原始: {original_len}, 限制: {max_samples})")
    else:
        print(f"从 {os.path.basename(feasible_file_path)} 加载了 {len(data)} 个样本")
    
    return data


def load_grasp_candidates(grasp_file_path, top_n=200):
    """
    加载抓取候选文件并取前top_n个
    
    :param grasp_file_path: 抓取候选pickle文件路径
    :param top_n: 取前多少个抓取
    :return: 抓取候选列表
    """
    with open(grasp_file_path, 'rb') as f:
        grasp_candidates = pickle.load(f)
    
    # 只取前top_n个抓取
    grasp_candidates = grasp_candidates._grasp_list[:top_n]
    
    # 处理suction的ee_value为None的情况
    for grasp in grasp_candidates:
        if grasp.ee_values is None:
            grasp.ee_values = 0.0
        elif isinstance(grasp.ee_values, (list, np.ndarray)):
            if grasp.ee_values[0] is None:
                grasp.ee_values = [0.0]
    
    print(f"从 {os.path.basename(grasp_file_path)} 加载了 {len(grasp_candidates)} 个抓取候选")
    return grasp_candidates


def merge_multi_gripper_data(feasible_files, grasp_files, top_n=200, max_samples=None):
    """
    合并多个夹爪的训练数据
    
    :param feasible_files: feasible数据文件列表
    :param grasp_files: 抓取候选文件列表
    :param top_n: 每个抓取文件取前多少个
    :param max_samples: 每个feasible文件最大样本数，None表示加载全部
    :return: 合并后的训练数据和抓取候选列表
    """
    all_merged_data = []
    all_grasp_candidates = []
    current_offset = 0
    
    # 首先加载所有抓取候选并合并
    for grasp_file in grasp_files:
        grasps = load_grasp_candidates(grasp_file, top_n)
        all_grasp_candidates.extend(grasps)
        print(f"抓取索引偏移: {current_offset}, 添加 {len(grasps)} 个抓取")
        current_offset += len(grasps)
    
    print(f"\n合并后总抓取候选数: {len(all_grasp_candidates)}")
    
    # 加载并合并feasible数据
    cumulative_offset = 0
    for idx, feasible_file in enumerate(feasible_files):
        data = load_feasible_data(feasible_file, max_samples)
        
        # 调整索引偏移
        for item in data:
            # feasible数据格式: [[pos, rotmat], feasible_gids, stable_id]
            if len(item) == 3:
                obj_pose, feasible_gids, stable_id = item
            elif len(item) == 2:
                obj_pose, feasible_gids = item
            else:
                print(f"警告: 未知的数据格式，长度={len(item)}")
                continue
            
            if feasible_gids is not None and len(feasible_gids) > 0:
                # 为该夹爪的抓取索引添加偏移
                adjusted_gids = [gid + cumulative_offset for gid in feasible_gids if gid < top_n]
                all_merged_data.append((obj_pose, adjusted_gids if adjusted_gids else []))
            else:
                all_merged_data.append((obj_pose, []))
        
        print(f"夹爪 {idx+1}: 添加 {len(data)} 个样本, 索引偏移 {cumulative_offset}")
        cumulative_offset += top_n
        
        del data
        gc.collect()
    
    print(f"\n合并后总训练样本数: {len(all_merged_data)}")
    
    # 统计正样本数量
    positive_count = sum(1 for _, gids in all_merged_data if gids and len(gids) > 0)
    print(f"有可行抓取的样本数: {positive_count} ({positive_count/len(all_merged_data)*100:.2f}%)")
    
    return all_merged_data, all_grasp_candidates


def get_feasible_file_path(feasible_dir, obj_name, gripper_name):
    return os.path.join(feasible_dir, f"feasible_{obj_name}_{gripper_name}.pickle")


def find_grasp_file(grasp_dir, obj_name, gripper_name):
    patterns = GRIPPER_GRASP_PATTERNS[gripper_name]
    for pattern in patterns:
        matches = glob.glob(os.path.join(grasp_dir, pattern.format(obj=obj_name)))
        matches = [m for m in matches if 'unseen' not in os.path.basename(m)]
        if matches:
            return sorted(matches)[0]
    return None


def get_gripper_file_paths(grasp_dir, feasible_dir, obj_name, gripper_names):
    """
    获取夹爪对应的文件路径

    :param grasp_dir: 抓取候选 pickle 目录
    :param feasible_dir: feasible 标签 pickle 目录
    :param obj_name: 物体名称
    :param gripper_names: 夹爪名称列表
    :return: (feasible_files, grasp_files, grasp_ids)
    """
    feasible_files = []
    grasp_files = []
    grasp_ids = []

    for gripper in gripper_names:
        feasible_file = get_feasible_file_path(feasible_dir, obj_name, gripper)
        feasible_files.append(feasible_file)

        grasp_file = find_grasp_file(grasp_dir, obj_name, gripper)
        if grasp_file is None:
            patterns = ", ".join(GRIPPER_GRASP_PATTERNS[gripper])
            raise FileNotFoundError(
                f"找不到 {obj_name} 的 {gripper} 抓取文件，搜索模式: {patterns}"
            )

        grasp_files.append(grasp_file)
        match = re.search(r'_(\d+)\.pickle$', grasp_file)
        if match:
            grasp_ids.append(int(match.group(1)))

    return feasible_files, grasp_files, grasp_ids


def train_ebm_for_single_gripper(obj_name, gripper_name, grasp_dir, feasible_dir, checkpoint_dir, args):
    """
    为单个物体的单个夹爪训练EBM模型
    
    :param obj_name: 物体名称
    :param gripper_name: 夹爪名称
    :param grasp_dir: 抓取候选目录
    :param feasible_dir: feasible 标签目录
    :param checkpoint_dir: 模型保存目录
    :param args: 训练参数
    :return: 测试指标
    """
    print(f"\n{'#'*100}")
    print(f"训练配置: {obj_name} - {gripper_name}")
    print(f"{'#'*100}")
    
    # 设置随机种子
    set_seed(args.seed)
    
    try:
        # 获取文件路径
        feasible_files, grasp_files, grasp_ids = get_gripper_file_paths(
            grasp_dir, feasible_dir, obj_name, [gripper_name]
        )
        
        feasible_file = feasible_files[0]
        grasp_file = grasp_files[0]
        
        print(f"\n数据文件:")
        print(f"  Feasible: {os.path.basename(feasible_file)}")
        print(f"  Grasp: {os.path.basename(grasp_file)}")
        
        # 检查文件是否存在
        if not os.path.exists(feasible_file):
            print(f"错误: Feasible文件不存在: {feasible_file}")
            return None
        
        if not os.path.exists(grasp_file):
            print(f"错误: Grasp文件不存在: {grasp_file}")
            return None
        
        # 直接加载单个夹爪的数据（不合并）
        print(f"\n加载feasible数据...")
        feasible_data = load_feasible_data(feasible_file, max_samples=args.max_samples)
        
        print(f"\n加载抓取候选数据...")
        grasp_candidates = load_grasp_candidates(grasp_file, top_n=200)
        
        if len(feasible_data) == 0:
            print(f"错误: 没有可用的训练数据")
            return None
        
        # 保存处理后的抓取候选到临时文件（解决suction的None值问题）
        temp_grasp_file = os.path.join(
            checkpoint_dir,
            f"temp_grasp_{obj_name}_{gripper_name}.pickle"
        )
        with open(temp_grasp_file, 'wb') as f:
            pickle.dump(grasp_candidates, f)
        print(f"临时抓取候选文件已保存: {os.path.basename(temp_grasp_file)}")
        
        # 划分数据集
        indices = split_data_indices(
            len(feasible_data),
            args.train_split,
            args.val_split
        )
        
        # 创建数据集 - 使用处理后的临时文件
        print(f"\n创建训练数据集...")
        train_dataset = EnergyModelDataset(
            [feasible_data[i] for i in indices['train']],
            [temp_grasp_file],
            use_6d_rotation=args.use_6d_rotation,
            use_ee_value=args.use_ee_value,
        )
        
        print(f"\n创建验证数据集...")
        val_dataset = EnergyModelDataset(
            [feasible_data[i] for i in indices['val']],
            [temp_grasp_file],
            use_6d_rotation=args.use_6d_rotation,
            use_ee_value=args.use_ee_value,
        )
        
        print(f"\n创建测试数据集...")
        test_dataset = EnergyModelDataset(
            [feasible_data[i] for i in indices['test']],
            [temp_grasp_file],
            use_6d_rotation=args.use_6d_rotation,
            use_ee_value=args.use_ee_value,
        )
        
        # 清理内存
        del feasible_data, indices
        gc.collect()
        
        # 创建数据加载器
        train_loader, val_loader, test_loader = create_data_loaders(
            train_dataset, val_dataset, test_dataset, args
        )
        
        # 设置训练组件
        model, criterion, optimizer, scheduler, device = setup_training(args)
        
        # 构建模型保存路径（不含 ee_value 时加 no_eevalue 后缀）
        model_basename = f"ebm_{obj_name}_{gripper_name}"
        if not args.use_ee_value:
            model_basename += "_no_eevalue"
        model_save_path = os.path.join(checkpoint_dir, f"{model_basename}.pth")
        
        # 初始化wandb（先确保没有活跃的run）
        if wandb.run is not None:
            wandb.finish()
        
        wandb_name = f"ebm_{obj_name}_{gripper_name}"
        if not args.use_ee_value:
            wandb_name += "_no_eevalue"
        wandb.init(
            project=args.wandb_project,
            name=wandb_name,
            reinit=True,
            settings=wandb.Settings(x_save_requirements=False),
            config={
                'obj_name': obj_name,
                'gripper_name': gripper_name,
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
        
        eval_args = EvalArgs(model_save_path, obj_name)
        test_metrics = evaluate_model(trained_model, test_loader, device, eval_args)
        
        # 关闭wandb
        wandb.finish()
        
        # 清理临时文件
        if os.path.exists(temp_grasp_file):
            os.remove(temp_grasp_file)
            print(f"\n已删除临时文件: {os.path.basename(temp_grasp_file)}")
        
        # 清理内存
        del train_dataset, val_dataset, test_dataset
        del train_loader, val_loader, test_loader
        del model, criterion, optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()
        
        return test_metrics
        
    except Exception as e:
        print(f"\n训练过程中出错: {str(e)}")
        import traceback
        traceback.print_exc()
        
        # 清理临时文件
        temp_grasp_file = os.path.join(
            checkpoint_dir,
            f"temp_grasp_{obj_name}_{gripper_name}.pickle"
        )
        if os.path.exists(temp_grasp_file):
            os.remove(temp_grasp_file)
            print(f"\n已删除临时文件: {os.path.basename(temp_grasp_file)}")
        
        return None


def print_summary(all_results):
    """打印所有实验的汇总结果"""
    print(f"\n{'='*100}")
    print("所有实验结果汇总")
    print(f"{'='*100}")
    
    for obj_name, obj_results in all_results.items():
        print(f"\n物体: {obj_name}")
        print(f"{'-'*100}")
        print(f"{'夹爪':<30} {'F1':<10} {'精度':<10} {'召回':<10} {'准确率':<10}")
        print(f"{'-'*100}")
        
        for gripper_name, metrics in obj_results.items():
            print(f"{gripper_name:<30} "
                  f"{metrics['f1']:<10.4f} "
                  f"{metrics['precision']:<10.4f} "
                  f"{metrics['recall']:<10.4f} "
                  f"{metrics['accuracy']:<10.4f}")
    
    print(f"\n{'='*100}")


def check_data_availability(grasp_dir, feasible_dir, objects):
    """
    检查单个夹爪的数据文件是否存在，并统计数据容量
    
    :param grasp_dir: 抓取候选目录
    :param feasible_dir: feasible 标签目录
    :param objects: 物体名称列表
    :return: (available_configs, missing_configs)
    """
    print(f"\n{'='*100}")
    print("数据可用性检查 (单个夹爪)")
    print(f"{'='*100}")
    
    available_configs = []  # [(obj_name, gripper_name), ...]
    missing_configs = []    # [(obj_name, gripper_name, missing_files), ...]
    
    all_grippers = ['wrs3gripper', 'robotiq140', 'robotiq85', 'suction_005', 'suction_big', 'suction_small']
    
    # 检查每个物体的每个夹爪
    for obj_name in objects:
        print(f"\n{'='*80}")
        print(f"物体: {obj_name}")
        print(f"{'='*80}")
        print(f"{'夹爪':<15} {'Feasible':<10} {'Grasp':<10} {'样本数':<12} {'文件大小':<12} {'状态':<10}")
        print(f"{'-'*80}")
        
        for gripper in all_grippers:
            feasible_file = get_feasible_file_path(feasible_dir, obj_name, gripper)
            feasible_exists = os.path.exists(feasible_file)
            
            grasp_file = find_grasp_file(grasp_dir, obj_name, gripper)
            grasp_exists = grasp_file is not None
            
            # 统计数据
            data_size = 0
            file_size_mb = 0.0
            if feasible_exists:
                try:
                    with open(feasible_file, 'rb') as f:
                        data = pickle.load(f)
                    data_size = len(data)
                    file_size_mb = os.path.getsize(feasible_file) / (1024 * 1024)
                    del data
                    gc.collect()
                except Exception as e:
                    print(f"{gripper:<15} {'ERROR':<10} {'--':<10} {'读取失败':<12} {'--':<12} {'✗':<10}")
                    missing_configs.append((obj_name, gripper, [f"读取错误: {e}"]))
                    continue
            
            # 判断状态
            if feasible_exists and grasp_exists:
                status = "✓"
                feasible_status = "✓"
                grasp_status = "✓"
                available_configs.append((obj_name, gripper))
            else:
                status = "✗"
                feasible_status = "✓" if feasible_exists else "✗"
                grasp_status = "✓" if grasp_exists else "✗"
                missing_files = []
                if not feasible_exists:
                    missing_files.append(os.path.basename(feasible_file))
                if not grasp_exists:
                    missing_files.extend(GRIPPER_GRASP_PATTERNS[gripper])
                missing_configs.append((obj_name, gripper, missing_files))
            
            # 格式化输出
            data_size_str = f"{data_size:,}" if feasible_exists else "--"
            file_size_str = f"{file_size_mb:.2f} MB" if feasible_exists else "--"
            
            print(f"{gripper:<15} {feasible_status:<10} {grasp_status:<10} {data_size_str:<12} {file_size_str:<12} {status:<10}")
    
    # 汇总统计
    print(f"\n{'='*100}")
    print(f"汇总统计:")
    print(f"{'-'*100}")
    total_configs = len(objects) * len(all_grippers)
    print(f"  • 总配置数 (物体 × 夹爪):  {total_configs}")
    print(f"  • 数据完整配置:            {len(available_configs)} ({len(available_configs)/total_configs*100:.1f}%)")
    print(f"  • 数据缺失配置:            {len(missing_configs)} ({len(missing_configs)/total_configs*100:.1f}%)")
    print(f"{'='*100}")
    
    # 详细缺失信息
    if missing_configs:
        print(f"\n缺失数据详情:")
        print(f"{'-'*100}")
        for obj_name, gripper, missing_files in missing_configs:
            print(f"  ✗ {obj_name} - {gripper}")
            for missing_file in missing_files:
                print(f"      - {missing_file}")
    
    return available_configs, missing_configs


def generate_final_report(all_results, checkpoint_dir, available_configs, missing_configs, use_ee_value=False):
    """
    生成最终的训练报告
    
    :param all_results: 所有训练结果
    :param checkpoint_dir: 模型保存目录
    :param available_configs: 可用的配置列表 [(obj_name, gripper_name), ...]
    :param missing_configs: 缺失的配置列表 [(obj_name, gripper_name, missing_files), ...]
    :param use_ee_value: 是否使用 ee_value 模型（影响报告中的模型文件名）
    """
    import glob
    
    print(f"\n{'='*100}")
    print("最终训练报告")
    print(f"{'='*100}")
    
    # 1. 统计训练成功的模型
    print(f"\n【训练成功的模型】")
    print(f"{'-'*100}")
    
    model_suffix = "" if use_ee_value else "_no_eevalue"
    successful_models = []
    for obj_name, obj_results in all_results.items():
        for gripper_name, metrics in obj_results.items():
            model_file = f"ebm_{obj_name}_{gripper_name}{model_suffix}.pth"
            model_path = os.path.join(checkpoint_dir, model_file)
            if os.path.exists(model_path):
                successful_models.append((obj_name, gripper_name, metrics))
                print(f"  ✓ {model_file}")
                print(f"      F1={metrics['f1']:.4f}, Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}")
    
    print(f"\n总计训练成功: {len(successful_models)} 个模型")
    
    # 2. 统计训练失败的配置
    print(f"\n【训练失败的配置】")
    print(f"{'-'*100}")
    
    failed_configs = []
    for obj_name, gripper_name in available_configs:
        # 检查是否在结果中
        if obj_name not in all_results or gripper_name not in all_results[obj_name]:
            failed_configs.append(f"{obj_name}_{gripper_name}")
            print(f"  ✗ {obj_name} - {gripper_name}")
    
    if not failed_configs:
        print(f"  (无)")
    else:
        print(f"\n总计训练失败: {len(failed_configs)} 个配置")
    
    # 3. 统计缺失数据的配置
    print(f"\n【缺失数据的配置】")
    print(f"{'-'*100}")
    
    if missing_configs:
        for obj_name, gripper_name, missing_list in missing_configs:
            print(f"  ✗ {obj_name} - {gripper_name}")
            for missing_file in missing_list:
                print(f"      - {missing_file}")
        print(f"\n总计缺失数据: {len(missing_configs)} 个配置")
    else:
        print(f"  (无)")
    
    # 4. 检查checkpoint目录中的所有模型文件
    print(f"\n【Checkpoint目录中的所有模型】")
    print(f"{'-'*100}")
    print(f"目录: {checkpoint_dir}")
    
    model_files = glob.glob(os.path.join(checkpoint_dir, "ebm_*.pth"))
    if model_files:
        for model_file in sorted(model_files):
            file_size = os.path.getsize(model_file) / (1024 * 1024)  # MB
            print(f"  • {os.path.basename(model_file)} ({file_size:.2f} MB)")
        print(f"\n总计: {len(model_files)} 个模型文件")
    else:
        print(f"  (无模型文件)")
    
    # 5. 总体统计
    print(f"\n{'='*100}")
    print(f"总体统计:")
    total_configs = len(available_configs) + len(missing_configs)
    print(f"  • 总配置数:       {total_configs}")
    print(f"  • 数据完整配置:   {len(available_configs)} ({len(available_configs)/total_configs*100:.1f}%)")
    print(f"  • 缺失数据配置:   {len(missing_configs)} ({len(missing_configs)/total_configs*100:.1f}%)")
    if len(available_configs) > 0:
        print(f"  • 训练成功模型:   {len(successful_models)} ({len(successful_models)/len(available_configs)*100:.1f}% of available)")
    else:
        print(f"  • 训练成功模型:   {len(successful_models)}")
    print(f"  • 训练失败配置:   {len(failed_configs)}")
    print(f"{'='*100}")
    
    # 6. 按物体分组的详细结果
    print(f"\n【按物体分组的结果】")
    print(f"{'-'*100}")
    
    all_objects = set([obj for obj, _ in available_configs] + 
                     [obj for obj, _, _ in missing_configs])
    
    for obj_name in sorted(all_objects):
        print(f"\n{obj_name}:")
        obj_available = [gripper for obj, gripper in available_configs if obj == obj_name]
        obj_successful = [gripper for obj, gripper, _ in successful_models if obj == obj_name]
        obj_missing = [gripper for obj, gripper, _ in missing_configs if obj == obj_name]
        
        print(f"  • 数据完整配置: {len(obj_available)} 个夹爪")
        print(f"  • 训练成功模型: {len(obj_successful)} 个夹爪")
        print(f"  • 缺失数据配置: {len(obj_missing)} 个夹爪")
        
        if obj_successful:
            print(f"  • 成功训练的夹爪:")
            for gripper in obj_successful:
                print(f"      - {gripper}")
    
    print(f"\n{'='*100}")


def parse_args():
    parser = argparse.ArgumentParser(description='训练EBM模型用于未见过末端执行器比较实验')
    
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
    parser.add_argument('--wandb_project', type=str, default='Unseen_Effector_Compare_EBM')
    parser.add_argument('--use_ee_value', action='store_true', help='是否在输入中包含 ee_value。默认 False，输入 18 维')
    parser.add_argument('--loss_type', type=str, default='nce',
                        help='nce=EnergyBasedLoss（与 18-D 一致）；ranking=PairwiseRankingLoss')
    parser.add_argument('--object', type=str, default=None)
    parser.add_argument('--gripper', type=str, default=None)
    
    # 数据采样参数
    parser.add_argument('--max_samples', type=int, default=20000,
                       help='每个feasible文件的最大样本数，None表示加载全部数据')
    
    args = parser.parse_args()
    return args


def main():
    # 解析参数
    args = parse_args()
    
    # 设置路径
    grasp_dir = GRASP_DIR
    feasible_dir = FEASIBLE_DIR
    checkpoint_dir = os.path.normpath(os.path.join(SCRIPT_DIR, "..", "model_checkpoint"))
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # 定义实验配置
    objects = ['pitcher', 'cracker_box', 'power_drill', 'chips_can']
    print(f"\n{'='*100}")
    print("EBM模型训练 - 单夹爪训练 (不融合数据)")
    print(f"抓取候选目录: {grasp_dir}")
    print(f"Feasible目录: {feasible_dir}")
    print(f"模型保存目录: {checkpoint_dir}")
    print(f"物体数量: {len(objects)}")
    print(f"物体列表: {objects}")
    print(f"输入维度: {'19 (含 ee_value)' if args.use_ee_value else '18 (不含 ee_value)'}")
    print(f"模型后缀: {'无' if args.use_ee_value else 'no_eevalue'}")
    print(f"{'='*100}")
    
    # 检查数据可用性
    available_configs, missing_configs = check_data_availability(
        grasp_dir=grasp_dir,
        feasible_dir=feasible_dir,
        objects=objects
    )
    if args.object:
        available_configs = [c for c in available_configs if c[0] == args.object]
    if args.gripper:
        available_configs = [c for c in available_configs if c[1] == args.gripper]
    
    if not available_configs:
        print(f"\n⚠️  错误: 没有可用的配置，所有数据都缺失！")
        return
    
    print(f"\n{'='*100}")
    print(f"开始训练 {len(available_configs)} 个可用配置...")
    print(f"{'='*100}")
    
    # 训练所有可用配置（单夹爪）
    all_results = {}
    current_idx = 0
    
    for obj_name, gripper_name in available_configs:
        current_idx += 1
        config_key = f"{obj_name}_{gripper_name}"
        model_basename = f"ebm_{obj_name}_{gripper_name}"
        if not args.use_ee_value:
            model_basename += "_no_eevalue"
        model_save_path = os.path.join(checkpoint_dir, f"{model_basename}.pth")
        if os.path.exists(model_save_path):
            print(f"skip existing {model_basename}.pth")
            continue
        
        print(f"\n{'='*100}")
        print(f"配置 [{current_idx}/{len(available_configs)}]: {config_key}")
        print(f"{'='*100}")
        
        test_metrics = train_ebm_for_single_gripper(
            obj_name=obj_name,
            gripper_name=gripper_name,
            grasp_dir=grasp_dir,
            feasible_dir=feasible_dir,
            checkpoint_dir=checkpoint_dir,
            args=args
        )
        
        if test_metrics is not None:
            if obj_name not in all_results:
                all_results[obj_name] = {}
            all_results[obj_name][gripper_name] = test_metrics
            print(f"\n✓ {config_key} 训练完成")
            print(f"  测试集F1: {test_metrics['f1']:.4f}")
            print(f"  测试集精度: {test_metrics['precision']:.4f}")
            print(f"  测试集召回: {test_metrics['recall']:.4f}")
        else:
            print(f"\n✗ {config_key} 训练失败")
    
    # 打印简要汇总结果
    print_summary(all_results)
    
    # 生成详细的最终报告
    generate_final_report(
        all_results=all_results,
        checkpoint_dir=checkpoint_dir,
        available_configs=available_configs,
        missing_configs=missing_configs,
        use_ee_value=args.use_ee_value
    )
    
    # 保存结果到文件
    results_file = os.path.join(checkpoint_dir, "training_results_summary.pickle")
    with open(results_file, 'wb') as f:
        pickle.dump({
            'all_results': all_results,
            'available_configs': available_configs,
            'missing_configs': missing_configs
        }, f)
    print(f"\n结果已保存到: {results_file}")
    
    print(f"\n{'='*100}")
    print("所有训练完成！")
    print(f"{'='*100}\n")


if __name__ == '__main__':
    main()

