import os
import sys
import re
import glob
import numpy as np
import pickle
import torch
import torch.nn as nn
from tqdm import tqdm
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score
import matplotlib
matplotlib.use('Agg')  # 批量模式不弹窗
import matplotlib.pyplot as plt
import argparse
import time

sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EXTRA_OBJECT_DIR = os.path.normpath(os.path.join(SCRIPT_DIR, ".."))
EBM_CHECKPOINTS_DIR = os.path.join(EXTRA_OBJECT_DIR, "model_checkpoint")
SHARED_GRASP_DATA_DIR = os.path.join(SCRIPT_DIR, "shared_grasp_data")
GRASP_BASE = os.path.join(EXTRA_OBJECT_DIR, "grasp", "data")
OUTPUT_DIR = os.path.join(EXTRA_OBJECT_DIR, "best_threshold")
MAX_GRASPS = 200

EFFECTORS = [
    'suction_005', 'suction_big', 'suction_small',
    'robotiq140', 'robotiq85', 'wrs3gripper',
]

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


# ============================================================================
# 工具函数
# ============================================================================

def rotmat_to_6d(rotmat):
    """
    将旋转矩阵转换为6D连续表示 (Zhou et al. CVPR 2019)
    
    Args:
        rotmat: (3, 3) 或 (..., 3, 3) 旋转矩阵
        
    Returns:
        rot_6d: (6,) 或 (..., 6) 6D表示（旋转矩阵的前两列）
    """
    if isinstance(rotmat, np.ndarray):
        rotmat = torch.from_numpy(rotmat.astype(np.float32))
    
    # 取旋转矩阵的前两列
    rot_6d = rotmat[..., :, :2].reshape(*rotmat.shape[:-2], 6)
    return rot_6d


def prepare_pose_features(pos, rotmat):
    """准备位姿特征（9D: pos_3d + rot_6d）"""
    pos = np.array(pos, dtype=np.float32).flatten()
    rot_6d = rotmat_to_6d(rotmat).numpy()
    return np.concatenate([pos, rot_6d])


def load_grasp_candidates(grasp_path, use_ee_value=True):
    """加载并预处理抓取候选
    use_ee_value=True: 10D (pos3+rot6d+ee_value)
    use_ee_value=False: 9D (pos3+rot6d)
    """
    with open(grasp_path, 'rb') as f:
        gc = pickle.load(f)
    grasps = gc._grasp_list[:MAX_GRASPS] if hasattr(gc, '_grasp_list') else gc[:MAX_GRASPS]
    grasp_poses = []
    for grasp in grasps:
        pos = np.array(grasp.ac_pos, dtype=np.float32).flatten()
        rot_6d = rotmat_to_6d(grasp.ac_rotmat).numpy()
        if use_ee_value:
            ev = grasp.ee_values
            ee_value = np.array([float(ev[0]) if isinstance(ev, (list, np.ndarray)) and len(ev) > 0 else float(ev) if ev is not None else 0.0], dtype=np.float32)
            grasp_pose = np.concatenate([pos, rot_6d, ee_value])
        else:
            grasp_pose = np.concatenate([pos, rot_6d])
        grasp_poses.append(grasp_pose)
    return torch.from_numpy(np.array(grasp_poses, dtype=np.float32))


def find_grasp_file(obj_name, effector):
    """查找 (obj, effector) 对应的 grasp 文件"""
    patterns = GRIPPER_GRASP_PATTERNS.get(effector)
    if patterns is None:
        return None
    for pattern in patterns:
        matches = glob.glob(os.path.join(GRASP_BASE, pattern.format(obj=obj_name)))
        matches = [m for m in matches if 'unseen' not in os.path.basename(m)]
        if matches:
            return sorted(matches)[0]
    return None


def discover_configs():
    """发现所有 (obj, effector) 配置：需同时存在 ebm、shared_data、grasp 文件
    支持 ebm_{obj}_{effector}.pth 和 ebm_{obj}_{effector}_no_eevalue.pth
    """
    configs = []
    for fname in os.listdir(EBM_CHECKPOINTS_DIR):
        if not fname.startswith("ebm_") or not fname.endswith(".pth"):
            continue
        inner = fname[4:-4]  # 去掉 ebm_ 和 .pth
        is_no_eevalue = inner.endswith("_no_eevalue")
        if is_no_eevalue:
            inner = inner[:-len("_no_eevalue")]
        obj, effector = None, None
        for eff in EFFECTORS:
            suffix = f"_{eff}"
            if inner.endswith(suffix):
                obj = inner[:-len(suffix)]
                effector = eff
                break
        if obj is None or effector is None:
            continue
        ebm_path = os.path.join(EBM_CHECKPOINTS_DIR, fname)
        shared_path = os.path.join(SHARED_GRASP_DATA_DIR, f"shared_{obj}_{effector}.pickle")
        grasp_path = find_grasp_file(obj, effector)
        if os.path.exists(shared_path) and grasp_path:
            configs.append((obj, effector, ebm_path, shared_path, grasp_path, is_no_eevalue))
    return sorted(configs)


# ============================================================================
# EBM 模型定义
# ============================================================================

class GraspEnergyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dims=None, num_layers=3, dropout_rate=0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        
        if len(hidden_dims) != num_layers:
            hidden_dims = [hidden_dims[0]] * num_layers
        
        layers = []
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.SELU())
        layers.append(nn.Dropout(dropout_rate))
        
        for i in range(1, num_layers):
            layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
            layers.append(nn.SELU())
            layers.append(nn.Dropout(dropout_rate))
        
        layers.append(nn.Linear(hidden_dims[-1], 1))
        self.model = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.model(x)


# ============================================================================
# EBM 评估函数
# ============================================================================

def evaluate_ebm(model, data, grasp_poses, device):
    """评估 EBM 模型
    
    Args:
        model: EBM 模型
        data: 测试数据列表，每个元素格式为 [init_pose, init_available_gids, goal_pose, goal_available_gids, shared_grasp_ids]
              或者 [init_pose, init_available_gids] (需要配对构造)
        grasp_poses: 抓取候选 (N, 10) tensor
        device: 计算设备
    
    Returns:
        scores: list of arrays, 每个样本的所有 grasp 能量分数
        labels: list of arrays, 每个样本的 ground truth 标签
    """
    model.eval()
    scores = []
    labels = []
    
    with torch.no_grad():
        for item in tqdm(data, desc="EBM 评估"):
            # 检查数据格式
            if len(item) >= 5:
                # 格式1: [init_pose, init_available_gids, init_stable_idx, goal_pose, goal_available_gids, shared_grasp_ids]
                init_pos, init_rotmat = item[0]
                goal_pos, goal_rotmat = item[3]
                shared_gids = item[5] if len(item) > 4 else None
            elif len(item) == 3:
                # 格式2: [init_pose, init_available_gids] - 需要配对构造
                # 这里假设数据已经配对好，或者需要外部处理
                init_pos, init_rotmat = item[0]
                goal_pos, goal_rotmat = item[2]
                shared_gids = None
            else:
                raise ValueError(f"未知数据格式，长度={len(item)}")
            
            # 准备 init 和 goal 位姿特征（9D）
            init_pose = prepare_pose_features(init_pos, init_rotmat)
            goal_pose = prepare_pose_features(goal_pos, goal_rotmat)
            
            # 构建所有 grasp 的特征
            num_grasps = len(grasp_poses)
            init_features = np.tile(init_pose, (num_grasps, 1))  # (N, 9)
            goal_features = np.tile(goal_pose, (num_grasps, 1))  # (N, 9)
            grasp_features = grasp_poses.numpy()  # (N, 10)
            
            # 拼接特征: [init_pose, grasp] 和 [goal_pose, grasp]
            init_input = torch.from_numpy(
                np.concatenate([init_features, grasp_features], axis=1)
            ).to(device).float()  # (N, 19)
            
            goal_input = torch.from_numpy(
                np.concatenate([goal_features, grasp_features], axis=1)
            ).to(device).float()  # (N, 19)
            
            # 预测能量
            init_energies = model(init_input).cpu().numpy().flatten()
            goal_energies = model(goal_input).cpu().numpy().flatten()
            
            # 能量相加（能量越低越好）
            combined_energies = init_energies + goal_energies
            
            scores.append(combined_energies)
            
            # 准备标签（过滤超出 grasp 数量的 gid）
            label = np.zeros(num_grasps, dtype=np.float32)
            if shared_gids is not None and len(shared_gids) > 0:
                valid_gids = [g for g in shared_gids if 0 <= g < num_grasps]
                if valid_gids:
                    label[valid_gids] = 1
            labels.append(label)
    
    return scores, labels


# ============================================================================
# 阈值搜索和评估
# ============================================================================

def find_optimal_threshold(scores, labels, higher_is_better=False):
    """找到最大化 F1 的最佳阈值
    
    Args:
        scores: list of arrays, 每个样本的所有 grasp 分数
        labels: list of arrays, 每个样本的 ground truth
        higher_is_better: True 表示分数越高越好（DM/FM/RF），False 表示越低越好（EBM）
    
    Returns:
        best_threshold: 最佳阈值
        best_f1: 最佳 F1 分数
        metrics_history: 所有阈值的指标历史
    """
    # 收集所有分数和标签
    all_scores = []
    all_labels = []
    
    for score_array, label_array in zip(scores, labels):
        all_scores.extend(score_array.flatten())
        all_labels.extend(label_array.flatten())
    
    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)
    
    print(f"总样本数: {len(all_scores)}")
    print(f"正样本数: {np.sum(all_labels)}")
    print(f"正样本比例: {np.sum(all_labels)/len(all_labels):.3f}")
    
    # 生成候选阈值（1%分辨率）
    thresholds = np.percentile(all_scores, np.linspace(0, 100, 101))
    
    best_f1 = 0
    best_threshold = 0
    metrics_history = []
    
    for threshold in tqdm(thresholds, desc="搜索最佳阈值"):
        if higher_is_better:
            predictions = (all_scores >= threshold).astype(int)
        else:
            predictions = (all_scores <= threshold).astype(int)
        
        accuracy = accuracy_score(all_labels, predictions)
        precision = precision_score(all_labels, predictions, zero_division=0)
        recall = recall_score(all_labels, predictions, zero_division=0)
        f1 = f1_score(all_labels, predictions, zero_division=0)
        
        metrics = {
            'threshold': threshold,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }
        metrics_history.append(metrics)
        
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = threshold
    
    return best_threshold, best_f1, metrics_history


def evaluate_with_threshold(scores, labels, threshold, higher_is_better=False):
    """使用固定阈值评估性能
    
    Returns:
        metrics: dict with precision, recall, f1, accuracy
    """
    all_predictions = []
    all_labels = []
    
    for score_array, label_array in zip(scores, labels):
        if higher_is_better:
            predictions = (score_array >= threshold).astype(int)
        else:
            predictions = (score_array <= threshold).astype(int)
        
        all_predictions.extend(predictions.flatten())
        all_labels.extend(label_array.flatten())
    
    all_predictions = np.array(all_predictions)
    all_labels = np.array(all_labels)
    
    accuracy = accuracy_score(all_labels, all_predictions)
    precision = precision_score(all_labels, all_predictions, zero_division=0)
    recall = recall_score(all_labels, all_predictions, zero_division=0)
    f1 = f1_score(all_labels, all_predictions, zero_division=0)
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def plot_metrics(metrics_history, save_path=None, show=False):
    """绘制评估指标图"""
    thresholds = [m['threshold'] for m in metrics_history]
    accuracies = [m['accuracy'] for m in metrics_history]
    precisions = [m['precision'] for m in metrics_history]
    recalls = [m['recall'] for m in metrics_history]
    f1_scores = [m['f1'] for m in metrics_history]
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    
    axes[0, 0].plot(thresholds, accuracies, 'b-', label='Accuracy')
    axes[0, 0].set_xlabel('Threshold')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_title('Accuracy vs Threshold')
    axes[0, 0].grid(True)
    
    axes[0, 1].plot(thresholds, precisions, 'r-', label='Precision')
    axes[0, 1].set_xlabel('Threshold')
    axes[0, 1].set_ylabel('Precision')
    axes[0, 1].set_title('Precision vs Threshold')
    axes[0, 1].grid(True)
    
    axes[1, 0].plot(thresholds, recalls, 'g-', label='Recall')
    axes[1, 0].set_xlabel('Threshold')
    axes[1, 0].set_ylabel('Recall')
    axes[1, 0].set_title('Recall vs Threshold')
    axes[1, 0].grid(True)
    
    axes[1, 1].plot(thresholds, f1_scores, 'm-', label='F1-Score')
    axes[1, 1].set_xlabel('Threshold')
    axes[1, 1].set_ylabel('F1-Score')
    axes[1, 1].set_title('F1-Score vs Threshold')
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"  指标图: {save_path}")
    plt.close()
    if show:
        plt.show()


# ============================================================================
# 主程序
# ============================================================================

def _str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('true', '1', 'yes'):
        return True
    if v.lower() in ('false', '0', 'no'):
        return False
    raise ValueError('期望 true/false')


def parse_args():
    parser = argparse.ArgumentParser(description='寻找 EBM shared grasp 判断的最佳阈值')
    parser.add_argument('--obj_name', type=str, default=None, help='单配置模式：对象名称')
    parser.add_argument('--effector', type=str, default=None, help='单配置模式：end-effector 名称')
    parser.add_argument('--use_no_eevalue', type=_str2bool, default=False, help='单配置模式：使用 no_eevalue 模型 (true/false)')
    parser.add_argument('--no_eevalue_only', type=_str2bool, default=True, help='自动发现时仅处理 no_eevalue 模型，跳过标准模型 (true/false)')
    parser.add_argument('--data_range', type=int, default=20000, help='数据采样个数（用于过滤后仍很多时）')
    parser.add_argument('--input_dim', type=int, default=19)
    parser.add_argument('--hidden_dims', type=int, nargs='+', default=[512, 512, 512])
    parser.add_argument('--num_layers', type=int, default=3)
    parser.add_argument('--dropout_rate', type=float, default=0.1)
    parser.add_argument('--output_dir', type=str, default=OUTPUT_DIR)
    parser.add_argument('--save_plot', type=_str2bool, default=True, help='是否保存指标图 (true/false)')
    parser.add_argument('--f', help=argparse.SUPPRESS)
    return parser.parse_args()


def run_single_config(obj_name, effector, ebm_path, data_path, grasp_path, args, device, is_no_eevalue=False):
    """对单个 (obj, effector) 配置运行阈值搜索"""
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
        data = data[:args.data_range]
    data_with_shared = []
    for item in data:
        shared_gids = item[5] if len(item) > 5 else (item[4] if len(item) >= 5 else None)
        if shared_gids is not None and len(shared_gids) > 0:
            data_with_shared.append(item)
    data = data_with_shared
    if len(data) == 0:
        print(f"  ⚠ 无有 shared grasp 的样本，跳过")
        return None
    input_dim = 18 if is_no_eevalue else args.input_dim
    grasp_poses = load_grasp_candidates(grasp_path, use_ee_value=not is_no_eevalue)
    ebm_model = GraspEnergyNetwork(
        input_dim=input_dim, hidden_dims=args.hidden_dims,
        num_layers=args.num_layers, dropout_rate=args.dropout_rate
    )
    checkpoint = torch.load(ebm_path, map_location=device, weights_only=False)
    ebm_model.load_state_dict(checkpoint['model_state_dict'])
    ebm_model = ebm_model.to(device).eval()
    scores, labels = evaluate_ebm(ebm_model, data, grasp_poses, device)
    best_threshold, best_f1, metrics_history = find_optimal_threshold(scores, labels, higher_is_better=False)
    test_metrics = evaluate_with_threshold(scores, labels, best_threshold, higher_is_better=False)
    return {
        'best_threshold': best_threshold, 'best_f1': best_f1,
        'test_metrics': test_metrics, 'metrics_history': metrics_history,
        'obj_name': obj_name, 'effector': effector,
        'ebm_path': ebm_path, 'data_path': data_path, 'grasp_path': grasp_path,
        'is_no_eevalue': is_no_eevalue,
    }


def main():
    args = parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.output_dir, exist_ok=True)
    
    if args.obj_name and args.effector:
        ebm_suffix = "_no_eevalue" if args.use_no_eevalue else ""
        ebm_fname = f"ebm_{args.obj_name}_{args.effector}{ebm_suffix}.pth"
        configs = [(args.obj_name, args.effector,
                   os.path.join(EBM_CHECKPOINTS_DIR, ebm_fname),
                   os.path.join(SHARED_GRASP_DATA_DIR, f"shared_{args.obj_name}_{args.effector}.pickle"),
                   find_grasp_file(args.obj_name, args.effector),
                   args.use_no_eevalue)]
        if not configs[0][4]:
            print(f"错误: 找不到 grasp 文件")
            sys.exit(1)
    else:
        configs = discover_configs()
        if args.no_eevalue_only:
            configs = [c for c in configs if len(c) > 5 and c[5]]  # 仅保留 is_no_eevalue=True
    
    print("="*70)
    print("EBM Shared Grasp 最佳阈值寻找")
    print("="*70)
    print(f"使用设备: {device}")
    print(f"配置数: {len(configs)}")
    print("="*70)
    
    all_results = {}
    for idx, config in enumerate(configs):
        obj, effector, ebm_path, data_path, grasp_path = config[:5]
        is_no_eevalue = config[5] if len(config) > 5 else False
        suffix = " (no_eevalue)" if is_no_eevalue else ""
        key = f"{obj}_{effector}"
        if is_no_eevalue:
            key += "_no_eevalue"
        outp = os.path.join(args.output_dir, f"best_threshold_{key}.pickle")
        if os.path.exists(outp):
            print(f"\n[{idx+1}/{len(configs)}] {obj} / {effector}{suffix} skip existing")
            continue
        print(f"\n[{idx+1}/{len(configs)}] {obj} / {effector}{suffix}")
        result = run_single_config(obj, effector, ebm_path, data_path, grasp_path, args, device, is_no_eevalue=is_no_eevalue)
        if result is None:
            continue
        print(f"  最佳阈值: {result['best_threshold']:.6f}, F1: {result['best_f1']:.4f}")
        key = f"{obj}_{effector}"
        if is_no_eevalue:
            key += "_no_eevalue"
        all_results[key] = result
        with open(os.path.join(args.output_dir, f'best_threshold_{key}.pickle'), 'wb') as f:
            pickle.dump(result, f)
        if args.save_plot:
            plot_metrics(result['metrics_history'], os.path.join(args.output_dir, f'threshold_optimization_{key}.png'), show=False)
    
    summary_path = os.path.join(args.output_dir, 'best_threshold_summary.pickle')
    with open(summary_path, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"\n{'='*70}")
    print(f"✅ 全部完成！汇总已保存: {summary_path}")
    print("="*70)
    for k, r in all_results.items():
        print(f"  {k}: threshold={r['best_threshold']:.4f}, F1={r['best_f1']:.4f}")


if __name__ == '__main__':
    main()

