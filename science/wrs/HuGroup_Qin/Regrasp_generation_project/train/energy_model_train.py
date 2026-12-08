import os
import sys
sys.path.append("/home/lqin/Desktop/wrs")
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset, random_split
import pickle
import numpy as np
import wandb
from sklearn.preprocessing import StandardScaler
from scipy.spatial.transform import Rotation as R
import argparse
import random
from tqdm import tqdm
from torch.utils.data import WeightedRandomSampler
import numpy as np
from sklearn.metrics import roc_curve, auc, precision_recall_curve
import torch.nn.functional as F
from sklearn.preprocessing import OneHotEncoder
import gc
import wrs.basis.robot_math as rm
import re
import matplotlib.pyplot as plt


def _normalize_path_arg(path_arg):
    """Normalize CLI/default path args that may be str or single-element list."""
    if isinstance(path_arg, (list, tuple)):
        return ",".join(str(p) for p in path_arg)
    return str(path_arg)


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


def rotmat_6d_to_matrix(rot_6d):
    """
    将6D连续表示转换回旋转矩阵 (Zhou et al. CVPR 2019)
    使用Gram-Schmidt正交化过程
    
    Args:
        rot_6d: (6,) 或 (..., 6) 6D表示
        
    Returns:
        rotmat: (3, 3) 或 (..., 3, 3) 旋转矩阵
    """
    if isinstance(rot_6d, np.ndarray):
        rot_6d = torch.from_numpy(rot_6d.astype(np.float32))
    
    # 重塑为 (..., 3, 2)
    x_raw = rot_6d[..., :3]  # 第一列
    y_raw = rot_6d[..., 3:]  # 第二列
    
    # Gram-Schmidt正交化
    # 归一化第一列得到x
    x = x_raw / torch.norm(x_raw, dim=-1, keepdim=True)
    
    # 从y中减去在x方向的投影，然后归一化得到y
    y = y_raw - (torch.sum(x * y_raw, dim=-1, keepdim=True) * x)
    y = y / torch.norm(y, dim=-1, keepdim=True)
    
    # 通过叉乘得到z
    z = torch.cross(x, y, dim=-1)
    
    # 组合成旋转矩阵
    rotmat = torch.stack([x, y, z], dim=-1)
    return rotmat


class EnergyModelDataset(Dataset):
    def __init__(self, data, grasp_pickle_files, use_6d_rotation=True,
                 grasp_type='robot_table', state_type='both'):
        """
        Args:
            data: 数据列表
            grasp_pickle_files: 逗号分隔的抓取候选文件路径字符串
            use_6d_rotation: 是否使用6D旋转表示 (Zhou et al. 2019)。默认True
            grasp_type: 使用哪种抓取集合，可选 'robot_table', 'table', 'robot'
            state_type: 处理哪种状态，可选 'init', 'goal', 'both'
        """
        self.use_6d_rotation = use_6d_rotation
        self.data = data
        self.grasp_type = grasp_type
        self.state_type = state_type
        
        # 加载所有抓取候选并合并
        all_grasp_candidates = []
        self.grasp_files_list = _normalize_path_arg(grasp_pickle_files).split(',')
        
        # TODO 只取前180个抓取候选
        for grasp_file in self.grasp_files_list:
            with open(grasp_file, 'rb') as f:
                grasp_candidates = pickle.load(f)
                # grasp_candidates = grasp_candidates._grasp_list[:180] # 只取前180个抓取候选
                all_grasp_candidates.extend(grasp_candidates)  
                print(f"从 {os.path.basename(grasp_file)} 加载了 {len(grasp_candidates)} 个抓取候选")
                
        # 预处理抓取位姿数据 - 使用6D旋转表示: pos(3) + rot_6d(6) + ee_value(1) = 10维
        grasp_poses = []
        for grasp in all_grasp_candidates:
            grasp_pos = np.array(grasp.ac_pos, dtype=np.float32).flatten()  # (3,)
            grasp_rotmat_6d = rotmat_to_6d(torch.from_numpy(grasp.ac_rotmat)).numpy()  # (6,)
            raw_ee = grasp.ee_values
            if raw_ee is None:
                raw_ee = 0.0
            elif isinstance(raw_ee, (list, np.ndarray)):
                raw_ee = float(raw_ee[0]) if len(raw_ee) else 0.0
            ee_value = np.array([raw_ee], dtype=np.float32)  # (1,)
            grasp_feature = np.concatenate([grasp_pos, grasp_rotmat_6d, ee_value])  # (10,)
            grasp_poses.append(grasp_feature)
        
        grasp_poses = np.array(grasp_poses, dtype=np.float32)
        
        print(f"合并后总抓取候选数量: {len(grasp_poses)}")
        print(f"抓取特征维度: {grasp_poses.shape[1]} (pos:3 + rot_6d:6 + ee_value:1)")
        self.grasp_poses = torch.from_numpy(grasp_poses.copy())
        del grasp_poses, all_grasp_candidates
        
        self.prepare_data()
    
    def _convert_rotation(self, rotmat):
        """转换旋转矩阵为6D表示 (Zhou et al. 2019)"""
        if self.use_6d_rotation:
            # 使用6D旋转表示
            return rotmat_to_6d(torch.from_numpy(rotmat)).numpy()  # (6,)
        else:
            # 兼容旧版本：使用四元数
            return R.from_matrix(rotmat).as_quat()  # (4,)
    
    def _get_position(self, pos):
        """返回完整的xyz位置"""
        return pos.copy()  # 始终返回完整的xyz (3,) 
        
    def prepare_data(self):
        """准备训练数据"""
        # 计算样本数量
        total_samples = 0
        samples_per_item = []
        
        # 预计算每个数据项的样本数，并计算总样本数
        for item in self.data:
            grasp_indices = item[1]  # available_gids_table
            if grasp_indices is not None:
                # 总样本数 = 抓取候选总数
                sample_count = len(self.grasp_poses)
                total_samples += sample_count
                samples_per_item.append(sample_count)
            else:
                samples_per_item.append(0)
            
        print(f"总样本数: {total_samples}")
        
        # 计算特征维度
        if self.use_6d_rotation:
            pose_dim = 9  # pos(3) + rot_6d(6)
        else:
            pose_dim = 7  # pos(3) + quaternion(4) [兼容旧版本]
            
        grasp_pose_dim = 10  # 抓取位姿: pos(3) + rot_6d(6) + ee_value(1)
        feature_dim = pose_dim + grasp_pose_dim  # 9 + 10 = 19维
        
        print(f"特征维度: {feature_dim} (物体位姿:{pose_dim} + 抓取位姿:{grasp_pose_dim})")
        
        # 预分配数组
        all_features = np.zeros((total_samples, feature_dim), dtype=np.float32)
        all_labels = np.zeros(total_samples, dtype=np.float32)
        
        # 批量处理数据
        current_idx = 0
        for item_idx, item in enumerate(self.data):
            if samples_per_item[item_idx] == 0:
                continue
                
            # 获取物体位姿和稳定性ID
            obj_pos = self._get_position(np.array(item[0][0], dtype=np.float32))
            obj_rot = self._convert_rotation(np.array(item[0][1], dtype=np.float32))
            
            obj_pose = np.concatenate([obj_pos, obj_rot])
            
            # 获取有效抓取索引
            grasp_indices = item[1]
            if grasp_indices is None:
                grasp_indices = []
            
            # 为该物体状态创建所有抓取的样本
            n_samples = len(self.grasp_poses)
            end_idx = current_idx + n_samples
            
            # 填充特征数组
            feature_start = 0
            
            # 添加物体位姿
            all_features[current_idx:end_idx, feature_start:feature_start+len(obj_pose)] = obj_pose
            feature_start += len(obj_pose)
            
            # 添加抓取位姿
            all_features[current_idx:end_idx, feature_start:] = self.grasp_poses.numpy()
            
            # 设置标签
            # 将有效抓取的标签设为1，其余为0
            if grasp_indices:
                all_labels[current_idx:end_idx][grasp_indices] = 1
            
            # 清理临时变量
            del obj_pos, obj_rot, obj_pose
            current_idx = end_idx
        
        # 转换为tensor并确保数据独立
        self.all_features = torch.from_numpy(all_features.copy())
        self.all_labels = torch.from_numpy(all_labels.copy())
        
        # 打印数据集信息
        positive_count = torch.sum(self.all_labels == 1).item()
        total_count = len(self.all_labels)
        if total_count > 0:
            print(f"总样本: {total_count}, 正样本: {positive_count}, 正样本比例: {positive_count/total_count:.3f}")
        else:
            print(f"警告: 总样本数为0，无法创建数据集！")
            raise ValueError("数据集为空，请检查输入数据")
        
        # 清理中间变量
        del all_features, all_labels
        gc.collect()
    
    def __len__(self):
        return len(self.all_features)
    
    def __getitem__(self, idx):
        return self.all_features[idx], self.all_labels[idx]

    def as_grouped(self):
        """按物体位姿分组，返回 (num_items, n_grasps, feat_dim) / (num_items, n_grasps)。

        prepare_data() 为每个物体位姿分配了长度固定为 len(self.grasp_poses)
        的连续区块，因此这里可以直接 reshape，不需要重新遍历原始数据。
        仅用于 ranking loss（组内正负样本配对），分类式 loss 不需要这个视图。
        """
        n_grasps = len(self.grasp_poses)
        total = len(self.all_features)
        assert total % n_grasps == 0, "数据未按固定长度的物体位姿分组，无法用于 ranking loss"
        num_items = total // n_grasps
        feat_dim = self.all_features.shape[1]
        return (self.all_features.view(num_items, n_grasps, feat_dim),
                self.all_labels.view(num_items, n_grasps))


class GroupedEnergyDataset(Dataset):
    """将 EnergyModelDataset 包装成按物体位姿分组的视图。

    每个样本是一个完整的 (n_grasps, feat_dim) / (n_grasps,) 组，用于
    PairwiseRankingLoss 在组内采样正负样本对，避免跨物体位姿比较能量
    （不同位姿的能量尺度不保证可比）。
    """
    def __init__(self, base_dataset: "EnergyModelDataset"):
        self.features, self.labels = base_dataset.as_grouped()

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]


class GraspEnergyNetwork(nn.Module):
    def __init__(self, input_dim, hidden_dims=None, num_layers=3, dropout_rate=0.1):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [256, 256, 256]
        
        # 确保hidden_dims是列表且长度等于num_layers
        if len(hidden_dims) != num_layers:
            hidden_dims = [hidden_dims[0]] * num_layers
        
        # 构建MLP层
        layers = []
        
        # 输入层
        layers.append(nn.Linear(input_dim, hidden_dims[0]))
        layers.append(nn.SELU())
        layers.append(nn.Dropout(dropout_rate))
        
        # 隐藏层
        for i in range(1, num_layers):
            layers.append(nn.Linear(hidden_dims[i-1], hidden_dims[i]))
            layers.append(nn.SELU())
            layers.append(nn.Dropout(dropout_rate))
        
        # 输出层
        layers.append(nn.Linear(hidden_dims[-1], 1))
        
        # 创建模型
        self.model = nn.Sequential(*layers)
        
        # 初始化权重
        self._init_weights()
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                # SELU激活函数推荐的初始化方法
                nn.init.kaiming_normal_(m.weight, nonlinearity='linear')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        return self.model(x)


class EnergyBasedLoss(nn.Module):
    def __init__(self, temperature=1.0, ml_coeff=1.0, l2_coeff=0.2):
        super().__init__()
        self.temperature = temperature
        self.ml_coeff = ml_coeff
        self.l2_coeff = l2_coeff

    def forward(self, energies, labels):
        """
        Args:
            energies: 模型输出的能量值 [batch_size, 1]
            labels: 二值标签 [batch_size]
        Returns:
            loss: 标量损失值
        """
        # 分离正样本和负样本
        pos_mask = labels.bool()
        neg_mask = ~pos_mask

        pos_energies = energies[pos_mask]
        neg_energies = energies[neg_mask]

        # 1. 对数配分函数 logZ（考虑所有样本）
        log_Z = torch.logsumexp(-energies.squeeze() / self.temperature, dim=0)

        # 2. 正样本的负对数似然损失
        pos_log_likelihood = -pos_energies.mean() / self.temperature - log_Z
        nll_loss = -pos_log_likelihood

        # 3. 对比散度损失（类似 contrastive divergence）
        contrastive_loss = 2 * (pos_energies.mean() - neg_energies.mean()) / self.temperature

        # 4. L2 正则化项（对正负样本分别正则化）
        l2_reg = self.l2_coeff * (pos_energies.pow(2).mean() + neg_energies.pow(2).mean())

        # 5. 总损失（结合最大似然和正则化）
        total_loss = self.ml_coeff * (nll_loss + contrastive_loss) + l2_reg

        return total_loss


def axis_angle_to_rotmat(axis_angle: torch.Tensor) -> torch.Tensor:
    """Rodrigues: axis_angle (N,3) with ||v||=angle → (N,3,3)."""
    angle = torch.linalg.norm(axis_angle, dim=-1, keepdim=True).clamp(min=1e-8)
    axis = axis_angle / angle
    x, y, z = axis.unbind(dim=-1)
    zeros = torch.zeros_like(x)
    K = torch.stack(
        [zeros, -z, y, z, zeros, -x, -y, x, zeros], dim=-1
    ).view(-1, 3, 3)
    eye = torch.eye(3, device=axis_angle.device, dtype=axis_angle.dtype).unsqueeze(0)
    ang = angle.unsqueeze(-1)
    return eye + torch.sin(ang) * K + (1.0 - torch.cos(ang)) * (K @ K)


def sample_perturbed_hardneg_feats(
    feats: torch.Tensor,
    labels: torch.Tensor,
    n_hard: int,
    pos_std: float = 0.008,
    angle_std_deg: float = 12.0,
    ee_std: float = 0.0,
) -> torch.Tensor:
    """Unverified SE(2) object-pose perturb (online fallback only).

    Preferred pipeline: offline collect with IK+collision check, keep only
    infeasible (T', g) as hard-negs. This online helper does NOT verify
    feasibility — do not treat its outputs as true hard-negs.

    Mid-pose DOF is (x, y, rz); grasp fixed; z / stable face kept.
    """
    del ee_std  # unused; grasp/jaw never changed
    bsz, _k, dim = feats.shape
    device = feats.device
    dtype = feats.dtype
    angle_std = float(np.deg2rad(angle_std_deg))
    rows = []
    for i in range(bsz):
        pos_idx = labels[i].nonzero(as_tuple=False).view(-1)
        if pos_idx.numel() == 0:
            rows.append(feats[i, :n_hard].clone())
            continue
        sel = pos_idx[torch.randint(pos_idx.numel(), (n_hard,), device=device)]
        base = feats[i, sel].clone()
        # SE(2): only x,y; keep z
        base[:, 0:2] = base[:, 0:2] + pos_std * torch.randn(
            n_hard, 2, device=device, dtype=dtype
        )
        # yaw about world z: R' = Rz(δ) @ R  (stable face preserved)
        r6 = base[:, 3:9]
        R = rotmat_6d_to_matrix(r6)
        ang = angle_std * torch.randn(n_hard, 1, device=device, dtype=dtype)
        axis_angle = torch.zeros(n_hard, 3, device=device, dtype=dtype)
        axis_angle[:, 2:3] = ang
        R_new = torch.bmm(axis_angle_to_rotmat(axis_angle), R)
        base[:, 3:9] = rotmat_to_6d(R_new)
        rows.append(base)
    return torch.stack(rows, dim=0)


class PairwiseRankingLoss(nn.Module):
    """Ranking-focused EBM 损失（默认损失）。

    只在同一个物体位姿的 grasp 组内比较能量，把每个正样本 grasp 的能量
    往下压、低于负样本 grasp 一个 margin：
        L_rank = mean softplus((E_pos - E_neg + margin) / temperature)
    负样本可来自：
      1) 组内标签负样本（同一物体姿态下的不可行 grasp 候选）
      2) 固定 grasp、扰动物体姿态得到的 hard neg（可选）
    不计算 log-partition 函数 Z；轻量 L2 anchor 防止能量发散。
    """
    def __init__(self, temperature=0.5, margin=1.0, lambda_reg=1e-4,
                 num_pairs_per_group=16, hard_neg_ratio=0.7):
        super().__init__()
        self.temperature = temperature
        self.margin = margin
        self.lambda_reg = lambda_reg
        self.num_pairs_per_group = num_pairs_per_group
        self.hard_neg_ratio = float(hard_neg_ratio)

    def forward(self, energies, labels, hard_neg_energies=None):
        """
        Args:
            energies: (B, K) 或 (B, K, 1)，每组（一个物体位姿）K 个 grasp 的能量
            labels:   (B, K) 二值标签，1=feasible，0=infeasible
            hard_neg_energies: optional (B, M) 扰动可行 grasp 得到的 hard-neg 能量
        """
        if energies.dim() == 3:
            energies = energies.squeeze(-1)
        batch_size, num_grasps = energies.shape
        n = self.num_pairs_per_group
        n_hard = int(round(n * self.hard_neg_ratio)) if hard_neg_energies is not None else 0
        n_hard = min(n_hard, n)
        n_pool = n - n_hard

        pair_losses = []
        reg_terms = [energies.pow(2).mean()]
        if hard_neg_energies is not None:
            reg_terms.append(hard_neg_energies.pow(2).mean())

        for i in range(batch_size):
            lbl = labels[i].bool()
            if not lbl.any():
                continue
            pos_e = energies[i][lbl]
            pool_neg = energies[i][~lbl]
            has_pool = pool_neg.numel() > 0
            if not has_pool and hard_neg_energies is None:
                continue

            n_h = n_hard if hard_neg_energies is not None else 0
            n_p = n_pool if has_pool else 0
            if n_h == 0 and n_p == 0:
                # only hard available, or only pool available
                if hard_neg_energies is not None:
                    n_h = n
                elif has_pool:
                    n_p = n
                else:
                    continue
            # If one source missing, give its quota to the other.
            if n_h > 0 and not has_pool:
                n_h = n
                n_p = 0
            if n_p > 0 and hard_neg_energies is None:
                n_p = n
                n_h = 0

            parts = []
            pi_all = pos_e[torch.randint(len(pos_e), (n_h + n_p,), device=energies.device)]
            cursor = 0
            if n_h > 0:
                h_e = hard_neg_energies[i]
                hi = h_e[torch.randint(len(h_e), (n_h,), device=energies.device)]
                pi = pi_all[cursor:cursor + n_h]
                cursor += n_h
                parts.append(F.softplus((pi - hi + self.margin) / self.temperature))
            if n_p > 0:
                ni = pool_neg[torch.randint(len(pool_neg), (n_p,), device=energies.device)]
                pi = pi_all[cursor:cursor + n_p]
                parts.append(F.softplus((pi - ni + self.margin) / self.temperature))
            pair_losses.append(torch.cat(parts).mean())

        if not pair_losses:
            return energies.sum() * 0.0

        l_rank = torch.stack(pair_losses).mean()
        l_reg = torch.stack(reg_terms).mean()
        return l_rank + self.lambda_reg * l_reg


def ranking_metrics(energies: np.ndarray, labels: np.ndarray,
                     topk_list=(1, 5, 10, 20)) -> dict:
    """计算组内排序指标：top-k 命中率和 MRR。

    Args:
        energies: (num_items, n_grasps)
        labels:   (num_items, n_grasps) 二值标签
    """
    results = {}
    num_items = energies.shape[0]
    valid = labels.any(axis=1)
    if not valid.any():
        for k in topk_list:
            results[f"top{k}_positive_rate"] = float("nan")
        results["mrr"] = float("nan")
        return results

    e_valid = energies[valid]
    l_valid = labels[valid].astype(bool)
    order = np.argsort(e_valid, axis=1)  # 能量越低排名越靠前

    for k in topk_list:
        top_k_idx = order[:, :k]
        hits = np.take_along_axis(l_valid, top_k_idx, axis=1).any(axis=1)
        results[f"top{k}_positive_rate"] = float(hits.mean())

    ranks = np.argsort(order, axis=1)  # rank[i, g] = grasp g 在物体位姿 i 中的排名(0-indexed)
    first_pos_rank = np.where(l_valid, ranks, ranks.shape[1]).min(axis=1)
    results["mrr"] = float(np.mean(1.0 / (first_pos_rank + 1)))
    results["num_valid_items"] = int(valid.sum())
    results["num_items"] = int(num_items)
    return results


class BalancedBatchSampler(torch.utils.data.Sampler):
    def __init__(self, dataset, batch_size):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        
        # 获取所有标签
        self.labels = torch.tensor([sample[1].item() for sample in dataset])
        
        # 计算数据集中的实际正样本比例
        self.actual_pos_ratio = float(torch.sum(self.labels == 1)) / len(self.labels)
        
        # 使用实际正样本比例来确定每个batch中的正样本数量
        self.pos_samples_per_batch = int(batch_size * self.actual_pos_ratio)
        self.neg_samples_per_batch = batch_size - self.pos_samples_per_batch
        
        # 分离正负样本的索引
        self.pos_indices = torch.where(self.labels == 1)[0]
        self.neg_indices = torch.where(self.labels == 0)[0]
        
        # 确保所有索引都是长整型
        self.pos_indices = self.pos_indices.long()
        self.neg_indices = self.neg_indices.long()
        
        # 打印采样器信息
        print(f"\n采样器信息:")
        print(f"数据集大小: {len(dataset)}")
        print(f"正样本数量: {len(self.pos_indices)}")
        print(f"负样本数量: {len(self.neg_indices)}")
        print(f"实际正样本比例: {self.actual_pos_ratio:.3f}")
        print(f"每个batch中的正样本数量: {self.pos_samples_per_batch}")
        print(f"每个batch中的负样本数量: {self.neg_samples_per_batch}")
        
        # 计算能够构建的完整batch数量
        self.num_batches = min(
            len(self.pos_indices) // self.pos_samples_per_batch,
            len(self.neg_indices) // self.neg_samples_per_batch
        )
        
        # 添加数据量检查
        if len(self.pos_indices) == 0 or len(self.neg_indices) == 0:
            raise RuntimeError("正样本或负样本数量为0, 无法进行平衡采样")
            
        # 使用replacement来处理样本不足的情况
        self.use_replacement = (len(self.pos_indices) < self.pos_samples_per_batch or 
                              len(self.neg_indices) < self.neg_samples_per_batch)
    
    def __iter__(self):
        # 根据是否需要replacement选择不同的采样策略
        if self.use_replacement:
            for _ in range(self.num_batches):
                # 有放回采样
                batch_pos = self.pos_indices[torch.randint(len(self.pos_indices), 
                          (self.pos_samples_per_batch,))]
                batch_neg = self.neg_indices[torch.randint(len(self.neg_indices), 
                          (self.neg_samples_per_batch,))]
                
                # 合并并打乱
                batch_indices = torch.cat([batch_pos, batch_neg])
                batch_indices = batch_indices[torch.randperm(len(batch_indices))]
                
                yield batch_indices
        else:
            # 无放回采样
            pos_indices = self.pos_indices[torch.randperm(len(self.pos_indices))]
            neg_indices = self.neg_indices[torch.randperm(len(self.neg_indices))]
            
            for i in range(self.num_batches):
                batch_pos = pos_indices[i * self.pos_samples_per_batch : 
                                      (i + 1) * self.pos_samples_per_batch]
                batch_neg = neg_indices[i * self.neg_samples_per_batch : 
                                      (i + 1) * self.neg_samples_per_batch]
                
                batch_indices = torch.cat([batch_pos, batch_neg])
                batch_indices = batch_indices[torch.randperm(len(batch_indices))]
                
                yield batch_indices
    
    def __len__(self):
        return self.num_batches


def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler,
                device, num_epochs, save_path, early_stop_patience=50):
    model.to(device)
    best_val_metric = 0
    patience_counter = 0
    best_threshold = 0  # 初始化最佳阈值
    
    for epoch in range(num_epochs):
        # 训练阶段
        model.train()
        epoch_loss = 0.0
        train_energies_list = []
        train_labels_list = []
        batch_count = 0
        
        train_loop = tqdm(train_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Train]')
        for inputs, labels in train_loop:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            energies = model(inputs)
            loss = criterion(energies, labels)
            
            loss.backward()
            optimizer.step()
            
            current_loss = loss.item()  # 保存当前loss值
            epoch_loss += current_loss
            batch_count += 1
            
            # 收集训练数据时立即转为numpy并释放tensor
            train_energies_list.append(energies.detach().cpu().numpy())
            train_labels_list.append(labels.cpu().numpy())
            
            # 及时清理GPU内存
            del energies, loss, inputs, labels
            
            train_loop.set_postfix({'loss': current_loss})
        
        # 计算训练指标
        train_energies = np.concatenate(train_energies_list)
        train_labels = np.concatenate(train_labels_list)
        train_metrics = calculate_metrics(train_energies, train_labels)
        avg_train_loss = epoch_loss / batch_count

        # 验证阶段
        model.eval()
        val_loss = 0.0
        val_energies_list = []
        val_labels_list = []
        
        val_loop = tqdm(val_loader, desc=f'Epoch {epoch+1}/{num_epochs} [Val]')
        with torch.no_grad():
            for val_inputs, val_labels in val_loop:
                val_inputs = val_inputs.to(device)
                val_labels = val_labels.to(device)
                val_energies = model(val_inputs)
                current_val_loss = criterion(val_energies, val_labels).item()
                val_loss += current_val_loss
                
                # 收集验证数据时立即转为numpy并释放tensor
                val_energies_list.append(val_energies.cpu().numpy())
                val_labels_list.append(val_labels.cpu().numpy())
                
                # 及时清理GPU内存
                del val_energies, val_inputs, val_labels
                
                val_loop.set_postfix({'loss': current_val_loss})
        
        # 计算验证指标
        val_energies = np.concatenate(val_energies_list)
        val_labels = np.concatenate(val_labels_list)
        val_metrics = calculate_metrics(val_energies, val_labels)
        avg_val_loss = val_loss / len(val_loader)

        # 更新学习率调度器
        scheduler.step(avg_val_loss)
        
        # 记录详细指标到wandb
        wandb.log({
            # 基础训练指标
            "epoch": epoch,
            "train/loss": avg_train_loss,
            "val/loss": avg_val_loss,
            "learning_rate": optimizer.param_groups[0]['lr'],
            
            # 训练集详细指标
            "train/accuracy": train_metrics['accuracy'],
            "train/precision": train_metrics['precision'],
            "train/recall": train_metrics['recall'],
            "train/f1": train_metrics['f1'],
            "train/auc": train_metrics['auc'],
            "train/pos_energy_mean": train_metrics['pos_energy_mean'],
            "train/pos_energy_std": train_metrics['pos_energy_std'],
            "train/neg_energy_mean": train_metrics['neg_energy_mean'],
            "train/neg_energy_std": train_metrics['neg_energy_std'],
            "train/energy_gap": train_metrics['energy_gap'],
            "train/optimal_threshold": train_metrics['optimal_threshold'],
            
            # 验证集详细指标
            "val/accuracy": val_metrics['accuracy'],
            "val/precision": val_metrics['precision'],
            "val/recall": val_metrics['recall'],
            "val/f1": val_metrics['f1'],
            "val/auc": val_metrics['auc'],
            "val/pos_energy_mean": val_metrics['pos_energy_mean'],
            "val/pos_energy_std": val_metrics['pos_energy_std'],
            "val/neg_energy_mean": val_metrics['neg_energy_mean'],
            "val/neg_energy_std": val_metrics['neg_energy_std'],
            "val/energy_gap": val_metrics['energy_gap'],
            "val/optimal_threshold": val_metrics['optimal_threshold']
        })

        # 打印当前epoch的主要指标
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {avg_train_loss:.4f}, Recall:{train_metrics['recall']:.4f}, Precision:{train_metrics['precision']:.4f},"
              f" F1: {train_metrics['f1']:.4f}, AUC: {train_metrics['auc']:.4f}")
        print(f"Val Loss: {avg_val_loss:.4f}, Recall:{val_metrics['recall']:.4f}, Precision:{val_metrics['precision']:.4f},"
              f" F1: {val_metrics['f1']:.4f}, AUC: {val_metrics['auc']:.4f}")
        print(f"Energy Gap - Train: {train_metrics['energy_gap']:.4f}, Val: {val_metrics['energy_gap']:.4f}")
        print(f"Optimal Threshold - Train: {train_metrics['optimal_threshold']:.4f}, Val: {val_metrics['optimal_threshold']:.4f}")

        # 验证阶段后的早停检查
        if val_metrics['f1'] > best_val_metric:  # 使用F1分数作为早停标准
            best_val_metric = val_metrics['f1']
            best_threshold = val_metrics['optimal_threshold']  # 保存最佳阈值
            patience_counter = 0
            
            # 保存模型和验证集确定的最佳阈值
            save_info = {
                'model_state_dict': model.state_dict(),
                'best_val_metric': best_val_metric,
                'epoch': epoch,
                'optimal_threshold': best_threshold,  # 保存验证集确定的最佳阈值
                'val_metrics': val_metrics,  # 保存完整的验证集指标
                'train_metrics': train_metrics  # 保存完整的训练集指标(可选)
            }
            print(f"\n保存最佳模型 - 验证集F1: {best_val_metric:.4f}, 最佳阈值: {best_threshold:.4f}")
            torch.save(save_info, save_path)
            
            # 额外分析：使用验证集阈值在训练集上的表现
            train_with_val_threshold = calculate_metrics_with_fixed_threshold(
                train_energies, train_labels, best_threshold)
            print(f"使用验证集阈值在训练集上的F1: {train_with_val_threshold['f1']:.4f}")
            
            # 记录到wandb
            wandb.log({
                "val/best_val_f1": best_val_metric,
                "val/best_threshold": best_threshold,
                "train/train_f1_with_val_threshold": train_with_val_threshold['f1']
            })
        else:
            patience_counter += 1
            
        if patience_counter >= early_stop_patience:
            print(f"\n早停: 验证集F1分数 {early_stop_patience} 个epoch没有改善")
            break

        # 清理内存
        del train_energies_list, train_labels_list, train_energies, train_labels
        del val_energies_list, val_labels_list, val_energies, val_labels
        gc.collect()
        torch.cuda.empty_cache()
    
    # 训练结束后，加载最佳模型并返回
    best_model_info = torch.load(save_path)
    model.load_state_dict(best_model_info['model_state_dict'])
    print(f"\n训练完成 - 加载最佳模型(Epoch {best_model_info['epoch']})")
    print(f"最佳验证集F1: {best_model_info['best_val_metric']:.4f}")
    print(f"最佳阈值: {best_model_info['optimal_threshold']:.4f}")
    
    return model, best_model_info['optimal_threshold']


def _run_grouped_epoch(model, loader, criterion, device, optimizer=None):
    """跑一遍 grouped (B, K, feat_dim) 数据。optimizer 非 None 时训练，否则只评估。

    训练时若 criterion.use_perturb_hardneg=True，则对可行 grasp 做扰动采样 hard neg。
    验证/测试只用候选池标签，不加扰动（指标仍基于真实 feasible 集合）。
    """
    train_mode = optimizer is not None
    model.train() if train_mode else model.eval()
    use_pert = bool(getattr(criterion, "use_perturb_hardneg", False)) and train_mode

    total_loss, batch_count = 0.0, 0
    energies_list, labels_list = [], []

    loop = tqdm(loader, desc="[Train]" if train_mode else "[Val]")
    ctx = torch.enable_grad() if train_mode else torch.no_grad()
    with ctx:
        for feats, labels in loop:
            feats = feats.to(device)     # (B, K, feat_dim)
            labels = labels.to(device)   # (B, K)
            b, k, d = feats.shape

            if train_mode:
                optimizer.zero_grad()

            energies = model(feats.view(b * k, d)).view(b, k)
            hard_e = None
            if use_pert:
                n_hard = int(getattr(criterion, "n_hard_neg_per_group", 16))
                hard_feats = sample_perturbed_hardneg_feats(
                    feats,
                    labels,
                    n_hard=n_hard,
                    pos_std=float(getattr(criterion, "pert_pos_std", 0.008)),
                    angle_std_deg=float(getattr(criterion, "pert_angle_deg", 12.0)),
                    ee_std=0.0,  # jaw never perturbed
                )
                hard_e = model(hard_feats.reshape(b * n_hard, d)).view(b, n_hard)
            loss = criterion(energies, labels, hard_neg_energies=hard_e)

            if train_mode:
                loss.backward()
                optimizer.step()

            total_loss += loss.item()
            batch_count += 1
            energies_list.append(energies.detach().cpu().numpy())
            labels_list.append(labels.cpu().numpy())
            loop.set_postfix({"loss": loss.item()})

    energies_all = np.concatenate(energies_list, axis=0)
    labels_all = np.concatenate(labels_list, axis=0)
    avg_loss = total_loss / max(batch_count, 1)
    return avg_loss, energies_all, labels_all


def train_model_ranking(model, train_loader, val_loader, criterion, optimizer,
                        scheduler, device, num_epochs, save_path,
                        early_stop_patience=20, topk_list=(1, 5, 10, 20),
                        monitor="top5_positive_rate"):
    """Ranking-focused 训练循环：不依赖分类阈值/F1，用 top-k / MRR 早停与选模型。"""
    model.to(device)
    best_val_metric = -float("inf")
    patience_counter = 0

    for epoch in range(num_epochs):
        train_loss, train_e, train_l = _run_grouped_epoch(
            model, train_loader, criterion, device, optimizer=optimizer)
        train_metrics = ranking_metrics(train_e, train_l, topk_list)

        val_loss, val_e, val_l = _run_grouped_epoch(
            model, val_loader, criterion, device, optimizer=None)
        val_metrics = ranking_metrics(val_e, val_l, topk_list)

        scheduler.step(val_loss)

        top_str = " ".join(f"Top{k}={val_metrics[f'top{k}_positive_rate']:.3f}"
                            for k in topk_list)
        print(f"\nEpoch {epoch+1}/{num_epochs}")
        print(f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        print(f"Val {top_str} | MRR={val_metrics['mrr']:.3f}")

        monitor_val = val_metrics[monitor]
        if monitor_val > best_val_metric:
            best_val_metric = monitor_val
            patience_counter = 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "best_val_metric": best_val_metric,
                "epoch": epoch,
                "val_metrics": val_metrics,
                "train_metrics": train_metrics,
                "loss_type": "ranking",
                "hardneg": {
                    "use_perturb_hardneg": bool(
                        getattr(criterion, "use_perturb_hardneg", False)
                    ),
                    "hard_neg_ratio": float(
                        getattr(criterion, "hard_neg_ratio", 0.0)
                    ),
                    "n_hard_neg_per_group": int(
                        getattr(criterion, "n_hard_neg_per_group", 0)
                    ),
                    "pert_pos_std": float(
                        getattr(criterion, "pert_pos_std", 0.0)
                    ),
                    "pert_angle_deg": float(
                        getattr(criterion, "pert_angle_deg", 0.0)
                    ),
                    "pert_ee_std": float(
                        getattr(criterion, "pert_ee_std", 0.0)
                    ),
                },
            }, save_path)
            print(f"\n保存最佳模型 - 验证集 {monitor}: {best_val_metric:.4f}")
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            print(f"\n早停: 验证集 {monitor} {early_stop_patience} 个 epoch 没有改善")
            break

    best_model_info = torch.load(save_path, weights_only=False)
    model.load_state_dict(best_model_info["model_state_dict"])
    print(f"\n训练完成 - 加载最佳模型(Epoch {best_model_info['epoch']})")
    print(f"最佳验证集 {monitor}: {best_model_info['best_val_metric']:.4f}")
    return model


def evaluate_model_ranking(model, test_loader, device, args, topk_list=(1, 5, 10, 20)):
    """Ranking 模式下的测试集评估：只报告 top-k / MRR，不做分类阈值评估。"""
    checkpoint = torch.load(args.model_save_path, weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device).eval()

    _, test_e, test_l = _run_grouped_epoch(
        model, test_loader, PairwiseRankingLoss(
            temperature=args.temperature, margin=args.margin,
            lambda_reg=args.lambda_reg, num_pairs_per_group=args.num_pairs_per_group,
        ).to(device),
        device, optimizer=None)
    metrics = ranking_metrics(test_e, test_l, topk_list)

    print("\n=== Ranking 测试集指标 ===")
    for k in topk_list:
        print(f"  Top-{k:2d} positive rate : {metrics[f'top{k}_positive_rate']:.4f}")
    print(f"  MRR : {metrics['mrr']:.4f}")
    return metrics


def calculate_metrics_with_fixed_threshold(energies, labels, threshold):
    """使用固定阈值计算评估指标"""
    # 确保输入是连续的numpy数组
    energies = np.ascontiguousarray(energies).flatten()
    labels = np.ascontiguousarray(labels).flatten()
    
    # 使用固定阈值进行预测
    predictions = (energies <= threshold)
    
    # 计算指标
    tp = np.sum((predictions == 1) & (labels == 1))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    tn = np.sum((predictions == 0) & (labels == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = (tp + tn) / len(labels)
    
    return {
        'threshold': threshold,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1
    }


def calculate_metrics(energies, labels):
    """计算评估指标并找到最佳阈值"""
    # 确保输入是连续的numpy数组
    energies = np.ascontiguousarray(energies).flatten()
    labels = np.ascontiguousarray(labels).flatten()
    
    # 分离正负样本能量
    pos_mask = (labels == 1)
    neg_mask = (labels == 0)
    pos_energies = energies[pos_mask]
    neg_energies = energies[neg_mask]
    
    # 计算能量统计量
    pos_energy_mean = np.mean(pos_energies) if len(pos_energies) > 0 else 0
    pos_energy_std = np.std(pos_energies) if len(pos_energies) > 0 else 0
    neg_energy_mean = np.mean(neg_energies) if len(neg_energies) > 0 else 0
    neg_energy_std = np.std(neg_energies) if len(neg_energies) > 0 else 0
    energy_gap = neg_energy_mean - pos_energy_mean
    
    # 计算ROC曲线和AUC
    fpr, tpr, thresholds = roc_curve(labels, -energies)  # 注意这里用-energies，因为能量越低越可能是正样本
    roc_auc = auc(fpr, tpr)
    
    # 找到最佳阈值（使F1分数最大化）
    precisions, recalls, thresholds_pr = precision_recall_curve(labels, -energies)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    best_idx = np.argmax(f1_scores)
    best_threshold = -thresholds_pr[best_idx] if best_idx < len(thresholds_pr) else 0
    
    # 使用最佳阈值计算预测结果
    predictions = (energies <= best_threshold)
    
    # 计算混淆矩阵
    tp = np.sum((predictions == 1) & (labels == 1))
    fp = np.sum((predictions == 1) & (labels == 0))
    fn = np.sum((predictions == 0) & (labels == 1))
    tn = np.sum((predictions == 0) & (labels == 0))
    
    # 计算各种指标
    accuracy = (tp + tn) / len(labels)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': roc_auc,
        'pos_energy_mean': pos_energy_mean,
        'pos_energy_std': pos_energy_std,
        'neg_energy_mean': neg_energy_mean,
        'neg_energy_std': neg_energy_std,
        'energy_gap': energy_gap,
        'optimal_threshold': best_threshold
    }


def plot_energy_distribution(energies, labels, threshold, save_path):
    """
    绘制正负样本的能量分布图（高斯分布）
    
    Args:
        energies: 能量值数组
        labels: 标签数组 (1=正样本/可行, 0=负样本/不可行)
        threshold: 分类阈值
        save_path: 保存路径
    """
    from scipy.stats import norm
    
    pos_energies = energies[labels == 1]
    neg_energies = energies[labels == 0]
    
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # 计算均值和标准差
    neg_mean = neg_energies.mean()
    neg_std = neg_energies.std()
    pos_mean = pos_energies.mean()
    pos_std = pos_energies.std()
    
    # 生成高斯分布曲线的 y 值
    pos_y_range = np.linspace(min(pos_energies.min(), threshold - 3*max(neg_std, pos_std)), 
                          max(pos_energies.max(), threshold + 3*max(neg_std, pos_std)), 500)

    neg_y_range = np.linspace(min(neg_energies.min(), threshold - 3*max(neg_std, pos_std)), 
                        max(neg_energies.max(), threshold + 3*max(neg_std, pos_std)), 500)                      
    
    # 计算高斯分布的概率密度
    neg_pdf = norm.pdf(neg_y_range, neg_mean, neg_std)
    pos_pdf = norm.pdf(pos_y_range, pos_mean, pos_std)
    
    # 归一化到合适的宽度（让曲线在 x 轴上占据合理的空间）
    scale_factor = 0.4  # 控制曲线宽度
    neg_pdf_scaled = neg_pdf / neg_pdf.max() * scale_factor
    pos_pdf_scaled = pos_pdf / pos_pdf.max() * scale_factor
    
    # 绘制高斯分布曲线（Infeasible 在左侧，x=0）
    ax.fill_betweenx(neg_y_range, 0 - neg_pdf_scaled, 0, alpha=0.5, color='red', 
                     label=f'Infeasible (n={len(neg_energies)})')
    ax.plot(0 - neg_pdf_scaled, neg_y_range, color='darkred', linewidth=2)
    
    # 绘制高斯分布曲线（Feasible 在右侧，x=1）
    ax.fill_betweenx(pos_y_range, 1, 1 - pos_pdf_scaled, alpha=0.5, color='blue', 
                     label=f'Feasible (n={len(pos_energies)})')
    ax.plot(1 - pos_pdf_scaled, pos_y_range, color='darkblue', linewidth=2)
    
    # 绘制均值线
    ax.hlines(neg_mean, -0.5, 0.5, colors='darkred', linewidth=3, 
              linestyles='--', label=f'Infeasible μ={neg_mean:.4f}')
    ax.hlines(pos_mean, 0.5, 1.5, colors='darkblue', linewidth=3, 
              linestyles='--', label=f'Feasible μ={pos_mean:.4f}')
    
    # 绘制 ±1σ 范围
    ax.hlines([neg_mean - 3*neg_std, neg_mean + 3*neg_std], -0.5, 0.5, 
              colors='darkred', linewidth=1, linestyles=':', alpha=0.5)
    ax.hlines([pos_mean - 3*pos_std, pos_mean + 3*pos_std], 0.5, 1.5, 
              colors='darkblue', linewidth=1, linestyles=':', alpha=0.5)
    
    # 绘制阈值线
    ax.axhline(threshold, color='blue', linestyle='-', linewidth=1.5, 
               label=f'Threshold={threshold:.4f}', zorder=10)
    
    # 设置 x 轴
    ax.set_xticks([0, 1])
    ax.set_xticklabels(['Infeasible', 'Feasible'], fontsize=18, fontweight='bold')
    ax.set_xlim(-0.6, 1.6)
    
    # 设置 y 轴
    ax.set_ylabel('Energy', fontsize=18, fontweight='bold')
    ax.tick_params(axis='y', labelsize=16)  # 设置y轴刻度字体大小
    ax.set_title('Energy Distribution by Feasibility (3σ)', fontsize=18, fontweight='bold')
    
    
    ax.legend(fontsize=15, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"能量分布图已保存到: {save_path}")
    plt.close()


def evaluate_model(model, test_loader, device, args):
    """评估模型性能"""
    # 加载保存的模型信息
    checkpoint = torch.load(args.model_save_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    val_threshold = checkpoint['optimal_threshold']  # 获取验证集确定的最佳阈值
    
    print(f"加载模型 - 最佳F1: {checkpoint['best_val_metric']:.4f}, Epoch: {checkpoint['epoch']}")
    print(f"使用验证集确定的最佳阈值: {val_threshold:.4f}")
    
    model = model.to(device)
    model.eval()
    test_energies = []
    test_labels = []
    
    # 收集所有预测结果
    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="评估模型"):
            inputs = inputs.to(device)
            energies = model(inputs).cpu().numpy().flatten()
            test_energies.extend(energies)
            test_labels.extend(labels.numpy().flatten())
    
    test_energies = np.array(test_energies)
    test_labels = np.array(test_labels)
    
    # 使用验证集阈值评估测试集
    test_metrics_with_val_threshold = calculate_metrics_with_fixed_threshold(
        test_energies, test_labels, val_threshold)
    
    print("\n=== 使用验证集阈值评估测试集 ===")
    print(f"阈值: {val_threshold:.4f}")
    print(f"Accuracy: {test_metrics_with_val_threshold['accuracy']:.4f}")
    print(f"Precision: {test_metrics_with_val_threshold['precision']:.4f}")
    print(f"Recall: {test_metrics_with_val_threshold['recall']:.4f}")
    print(f"F1 Score: {test_metrics_with_val_threshold['f1']:.4f}")
    
    # 仅供参考：计算测试集自身的最佳阈值和性能
    test_metrics = calculate_metrics(test_energies, test_labels)
    
    print("\n=== 测试集自身的最佳阈值(仅供参考) ===")
    print(f"最佳阈值: {test_metrics['optimal_threshold']:.4f}")
    print(f"Accuracy: {test_metrics['accuracy']:.4f}")
    print(f"Precision: {test_metrics['precision']:.4f}")
    print(f"Recall: {test_metrics['recall']:.4f}")
    print(f"F1 Score: {test_metrics['f1']:.4f}")
    print(f"AUC: {test_metrics['auc']:.4f}")
    
    # 绘制能量分布图
    print("\n=== 绘制能量分布图 ===")
    save_dir = os.path.dirname(args.model_save_path)
    energy_dist_path = os.path.join(save_dir, f'energy_distribution_{args.obj_name}.png')
    plot_energy_distribution(test_energies, test_labels, val_threshold, energy_dist_path)
    
    return test_metrics_with_val_threshold


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    

def get_id_regex(file_path):
    match = re.search(r'_(\d+)\.pickle$', file_path)
    if match:
        return int(match.group(1))
    return None


def load_raw_data(data_paths, ratio=0.5, data_range=None):
    """加载多个数据集并合并（使用numpy优化）"""
    all_raw_data = []
    data_path_list = _normalize_path_arg(data_paths).split(',')
    grasp_candidiate_num = 0
    
    for index, data_path in enumerate(data_path_list):
        if index != 0:
            grasp_candidiate = get_id_regex(data_path_list[index-1])
            grasp_candidiate_num += grasp_candidiate
            
        with open(data_path, 'rb') as f:
            raw_data = pickle.load(f)

            if data_range is not None:
                raw_data = raw_data[:data_range]
                print(f"加载数据: 数据总量 {len(raw_data)}")

            all_raw_data.extend(raw_data)
            print(f"从 {os.path.basename(data_path)} 加载了 {len(raw_data)} 个样本")
            
            # 及时清理内存
            del raw_data
            gc.collect()
    
    print(f"合并后总数据量: {len(all_raw_data)}")
    return all_raw_data
    

def split_data_indices(total_size, train_split, val_split):
    """划分数据集索引"""
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size
    
    indices = list(range(total_size))
    random.shuffle(indices)
    
    return {
        'train': indices[:train_size],
        'val': indices[train_size:train_size+val_size],
        'test': indices[train_size+val_size:]
    }


def create_datasets(raw_data, indices, args):
    # 创建训练集
    train_dataset = EnergyModelDataset(
        [raw_data[i] for i in indices['train']],
        args.grasp_data_path,
        use_6d_rotation=args.use_6d_rotation,
    )

    # 创建验证集和测试集
    val_dataset = EnergyModelDataset(
        [raw_data[i] for i in indices['val']],
        args.grasp_data_path,
        use_6d_rotation=args.use_6d_rotation,
    )
    
    test_dataset = EnergyModelDataset(
        [raw_data[i] for i in indices['test']],
        args.grasp_data_path,
        use_6d_rotation=args.use_6d_rotation,
    )
    
    return train_dataset, val_dataset, test_dataset


def create_data_loaders(train_dataset, val_dataset, test_dataset, args):
    """创建数据加载器（分类式 EnergyBasedLoss 用，跨物体位姿混合采样）"""
    train_sampler = BalancedBatchSampler(train_dataset, args.batch_size)
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,  # 添加这个参数
        prefetch_factor=2  # 添加这个参数
    )
    
    # 验证和测试加载器类似修改
    val_loader = DataLoader(
        val_dataset, 
        shuffle=False,
        batch_size=args.batch_size * 2,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=args.batch_size * 2,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2
    )
    
    return train_loader, val_loader, test_loader


def create_grouped_data_loaders(train_dataset, val_dataset, test_dataset, args):
    """创建按物体位姿分组的数据加载器（PairwiseRankingLoss 用）。

    batch 维度是"物体位姿组"的数量（args.group_batch_size），每组内含
    该位姿的全部 grasp，供 ranking loss 在组内采样正负样本对。
    """
    grouped_train = GroupedEnergyDataset(train_dataset)
    grouped_val = GroupedEnergyDataset(val_dataset)
    grouped_test = GroupedEnergyDataset(test_dataset)

    train_loader = DataLoader(
        grouped_train, shuffle=True, batch_size=args.group_batch_size,
        num_workers=args.num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        grouped_val, shuffle=False, batch_size=args.group_batch_size,
        num_workers=args.num_workers, pin_memory=True,
    )
    test_loader = DataLoader(
        grouped_test, shuffle=False, batch_size=args.group_batch_size,
        num_workers=args.num_workers, pin_memory=True,
    )
    return train_loader, val_loader, test_loader


def calculate_input_dim(args):
    """根据参数计算输入维度"""
    # 抓取位姿: pos(3) + rot_6d(6) + ee_value(1) = 10维
    grasp_pose_dim = 10
    
    # 计算物体位姿维度
    if args.use_6d_rotation:
        pose_dim = 9  # pos(3) + rot_6d(6)
    else:
        pose_dim = 7  # pos(3) + quaternion(4) [兼容旧版本]
    
    # EnergyModelDataset只使用单个物体位姿，不是两个位姿对
    return pose_dim + grasp_pose_dim  # 9 + 10 = 19维


def setup_training(args):
    """设置模型、损失函数、优化器等训练组件"""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 自动计算输入维度
    input_dim = calculate_input_dim(args)
    print(f"计算得到的输入维度: {input_dim}")
    
    model = GraspEnergyNetwork(
        input_dim=input_dim,
        hidden_dims=args.hidden_dims,
        num_layers=args.num_layers,
        dropout_rate=args.dropout_rate
    )
    
    # 初始化损失函数
    if args.loss_type == "ranking":
        criterion = PairwiseRankingLoss(
            temperature=args.temperature, margin=args.margin,
            lambda_reg=args.lambda_reg, num_pairs_per_group=args.num_pairs_per_group,
            hard_neg_ratio=getattr(args, "hard_neg_ratio", 0.7),
        )
        criterion.use_perturb_hardneg = bool(
            getattr(args, "use_perturb_hardneg", True)
        )
        criterion.n_hard_neg_per_group = int(
            getattr(args, "n_hard_neg_per_group", 16)
        )
        criterion.pert_pos_std = float(getattr(args, "pert_pos_std", 0.008))
        criterion.pert_angle_deg = float(getattr(args, "pert_angle_deg", 12.0))
        criterion.pert_ee_std = 0.0  # jaw never perturbed
        if criterion.use_perturb_hardneg:
            print(
                f"[hard-neg] perturb OBJECT pose, fix grasp: ratio={criterion.hard_neg_ratio} "
                f"n_hard={criterion.n_hard_neg_per_group} "
                f"obj_pos_std={criterion.pert_pos_std} "
                f"obj_angle_deg={criterion.pert_angle_deg}"
            )
    else:
        criterion = EnergyBasedLoss(temperature=args.temperature)
    
    # 初始化优化器
    optimizer = optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay
    )
    
    # 初始化学习率调度器
    # ranking 模式跟踪 val_loss（越小越好）；分类模式沿用原有 F1（越大越好）
    scheduler_mode = 'min' if args.loss_type == 'ranking' else 'max'
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode=scheduler_mode,
        factor=args.lr_factor,
        patience=args.lr_patience,
        min_lr=args.min_lr
    )
    
    return model, criterion, optimizer, scheduler, device


def parse_args():
    parser = argparse.ArgumentParser(description='Energy-based Grasp Model')
    
    # 数据相关参数
    parser.add_argument('--obj_name', type=str, default='big_screwer')
    parser.add_argument('--data_path', type=str, default=[r'/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/experiments/exp1-grasp_pose/grasp/SharedGraspNetwork_big_screwer_experiment_data_final_236_with_goal.pickle'])
    parser.add_argument('--grasp_data_path', type=str, default=[r'/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/experiments/exp1-grasp_pose/grasp/big_screwer_grasp_236.pickle'])
    parser.add_argument('--model_save_path', type=str,
                       default=r'/home/lqin/Desktop/wrs/wrs/HuGroup_Qin/Regrasp_generation_project/model_checkpoint/best_energy_base_model_big_screwer_2cons.pth')
    parser.add_argument('--train_split', type=float, default=0.7)
    parser.add_argument('--val_split', type=float, default=0.1)
    
    # 数据加载参数
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--pin_memory', type=bool, default=True)
    parser.add_argument('--data_range', type=int, default=20000, help='数据采样个数')
    parser.add_argument('--data_ratio', type=float, default=None, help='数据采样比例')
    
    # 旋转表示参数
    parser.add_argument('--use_6d_rotation', type=bool, default=True, help='使用6D旋转表示 (Zhou et al. 2019)')
    
    # 模型结构参数 - 更新为简化的MLP参数
    parser.add_argument('--input_dim', type=int, default=19, help='输入维度 (自动计算，此参数仅作参考)')
    parser.add_argument('--hidden_dims', nargs='+', type=int, default=[512, 512, 512])
    parser.add_argument('--num_layers', type=int, default=3)  # 替换num_res_blocks
    parser.add_argument('--dropout_rate', type=float, default=0.1)
    
    # 训练超参数
    parser.add_argument('--batch_size', type=int, default=1024)
    parser.add_argument('--num_epochs', type=int, default=100)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--weight_decay', type=float, default=1e-4)
    parser.add_argument('--early_stop_patience', type=int, default=20)
    
    # 损失函数参数
    parser.add_argument('--loss_type', type=str, default='ranking',
                        choices=['ranking', 'contrastive_nll'],
                        help="'ranking'（默认）：仅比较同一物体位姿内 grasp 的相对能量，"
                             "不计算 log-partition Z，不使用分类阈值。"
                             "'contrastive_nll'：旧的 NLL+对比散度+L2 分类式损失，"
                             "仅用于与旧结果对比。")
    parser.add_argument('--temperature', type=float, default=0.5)
    parser.add_argument('--margin', type=float, default=1.0,
                        help='ranking loss 的 margin（仅 loss_type=ranking 时生效）')
    parser.add_argument('--lambda_reg', type=float, default=1e-4,
                        help='ranking loss 的能量 L2 anchor 权重（不是分类阈值）')
    parser.add_argument('--num_pairs_per_group', type=int, default=16,
                        help='ranking loss 每个物体位姿组内采样的正负样本对数')
    parser.add_argument('--group_batch_size', type=int, default=32,
                        help='ranking loss 每个 batch 包含的物体位姿组数量')
    parser.add_argument('--use_perturb_hardneg', action='store_true', default=True,
                        help='对可行 grasp 做 SE(3)/jaw 扰动采样 hard neg（默认开）')
    parser.add_argument('--no_perturb_hardneg', action='store_true',
                        help='关闭扰动 hard neg，退回纯候选池随机负样本')
    parser.add_argument('--hard_neg_ratio', type=float, default=0.7,
                        help='每组 pair 中扰动 hard neg 的比例（其余用池内负样本）')
    parser.add_argument('--n_hard_neg_per_group', type=int, default=16,
                        help='每组每个 batch 生成的扰动 hard-neg 数量')
    parser.add_argument('--pert_pos_std', type=float, default=0.008,
                        help='扰动位移标准差（米）')
    parser.add_argument('--pert_angle_deg', type=float, default=12.0,
                        help='扰动旋转角标准差（度）')
    parser.add_argument('--pert_ee_std', type=float, default=0.0,
                        help='已禁用：hard-neg 不扰动 jaw/ee（始终为 0）')

    # 学习率调度器参数
    parser.add_argument('--lr_factor', type=float, default=0.5)
    parser.add_argument('--lr_patience', type=int, default=10)
    parser.add_argument('--min_lr', type=float, default=1e-6)
    
    # 其他参数
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--train_model', type=bool, default=True)
    parser.add_argument('--wandb_project', type=str, default='Mid_pose_generation')
    parser.add_argument('--wandb_name', type=str, default='energy_base_model_train_big_screwer_2cons')
    
    args = parser.parse_args()
    if getattr(args, "no_perturb_hardneg", False):
        args.use_perturb_hardneg = False

    return args


def main():
    # 解析参数并设置随机种子
    args = parse_args()
    set_seed(args.seed)
    
    # 加载原始数据
    raw_data = load_raw_data(args.data_path, args.data_ratio, args.data_range)
    indices = split_data_indices(len(raw_data), args.train_split, args.val_split)
    
    # 创建数据集
    train_dataset, val_dataset, test_dataset = create_datasets(raw_data, indices, args)
    
    # 及时清理原始数据
    del raw_data, indices
    gc.collect()
    
    # 创建数据加载器（ranking loss 需要按物体位姿分组，分类式 loss 用原有混合采样）
    if args.loss_type == "ranking":
        train_loader, val_loader, test_loader = create_grouped_data_loaders(
            train_dataset, val_dataset, test_dataset, args
        )
    else:
        train_loader, val_loader, test_loader = create_data_loaders(
            train_dataset, val_dataset, test_dataset, args
        )
    
    # 设置训练组件
    model, criterion, optimizer, scheduler, device = setup_training(args)
    
    if args.train_model:
        # 初始化wandb（requirements 扫描在部分环境会因 MetadataNotFound 崩溃）
        try:
            wandb.init(
                project=args.wandb_project,
                name=args.wandb_name,
                config=vars(args),
                settings=wandb.Settings(x_save_requirements=False),
            )
        except Exception as e:
            print(f"[WARNING] wandb.init failed ({e}); continuing without wandb.")
            os.environ["WANDB_MODE"] = "disabled"
            try:
                wandb.init(mode="disabled")
            except Exception:
                pass
        if args.loss_type == "ranking":
            train_model_ranking(
                model=model, train_loader=train_loader, val_loader=val_loader,
                criterion=criterion, optimizer=optimizer, scheduler=scheduler,
                device=device, num_epochs=args.num_epochs,
                save_path=args.model_save_path,
                early_stop_patience=args.early_stop_patience,
            )
            print("开始评估模型...")
            evaluate_model_ranking(model, test_loader, device, args)
        else:
            train_model(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                criterion=criterion,
                optimizer=optimizer,
                scheduler=scheduler,
                device=device,
                num_epochs=args.num_epochs,
                save_path=args.model_save_path,
                early_stop_patience=args.early_stop_patience
            )
            print("开始评估模型...")
            evaluate_model(model, test_loader, device, args)
    else:
        # 评估模型
        print("开始评估模型...")
        if args.loss_type == "ranking":
            evaluate_model_ranking(model, test_loader, device, args)
        else:
            evaluate_model(model, test_loader, device, args)


if __name__ == '__main__':
    main()
