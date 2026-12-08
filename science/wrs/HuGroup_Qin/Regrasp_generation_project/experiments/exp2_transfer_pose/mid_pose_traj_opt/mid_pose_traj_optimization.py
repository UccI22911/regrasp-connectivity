"""
并行重抓取轨迹规划器 (Parallel Regrasp Planner)
基于能量模型（EBM）的轨迹优化，使用 Langevin 动力学

核心思想：
1. 自适应搜索轨迹长度 N（从 N=1 开始递增）
2. 并行优化 batch_size 条轨迹（每条轨迹有不同的离散拓扑骨架）
3. 使用梯度下降 + Langevin 噪声优化连续参数 (x, y, theta)
4. 直到找到满足阈值的轨迹

作者: Assistant
日期: 2025-12-21
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import math
from tqdm import tqdm
from scipy.spatial.transform import Rotation as R

# WRS imports
sys.path.append("/home/lqin/Desktop/wrs")
import wrs.basis.robot_math as rm


# ============================================================================
# 辅助函数：6D 旋转表示转换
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


# ============================================================================
# 可微分的抓取连通性计算
# ============================================================================



def grasp_flink(ebm_model, a_pos, a_rotmat, b_pos, b_rotmat, grasp_list, device='cuda', use_ee_value=True):
    """
    计算给定两个位姿之间的抓取连通性（目标函数值）
    use_ee_value: True 时 19 维 (9+10)，False 时 18 维 (9+9)
    """
    n_grasps = len(grasp_list)
    grasp_features_list = []
    for grasp_pose in grasp_list:
        grasp_pos = grasp_pose.ac_pos
        grasp_rotmat_6d = rotmat_to_6d(torch.from_numpy(grasp_pose.ac_rotmat)).numpy()
        if use_ee_value:
            ee_value = np.array([grasp_pose.ee_values], dtype=np.float32)
            grasp_features = np.concatenate([grasp_pos, grasp_rotmat_6d, ee_value])
        else:
            grasp_features = np.concatenate([grasp_pos, grasp_rotmat_6d])
        grasp_features_list.append(grasp_features)
    grasp_features_tensor = torch.from_numpy(np.array(grasp_features_list).astype(np.float32)).to(device)

    # 构建物体特征：pos(3) + rot_6d(6) = 9维
    a_rotmat_6d = rotmat_to_6d(torch.from_numpy(a_rotmat)).numpy()
    b_rotmat_6d = rotmat_to_6d(torch.from_numpy(b_rotmat)).numpy()
    a_obj_features = np.concatenate([a_pos, a_rotmat_6d])
    b_obj_features = np.concatenate([b_pos, b_rotmat_6d])
    a_obj_tensor = torch.from_numpy(a_obj_features.astype(np.float32)).to(device)
    b_obj_tensor = torch.from_numpy(b_obj_features.astype(np.float32)).to(device)
    
    
    a_obj_expanded = a_obj_tensor.unsqueeze(0).expand(n_grasps, -1)
    b_obj_expanded = b_obj_tensor.unsqueeze(0).expand(n_grasps, -1)
    
    a_full_features = torch.cat([a_obj_expanded, grasp_features_tensor], dim=1)
    b_full_features = torch.cat([b_obj_expanded, grasp_features_tensor], dim=1)
    
    with torch.no_grad():
        a_energies = ebm_model(a_full_features)  # (n_grasps, 1)
        b_energies = ebm_model(b_full_features)  # (n_grasps, 1)

    # 计算目标函数 
    alpha_q = 1
    lme_joint = torch.logsumexp(-(a_energies + b_energies)/alpha_q, dim=0) #- math.log(n_grasps)
    quantity_loss = -lme_joint.item()  # 重叠抓取越多越好 → 越小

    return quantity_loss



# ============================================================================
# 并行重抓取规划器
# ============================================================================

class ParallelRegraspPlanner:
    """
    并行重抓取轨迹规划器
    
    使用"大规模并行轨迹系综"方法解决混合整数非线性规划(MINLP)问题：
    1. 离散约束：每个中间姿态必须处于 K 个稳定模态之一
    2. 连续优化：在选定模态后，物体可以在平面内连续变换 (x, y, theta)
    3. 自适应搜索：从 N=1 开始，逐步增加中间姿态数量，直到满足阈值
    """
    
    def __init__(self, ebm_model, shared_grasp_threshold, fs_reference_poses, grasp_list,
                 device='cuda', use_ee_value=True,
                 skeleton_mode='random', path_loss_mode='pairwise_sum'):
        """
        初始化规划器
        
        Args:
            ebm_model: 预训练的能量网络（GraspEnergyNetwork）
            fs_reference_poses: FSReferencePoses 对象，包含 K 个稳定模态
            grasp_list: 可行抓取列表
            device: 计算设备 ('cuda' 或 'cpu')
            skeleton_mode: 'random' | 'enumerate' (均匀覆盖全部 K^N mode sequences)
            path_loss_mode: 'pairwise_sum' (manuscript objective)
        """
        self.ebm_model = ebm_model
        self.ebm_model_shared_grasp_threshold = shared_grasp_threshold
        self.fs_reference_poses = fs_reference_poses
        self.grasp_list = grasp_list
        self.device = device
        assert skeleton_mode in ('random', 'enumerate'), skeleton_mode
        if path_loss_mode != 'pairwise_sum':
            raise ValueError('Only the manuscript pairwise_sum objective is supported')
        self.skeleton_mode = skeleton_mode
        self.path_loss_mode = path_loss_mode
        self.use_ee_value = use_ee_value
        
        # 提取稳定模态数量
        self.K = len(fs_reference_poses)
        
        # 预计算稳定模态的 4x4 变换矩阵
        self.stable_modes = self._precompute_stable_modes()
        
        print(f"ParallelRegraspPlanner 初始化完成:")
        print(f"  - 稳定模态数量: {self.K}")
        print(f"  - 抓取候选数量: {len(grasp_list)}")
        print(f"  - 计算设备: {device}")
    
    def _precompute_stable_modes(self):
        """
        预计算所有稳定模态的 4x4 齐次变换矩阵
        
        Returns:
            stable_modes: (K, 4, 4) numpy 数组
        """
        stable_modes = []
        for i in range(self.K):
            pos, rotmat = self.fs_reference_poses._poses[i]
            # 构建 4x4 齐次变换矩阵
            T = np.eye(4)
            T[:3, :3] = rotmat
            T[:3, 3] = pos
            stable_modes.append(T)
        
        return np.array(stable_modes)  # (K, 4, 4)
    
    def plan(self, T_init, T_goal, user_threshold, 
             max_steps=10, batch_size=2048, iterations=100, lr=0.01,
             workspace_bounds=None, noise_scale=0.02, verbose=True, debug_mode=False,
             update="langevin"):
        """
        执行并行规划，自适应搜索轨迹长度
        
        Args:
            T_init: (4, 4) 初始姿态的齐次变换矩阵
            T_goal: (4, 4) 目标姿态的齐次变换矩阵
            user_threshold: 用户定义的阈值，当最大连接值 < 阈值时停止搜索
            max_steps: 最大中间姿态数量
            batch_size: 并行优化的轨迹数量
            iterations: 每个 N 的优化迭代次数
            lr: 学习率
            workspace_bounds: 工作空间范围 [[x_min, x_max], [y_min, y_max], [theta_min, theta_max]]
            noise_scale: Langevin 噪声的初始尺度
            verbose: 是否打印详细信息
            debug_mode: 是否启用调试模式（输出更详细的信息）
            
        Returns:
            result: 字典，包含：
                - 'success': bool, 是否找到满足阈值的轨迹
                - 'N': int, 最终轨迹长度
                - 'trajectory': (N, 4, 4), 中间姿态矩阵（不含init/goal）
                - 'full_trajectory': (N+2, 4, 4), 完整轨迹（含init/goal）
                - 'connection_values': list, 每段连接值
                - 'max_connection': float, 瓶颈连接值
                - 'mean_connection': float, 平均连接值
                - 'stable_indices': (N,), 每个中间姿态的 stable mode 索引
                - 'planar_params': (N, 3), 每个中间姿态的 (x, y, theta)
                - 'optimization_history': dict, 优化过程记录
                - 'debug_info': dict (仅当 debug_mode=True), 调试信息
        """
        # 设置默认工作空间范围
        if workspace_bounds is None:
            workspace_bounds = [
                [-0.45, 0.45],     # x
                [0.1, 0.6],        # y
                [0, 2 * np.pi]     # theta
            ]
        
        # 转换 init 和 goal 为 9D 表示
        init_pose_9d = self._transform_to_9d(T_init)
        goal_pose_9d = self._transform_to_9d(T_goal)
        
        if verbose:
            print("\n" + "="*70)
            print("开始并行重抓取轨迹规划")
            print("="*70)
            print(f"阈值: {user_threshold:.4f}")
            print(f"最大步数: {max_steps}")
            print(f"批量大小: {batch_size}")
            print(f"优化迭代: {iterations}")
        
        # 自适应搜索轨迹长度
        for N in range(1, max_steps + 1):
            if verbose:
                print(f"\n{'─'*70}")
                print(f"尝试 N={N} 个中间姿态...")
                print(f"{'─'*70}")
            
            # 优化 N 步轨迹
            best_result = self._optimize_N_steps(
                init_pose_9d, goal_pose_9d, N,
                batch_size, iterations, lr,
                workspace_bounds, noise_scale, verbose, update,
            )

            # 检查轨迹是否满足阈值（使用 grasp_flink 逐段检查）
            mid_trajectory = best_result['best_mid_trajectory']  # (N, 4, 4)
            full_trajectory = [T_init] + [mid_trajectory[i] for i in range(N)] + [T_goal]  # N+2 个姿态
            
            # 逐段检查：对于 N+1 段，检查是否至少有一个 grasp 满足条件
            all_segments_valid = True
            segment_energies_debug = []  # 用于调试
            
            for i in range(len(full_trajectory) - 1):
                Ta, Tb = full_trajectory[i], full_trajectory[i+1]
                # 批量计算所有 grasp 的能量
                energies_sum = self._compute_segment_energies(Ta[:3, 3], Ta[:3, :3], 
                                                            Tb[:3, 3], Tb[:3, :3])  # (n_grasps,)
                
                # 收集调试信息
                if debug_mode:
                    segment_energies_debug.append({
                        'segment_idx': i,
                        'min': float(energies_sum.min()),
                        'max': float(energies_sum.max()),
                        'mean': float(energies_sum.mean()),
                        'median': float(np.median(energies_sum)),
                        'passed': bool((energies_sum < user_threshold).any()),
                        'num_passed': int((energies_sum < user_threshold).sum()),
                        'energies': energies_sum.copy()  # 保存完整能量数组
                    })
                
                # 检查是否至少有一个 grasp 满足条件
                segment_passed = (energies_sum < user_threshold).any()
                if not segment_passed:
                    all_segments_valid = False
                    if debug_mode:
                        # 找出最接近阈值的几个 grasp
                        sorted_indices = np.argsort(energies_sum)
                        top_k = min(5, len(sorted_indices))
                        segment_energies_debug[-1]['closest_grasps'] = [
                            {'grasp_idx': int(sorted_indices[j]), 
                             'energy': float(energies_sum[sorted_indices[j]]),
                             'gap': float(energies_sum[sorted_indices[j]] - user_threshold)}
                            for j in range(top_k)
                        ]
                    break
            
            if verbose:
                print(f"\n优化结果:")
                print(f"  轨迹段数: {len(full_trajectory)-1}")
                print(f"  所有段是否有效: {all_segments_valid}")
                print(f"  阈值: {user_threshold:.4f}")
                
                # 调试模式：显示每段的详细信息
                if debug_mode:
                    print(f"\n  各段能量详情:")
                    for seg_info in segment_energies_debug:
                        seg_idx = seg_info['segment_idx']
                        print(f"    段 {seg_idx}: min={seg_info['min']:.4f}, "
                              f"median={seg_info['median']:.4f}, "
                              f"max={seg_info['max']:.4f}, "
                              f"通过数={seg_info['num_passed']}/{len(self.grasp_list)}, "
                              f"状态={'✓' if seg_info['passed'] else '✗'}")
                        
                        # 如果该段失败，显示最接近的 grasp
                        if not seg_info['passed'] and 'closest_grasps' in seg_info:
                            print(f"      最接近阈值的 5 个 grasp:")
                            for g in seg_info['closest_grasps']:
                                print(f"        grasp {g['grasp_idx']}: energy={g['energy']:.4f}, "
                                      f"差距={g['gap']:.4f}")
                    
                    # 显示最优轨迹的参数
                    print(f"\n  最优轨迹参数:")
                    for i in range(N):
                        stable_idx = best_result['best_stable_indices'][i]
                        T_mid = mid_trajectory[i]
                        pos = T_mid[:3, 3]
                        # 从旋转矩阵提取 z 轴旋转角
                        theta = np.arctan2(T_mid[1, 0], T_mid[0, 0])
                        print(f"    Mid {i}: stable_idx={stable_idx}, "
                              f"pos=[{pos[0]:.4f}, {pos[1]:.4f}, {pos[2]:.4f}], "
                              f"theta={theta:.4f} rad ({np.degrees(theta):.2f}°)")
            
            # 检查是否满足阈值
            if all_segments_valid:
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"✓ 成功！找到长度 N={N} 的轨迹")
                    print(f"{'='*70}")
                
                # 构建完整轨迹
                mid_trajectory = best_result['best_mid_trajectory']  # (N, 4, 4)
                full_trajectory = np.concatenate([
                    T_init[np.newaxis, :, :],
                    mid_trajectory,
                    T_goal[np.newaxis, :, :]
                ], axis=0)  # (N+2, 4, 4)
                
                return {
                    'success': True,
                    'N': N,
                    'trajectory': mid_trajectory,
                    'full_trajectory': full_trajectory,
                    'stable_indices': best_result['best_stable_indices'],
                    'optimization_history': best_result['history']
                }
        
        # 达到最大步数仍未找到
        if verbose:
            print(f"\n{'='*70}")
            print(f"✗ 警告：达到最大步数 {max_steps}，未找到满足阈值的轨迹")
            print(f"{'='*70}")
        
        # 构建返回结果（包含最后一次尝试的调试信息）
        result = {
            'success': False,
            'N': max_steps,
            'trajectory': None,
            'full_trajectory': None,
            'connection_values': None,
            'max_connection': None,
            'mean_connection': None,
            'stable_indices': best_result['best_stable_indices'],
            'planar_params': None,
            'optimization_history': best_result['history']
        }
        
        # 如果启用调试模式，添加最后一次尝试的详细信息
        if debug_mode and len(segment_energies_debug) > 0:
            # 提取最优轨迹参数
            best_traj_params = []
            for i in range(N):
                stable_idx = best_result['best_stable_indices'][i]
                T_mid = mid_trajectory[i]
                pos = T_mid[:3, 3]
                theta = np.arctan2(T_mid[1, 0], T_mid[0, 0])
                best_traj_params.append({
                    'stable_idx': int(stable_idx),
                    'x': float(pos[0]),
                    'y': float(pos[1]),
                    'z': float(pos[2]),
                    'theta': float(theta)
                })
            
            # 提取优化统计
            history = best_result['history']
            initial_loss = float(history['losses'][0].min()) if len(history['losses']) > 0 else 0.0
            final_loss = float(history['losses'][-1].min()) if len(history['losses']) > 0 else 0.0
            
            result['debug_info'] = {
                'segment_energies': segment_energies_debug,
                'best_trajectory_params': best_traj_params,
                'optimization_stats': {
                    'initial_loss': initial_loss,
                    'final_loss': final_loss,
                    'improvement': initial_loss - final_loss,
                    'loss_history': [float(losses.min()) for losses in history['losses']]
                }
            }
        
        return result
    
    def _optimize_N_steps(self, init_pose_9d, goal_pose_9d, N, 
                          batch_size, iterations, lr,
                          workspace_bounds, noise_scale, verbose, update="langevin"):
        """
        优化 N 个中间姿态的轨迹
        
        Args:
            init_pose_9d: (9,) 初始姿态的9D表示
            goal_pose_9d: (9,) 目标姿态的9D表示
            N: 中间姿态数量
            batch_size: 并行轨迹数量
            iterations: 优化迭代次数
            lr: 学习率
            workspace_bounds: 工作空间范围
            noise_scale: Langevin 噪声尺度
            verbose: 是否打印详细信息
            
        Returns:
            best_result: 字典，包含最优轨迹的信息
        """
        # 1. 并行初始化：离散骨架 + 连续参数
        skeleton_indices, planar_params = self._initialize_trajectories(
            N, batch_size, workspace_bounds
        )
        
        # 转换为 tensor 并设置 requires_grad
        planar_params = torch.from_numpy(planar_params).float().to(self.device)
        planar_params.requires_grad_(True)
        
        # 优化历史记录
        history = {
            'losses': [],
            'best_loss_per_iter': [],
            'noise_scales': [],
            'planar_params': [],
            'skeleton_indices': []
        }
        
        # 2. Langevin 动力学优化
        best_loss = float('inf')
        best_planar_params = None
        best_skeleton = None
        
        if verbose:
            pbar = tqdm(range(iterations), desc=f"优化 N={N}")
        else:
            pbar = range(iterations)
        
        for iter_idx in pbar:
            # 组装完整的 9D 中间姿态
            mid_poses_9d = self._assemble_poses(
                planar_params, skeleton_indices
            )  # (batch, N, 9)
            
            # 计算路径损失（平均连接损失）
            losses = self._compute_batch_path_loss(
                init_pose_9d, goal_pose_9d, mid_poses_9d, 
                test_mode=False, balance_loss_flag=True
            )  
            # 关键：test_mode=True 表示使用共享抓取阈值过滤抓取，False 表示不使用
            # 关键：balance_loss_flag=True 表示使用平衡损失，False 表示不使用
            
            # 总损失（用于反向传播）
            total_loss = losses.mean()

            # losses 必须与同一批 planar_params 一一对应
            current_planar = planar_params.detach().cpu().numpy().copy()
            current_losses = losses.detach().cpu().numpy()
            history['losses'].append(current_losses)
            history['planar_params'].append(current_planar)
            history['skeleton_indices'].append(skeleton_indices.copy())

            current_best_loss = losses.min().item()
            if current_best_loss < best_loss:
                best_loss = current_best_loss
                best_idx = losses.argmin().item()
                best_planar_params = current_planar[best_idx].copy()
                best_skeleton = skeleton_indices[best_idx].copy()
            
            # 反向传播
            if planar_params.grad is not None:
                planar_params.grad.zero_()
            total_loss.backward()
            
            # Langevin 动力学更新
            with torch.no_grad():
                # 计算噪声尺度（随迭代衰减）
                current_noise_scale = noise_scale * (1 - iter_idx / iterations)
                grad = planar_params.grad
                noise = torch.randn_like(planar_params) * current_noise_scale
                if update == "nograd" or grad is None:
                    planar_params -= noise
                elif update == "grad":
                    planar_params -= lr * grad
                else:
                    planar_params -= lr * grad + noise
                
                # 约束到工作空间范围
                planar_params[:, :, 0].clamp_(workspace_bounds[0][0], workspace_bounds[0][1])  # x
                planar_params[:, :, 1].clamp_(workspace_bounds[1][0], workspace_bounds[1][1])  # y
                planar_params.data[:, :, 2] = planar_params[:, :, 2] % (2 * math.pi)          # theta: wrap
            
            # 重新设置 requires_grad
            planar_params.requires_grad_(True)
            
            # 更新进度条
            if verbose:
                pbar.set_postfix({
                    'best_loss': f'{best_loss:.4f}',
                    'mean_loss': f'{total_loss.item():.4f}'
                })

        # 记录最后一次更新后的 batch 及其对应 J_seq
        with torch.no_grad():
            final_mid_poses_9d = self._assemble_poses(
                planar_params, skeleton_indices
            )
            final_losses = self._compute_batch_path_loss(
                init_pose_9d, goal_pose_9d, final_mid_poses_9d,
                test_mode=False, balance_loss_flag=True
            )
        final_planar = planar_params.detach().cpu().numpy()
        history['losses'].append(final_losses.cpu().numpy())
        history['planar_params'].append(final_planar)
        history['skeleton_indices'].append(skeleton_indices.copy())

        final_best_idx = final_losses.argmin().item()
        final_best_loss = final_losses[final_best_idx].item()
        if final_best_loss < best_loss:
            best_loss = final_best_loss
            best_planar_params = final_planar[final_best_idx].copy()
            best_skeleton = skeleton_indices[final_best_idx].copy()
        
        # 3. 构建最优轨迹
        best_mid_trajectory = self._build_trajectory_from_params(
            best_planar_params, best_skeleton
        )  # (N, 4, 4)
        

        return {
            'best_mid_trajectory': best_mid_trajectory,
            'best_stable_indices': best_skeleton,
            'history': history}
    
    def _initialize_trajectories(self, N, batch_size, workspace_bounds):
        """
        并行初始化轨迹
        
        Args:
            N: 中间姿态数量
            batch_size: 并行轨迹数量
            workspace_bounds: 工作空间范围
            
        Returns:
            skeleton_indices: (batch, N) 离散骨架（stable mode 索引）
            planar_params: (batch, N, 3) 连续参数 (x, y, theta)
        """
        if self.skeleton_mode == 'enumerate':
            # Enumerate all K^N mode sequences; tile evenly across batch.
            grids = np.meshgrid(*[np.arange(self.K) for _ in range(N)], indexing='ij')
            all_seq = np.stack([g.reshape(-1) for g in grids], axis=1)  # (K^N, N)
            n_seq = all_seq.shape[0]
            reps = int(np.ceil(batch_size / float(n_seq)))
            skeleton_indices = np.tile(all_seq, (reps, 1))[:batch_size]
            # Shuffle within batch so identical skeletons are not contiguous blocks only
            # (planar params still provide diversity per skeleton).
            # Keep deterministic order for reproducibility of coverage.
        else:
            skeleton_indices = np.random.randint(0, self.K, size=(batch_size, N))
        
        # 连续参数：在工作空间范围内随机初始化
        x_min, x_max = workspace_bounds[0]
        y_min, y_max = workspace_bounds[1]
        theta_min, theta_max = workspace_bounds[2]
        
        planar_params = np.zeros((batch_size, N, 3), dtype=np.float32)
        planar_params[:, :, 0] = np.random.uniform(x_min, x_max, (batch_size, N))  # x
        planar_params[:, :, 1] = np.random.uniform(y_min, y_max, (batch_size, N))  # y
        planar_params[:, :, 2] = np.random.uniform(theta_min, theta_max, (batch_size, N))  # theta
        
        return skeleton_indices, planar_params
    
    def _assemble_poses(self, planar_params, skeleton_indices):
        """
        根据平面参数和离散骨架组装完整的 9D 姿态（向量化版本，保持梯度）
        
        公式：T_world = Trans(x, y, 0) * Rot_z(theta) * T_stable[k]
        
        性能优化：
        - 使用 PyTorch 向量化操作保持梯度连接
        - 使用 einsum 进行批量矩阵乘法
        - 对于 batch_size=2048, N=5，性能提升约 10-50 倍
        
        Args:
            planar_params: (batch, N, 3) tensor, (x, y, theta)
            skeleton_indices: (batch, N) numpy array, stable mode 索引
            
        Returns:
            poses_9d: (batch, N, 9) tensor, [x, y, z, rot_6d(6)]
        """
        batch_size, N, _ = planar_params.shape
        
        # 提取 x, y, theta（保持梯度）
        x_vals = planar_params[:, :, 0]  # (batch, N)
        y_vals = planar_params[:, :, 1]  # (batch, N)
        theta_vals = planar_params[:, :, 2]  # (batch, N)
        
        # 预先提取所有需要的基准姿态（转换为 tensor）
        # 展平索引以便批量提取
        flat_indices = skeleton_indices.flatten()  # (batch * N,)
        
        # 批量获取基准姿态（numpy 操作，不参与梯度）
        base_positions_np = np.array([self.fs_reference_poses._poses[idx][0] for idx in flat_indices])  # (batch*N, 3)
        base_rotmats_np = np.array([self.fs_reference_poses._poses[idx][1] for idx in flat_indices])  # (batch*N, 3, 3)
        
        # 转换为 tensor（不参与梯度，但需要与 planar_params 在同一设备）
        base_positions = torch.from_numpy(base_positions_np).float().to(self.device).reshape(batch_size, N, 3)
        base_rotmats = torch.from_numpy(base_rotmats_np).float().to(self.device).reshape(batch_size, N, 3, 3)
        
        # 构建世界坐标系位置（保持 z 不变，x, y 保持梯度）
        world_positions = torch.stack([
            x_vals,
            y_vals,
            base_positions[:, :, 2]
        ], dim=-1)  # (batch, N, 3)
        
        # 向量化构建 Rot_z(theta) 旋转矩阵（保持梯度）
        # Rot_z(theta) = [[cos, -sin, 0], [sin, cos, 0], [0, 0, 1]]
        cos_theta = torch.cos(theta_vals)  # (batch, N)
        sin_theta = torch.sin(theta_vals)  # (batch, N)
        zeros = torch.zeros_like(cos_theta)
        ones = torch.ones_like(cos_theta)
        
        # 构建旋转矩阵 (batch, N, 3, 3)
        rot_z_matrices = torch.stack([
            torch.stack([cos_theta, -sin_theta, zeros], dim=-1),
            torch.stack([sin_theta, cos_theta, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1)
        ], dim=-2)  # (batch, N, 3, 3)
        
        # 批量矩阵乘法：Rot_z(theta) @ base_rotmat（保持梯度）
        # 使用 einsum 进行批量矩阵乘法
        world_rotmats = torch.einsum('bnij,bnjk->bnik', rot_z_matrices, base_rotmats)  # (batch, N, 3, 3)
        
        # 转换为 6D 表示（保持梯度）
        # 将 (batch, N, 3, 3) 转换为 (batch*N, 3, 3) 进行处理
        world_rotmats_flat = world_rotmats.reshape(-1, 3, 3)
        world_rotmats_6d_flat = rotmat_to_6d(world_rotmats_flat)  # (batch*N, 6)
        world_rotmats_6d = world_rotmats_6d_flat.reshape(batch_size, N, 6)  # (batch, N, 6)
        
        # 组合为 9D 表示 [x, y, z, rot_6d(6)]（保持梯度）
        poses_9d = torch.cat([world_positions, world_rotmats_6d], dim=-1)  # (batch, N, 9)
        
        return poses_9d  # (batch, N, 9)
    
    def _grasp_feature_tensor(self):
        """Cached (n_grasps, Dg) grasp feature tensor on device."""
        if getattr(self, '_grasp_feat_cache', None) is None:
            rows = []
            for grasp_pose in self.grasp_list:
                grasp_pos = grasp_pose.ac_pos
                grasp_rotmat_6d = rotmat_to_6d(
                    torch.from_numpy(np.asarray(grasp_pose.ac_rotmat, dtype=np.float32))
                ).numpy()
                if self.use_ee_value:
                    ee_value = np.array([grasp_pose.ee_values], dtype=np.float32)
                    rows.append(np.concatenate([grasp_pos, grasp_rotmat_6d, ee_value]))
                else:
                    rows.append(np.concatenate([grasp_pos, grasp_rotmat_6d]))
            self._grasp_feat_cache = torch.from_numpy(
                np.asarray(rows, dtype=np.float32)
            ).to(self.device)
        return self._grasp_feat_cache

    def _batch_pair_quantity_loss(self, pose_a_9d, pose_b_9d):
        """Differentiable Q_pair for a batch of adjacent poses.

        Q = -logsumexp(-(Ea+Eb)) + log(n_grasps)  (smaller is better)
        pose_*: (batch, 9)
        returns: (batch,)
        """
        grasp_feat = self._grasp_feature_tensor()  # (G, Dg)
        n_grasps = grasp_feat.shape[0]
        batch = pose_a_9d.shape[0]
        # (batch, G, 9) + (batch, G, Dg)
        a_exp = pose_a_9d.unsqueeze(1).expand(-1, n_grasps, -1)
        b_exp = pose_b_9d.unsqueeze(1).expand(-1, n_grasps, -1)
        g_exp = grasp_feat.unsqueeze(0).expand(batch, -1, -1)
        a_full = torch.cat([a_exp, g_exp], dim=2).reshape(batch * n_grasps, -1)
        b_full = torch.cat([b_exp, g_exp], dim=2).reshape(batch * n_grasps, -1)
        ea = self.ebm_model(a_full).reshape(batch, n_grasps)
        eb = self.ebm_model(b_full).reshape(batch, n_grasps)
        alpha_q = 1.0
        lme = torch.logsumexp(-(ea + eb) / alpha_q, dim=1) - math.log(n_grasps)
        return -lme

    def _compute_batch_path_loss(self, init_pose_9d, goal_pose_9d, mid_poses_9d,
                                 test_mode=False, balance_loss_flag=False):
        """Manuscript edge-wise Q sum, with the optional .5/N gap penalty."""
        if test_mode:
            raise ValueError('Construct the truncated comparator with paper_sequence_objective.planner_class')
        if getattr(self, 'path_loss_mode', 'pairwise_sum') != 'pairwise_sum':
            raise ValueError('Only the manuscript pairwise_sum objective is supported')
        batch_size, N, _ = mid_poses_9d.shape
        if isinstance(init_pose_9d, np.ndarray):
            init_pose_9d = torch.from_numpy(init_pose_9d.astype(np.float32)).to(self.device)
        if isinstance(goal_pose_9d, np.ndarray):
            goal_pose_9d = torch.from_numpy(goal_pose_9d.astype(np.float32)).to(self.device)
        init_expanded = init_pose_9d.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        goal_expanded = goal_pose_9d.unsqueeze(0).unsqueeze(0).expand(batch_size, 1, -1)
        full_path = torch.cat([init_expanded, mid_poses_9d, goal_expanded], dim=1)
        seg_losses = [self._batch_pair_quantity_loss(full_path[:, i, :], full_path[:, i + 1, :])
                      for i in range(N + 1)]
        seg_stack = torch.stack(seg_losses, dim=1)
        losses = seg_stack.sum(dim=1)
        if balance_loss_flag and seg_stack.shape[1] >= 2:
            bal = ((seg_stack[:, 1:] - seg_stack[:, :-1]) ** 2).mean(dim=1)
            losses = losses + 0.5 * bal
        return losses
    
    
    def _build_trajectory_from_params(self, planar_params, skeleton_indices):
        """
        从平面参数和离散骨架构建轨迹的 4x4 矩阵表示
        
        Args:
            planar_params: (N, 3) numpy array, (x, y, theta)
            skeleton_indices: (N,) numpy array, stable mode 索引
            
        Returns:
            trajectory: (N, 4, 4) numpy array, 齐次变换矩阵
        """
        N = planar_params.shape[0]
        trajectory = []
        
        for i in range(N):
            x, y, theta = planar_params[i]
            stable_idx = skeleton_indices[i]
            
            # 获取基准姿态
            base_pos, base_rotmat = self.fs_reference_poses._poses[stable_idx]
            
            # 应用平面变换
            world_pos = np.array([x, y, base_pos[2]])
            world_rotmat = rm.rotmat_from_euler(0, 0, theta) @ base_rotmat
            
            # 构建 4x4 矩阵
            T = np.eye(4)
            T[:3, :3] = world_rotmat
            T[:3, 3] = world_pos
            trajectory.append(T)
        
        return np.array(trajectory)
    
    def _transform_to_9d(self, T):
        """
        将 4x4 齐次变换矩阵转换为 9D 表示 [x, y, z, rot_6d(6)]
        
        Args:
            T: (4, 4) 齐次变换矩阵
            
        Returns:
            pose_9d: (9,) numpy array
        """
        pos = T[:3, 3]
        rotmat = T[:3, :3]
        rotmat_6d = rotmat_to_6d(torch.from_numpy(rotmat.astype(np.float32))).numpy()
        pose_9d = np.concatenate([pos, rotmat_6d])
        return pose_9d
    
    def _compute_segment_energies(self, a_pos, a_rotmat, b_pos, b_rotmat):
        """
        批量计算一段轨迹中所有 grasp 的能量和 E(Ta,g) + E(Tb,g)
        
        Args:
            a_pos: (3,) 起始位置
            a_rotmat: (3, 3) 起始旋转矩阵
            b_pos: (3,) 终止位置
            b_rotmat: (3, 3) 终止旋转矩阵
            
        Returns:
            energies_sum: (n_grasps,) 每个 grasp 的能量和
        """
        n_grasps = len(self.grasp_list)
        
        # 构建 grasp 特征: use_ee_value 时 10维，否则 9维
        grasp_features = []
        for grasp_pose in self.grasp_list:
            grasp_pos = grasp_pose.ac_pos
            grasp_rotmat_6d = rotmat_to_6d(torch.from_numpy(grasp_pose.ac_rotmat)).numpy()
            if self.use_ee_value:
                ee_value = np.array([grasp_pose.ee_values], dtype=np.float32)
                grasp_features.append(np.concatenate([grasp_pos, grasp_rotmat_6d, ee_value]))
            else:
                grasp_features.append(np.concatenate([grasp_pos, grasp_rotmat_6d]))
        grasp_features_tensor = torch.from_numpy(np.array(grasp_features, dtype=np.float32)).to(self.device)
        
        # 构建物体特征：pos(3) + rot_6d(6) = 9维
        a_rotmat_6d = rotmat_to_6d(torch.from_numpy(a_rotmat.astype(np.float32))).numpy()
        b_rotmat_6d = rotmat_to_6d(torch.from_numpy(b_rotmat.astype(np.float32))).numpy()
        a_obj_features = torch.from_numpy(np.concatenate([a_pos, a_rotmat_6d]).astype(np.float32)).to(self.device)
        b_obj_features = torch.from_numpy(np.concatenate([b_pos, b_rotmat_6d]).astype(np.float32)).to(self.device)
        
        # 扩展并拼接
        a_full_features = torch.cat([a_obj_features.unsqueeze(0).expand(n_grasps, -1), grasp_features_tensor], dim=1)
        b_full_features = torch.cat([b_obj_features.unsqueeze(0).expand(n_grasps, -1), grasp_features_tensor], dim=1)
        
        # 批量计算能量
        with torch.no_grad():
            a_energies = self.ebm_model(a_full_features).squeeze()  # (n_grasps,)
            b_energies = self.ebm_model(b_full_features).squeeze()  # (n_grasps,)
        
        return (a_energies + b_energies).cpu().numpy()  # (n_grasps,)

    def check_planning_top_k(self, planar_params, skeleton_indices, losses, T_init, T_goal, user_threshold, top_k_list):
        """
        检查 top K 候选（按 loss 排序）中是否有人通过规划检测（shared grasp 能量阈值）。
        Returns:
            dict: {k: {
                'success': bool, 
                'num_passed': int,
                'passed_N_list': list,  # 通过的候选的N值列表
                'min_N': int or None,   # 通过候选中的最小N
                'avg_N': float or None  # 通过候选的平均N
            } for k in top_k_list}
        """
        sorted_indices = np.argsort(losses)[:max(top_k_list)]
        out = {}
        for k in top_k_list:
            indices = sorted_indices[:k]
            n_passed = 0
            passed_N_list = []
            for idx in indices:
                mid_traj = self._build_trajectory_from_params(
                    planar_params[idx], skeleton_indices[idx]
                )
                full_traj = [T_init] + [mid_traj[i] for i in range(len(mid_traj))] + [T_goal]
                all_segments_valid = True
                for i in range(len(full_traj) - 1):
                    Ta, Tb = full_traj[i], full_traj[i + 1]
                    energies_sum = self._compute_segment_energies(
                        Ta[:3, 3], Ta[:3, :3], Tb[:3, 3], Tb[:3, :3]
                    )
                    if not (energies_sum < user_threshold).any():
                        all_segments_valid = False
                        break
                if all_segments_valid:
                    n_passed += 1
                    passed_N_list.append(len(mid_traj))
            
            out[k] = {
                'success': n_passed > 0, 
                'num_passed': n_passed,
                'passed_N_list': passed_N_list,
                'min_N': min(passed_N_list) if passed_N_list else None,
                'avg_N': np.mean(passed_N_list) if passed_N_list else None
            }
        return out


# ============================================================================
# 测试代码
# ============================================================================

if __name__ == "__main__":
    print("ParallelRegraspPlanner 模块加载成功！")
    print("\n使用示例:")
    print("""
    from mid_pose_traj_optimization import ParallelRegraspPlanner
    
    # 初始化规划器
    planner = ParallelRegraspPlanner(
        ebm_model=your_ebm_model,
        fs_reference_poses=your_fs_reference_poses,
        grasp_list=your_grasp_list,
        device='cuda'
    )
    
    # 执行规划
    result = planner.plan(
        T_init=init_transform_matrix,
        T_goal=goal_transform_matrix,
        user_threshold=0.5,
        max_steps=10,
        batch_size=2048,
        iterations=100
    )
    
    if result['success']:
        print(f"找到轨迹！长度: {result['N']}")
        print(f"轨迹: {result['full_trajectory'].shape}")
    """)

