"""
轨迹物理可行性验证模块

验证优化后的轨迹是否满足 IK + 碰撞约束
"""

import numpy as np
import wrs.modeling.collision_model as mcm


def _ee_values_to_scalar(ee_values):
    """将 grasp.ee_values 转为 goto_given_conf 可用的标量，兼容 None/array/scalar"""
    if ee_values is None:
        return None
    if isinstance(ee_values, (list, np.ndarray)):
        return float(ee_values[0]) if len(ee_values) > 0 else None
    if isinstance(ee_values, (int, float, np.number)):
        return float(ee_values)
    return None


def _has_collision_free_ik(robot, grasp_pos, grasp_rotmat, obj_cmodel, ee_val):
    """Multi-IK: True if any IK solution is collision-free with obj_cmodel."""
    jnt_values = robot.ik(grasp_pos, grasp_rotmat, option='multiple')
    if jnt_values is None or len(jnt_values) == 0:
        return False, 'ik_failed'
    for jnt_value in jnt_values:
        robot.goto_given_conf(jnt_values=jnt_value, ee_values=ee_val)
        if not robot.is_collided(obstacle_list=[obj_cmodel]):
            return True, 'ok'
    return False, 'collision'


def _check_grasp_at_pose(gid, pos, rotmat, grasp_list, grasp_reasoner,
                         obj_cmodel, cache):
    """Exact IK/collision check, cached by grasp id for one object pose."""
    gid = int(gid)
    if gid not in cache:
        grasp = grasp_list._grasp_list[gid]
        obj_cmodel.pos = pos
        obj_cmodel.rotmat = rotmat
        cache[gid] = _has_collision_free_ik(
            grasp_reasoner._robot,
            rotmat @ grasp.ac_pos + pos,
            rotmat @ grasp.ac_rotmat,
            obj_cmodel,
            _ee_values_to_scalar(grasp.ee_values),
        )
    return cache[gid]


def _feasible_gids_at_pose(pos, rotmat, grasp_list, grasp_reasoner,
                           obj_cmodel, cache):
    """Return exact feasible grasp ids and fill the per-pose cache."""
    feasible = []
    for gid in range(len(grasp_list._grasp_list)):
        ok, _ = _check_grasp_at_pose(
            gid, pos, rotmat, grasp_list, grasp_reasoner, obj_cmodel, cache
        )
        if ok:
            feasible.append(gid)
    return feasible


def _validate_segment_cached(pos_from, rotmat_from, pos_to, rotmat_to,
                             candidate_gids, from_cache, to_cache,
                             grasp_list, grasp_reasoner, obj_cmodel):
    """Exact shared-grasp test with cached pose checks and early success."""
    checked = 0
    for gid in candidate_gids:
        checked += 1
        from_ok, _ = _check_grasp_at_pose(
            gid, pos_from, rotmat_from, grasp_list, grasp_reasoner,
            obj_cmodel, from_cache
        )
        if not from_ok:
            continue
        to_ok, _ = _check_grasp_at_pose(
            gid, pos_to, rotmat_to, grasp_list, grasp_reasoner,
            obj_cmodel, to_cache
        )
        if to_ok:
            return {
                'passed': True,
                'energy_candidates': len(candidate_gids),
                'shared_grasps': 1,
                'valid_grasps': [{'grasp_id': int(gid), 'energy_sum': None}],
                'failed_reason': None,
                'failed_details': [],
                'checked_grasps': checked,
            }
    return {
        'passed': False,
        'energy_candidates': len(candidate_gids),
        'shared_grasps': 0,
        'valid_grasps': [],
        'failed_reason': '无共享抓取',
        'failed_details': [],
        'checked_grasps': checked,
    }


def validate_trajectory_candidates(
    trajectories, stable_indices, grasp_list, 
    fs_reference_poses, grasp_reasoner, obj_cmodel,
    energy_model, device, threshold, top_k=10,
    init_pos=None, init_rotmat=None, goal_pos=None, goal_rotmat=None,
    use_ee_value=True, verbose=False, energy_prefilter=False,
    ranking_scores=None
):
    """
    验证最佳骨架的 top-k 个候选轨迹。按 last-iterate J_seq 排序。
    """
    import wrs.basis.robot_math as rm
    final_trajectories = trajectories[-1]  # (n_particles, N, 3)
    n_particles, N, _ = final_trajectories.shape
    scores = np.asarray(ranking_scores).reshape(-1)
    if scores.shape[0] != n_particles:
        raise ValueError(
            f"ranking_scores length {scores.shape[0]} != n_particles {n_particles}"
        )
    stable_indices = np.asarray(stable_indices)
    if stable_indices.ndim == 1:
        stable_indices = np.broadcast_to(stable_indices, (n_particles, N))
    if stable_indices.shape != (n_particles, N):
        raise ValueError(
            f"stable_indices shape {stable_indices.shape} != {(n_particles, N)}"
        )
    sorted_indices = np.argsort(scores)[:top_k]
    
    if verbose:
        print(f"\n开始验证 top-{top_k} 候选轨迹...")
        print(f"  骨架 stable_indices: {stable_indices}")
    
    # Exact fast path: endpoints are fixed for every candidate, so evaluate
    # each endpoint once. Intermediate-pose checks are cached per candidate,
    # and each segment stops after finding its first analytical shared grasp.
    # No EBM threshold is used, so this gives the same pass/fail result as a
    # full-pool hard check.
    fast_exact = not energy_prefilter and not verbose
    if fast_exact:
        init_cache, goal_cache = {}, {}
        init_feasible = _feasible_gids_at_pose(
            init_pos, init_rotmat, grasp_list, grasp_reasoner,
            obj_cmodel, init_cache
        )
        goal_feasible = _feasible_gids_at_pose(
            goal_pos, goal_rotmat, grasp_list, grasp_reasoner,
            obj_cmodel, goal_cache
        )

    validation_results = []
    
    for rank, p_idx in enumerate(sorted_indices):
        if verbose:
            print(f"\n验证候选 {rank+1}/{top_k} (粒子 {p_idx}, loss={scores[p_idx]:.4f})...")
        
        # 构建完整轨迹 (N+2 个姿态): [init, mid1, ..., midN, goal]
        trajectory_poses = [(init_pos, init_rotmat)]  # 添加 init
        
        for mid_idx in range(N):
            x, y, theta = final_trajectories[p_idx, mid_idx]
            stable_idx = int(stable_indices[p_idx, mid_idx])
            base_pos, base_rotmat = fs_reference_poses._poses[stable_idx]
            
            world_pos = np.array([x, y, base_pos[2]])
            world_rotmat = rm.rotmat_from_euler(0, 0, theta) @ base_rotmat
            trajectory_poses.append((world_pos, world_rotmat))
        
        trajectory_poses.append((goal_pos, goal_rotmat))  # 添加 goal
        
        # 验证每一段（包括 init/goal 段）
        segment_results = []
        all_passed = True
        
        # trajectory_poses = [init, mid1, ..., midN, goal]，共 N+2 个姿态
        # 需要验证 N+1 段：init→mid1, mid1→mid2, ..., midN→goal
        if verbose:
            print(f"  轨迹姿态数: {len(trajectory_poses)}，需要验证 {len(trajectory_poses)-1} 段")
        
        if fast_exact:
            pose_caches = [init_cache] + [{} for _ in range(N)] + [goal_cache]

        for seg_idx in range(len(trajectory_poses) - 1):
            pos_from, rotmat_from = trajectory_poses[seg_idx]
            pos_to, rotmat_to = trajectory_poses[seg_idx + 1]
            
            if fast_exact:
                if seg_idx == 0:
                    candidate_gids = init_feasible
                elif seg_idx == len(trajectory_poses) - 2:
                    candidate_gids = goal_feasible
                else:
                    candidate_gids = range(len(grasp_list._grasp_list))
                seg_result = _validate_segment_cached(
                    pos_from, rotmat_from, pos_to, rotmat_to,
                    candidate_gids, pose_caches[seg_idx],
                    pose_caches[seg_idx + 1], grasp_list,
                    grasp_reasoner, obj_cmodel
                )
            else:
                seg_result = _validate_segment(
                    pos_from, rotmat_from, pos_to, rotmat_to,
                    grasp_list, grasp_reasoner, obj_cmodel,
                    energy_model, device, threshold, use_ee_value=use_ee_value,
                    energy_prefilter=energy_prefilter
                )
            seg_result['segment_idx'] = seg_idx  # 添加段索引
            
            if verbose:
                # 详细输出验证结果
                print(f"    段 {seg_idx}:")
                print(f"      - 能量筛选: {seg_result.get('energy_candidates', 0)}/{len(grasp_list._grasp_list)} 个抓取")
                
                # 显示 from 姿态的详细统计
                ik_from = seg_result.get('ik_feasible_from', 0)
                ik_fail_from = seg_result.get('ik_failed_from', 0)
                col_fail_from = seg_result.get('collision_failed_from', 0)
                print(f"      - From 姿态: IK可行 {ik_from}, IK失败 {ik_fail_from}, 碰撞 {col_fail_from}")
                
                # 显示 to 姿态的详细统计
                ik_to = seg_result.get('ik_feasible_to', 0)
                ik_fail_to = seg_result.get('ik_failed_to', 0)
                col_fail_to = seg_result.get('collision_failed_to', 0)
                print(f"      - To   姿态: IK可行 {ik_to}, IK失败 {ik_fail_to}, 碰撞 {col_fail_to}")
                
                print(f"      - 共享抓取: {seg_result.get('shared_grasps', 0)} 个")
                
                # 显示失败原因
                if not seg_result['passed']:
                    reason = seg_result.get('failed_reason', 'unknown')
                    details = seg_result.get('failed_details', [])
                    print(f"      ✗ 失败原因: {reason}")
                    if details:
                        for detail in details:
                            print(f"         • {detail}")
                    if 'energy_candidate_ids' in seg_result and len(seg_result['energy_candidate_ids']) > 0:
                        print(f"         能量候选示例 (前5): {seg_result['energy_candidate_ids'][:5]}")
                else:
                    print(f"      ✓ 通过验证")
            
            segment_results.append(seg_result)
            if not seg_result['passed']:
                all_passed = False
                if fast_exact:
                    break
        
        validation_results.append({
            'candidate_idx': rank,
            'particle_idx': int(p_idx),
            'loss': float(scores[p_idx]),
            'feasible': all_passed,
            'total_segments': len(trajectory_poses) - 1,
            'passed_segments': sum(1 for s in segment_results if s['passed']),
            'segments': segment_results
        })
        
        if verbose:
            if all_passed:
                print(f"  ✓ 候选 {rank+1} 完全可行！")
            else:
                print(f"  ✗ 候选 {rank+1} 失败")
    
    return validation_results


def _validate_segment(pos_from, rotmat_from, pos_to, rotmat_to,
                      grasp_list, grasp_reasoner, obj_cmodel,
                      energy_model, device, threshold, use_ee_value=True,
                      energy_prefilter=False):
    """
    验证单段轨迹。use_ee_value: EBM 输入是否包含 ee_value（no_eevalue 模型为 False）

    Args:
        obj_cmodel: CollisionModel 对象（复用，避免重复创建）
        energy_prefilter: False（默认）时对 grasp_list 中的全部 grasp 做
            multi-IK + 碰撞检查，不使用 EBM 能量做任何预筛选或排序；
            True 时保留旧行为，先用 `energy_sums < threshold` 筛掉一部分
            grasp 再做硬校验（仅用于与旧结果对比，不建议用于最终报告）。
    """
    import torch
    from mid_pose_traj_optimization import rotmat_to_6d

    n_grasps = len(grasp_list._grasp_list)

    if energy_prefilter:
        # 1. 计算所有 grasp 的能量和，仅用于预筛选（旧行为）
        grasp_features = []
        for grasp_pose in grasp_list._grasp_list:
            grasp_pos = grasp_pose.ac_pos
            grasp_rotmat_6d = rotmat_to_6d(torch.from_numpy(grasp_pose.ac_rotmat)).numpy()
            if use_ee_value:
                ee_value = np.array([grasp_pose.ee_values], dtype=np.float32)
                grasp_features.append(np.concatenate([grasp_pos, grasp_rotmat_6d, ee_value]))
            else:
                grasp_features.append(np.concatenate([grasp_pos, grasp_rotmat_6d]))
        grasp_features_tensor = torch.from_numpy(np.array(grasp_features, dtype=np.float32)).to(device)

        from_rotmat_6d = rotmat_to_6d(torch.from_numpy(rotmat_from.astype(np.float32))).numpy()
        to_rotmat_6d = rotmat_to_6d(torch.from_numpy(rotmat_to.astype(np.float32))).numpy()
        from_obj = torch.from_numpy(np.concatenate([pos_from, from_rotmat_6d]).astype(np.float32)).to(device)
        to_obj = torch.from_numpy(np.concatenate([pos_to, to_rotmat_6d]).astype(np.float32)).to(device)

        from_full = torch.cat([from_obj.unsqueeze(0).expand(n_grasps, -1), grasp_features_tensor], dim=1)
        to_full = torch.cat([to_obj.unsqueeze(0).expand(n_grasps, -1), grasp_features_tensor], dim=1)

        with torch.no_grad():
            from_energies = energy_model(from_full).squeeze().cpu().numpy()
            to_energies = energy_model(to_full).squeeze().cpu().numpy()

        energy_sums = from_energies + to_energies
        candidate_gids = np.where(energy_sums < threshold)[0]
    else:
        # 默认：不做任何基于 EBM 能量的预筛选/排序，对所有 grasp 做硬校验。
        energy_sums = None
        candidate_gids = np.arange(n_grasps)

    if len(candidate_gids) == 0:
        return {
            'passed': False,
            'energy_candidates': 0,
            'valid_grasps': [],
            'failed_reason': 'no_energy_candidates'
        }
    
    # 3. 分别检查 IK 和碰撞（细粒度诊断）
    # 复用传入的 obj_cmodel，只更新位姿
    obj_cmodel.pos = pos_from
    obj_cmodel.rotmat = rotmat_from
    
    # 3.1 检查候选 grasp 在 from 姿态下的 Multi-IK + 碰撞
    # 规则：多个 IK 解里，只要有一个无碰撞就算通过。
    ik_success_from = []
    ik_failed_from = []
    collision_failed_from = []
    
    for gid in candidate_gids:
        grasp = grasp_list._grasp_list[gid]
        grasp_pos = rotmat_from @ grasp.ac_pos + pos_from
        grasp_rotmat = rotmat_from @ grasp.ac_rotmat
        ee_val = _ee_values_to_scalar(grasp.ee_values)
        ok, reason = _has_collision_free_ik(
            grasp_reasoner._robot, grasp_pos, grasp_rotmat, obj_cmodel, ee_val
        )
        if ok:
            ik_success_from.append(gid)
        elif reason == 'ik_failed':
            ik_failed_from.append(gid)
        else:
            collision_failed_from.append(gid)
    
    # 3.2 检查候选 grasp 在 to 姿态下的 Multi-IK + 碰撞
    # 更新 obj_cmodel 的位姿到 to 状态
    obj_cmodel.pos = pos_to
    obj_cmodel.rotmat = rotmat_to
    
    ik_success_to = []
    ik_failed_to = []
    collision_failed_to = []
    
    for gid in candidate_gids:
        grasp = grasp_list._grasp_list[gid]
        grasp_pos = rotmat_to @ grasp.ac_pos + pos_to
        grasp_rotmat = rotmat_to @ grasp.ac_rotmat
        ee_val = _ee_values_to_scalar(grasp.ee_values)
        ok, reason = _has_collision_free_ik(
            grasp_reasoner._robot, grasp_pos, grasp_rotmat, obj_cmodel, ee_val
        )
        if ok:
            ik_success_to.append(gid)
        elif reason == 'ik_failed':
            ik_failed_to.append(gid)
        else:
            collision_failed_to.append(gid)
    
    # 4. 找出 shared grasps
    shared_gids = set(candidate_gids) & set(ik_success_from) & set(ik_success_to)
    
    valid_grasps = [
        {
            'grasp_id': int(gid),
            'energy_sum': float(energy_sums[gid]) if energy_sums is not None else None
        }
        for gid in shared_gids
    ]
    
    # 诊断失败原因（细化到 IK/碰撞）
    failed_reason = None
    failed_details = []
    
    if len(shared_gids) == 0:
        if len(candidate_gids) == 0:
            failed_reason = 'no_energy_candidates'
        else:
            # 分析 from 姿态失败原因
            if len(ik_failed_from) > 0:
                failed_details.append(f"from: IK失败 {len(ik_failed_from)}/{len(candidate_gids)}")
            if len(collision_failed_from) > 0:
                failed_details.append(f"from: 碰撞 {len(collision_failed_from)}/{len(candidate_gids)}")
            
            # 分析 to 姿态失败原因
            if len(ik_failed_to) > 0:
                failed_details.append(f"to: IK失败 {len(ik_failed_to)}/{len(candidate_gids)}")
            if len(collision_failed_to) > 0:
                failed_details.append(f"to: 碰撞 {len(collision_failed_to)}/{len(candidate_gids)}")
            
            # 综合判断主要失败原因
            if len(ik_success_from) == 0:
                failed_reason = 'from: 无IK可行' if len(ik_failed_from) > 0 else 'from: 全部碰撞'
            elif len(ik_success_to) == 0:
                failed_reason = 'to: 无IK可行' if len(ik_failed_to) > 0 else 'to: 全部碰撞'
            else:
                failed_reason = '无共享抓取'
    
    # 准备返回结果（在释放内存之前）
    result = {
        'passed': len(shared_gids) > 0,
        'energy_candidates': len(candidate_gids),
        'ik_feasible_from': len(ik_success_from),
        'ik_feasible_to': len(ik_success_to),
        'ik_failed_from': len(ik_failed_from),
        'ik_failed_to': len(ik_failed_to),
        'collision_failed_from': len(collision_failed_from),
        'collision_failed_to': len(collision_failed_to),
        'shared_grasps': len(shared_gids),
        'valid_grasps': valid_grasps,
        'failed_reason': failed_reason,
        'failed_details': failed_details,
        # 添加 ID 列表用于诊断
        'energy_candidate_ids': list(candidate_gids),
        'ik_from_ids': ik_success_from,
        'ik_to_ids': ik_success_to
    }
    
    # 释放内存（不删除 obj_cmodel，因为它是外部传入的复用对象）
    del shared_gids
    del ik_success_from, ik_failed_from, collision_failed_from
    del ik_success_to, ik_failed_to, collision_failed_to
    del energy_sums, candidate_gids
    if energy_prefilter:
        del from_full, to_full, from_energies, to_energies
        del grasp_features_tensor, grasp_features

    return result

