"""Opt-in implementation of the manuscript edge-wise objective; no joint triplets."""
from __future__ import annotations
import math
import numpy as np
import torch

VERSION = 'paper-pairwise-qsum-v1'


def energy_loss(energies, lambda_reg=0.5, agg='sum', smooth_alpha=1.0):
    # (batch, poses, grasps), including the fixed endpoints.
    edges = energies[:, :-1] + energies[:, 1:]
    q = -torch.logsumexp(-edges, dim=-1) + math.log(energies.shape[-1])
    if agg == 'smoothmax':
        return smooth_alpha * torch.logsumexp(q / smooth_alpha, dim=1)
    if agg != 'sum':
        raise ValueError(agg)
    if edges.shape[1] == 1:
        return q[:, 0]
    return q.sum(dim=1) + lambda_reg * ((q[:, :-1] - q[:, 1:]) ** 2).mean(dim=1)



def planner_class(Base):
    class JointPlanner(Base):
        def __init__(self, *args, lambda_reg=None, agg='sum', smooth_alpha=1.0, **kwargs):
            cost = kwargs.get('cost_mode', 'Jseq')
            self.paper_truncated = cost == 'Jseq_h'
            self.joint_lambda = (0.0 if cost == 'Jseq_plus' else 0.5) if lambda_reg is None else lambda_reg
            self.joint_agg = agg
            self.joint_smooth_alpha = smooth_alpha
            # Avoid the old independent-pair branch throughout this opt-in class.
            kwargs['path_loss_mode'] = 'pairwise_sum'
            super().__init__(*args, **kwargs)

        def _compute_batch_path_loss(self, init_pose_9d, goal_pose_9d, mid_poses_9d,
                                     test_mode=False, balance_loss_flag=False):
            mid = mid_poses_9d
            batch = mid.shape[0]
            g = self._grasp_feature_tensor()
            count = g.shape[0]

            def evaluate(pose):
                pose = torch.as_tensor(pose, dtype=mid.dtype, device=mid.device)
                if pose.ndim == 1:
                    x = torch.cat([pose[None].expand(count, -1), g], dim=-1)
                    return self.ebm_model(x).reshape(1, count).expand(batch, -1)
                if pose.shape != (batch, 9):
                    raise ValueError(f'Unexpected pose shape: {pose.shape}')
                x = torch.cat([pose[:, None].expand(-1, count, -1),
                               g[None].expand(batch, -1, -1)], dim=-1)
                flat = x.reshape(batch * count, -1)
                # Bound activation memory without changing the formula or RNG.
                from torch.utils.checkpoint import checkpoint
                parts = []
                for chunk in flat.split(4096):
                    if torch.is_grad_enabled() and chunk.requires_grad:
                        parts.append(checkpoint(self.ebm_model, chunk, use_reentrant=False, preserve_rng_state=False))
                    else:
                        parts.append(self.ebm_model(chunk))
                return torch.cat(parts).reshape(batch, count)

            energies = torch.stack([evaluate(init_pose_9d)] +
                                   [evaluate(mid[:, i]) for i in range(mid.shape[1])] +
                                   [evaluate(goal_pose_9d)], dim=1)
            if self.paper_truncated:
                edges = energies[:, :-1] + energies[:, 1:]
                active = edges < self.ebm_model_shared_grasp_threshold
                present = active.any(dim=-1)
                logits = (-edges).masked_fill(~active, -torch.inf)
                # Empty active sets have exactly constant zero cost/gradient.
                safe = torch.where(present[..., None], logits, torch.zeros_like(logits))
                q = -torch.logsumexp(safe, dim=-1)
                return torch.where(present, q, torch.zeros_like(q)).sum(dim=1)
            return energy_loss(energies, self.joint_lambda, self.joint_agg, self.joint_smooth_alpha)

    return JointPlanner


def install(L, C):
    """Install only in the new worker process; existing/R2-1 source stays intact."""
    Base = C.get_cost_mode_planner_class()
    JointPlanner = planner_class(Base)

    def make_planner(ebm, h, fs_ref, grasp_list, device, obj, cost_mode='Jseq',
                     path_loss_mode='pairwise_sum', lambda_reg=None, pair_model=None,
                     reg_reduce='mean', skeleton_mode='random', agg='sum', smooth_alpha=1.0):
        if pair_model is not None or reg_reduce != 'mean':
            raise ValueError('Unsupported comparator in frozen joint rerun')
        return JointPlanner(ebm_model=ebm, shared_grasp_threshold=h,
                            fs_reference_poses=fs_ref, grasp_list=grasp_list,
                            device=device, cost_mode=cost_mode,
                            use_ee_value=C.use_ee_value_for_object(obj),
                            skeleton_mode=skeleton_mode, lambda_reg=lambda_reg,
                            agg=agg, smooth_alpha=smooth_alpha)

    L.make_planner = make_planner
    C.get_cost_mode_planner_class = lambda: JointPlanner
    return JointPlanner
