"""Independent manuscript Eq. Q_pair/J_seq, with native-sized model calls."""
import math
import numpy as np
import torch


def evaluate(ctx, p, sk, ti, tg):
    n, g = len(p), len(ctx.grasps._grasp_list)
    feat = ctx.planner._grasp_feature_tensor()
    mid = ctx.planner._assemble_poses(p[:, None, :], np.asarray(sk)[:, None])
    full = torch.cat((torch.as_tensor(ti, dtype=p.dtype, device=ctx.device).view(1, 1, 9).expand(n, 1, -1),
                      mid, torch.as_tensor(tg, dtype=p.dtype, device=ctx.device).view(1, 1, 9).expand(n, 1, -1)), 1)
    def energy(f):
        x = torch.cat((f[:, None, :].expand(-1, g, -1),
                       feat[None, :, :].expand(n, -1, -1)), 2).reshape(n*g, -1)
        return ctx.model(x).reshape(n, g)
    a = energy(full[:, 0]) + energy(full[:, 1])
    b = energy(full[:, 1]) + energy(full[:, 2])
    q = torch.stack((-(torch.logsumexp(-a, 1)-math.log(g)),
                     -(torch.logsumexp(-b, 1)-math.log(g))), 1)
    j0 = q.sum(1)
    j = j0 + .5*(q[:, 0]-q[:, 1]).square()
    return {'Jseq': j, 'J0': j0}, q


def audit(ctx, p0, sk, ti, tg):
    p = torch.tensor(p0, device=ctx.device, requires_grad=True)
    scores, _ = evaluate(ctx, p, sk, ti, tg)
    mid = ctx.planner._assemble_poses(p[:, None, :], np.asarray(sk)[:, None])
    errors = {}
    for arm, mode in [('Jseq', 'Jseq'), ('J0', 'Jseq_plus')]:
        ctx.planner.cost_mode = mode
        native = ctx.planner._compute_batch_path_loss(ti, tg, mid)
        a, = torch.autograd.grad(scores[arm].sum(), p, retain_graph=True)
        b, = torch.autograd.grad(native.sum(), p, retain_graph=True)
        errors[arm] = dict(value_max=float((native-scores[arm]).abs().max()),
                           gradient_max=float((a-b).abs().max()))
        assert torch.allclose(native, scores[arm], atol=1e-4, rtol=1e-5), errors
        assert torch.allclose(a, b, atol=1e-3, rtol=1e-4), errors
    return errors
