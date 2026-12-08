"""Differentiable SAT on the CollisionBoxes used by the WRS verifier.

Only the optimizer loss uses this module. No hard collision acceptance gate,
new planner, grasp switch, or best-feasible-iterate substitution is added.
"""
import numpy as np
import torch
from panda3d.core import CollisionBox, Point3, Vec3
import wrs.modeling._panda_cdhelper as mph
import nova2_diff as D


def box_penetration(a, ra, ha, b, rb, hb, margin=.001):
    """Positive SAT overlap or safety-margin violation for paired oriented boxes."""
    ra,rb=torch.broadcast_tensors(ra,rb)
    aa, bb = ra.transpose(-1, -2), rb.transpose(-1, -2)
    cross = torch.linalg.cross(aa.unsqueeze(-2), bb.unsqueeze(-3), dim=-1)
    axes = torch.cat([aa, bb, cross.flatten(-3, -2)], dim=-2)
    norms = axes.norm(dim=-1, keepdim=True)
    axes = axes / norms.clamp_min(1e-6)
    radius_a = ((axes @ ra).abs() * ha.unsqueeze(-2)).sum(-1)
    radius_b = ((axes @ rb).abs() * hb.unsqueeze(-2)).sum(-1)
    gap = ((b-a).unsqueeze(-2)*axes).sum(-1).abs()-radius_a-radius_b
    gap = gap.masked_fill(norms.squeeze(-1) < 1e-6, -1e6)
    return torch.relu(margin-gap.amax(-1))


def local_boxes(root):
    boxes = []
    for node in root.findAllMatches('**/+CollisionNode'):
        for solid in node.node().getSolids():
            if not isinstance(solid, CollisionBox):
                raise ValueError(f'Unsupported verifier primitive: {type(solid).__name__}')
            center = np.asarray(root.getRelativePoint(node, solid.getCenter()), float)
            axes = np.column_stack([np.asarray(root.getRelativeVector(node, Vec3(*v)), float)
                                    for v in np.eye(3)])
            scale = np.linalg.norm(axes, axis=0)
            half = (np.asarray(solid.getMax())-np.asarray(solid.getMin()))*.5*scale
            boxes.append((center, axes/scale, half))
    if not boxes:
        raise ValueError('Verifier has no collision boxes')
    return boxes


class CollisionGeometry:
    def __init__(self, scene, jaw):
        robot, obj = scene['ctx']['robot'], scene['ctx']['obj_cm']
        if robot.oiee_list:
            raise ValueError('Extract collision geometry with an empty hand')
        old_q, old_jaw = robot.get_jnt_values().copy(), robot.get_ee_values()
        try:
            robot.goto_given_conf(jnt_values=np.zeros(6), ee_values=jaw)
            _, _, frames = D.tcp_pose(torch.zeros((1,6), dtype=torch.float64))
            frames = frames[0].numpy()
            arm = {j.lnk.uuid:i for i,j in enumerate(robot.manipulator.jlc.jnts)}
            ee = {x.uuid for x in robot.end_effector.cdelements}
            self.centers, self.rotations, self.half, self.frames = [], [], [], []
            by_uuid, self.external, self.inner = {}, [], []
            cces = list(robot.cc.cce_dict.values())
            for cce in cces:
                link = cce.lnk
                frame_id = arm.get(link.uuid, 5 if link.uuid in ee else -1)
                frame = frames[frame_id] if frame_id >= 0 else np.eye(4)
                ids=[]
                for center, rotation, half in local_boxes(cce.tfd_cdprim):
                    world_p = link.gl_pos + link.gl_rotmat @ center
                    world_r = link.gl_rotmat @ rotation
                    ids.append(len(self.centers))
                    self.centers.append(frame[:3,:3].T @ (world_p-frame[:3,3]))
                    self.rotations.append(frame[:3,:3].T @ world_r)
                    self.half.append(half); self.frames.append(frame_id)
                by_uuid[link.uuid]=ids
                if link.uuid in arm or link.uuid in ee:
                    self.external.extend(ids)
                if bool(cce.get_cdmask(type='into') & mph.bitmask_inner):
                    self.inner.extend(ids)
            pairs=set()
            for cce in cces:
                for into_list in cce.cce_into_dict.values():
                    for other in into_list:
                        for a in by_uuid[cce.lnk.uuid]:
                            for b in by_uuid[other.lnk.uuid]:pairs.add(tuple(sorted((a,b))))
            self.pairs=sorted(pairs)
            self.no_gripper=[i for uid,ids in by_uuid.items() if uid in arm for i in ids]
            self.env=by_uuid[robot.body.lnk_list[0].uuid]
            self.object_boxes=local_boxes(obj.cdprim)
            self.vertices=np.asarray(obj.trm_mesh.convex_hull.vertices).copy()
        finally:
            robot.goto_given_conf(jnt_values=old_q, ee_values=old_jaw)
        self._tensors={}

    def tensors(self, q):
        key=(str(q.device),q.dtype)
        if key not in self._tensors:
            self._tensors[key]=tuple(q.new_tensor(np.asarray(x)) for x in
                                     (self.centers,self.rotations,self.half,self.vertices))
        return self._tensors[key]

    def world(self,q):
        centers,rotations,half,_=self.tensors(q)
        _,_,frames=D.tcp_pose(q)
        identity=torch.eye(4,device=q.device,dtype=q.dtype).expand(len(q),1,4,4)
        frames=torch.cat([identity,frames],1)
        transforms=frames[:,np.asarray(self.frames)+1]
        r=transforms[...,:3,:3]
        return ((r@centers[...,None]).squeeze(-1)+transforms[...,:3,3],r@rotations,half)

    def cost(self,q,mode,pos=None,rot=None,rel=None):
        q=q.reshape(-1,6)
        # Include interval midpoints in the optimizer, not only saved waypoints.
        if len(q)>1:q=torch.cat([q,(q[:-1]+q[1:])*.5])
        c,r,h=self.world(q)
        left=[x[0] for x in self.pairs];right=[x[1] for x in self.pairs]
        cost=box_penetration(c[:,left],r[:,left],h[left],c[:,right],r[:,right],h[right]).sum(-1)
        held=rel is not None
        if held:
            p,t,_=D.tcp_pose(q);pos=p+(t@rel[0][...,None]).squeeze(-1);rot=t@rel[1]
        if pos is not None:
            pos=pos.expand(len(q),3);rot=rot.expand(len(q),3,3)
            ids=([i for i in self.inner if i not in self.env] if held else
                 (self.no_gripper if mode=='open_line' else self.external))
            for center,rotation,half in self.object_boxes:
                oc=pos+(rot@q.new_tensor(center)[...,None]).squeeze(-1)
                orot=rot@q.new_tensor(rotation);oh=q.new_tensor(half)
                cost=cost+box_penetration(c[:,ids],r[:,ids],h[ids],oc[:,None],orot[:,None],oh).sum(-1)
                if held:
                    # The table support exception uses mesh geometry exactly
                    # as the final verifier does; the other environment box
                    # retains its original padded primitive.
                    for i in self.env:
                        if float(self.centers[i][2]) < -.1:
                            vertices=self.tensors(q)[3]
                            xyz=(rot@vertices.T).transpose(-1,-2)+pos[:,None]
                            overlap=((xyz[...,:2].amin(1)<c[:,i,:2]+h[i,:2]) &
                                     (xyz[...,:2].amax(1)>c[:,i,:2]-h[i,:2])).all(-1)
                            cost=cost+torch.relu(-xyz[...,2].amin(1)-.001)*overlap
                        else:
                            cost=cost+box_penetration(oc,orot,oh,c[:,i],r[:,i],h[i])
        # Per-segment mean keeps the common penalty scale independent of the
        # original RRT waypoint count. All four arms use identical samples.
        return cost.mean()
