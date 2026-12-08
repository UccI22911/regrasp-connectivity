#!/usr/bin/env python3
"""Portable serial entry to the frozen native generator and analytical checker.
CPU runs are functional reruns, not bitwise replicas of A6000 CUDA random streams.
No original dispatch services, hostname assumptions or reference-result overwrites.
"""
from pathlib import Path
import argparse,json,sys,time
ROOT=Path(__file__).resolve().parents[1]
def main():
 q=argparse.ArgumentParser();q.add_argument('--workspace',type=Path,required=True);q.add_argument('--query',default='bottle_q0000');q.add_argument('--arm',choices=['sum','reg','smax','jh','grad','noise','initial'],default='reg');q.add_argument('--device',default='cuda:0');q.add_argument('--candidates',type=int,default=1000);q.add_argument('--updates',type=int,default=10);q.add_argument('--verify-top',type=int,default=50);q.add_argument('--search',action='store_true');q.add_argument('--out',type=Path,required=True);a=q.parse_args()
 w=a.workspace.resolve();proj=w/'wrs/HuGroup_Qin/Regrasp_generation_project';e=proj/'access_paper/response_letter_2/extra_exp'
 if not (w/'portable_paths.json').is_file():raise ValueError('Run materialize.py first')
 if a.out.exists():raise ValueError('Use a new output directory')
 if not 0<=a.verify_top<=a.candidates:raise ValueError('Invalid top count')
 if a.search and a.verify_top!=50:raise ValueError('Formal search checks all top 50 candidates per visited stage')
 sys.path[:0]=[str(w),str(e),str(proj/'access_paper/response_letter/extra_exp')]
 from table14_fixedN_v2.worker import context
 import numpy as np,torch
 torch.set_num_threads(1)
 m=json.loads((ROOT/'provenance/table14_fixedN_20261121_v2/manifest.json').read_text());t=next(t for t in m['tasks'] if t['id']==a.query)
 L,C,np,torch,obj,grasps,ps,init,goal=context(t,a.device)
 p=ps.get(a.arm,ps['sum'])
 if a.arm=='jh':p=L.make_planner(p.ebm_model,p.ebm_model_shared_grasp_threshold,p.fs_reference_poses,grasps,a.device,t['object'],cost_mode='Jseq_h',lambda_reg=0.,agg='sum')
 if a.verify_top:_,reasoner=C.setup_robot_and_reasoner(grasps)
 a.out.mkdir(parents=True);stages=[]
 for n in (range(1,4) if a.search else [t['N']]):
  C.set_init_seed(t['seed']);tick=time.perf_counter();update={'grad':'grad','noise':'nograd'}.get(a.arm,'langevin');iterations=0 if a.arm=='initial' else a.updates
  opt=p._optimize_N_steps(p._transform_to_9d(init),p._transform_to_9d(goal),n,a.candidates,iterations,.3,L.WORKSPACE,.1,verbose=False,update=update)
  h=opt['history'];pp=np.stack(h['planar_params']);sk=np.stack(h['skeleton_indices']);own=np.stack([np.asarray(x).reshape(-1) for x in h['losses']])
  with torch.no_grad():
   mids=p._assemble_poses(torch.as_tensor(pp[-1],dtype=torch.float32,device=a.device),sk[-1]);score=ps['sum']._compute_batch_path_loss(p._transform_to_9d(init),p._transform_to_9d(goal),mids).cpu().numpy().reshape(-1)
  ids=np.argsort(score,kind='stable')[:a.verify_top];counts=[int(L.hard_seq(ps['sum'],pp[-1,i],sk[-1,i],init,goal,reasoner,obj)[1]) for i in ids]
  np.savez_compressed(a.out/f'N{n}.npz',history_planar=pp,history_skeleton=sk,history_own=own,final_common=score,selected_indices=ids,counts=counts)
  stages.append(dict(N=n,counts=counts,success=any(c>0 for c in counts),component_seconds=time.perf_counter()-tick));print(stages[-1],flush=True)
  if a.search and stages[-1]['success']:break
 (a.out/'result.json').write_text(json.dumps(dict(query=t,arm=a.arm,device=a.device,candidates=a.candidates,updates=iterations,verify_top=a.verify_top,formal_settings=a.candidates==1000 and a.updates==10 and a.verify_top==50,stages=stages),indent=2)+'\n')
if __name__=='__main__':main()
