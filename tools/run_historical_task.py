#!/usr/bin/env python3
"""Serial portable adapter for the retained pose-budget/cross-EE worker families.
Only operational initialization, output metadata and in-memory path lookup are adapted.
Scientific generation, calibration and analytical checks call the released source.
"""
from pathlib import Path
import argparse,json,gzip,sys,hashlib,contextlib,time,os
ROOT=Path(__file__).resolve().parents[1]
PREFIXES=['/home/lqin/Desktop/2nd_paper_access/wrs','/home/lqin/Desktop/qinl/wrs','/home/lqin/Desktop/wrs']
def main():
 q=argparse.ArgumentParser();q.add_argument('--workspace',type=Path);q.add_argument('--task');q.add_argument('--list-family',choices=['pose_budget','cross_ee']);q.add_argument('--device',default='cuda:0');q.add_argument('--check-only',action='store_true');q.add_argument('--out',type=Path);a=q.parse_args()
 definitions=json.loads(gzip.decompress((ROOT/'data/task_definitions.json.gz').read_bytes()))
 if a.list_family:
  seen=set()
  for t in definitions:
   key=(t['object'],t.get('budget'),t.get('train'),t.get('test'),t.get('model'))
   if t['family']==a.list_family and key not in seen:print(t['id'],key);seen.add(key)
  return
 if not a.workspace or not a.task:raise ValueError('Provide --workspace and --task, or --list-family')
 w=a.workspace.resolve();p=w/'wrs/HuGroup_Qin/Regrasp_generation_project';e=p/'access_paper/response_letter_2/extra_exp';old=p/'access_paper/response_letter/extra_exp';sys.path[:0]=[str(w),str(e),str(old)]
 import torch
 from run_non_r21_paper_worker import Worker,C,L,module
 from paper_worker_families import PaperFamilies
 from paper_sequence_objective import install
 from r21_native_memory import configure_headless_memory
 configure_headless_memory();torch.set_num_threads(1);install(L,C)
 # Flat-data metadata still contains its original absolute data_path. Resolve it
 # in memory; source pickles/checkpoints and their SHA256 remain untouched.
 original=L.load_pickle
 def relocate(v):
  if isinstance(v,str):
   for prefix in PREFIXES:
    if v==prefix or v.startswith(prefix+'/'):return str(w)+v[len(prefix):]
  if isinstance(v,dict):return {k:relocate(x) if k in ['meta','data_path','grasp_path'] else x for k,x in v.items()}
  return v
 L.load_pickle=lambda path:relocate(original(path))
 t=next(t for t in definitions if t['id']==a.task)
 # Import both dynamically loaded helpers now so missing dependencies are caught
 # without any GPU generation or analytical query execution.
 helper=e/'paper_pose_budget_support.py' if t['family']=='pose_budget' else old/'e5_cross_ee/support.py'
 module('portable_family_preflight',helper)
 if a.check_only:print(json.dumps(dict(passed=True,task=t['id'],family=t['family'],scope='imports/path adapter only; no formal computation')));return
 if not a.out or a.out.exists():raise ValueError('Provide a new, nonexistent output directory')
 a.out.mkdir(parents=True)
 class PortableWorker(Worker):
  def __init__(self):
   self.root=a.out;self.task=t;self.out=a.out/'tasks'/t['id'];self.out.mkdir(parents=True);self.obj=t['object'];self.device=torch.device(a.device);self.gpu_slots=1;self.query=None;self.phase='loading';self.manifest_sha=hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest();self.progress()
  def save(self,key,row):
   target=self.out/'results';target.mkdir(exist_ok=True);(target/(key+'.json')).write_text(json.dumps(dict(kind='independent_portable_rerun',reference_task=t['id'],object=self.obj,device=str(self.device),row=row),indent=2,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))+'\n');self.progress(saved=key)
  def done(self,key):return (self.out/'results'/(key+'.json')).is_file()
 if str(a.device).startswith('cuda') and not torch.cuda.is_available():raise RuntimeError('Requested CUDA unavailable')
 worker=PortableWorker();beg=time.perf_counter()
 if t['family']=='pose_budget':PaperFamilies.run_pose_budget(worker)
 else:PaperFamilies.run_cross_ee(worker)
 (a.out/'portable_run.json').write_text(json.dumps(dict(task=t,device=a.device,reference_source_manifest='non_r21_paper_20261117',component_seconds=time.perf_counter()-beg,source='preserved scientific worker family with independent operational adapter'),indent=2)+'\n')
if __name__=='__main__':main()
