from .common import *
import csv,collections,sys,shutil
def main():
 if (ROOT/'manifest.json').exists():raise RuntimeError('Refusing to overwrite manifest')
 sys.path.insert(0,str(PROJ/'access_paper/response_letter/extra_exp'))
 import lib as L
 import _common as C
 source=EXTRA/'reports/paper_fill_20261117/table10_deduplicated.csv'
 rows=list(csv.DictReader(source.open()));queries={}
 for r in rows:
  key=(r['object'],int(r['pair_id']));v=dict(object=r['object'],query=int(r['pair_id']),i=int(r['i']),j=int(r['j']),N=int(r['graph_N']))
  assert key not in queries or queries[key]==v
  queries[key]=v
 assert len(queries)==5443 and len(rows)==21772
 inputs={str(source):digest(source)};objects={};tasks=[]
 for obj in L.ALL_OBJS:
  paths=L.nll_paths(obj);cfg=C.get_object_paths(obj);pack=L.load_flat(obj)
  files=[paths['flat'],paths['ckpt'],paths['thr'],pack['meta']['data_path'],cfg['mesh'],cfg['grasp']]
  fs=C.OBJECT_REGISTRY.get(obj,{}).get('fs_poses_pickle')
  if fs:files.append(str(Path(C.BASE_DIR)/fs) if not Path(fs).is_absolute() else fs)
  hashes={str(Path(x).resolve()):digest(x) for x in files}
  inputs.update(hashes);poses=L.raw_poses(obj)
  objects[obj]=dict(inputs=hashes,model=paths['ckpt'],threshold=L.load_h(obj))
  for v in sorted((v for v in queries.values() if v['object']==obj),key=lambda x:x['query']):
   a,b=poses[v['i']],poses[v['j']]
   tasks.append(dict(id=f'{obj}_q{v["query"]:04d}',**v,seed=0,host='remote',init=dict(pos=a[0].tolist(),rot=a[1].tolist()),goal=dict(pos=b[0].tolist(),rot=b[1].tolist()),inputs=hashes))
 files=list(Path(__file__).parent.glob('*.py'))+[Path(__file__).parent/'SETUP.md',PROJ/'access_paper/response_letter/extra_exp/lib.py',PROJ/'extra_experimenets/_common.py',EXTRA/'paper_sequence_objective.py',EXTRA/'paper_exact_count_cache.py',EXTRA/'r21_native_memory.py',EXTRA/'paper_runtime.py']
 native=PROJ/'experiments/exp2_transfer_pose/mid_pose_traj_opt'
 files += [native/'mid_pose_traj_optimization.py',native/'trajectory_validator.py',PROJ/'train/energy_model_train.py']
 # Include native geometry dependencies already frozen by the audited trajectory manifest.
 prior=read(EXTRA/'results/r21_trajectory_g20_20261119_v1/manifest.json')
 files += [Path(x) for x in prior['sources'] if Path(x).suffix=='.py' and Path(x).exists()]
 sources={str(p.resolve()):digest(p) for p in files}
 for p in (PROJ/'extra_experimenets/extra_object_related/fs_reference_poses').glob('*.pickle'):inputs[str(p)]=digest(p)
 m=dict(version=VERSION,created_utc=utc(),objective_version='paper-pairwise-qsum-v1',protocol=dict(query_count=5443,method_groups=16329,model_poses=10000,grasps=20,batch=1000,iterations=10,lr=.3,noise=.1,workspace=L.WORKSPACE,seed=0,N='fixed registered graph_N, same across methods',ranking='common plain J_seq, stable argsort, final batch top50',prediction_gate='diagnostic only, no stopping',analytical_predicate='original full IK/collision shared-grasp chain, no energy prefilter',metrics=['query S50','query-averaged SV50','Zero50','mean Cmin50']),objects=objects,tasks=tasks,sources=sources,inputs=inputs,source_csv_sha256=digest(source),limits=dict(cpus=list(range(1,20)),total_workers=19,gpu_workers=3,reserve_gpu_mib=4096,reserve_ram_mib=12288))
 m['id']=identity(m);atomic(ROOT/'manifest.json',m)
 for p,h in sources.items():
  dst=ROOT/'source_snapshots'/h/Path(p).name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dst)
 print(json.dumps(dict(id=m['id'],queries=len(tasks),method_groups=3*len(tasks),groups=dict(collections.Counter(f'{t["object"]}/N{t["N"]}' for t in tasks)),sources=len(sources),inputs=len(inputs))))
if __name__=='__main__':main()
