from .common import *
import argparse,socket,sys
_DEPENDENCIES=None
def dependencies():
 global _DEPENDENCIES
 if _DEPENDENCIES is not None:return _DEPENDENCIES
 sys.path.insert(0,str(PROJ/'access_paper/response_letter/extra_exp'))
 import lib as L
 import _common as C
 import numpy as np,torch
 from paper_sequence_objective import install
 from r21_native_memory import configure_headless_memory
 configure_headless_memory();torch.set_num_threads(1);install(L,C)
 _DEPENDENCIES=(L,C,np,torch)
 return _DEPENDENCIES
def context(t,device):
 L,C,np,torch=dependencies();ebm,_,_=L.load_nll_ebm(t['object'],device);h=L.load_h(t['object'])
 obj,fs=C.setup_object_env(t['object']);grasps=C.load_plan_grasp_candidates(t['object'],top_n=20)
 assert len(grasps)==20
 planners={a:L.make_planner(ebm,h,fs,grasps,device,t['object'],cost_mode='Jseq_plus' if a=='sum' else 'Jseq',lambda_reg=.5 if a=='reg' else 0.,agg='smoothmax' if a=='smax' else 'sum',smooth_alpha=1.) for a in ARMS}
 for arm,planner in planners.items():
  assert planner.joint_lambda==(.5 if arm=='reg' else 0.)
  assert planner.joint_agg==('smoothmax' if arm=='smax' else 'sum')
 init=C.make_T(np.asarray(t['init']['pos']),np.asarray(t['init']['rot']));goal=C.make_T(np.asarray(t['goal']['pos']),np.asarray(t['goal']['rot']))
 return L,C,np,torch,obj,grasps,planners,init,goal
def progress(p,phase,**kw):atomic(p/'progress.json',dict(utc=utc(),pid=os.getpid(),host=socket.gethostname(),phase=phase,**kw))
def generate(t,m,p):
 L,C,np,torch=dependencies();assert torch.cuda.is_available()
 with gpu_lease():
  L,C,np,torch,obj,grasps,ps,init,goal=context(t,'cuda:0');records={};initial_ref=None;rng_ref=None
  for arm in ARMS:
   guard();progress(p,'generation',arm=arm);planner=ps[arm];C.set_init_seed(t['seed']);start=time.perf_counter()
   opt=planner._optimize_N_steps(planner._transform_to_9d(init),planner._transform_to_9d(goal),t['N'],1000,10,.3,L.WORKSPACE,.1,verbose=False,update='langevin')
   torch.cuda.synchronize();elapsed=time.perf_counter()-start;hist=opt['history']
   hp=np.stack(hist['planar_params']);hs=np.stack(hist['skeleton_indices']);own=np.stack([np.asarray(x).reshape(-1) for x in hist['losses']]);assert hp.shape==(11,1000,t['N'],3)
   fingerprint=hashlib.sha256(hp[0].tobytes()+hs[0].tobytes()).hexdigest()
   rng=hashlib.sha256(torch.get_rng_state().numpy().tobytes()+torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest()
   if initial_ref is None:initial_ref=fingerprint;rng_ref=rng
   assert fingerprint==initial_ref,'Unmatched initial candidate pool'
   assert rng==rng_ref,'Unmatched random draw consumption'
   pp=hp[-1];sk=hs[-1]
   with torch.no_grad():
    mid=planner._assemble_poses(torch.as_tensor(pp,dtype=torch.float32,device='cuda:0'),sk)
    a=planner._transform_to_9d(init);b=planner._transform_to_9d(goal)
    final_own=planner._compute_batch_path_loss(a,b,mid).cpu().numpy().reshape(-1)
    common=ps['sum']._compute_batch_path_loss(a,b,mid).cpu().numpy().reshape(-1)
   np.testing.assert_allclose(final_own,own[-1],rtol=1e-5,atol=1e-4)
   order=np.argsort(common,kind='stable')[:50]
   rec=L.record_batch(planner,opt,init,goal)
   seg_min=rec['best_seg_min'].tolist()
   target=p/(arm+'.npz');tmp=p/(arm+'.tmp.npz')
   np.savez_compressed(tmp,history_planar=hp,history_skeleton=hs,history_own=own,final_common=common,selected_indices=order);tmp.replace(target)
   records[arm]=dict(batch_sha256=digest(target),initial_sha256=fingerprint,final_rng_sha256=rng,generation_seconds=elapsed,lambda_reg=.5 if arm=='reg' else 0.,agg='smoothmax' if arm=='smax' else 'sum',actual_lambda=planner.joint_lambda,actual_agg=planner.joint_agg,gate_at_fixed_N=bool(all(v<L.load_h(t['object']) for v in seg_min)),best_segment_min=seg_min)
   del opt,hp,hs,own,mid,pp,sk;torch.cuda.empty_cache()
  atomic(p/'generated.json',dict(manifest_id=m['id'],objective_version=m['objective_version'],task=t['id'],host=socket.gethostname(),backend='cuda:0',gpu=torch.cuda.get_device_name(),torch_version=torch.__version__,paired_initialization=True,paired_random_draws=True,arms=records,utc=utc()))
def metrics(counts):
 n=len(counts);valid=sum(c>0 for c in counts)
 return dict(selected_count=n,valid_count=valid,S50=int(valid>0),SV50=100*valid/n,Zero50=100*(n-valid)/n,Cmin50=sum(counts)/n)
def verify(t,m,p,smoke):
 assert os.environ.get('CUDA_VISIBLE_DEVICES')=='','Verifier must be CPU only'
 L,C,np,torch,obj,grasps,ps,init,goal=context(t,'cpu');_,reasoner=C.setup_robot_and_reasoner(grasps)
 from paper_exact_count_cache import ExactCountCache
 cache=ExactCountCache(L.hard_seq);generated=read(p/'generated.json');assert generated['manifest_id']==m['id'];rows={}
 for arm in ARMS:
  source=p/(arm+'.npz');assert digest(source)==generated['arms'][arm]['batch_sha256'];z=np.load(source);ids=z['selected_indices'].tolist();assert len(ids)==50
  counts=[];start=time.perf_counter()
  for j,index in enumerate(ids):
   guard();pp=z['history_planar'][-1,index];sk=z['history_skeleton'][-1,index]
   value=cache(ps[arm],pp,sk,init,goal,reasoner,obj)[1];counts.append(int(value))
   if smoke and j<3:assert value==L.hard_seq(ps[arm],pp,sk,init,goal,reasoner,obj)[1],'Cache changed analytical predicate'
   if j%10==0:progress(p,'analytical_verification',arm=arm,candidate=j,total=50)
  stat=metrics(counts);assert abs(stat['SV50']+stat['Zero50']-100)<1e-10
  rows[arm]=dict(**stat,counts=counts,selected_indices=ids,verification_seconds=time.perf_counter()-start,generation=generated['arms'][arm])
 result=dict(version=VERSION,objective_version=m['objective_version'],manifest_id=m['id'],task=t['id'],object=t['object'],query=t['query'],fixed_N=t['N'],seed=t['seed'],host=socket.gethostname(),verification_backend='cpu',rows=rows,utc=utc())
 atomic(p/'result.json',result)
 artifacts={name:digest(p/name) for name in ['generated.json','result.json','sum.npz','reg.npz','smax.npz']}
 atomic(p/'artifact_hashes.json',dict(manifest_id=m['id'],files=artifacts))
 atomic(p/('smoke_pass.json' if smoke else 'complete.json'),dict(manifest_id=m['id'],result_sha256=digest(p/'result.json'),artifact_sha256=digest(p/'artifact_hashes.json'),passed=True,utc=utc()))
 progress(p,'complete')
def main():
 q=argparse.ArgumentParser();q.add_argument('mode',choices=['generate','verify']);q.add_argument('task');q.add_argument('--smoke',action='store_true');args=q.parse_args()
 m=validate();assert read(ROOT/'preflight_remote.json')['manifest_id']==m['id'];t=next(t for t in m['tasks'] if t['id']==args.task);check_inputs(t)
 p=ROOT/('smoke' if args.smoke else 'tasks')/t['id'];p.mkdir(parents=True,exist_ok=True)
 try:
  with lock(p/(args.mode+'.lock'),False):
   if not args.smoke and ready(t,m):return
   if args.mode=='generate':generate(t,m,p)
   else:verify(t,m,p,args.smoke)
 except ResourceStop as e:progress(p,'resource_interruption',reason=str(e));sys.exit(75)
if __name__=='__main__':main()
