#!/usr/bin/env python3
"""Reaggregate the released query records. Does not read reference_tables or run training."""
from pathlib import Path
import argparse,collections,csv,gzip,json
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OBJS=['bottle','mug','bunny_lowpoly','big_screwer','cracker_box','pitcher','chips_can','power_drill']

def load(name):
 p=ROOT/'data'/name
 return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_text())
def mean(v):return float(np.mean(v)) if len(v) else None
def ci(v,draws=10000,seed=20261121):
 if len(v)<2 or not draws:return (None,None)
 v=np.asarray(v,dtype=float);r=np.random.default_rng(seed);b=[]
 for i in range(0,draws,128):b.extend(v[r.integers(len(v),size=(min(128,draws-i),len(v)))].mean(1))
 return tuple(float(x) for x in np.quantile(b,[.025,.975]))
def estimate(v,draws,seed=20261121):
 lo,hi=ci(v,draws,seed);return dict(n=len(v),mean=mean(v),ci95_low=lo,ci95_high=hi)
def metrics(row):
 c=np.asarray(row['counts'],int);assert len(c)==50 and np.all(c>=0)
 return dict(SV50=float(100*np.mean(c>0)),Zero50=float(100*np.mean(c==0)),Cmin50=float(c.mean()),S50=float(100*np.any(c>0)))
def aggregate(records,keys,values):
 g=collections.defaultdict(list)
 for r in records:g[tuple(r[k] for k in keys)].append(r)
 return [dict(zip(keys,k),n=len(rs),**{v:mean([r[v] for r in rs]) for v in values}) for k,rs in g.items()]
def export(out,name,rows):
 p=out/(name+'.csv');keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,keys);w.writeheader();w.writerows(rows)
 print(name,len(rows))

def main():
 a=argparse.ArgumentParser();a.add_argument('--out',type=Path,default=ROOT/'outputs');a.add_argument('--bootstrap',type=int,default=10000,help='0 for fast point estimates; publication uses 10000');args=a.parse_args();out=args.out;out.mkdir(parents=True,exist_ok=True);b=args.bootstrap
 # Table 1: retained pair-evaluation summaries, not freshly recomputed EBM inference.
 export(out,'table_01',[dict(object=r['obj'],test_pairs=r['n_test_pairs'],connected_pairs=r['n_connected_test_pairs'],rho=r['spearman_all']['rho'],rho_positive=r['spearman_pos']['rho'],FPR_percent=100*r['pair_gate_fpr_fnr']['fpr'],FNR_percent=100*r['pair_gate_fpr_fnr']['fnr']) for r in load('pair_score.json.gz')])
 controls=load('generation_controls.json.gz');fixed=load('fixed_n.json.gz');jh1=load('jh_n1.json.gz');jh23=load('jh_n23.json.gz');search=load('verified_horizon.json.gz')
 # Same query records can contribute to different tables, never as extra independent queries.
 n1=[];cross=[];fx=[]
 for r in jh1:
  for arm,row in r['rows'].items():n1.append(dict(object=r['object'],N=1,arm=arm,**metrics(row)))
 for r in controls:
  for arm,row in r['cross'].items():cross.append(dict(object=r['object'],N=r['N'],arm=arm,**metrics(row)))
 for r in fixed:
  for arm,row in r['rows'].items():fx.append(dict(object=r['object'],N=r['fixed_N'],arm=arm,**metrics(row)))
 vals=['SV50','Cmin50','Zero50','S50']
 # Include query-equal overall rows, not an average of object means.
 def allrows(rr):return rr+[dict(r,object='ALL') for r in rr]
 t2=[dict(panel='matched_updates',**r) for r in aggregate(allrows(n1),['object','arm'],vals)]
 t2 += [dict(panel='cross_ranking',**r) for r in aggregate(allrows([r for r in cross if r['N']==1]),['object','arm'],vals)]
 export(out,'table_02',t2)
 t3=[dict(panel='fixed_N',**r) for r in aggregate(fx,['object','N','arm'],vals)]
 # Explicit empty cells for every object/horizon/arm.
 seen={(r['object'],r['N'],r['arm']) for r in t3}
 for o in OBJS:
  for n in [1,2,3]:
   for arm in ['sum','reg','smax']:
    if (o,n,arm) not in seen:t3.append(dict(panel='fixed_N',object=o,N=n,arm=arm,n=0,**{v:None for v in vals}))
 sr=[]
 for r in search:
  for arm,x in r['outcomes'].items():sr.append(dict(object=r['object'],graph_N=r['graph_N'],arm=arm,query=r['task'],**{k:x[k] for k in ['success','returned_N','visited_horizons','generated_candidates','update_steps','analytical_candidates']}))
 for o in OBJS:
  for arm in ['sum','reg','smax']:
   rr=[r for r in sr if r['object']==o and r['arm']==arm]
   t3.append(dict(panel='verification_search',object=o,arm=arm,n=len(rr),successes=sum(r['success'] for r in rr)))
 export(out,'table_03',t3)
 t4=[dict(panel='bottleneck',**r) for r in aggregate(fx,['arm'],['Cmin50'])]
 for n in [1,2,3,'ALL']:
  t4 += [dict(panel='cross_ranking',N=n,**r) for r in aggregate([x for x in cross if n=='ALL' or x['N']==n],['arm'],vals)]
 for arm in ['sum','reg','smax']:
  rr=[r for r in sr if r['arm']==arm]
  t4.append(dict(panel='verification_search',arm=arm,n=len(rr),successes=sum(r['success'] for r in rr),budget_exhausted=sum(not r['success'] for r in rr),mean_checks=mean([r['analytical_candidates'] for r in rr]),**{f'returned_N{n}':sum(r['returned_N']==n for r in rr) for n in [1,2,3]},**{f'graph_N{n}_success':sum(r['success'] for r in rr if r['graph_N']==n) for n in [1,2,3]}))
 export(out,'table_04',t4)
 graph=load('graph_motion.json.gz');t5=[]
 # Legacy CSV `j` is the ordinary sum, `jseq` includes lambda=.5.
 for o in OBJS:
  for n in [1,2,3]:
   rr=[r for r in graph if r['object']==o and int(r['N'])==n]
   for arm in ['j','jseq','share','rand']:
    t5.append(dict(object=o,N=n,arm={'j':'sum','jseq':'reg'}.get(arm,arm),n=len(rr),first_call_successes=sum(int(r[arm+'_ok1']) for r in rr) if rr else None,mean_calls=mean([float(r[arm+'_calls']) for r in rr])))
 export(out,'table_05',t5)
 motion=load('trajectory.json.gz');cells=motion['cells'];t6=[]
 for condition in ['Cold','Warm']:
  for o in OBJS+['ALL']:
   rr=[r for r in cells if r['condition']==condition and (o=='ALL' or r['object']==o)]
   grouped=collections.defaultdict(dict)
   for r in rr:grouped[r['query']][r['arm']]=r
   common=sorted(q for q,arms in grouped.items() if len(arms)==4 and all(x['final_exec'] for x in arms.values()))
   for arm in ['C','R','J0','J']:
    ar=[r for r in rr if r['arm']==arm];lens=[grouped[q][arm]['final_length'] for q in common];lo,hi=ci(lens,b,20261119)
    t6.append(dict(condition=condition,object=o,arm=arm,n=len(ar),first_success=sum(r['first_step'] is not None and r['first_step']<=5 for r in ar),final_success=sum(r['final_exec'] for r in ar),common_n=len(common),common_length_mean=mean(lens),common_length_ci_low=lo,common_length_ci_high=hi,warm_common_initial_mean=mean([grouped[q][arm]['warm_initial_length'] for q in common]) if condition=='Warm' else None,mean_IK=mean([r['total_ik'] for r in ar]),mean_RRT=mean([r['total_rrt'] for r in ar])))
 export(out,'table_06',t6)
 # Fresh evaluation scores released from checkpoints and the exact held-out record IDs.
 from sklearn.metrics import precision_score,recall_score,f1_score,roc_auc_score,precision_recall_curve,auc,average_precision_score
 t7=[]
 for o in OBJS:
  z=np.load(ROOT/'data/single_pose'/f'{o}.npz');y=z['labels'];e=z['energies'];h=float(z['threshold']);pred=e<h;p,r,_=precision_recall_curve(y,-e)
  t7.append(dict(object=o,n=len(y),threshold=h,precision=float(precision_score(y,pred)),recall=float(recall_score(y,pred)),F1=float(f1_score(y,pred)),ROC_AUC=float(roc_auc_score(y,-e)),PR_AUC=float(average_precision_score(y,-e))))
 export(out,'table_07',t7)
 t8=[]
 for r in load('matched_models.json.gz'):
  for arm in ['composed','pairwise']:
   x=r[arm];t8.append(dict(object=r['obj'],training_poses=r['data_size'],arm=arm,pair_AUROC=100*x['pair_auroc'],pair_AP=100*x['pair_ap'],FPR=100*x['pair']['fpr'],FNR=100*x['pair']['fnr']))
 export(out,'table_08',t8)
 t9=[]
 for x in load('grasp_approximation.json.gz'):
  t9 += [dict(object=x['object'],**r) for r in aggregate(x['rows'],['m','mode'],['mae','spearman'])]
 export(out,'table_09',t9)
 # Cold connectivity and Warm telescoping decomposition use all methods on common query units.
 t10=[]
 for arm in ['C','R','J0','J']:
  cold=[r for r in cells if r['condition']=='Cold' and r['arm']==arm]
  t10.append(dict(panel='Cold',arm=arm,n=len(cold),connected_k5=mean([r['checkpoints'][0]['connected_fraction'] for r in cold]),connected_k20=mean([r['checkpoints'][-1]['connected_fraction'] for r in cold]),Cmin_k20=mean([r['checkpoints'][-1]['mean_Cmin'] for r in cold]),new_paths_after_k5=mean([sum(c['new_candidate_success_count'] for c in r['checkpoints'][1:]) for r in cold])))
 warm=collections.defaultdict(dict)
 for r in cells:
  if r['condition']=='Warm':warm[r['query']][r['arm']]=r
 common=sorted(q for q,x in warm.items() if len(x)==4 and all(r['provided_decomposition_complete'] for r in x.values()))
 for arm in ['C','R','J0','J']:
  rr=[warm[q][arm] for q in common];ks=['provided_continuous_gain','provided_replan_gain','selection_gain','total_shortening']
  t10.append(dict(panel='Warm_common_decomposition',arm=arm,n=len(rr),**{k:mean([r[k] for r in rr]) for k in ks}))
 export(out,'table_10',t10)
 t10p=[]
 g={a0:{r['query']:r for r in cells if r['condition']=='Cold' and r['arm']==a0} for a0 in ['J0','R']}
 qs=sorted(g['J0']);v=[100*(g['J0'][q]['checkpoints'][0]['connected_fraction']-g['R'][q]['checkpoints'][0]['connected_fraction']) for q in qs]
 t10p.append(dict(panel='Cold_J0_minus_R',metric='connected_k5_pp',**estimate(v,b,20261119)))
 for k in ['provided_continuous_gain','provided_replan_gain','selection_gain','total_shortening']:
  v=[warm[q]['J0'][k]-warm[q]['C'][k] for q in common];t10p.append(dict(panel='Warm_J0_minus_C',metric=k,**estimate(v,b,20261119)))
 export(out,'table_10_paired',t10p)
 t11=[]
 for condition in ['Cold','Warm']:
  for a0,a1 in [('J0','C'),('J0','R'),('J','J0')]:
   g=collections.defaultdict(dict)
   for r in cells:
    if r['condition']==condition:g[r['query']][r['arm']]=r
   qs=sorted(q for q,x in g.items() if x[a0]['final_exec'] and x[a1]['final_exec']);v=[g[q][a0]['final_length']-g[q][a1]['final_length'] for q in qs]
   t11.append(dict(condition=condition,comparison=a0+'-'+a1,**estimate(v,b,20261119)))
 export(out,'table_11',t11)
 # Published query-paired contrasts, regenerated from paired records (not saved means).
 t12=[]
 for n in [1,2,3,'ALL']:
  rr=[r for r in controls if n=='ALL' or r['N']==n]
  for rank in ['sum','reg']:
   v=[metrics(r['cross']['reg/'+rank])['SV50']-metrics(r['cross']['sum/'+rank])['SV50'] for r in rr]
   t12.append(dict(panel='generation',N=n,rank=rank,**estimate(v,b)))
 for arm in ['reg','smax']:
  rr=search;v=[100*(r['outcomes'][arm]['success']-r['outcomes']['sum']['success']) for r in rr]
  t12.append(dict(panel='search_success',arm=arm,**estimate(v,b,20261122)))
  rr=[r for r in search if r['outcomes'][arm]['success'] and r['outcomes']['sum']['success']];v=[r['outcomes'][arm]['returned_N']-r['outcomes']['sum']['returned_N'] for r in rr]
  t12.append(dict(panel='search_common_returned_N',arm=arm,**estimate(v,b,20261122)))
 export(out,'table_12',t12)
 t13=[]
 for o in OBJS+['ALL']:
  rr=[r for r in jh1 if o=='ALL' or r['object']==o]
  for first,second,name in [('sum','noise','gradient_contribution'),('reg','sum','regularizer_contribution')]:
   v=[metrics(r['rows'][first])['SV50']-metrics(r['rows'][second])['SV50'] for r in rr];t13.append(dict(panel='paired_N1',object=o,comparison=name,**estimate(v,b)))
 alljh=[dict(object=r['object'],N=r['N'],arm='jh',**metrics(r['rows']['jh'])) for r in jh1+jh23]
 t13 += [dict(panel='bottleneck',**r) for r in aggregate(fx+alljh,['object','N','arm'],['Cmin50'])]
 export(out,'table_13',t13)
 legacy=load('threshold_gap.json.gz');t14=[]
 for o in OBJS:
  rr=[r for r in legacy if r['object']==o];q=len(rr)
  t14.append(dict(object=o,n=q,graph_selected_gap=100*mean([r['dh']-r['v_sel'] for r in rr]),in_batch_miss=100*mean([bool(r['dh']) and bool(r['r_ret']) and not r['v_sel'] and bool(r['s_50']) for r in rr]),batch_failure=100*mean([bool(r['r_ret']) and not r['s_50'] for r in rr]),no_return=100*mean([bool(r['dh']) and not r['r_ret'] for r in rr]),later_horizon_success=100*mean([r['continuation']['v_next'] for r in rr])))
 export(out,'table_14',t14)
 t15=[]
 for r in load('threshold_replay.json.gz'):
  for gate in ['hF1',r['selected_plan']]:
   x=r['test_'+gate];t15.append(dict(object=r['obj'],gate=gate,threshold=r['h_F1'] if gate=='hF1' else r['h_plan'],n=x['Q'],predicted_return=x['R_ret']['rate'],selected_valid=x['V_sel']['rate'],any_top50=x['S_50']['rate'],selection_error=x.get('sel_err')))
 export(out,'table_15',t15)
 t16=[];budget=load('grasp_budget.json.gz')
 for o in OBJS:
  for m in [20,50,100]:
   rr=[r for r in budget if r['object']==o and r['grasps']==m];t16.append(dict(object=o,grasps=m,n=len(rr),selected_return_percent=100*mean([r['v_sel'] for r in rr]),graph_percent=100*mean([r['dh'] for r in rr])))
 export(out,'table_16',t16)
 pb=[]
 for r in load('pose_budget.json.gz'):
  x=r['row'];pb.append(dict(object=r['object'],budget=r['budget'],arm='sum' if x['lambda_reg']==0 else 'reg',success_percent=100*x['shr'],graph_percent=100*x['dh']))
 export(out,'table_17',aggregate(pb,['object','budget','arm'],['success_percent','graph_percent']))
 export(out,'table_18',load('physical_measurements.json')['rows'])
 cross_ee=[]
 for r in load('cross_ee.json.gz'):
  x=r['row'];assert x['n_eval']==100
  cross_ee.append(dict(object=r['object'],model=x['model'],train=x['train_ee'],test=x['test_ee'],SV=100*x['n_valid']/x['n_eval']))
 for i,o in enumerate(OBJS,1):export(out,f'supplement_S{i}',aggregate([r for r in cross_ee if r['object']==o],['model','train','test'],['SV']))
 (out/'README.txt').write_text('Reaggregated from released measurements and query records. Missing values are blank, not zero. S.V. and S50 are percentages. Counts are averaged inside a query before equal weighting across queries. Table 18 retains aggregate physical measurements, not simulated repetitions. Tables 1 and 8 use retained evaluation summaries. See docs/REPRODUCIBILITY.md for full rerun requirements.\n')

if __name__=='__main__':main()
