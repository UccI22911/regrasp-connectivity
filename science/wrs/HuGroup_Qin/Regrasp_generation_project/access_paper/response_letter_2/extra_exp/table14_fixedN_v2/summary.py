from .common import *
import collections
def summarize(m,final=False):
 groups=collections.defaultdict(list);results=[];hashes={}
 for t in m['tasks']:
  if not ready(t,m):continue
  p=ROOT/'tasks'/t['id'];v=read(p/'result.json');assert v['fixed_N']==t['N'] and v['manifest_id']==m['id'] and v['objective_version']==m['objective_version']
  for a in ARMS:
   x=v['rows'][a];assert x['selected_count']==50 and len(x['counts'])==50
   assert x['valid_count']==sum(c>0 for c in x['counts']) and x['S50']==int(x['valid_count']>0)
   assert abs(x['SV50']+x['Zero50']-100)<1e-10
   groups[(t['object'],t['N'],a)].append(x)
  if final:
   c=read(p/'complete.json');assert c['artifact_sha256']==digest(p/'artifact_hashes.json')
   for name,h in read(p/'artifact_hashes.json')['files'].items():assert digest(p/name)==h,(p,name)
  results.append(v);hashes[t['id']]=digest(p/'result.json')
 rows=[]
 for obj in m['objects']:
  for n in [1,2,3]:
   for a in ARMS:
    rr=groups[(obj,n,a)];row=dict(object=obj,N=n,arm=a,n=len(rr))
    for metric in ['S50','SV50','Zero50','Cmin50','verification_seconds']:
     row[metric]=sum(r[metric] for r in rr)/len(rr) if rr else None
    if rr:row['S50']*=100
    row['generation_seconds']=sum(r['generation']['generation_seconds'] for r in rr)/len(rr) if rr else None
    rows.append(row)
 s=dict(manifest_id=m['id'],utc=utc(),completed_queries=len(results),expected_queries=5443,completed_method_groups=len(results)*3,rows=rows,final_audit_pass=final and len(results)==5443)
 atomic(ROOT/'summary.json',s)
 if not final:return s
 assert len(results)==5443
 import numpy as np
 paired=[]
 for obj in ['ALL',*m['objects']]:
  for n in [0,1,2,3]:
   rr=[r for r in results if (obj=='ALL' or r['object']==obj) and (n==0 or r['fixed_N']==n)]
   for a,b in [('reg','sum'),('smax','sum'),('smax','reg')]:
    for metric in ['S50','SV50','Cmin50']:
     values=np.asarray([r['rows'][a][metric]-r['rows'][b][metric] for r in rr],float)
     if metric=='S50':values*=100
     ci=None
     if len(values)>1:
      rng=np.random.default_rng(20261121);boots=[]
      for _ in range(10):boots.append(values[rng.integers(len(values),size=(1000,len(values)))].mean(axis=1))
      ci=np.quantile(np.concatenate(boots),[.025,.975]).tolist()
     paired.append(dict(object=obj,N=n or 'pooled',first=a,second=b,metric=metric,n=len(values),mean_difference=float(values.mean()) if len(values) else None,query_bootstrap_95=ci))
 analysis=dict(manifest_id=m['id'],summary_sha256=digest(ROOT/'summary.json'),result_sha256=hashes,paired=paired,bootstrap=dict(unit='query',samples=10000,seed=20261121),host='WRS-A6000',generation_backend='cuda:0',verification_backend='cpu')
 atomic(ROOT/'analysis.json',analysis)
 atomic(ROOT/'decision.json',dict(manifest_id=m['id'],summary_sha256=digest(ROOT/'summary.json'),analysis_sha256=digest(ROOT/'analysis.json'),state='complete',claim='Fixed-horizon objective comparison; no gated return or full robot-motion success claim'))
 atomic(ROOT/'completion.json',dict(manifest_id=m['id'],final_audit_pass=True,completed_queries=5443,completed_method_groups=16329,summary_sha256=digest(ROOT/'summary.json'),analysis_sha256=digest(ROOT/'analysis.json'),decision_sha256=digest(ROOT/'decision.json'),utc=utc()))
 return s
