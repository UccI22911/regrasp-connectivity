#!/usr/bin/env python3
"""Compare reaggregated readouts against published numeric table cells.
Reference TeX is read only by this checker, never by the aggregation program.
"""
from pathlib import Path
import argparse,csv,re,json
ROOT=Path(__file__).resolve().parents[1]
OBJ=dict(Bt='bottle',M='mug',Bn='bunny_lowpoly',P='big_screwer',Cb='cracker_box',Pi='pitcher',Cc='chips_can',Pd='power_drill',All='ALL')
number=re.compile(r'[-+]?\d+(?:\.\d+)?')
def main():
 p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'outputs');a=p.parse_args();counts={};fail=[]
 def rows(n):return list(csv.DictReader((a.out/f'table_{n:02}.csv').open()))
 def get(n,**keys):
  r=[r for r in rows(n) if all(str(r.get(k))==str(v) for k,v in keys.items())];assert len(r)==1,(n,keys,len(r));return r[0]
 def compare(n,key,source,pred):
  toks=number.findall(source);exp=[float(x) for x in toks];pred=[float(x) for x in pred if x not in [None,'']]
  if len(exp)!=len(pred):fail.append(dict(table=n,key=key,issue='cell count',expected=exp,actual=pred));return
  for token,x,y in zip(toks,exp,pred):
   digits=len(token.split('.')[1]) if '.' in token else 0
   if abs(x-y)>0.50001*10**(-digits):fail.append(dict(table=n,key=key,expected=x,actual=y))
  counts[n]=counts.get(n,0)+len(exp)
 def text(n):return (ROOT/'reference_tables'/f'table_{n:02}.tex').read_text()
 def object_lines(n):
  for line in text(n).splitlines():
   m=re.match(r'(Bt|M|Bn|P|Cb|Pi|Cc|Pd|All)\s*&',line)
   if m:yield OBJ[m[1]],line.split('&',1)[1]
 # 1 uses two four-column object blocks per row.
 for line in text(1).splitlines():
  if not re.match(r'(Bt|M|Bn|P) &',line):continue
  for code,segment in re.findall(r'(Bt|M|Bn|P|Cb|Pi|Cc|Pd)\s*&\s*(.*?)(?=\s*&\s*(?:Bt|M|Bn|P|Cb|Pi|Cc|Pd)\s*&|\\\\|$)',line):
   r=get(1,object=OBJ[code]);compare(1,code,segment,[r[k] for k in ['rho','rho_positive','FPR_percent','FNR_percent']])
 for o,line in object_lines(2):
  arms=['sum','reg','jh','grad','noise','initial'];pred=[get(2,panel='matched_updates',object=o,arm=arms[0])['n']]+[get(2,panel='matched_updates',object=o,arm=arm)['SV50'] for arm in arms]+[get(2,panel='cross_ranking',object=o,arm=arm)['SV50'] for arm in ['sum/sum','sum/reg','reg/sum','reg/reg']];compare(2,o,line,pred)
 for o,line in object_lines(3):
  pred=[]
  for n in [1,2,3]:pred += [get(3,panel='fixed_N',object=o,N=n,arm='sum')['n']]+[get(3,panel='fixed_N',object=o,N=n,arm=arm)['SV50'] for arm in ['sum','reg','smax']]
  pred += [get(3,panel='verification_search',object=o,arm='sum')['n']]+[get(3,panel='verification_search',object=o,arm=arm)['successes'] for arm in ['sum','reg','smax']];compare(3,o,line,pred)
 # Pooled Table 4 rows.
 for line in text(4).splitlines():
  if line.startswith('Mean $C_'):compare(4,'Cmin',line.split('&',1)[1],[get(4,panel='bottleneck',arm=x)['Cmin50'] for x in ['sum','reg','smax']])
  elif re.match(r'\$J_',line) and line.count('&')==5:
   # The four rows appear in the same generator/ranker order.
   pass
 crosslines=[l for l in text(4).splitlines() if l.startswith('$J_') and l.count('&')==5]
 for arm,line in zip(['sum/sum','sum/reg','reg/sum','reg/reg'],crosslines):compare(4,arm,'&'.join(line.split('&')[2:]),[get(4,panel='cross_ranking',N=n,arm=arm)['SV50'] for n in [1,2,3,'ALL']])
 for line in text(4).splitlines():
  label=line.split('&')[0].strip();pred=[]
  if label=='Graph-$N$ successes':pred=[get(4,panel='verification_search',arm=x)[f'graph_N{n}_success'] for x in ['sum','reg','smax'] for n in [1,2,3]]
  if label=='Returned $N$':pred=[get(4,panel='verification_search',arm=x)[f'returned_N{n}'] for x in ['sum','reg','smax'] for n in [1,2,3]]
  if label in ['Total successes','Budget exhausted','Mean checks']:
   key={'Total successes':'successes','Budget exhausted':'budget_exhausted','Mean checks':'mean_checks'}[label];pred=[get(4,panel='verification_search',arm=x)[key] for x in ['sum','reg','smax']]
  if pred:compare(4,label,line.split('&',1)[1],pred)
 n=0
 for line in text(5).splitlines():
  m=re.search(r'\$N\{=\}(\d)\$',line)
  if m:n=int(m[1])
  m=re.match(r'(Bt|M|Bn|P|Cb|Pi|Cc|Pd)\s*&',line)
  if m and n:
   o=OBJ[m[1]];rr=[get(5,object=o,N=n,arm=x) for x in ['sum','reg','share','rand']]
   if rr[0]['n']=='0':continue
   compare(5,f'{o}/{n}',line.split('&',1)[1],[v for r in rr for v in [r['first_call_successes'],r['n']]]+[r['mean_calls'] for r in rr])
 # Motion means/intervals and per-query planning calls, including both initializations.
 o=None
 for line in text(6).splitlines():
  m=re.search(r'\*\}\{(Bt|M|Bn|P|Cb|Pi|Cc|Pd|All)\}',line)
  if m:o=OBJ[m[1]]
  if not (' & Cold & ' in line or ' & Warm & ' in line):continue
  cols=line.split('&');condition=cols[1].strip();rr=[get(6,object=o,condition=condition,arm=x) for x in ['C','R','J0','J']]
  pred=[rr[0]['n']]+[v for r in rr for v in [r['first_success'],r['final_success']]]+[rr[0]['common_n'],rr[0]['warm_common_initial_mean']]+[v for r in rr for v in [r['common_length_mean'],r['common_length_ci_low'],r['common_length_ci_high']]];compare(6,o+condition,'&'.join(cols[2:]),pred)
 for line in text(6).splitlines():
  m=re.match(r'(Cold|Warm) & (\d+) & (IK|RRT) &',line)
  if m:compare(6,m[1]+m[3],'&'.join(line.split('&')[3:]).replace(',',''),[get(6,object='ALL',condition=m[1],arm=x)['mean_'+m[3]] for x in ['C','R','J0','J']])
 # Table 7 has paired object blocks spanning source lines; remove formatting only.
 for code in OBJ:
  if code=='All':continue
  m=re.search(r'\b'+code+r' & \$(-?\d+\.\d+)\$(.*?)(?:\\\\|&\s*\n)',text(7),re.S)
  if m:
   # Up to the next object cell, excluding the second object's data.
   seg=m[0];mm=re.search(r'&\s*(?:Bt|M|Bn|P|Cb|Pi|Cc|Pd)\s*&',seg)
   if mm:seg=seg[:mm.start()]
   r=get(7,object=OBJ[code]);compare(7,code,seg.split('&',1)[1],[r[k] for k in ['threshold','precision','recall','F1','ROC_AUC','PR_AUC']])
 # Diagnostics Tables 8–9, continuing multirow object labels.
 for tn in [8]:
  o=None
  for line in text(tn).splitlines():
   m=re.search(r'\*\}\{(Bt|M|Bn|P|Cb|Pi|Cc|Pd)\}',line)
   if m:o=OBJ[m[1]]
   if not o or not '&' in line:continue
   cols=line.split('&')
   if tn==8:
    m=re.search(r'(100|70|40)\\%',cols[1])
    if not m:continue
    frac=int(m[1]);rr=[r for r in rows(8) if r['object']==o];sizes=sorted({int(r['training_poses']) for r in rr},reverse=True);size=sizes[[100,70,40].index(frac)];rr={r['arm']:r for r in rr if int(r['training_poses'])==size};pred=[frac]+[rr[arm][k] for k in ['pair_AUROC','pair_AP','FPR','FNR'] for arm in ['composed','pairwise']];compare(8,o+str(frac),'&'.join(cols[1:]),pred)
   else:
    m=re.fullmatch(r'\s*(25|50|100|200)\s*',cols[1])
    if not m:continue
    k=int(m[1]);rr=[get(9,object=o,m=k,mode=x) for x in ['random','fps']];pred=[k]+[r[v] for v in ['mae','spearman'] for r in rr];compare(9,o+str(k),'&'.join(cols[1:]),pred)
 # Table 9 puts the four objects across columns.
 mcount=None
 for line in text(9).splitlines():
  m=re.search(r'\\multirow\{2\}\{\*\}\{(25|50|100|200)\}',line)
  if m:mcount=int(m[1])
  if mcount and (' & rand &' in line or ' & FPS &' in line):
   mode='random' if ' & rand &' in line else 'fps';rr=[get(9,object=o,m=mcount,mode=mode) for o in ['bottle','mug','big_screwer','power_drill']];compare(9,str(mcount)+mode,'&'.join(line.split('&')[2:]),[r[k] for k in ['mae','spearman'] for r in rr])
 # Tables 10–11 are already paired on identical IDs; check all displayed means/bounds.
 keys={'Connected at $k=5$ (\\%)':('Cold','connected_k5',100),'Connected at $k=20$ (\\%)':('Cold','connected_k20',100),'$C_{\\min}$ at $k=20$':('Cold','Cmin_k20',1),'New executable candidates':('Cold','new_paths_after_k5',1),'Continuous updates':('Warm_common_decomposition','provided_continuous_gain',1),'Replanning':('Warm_common_decomposition','provided_replan_gain',1),'Candidate selection':('Warm_common_decomposition','selection_gain',1),'Total':('Warm_common_decomposition','total_shortening',1)}
 for line in text(10).splitlines():
  lab=line.split('&')[0].strip()
  if lab in keys:
   pan,k,mul=keys[lab];compare(10,lab,line.split('&',1)[1],[float(get(10,panel=pan,arm=x)[k])*mul for x in ['C','R','J0','J']])
 contrasts=iter(['J0-C','J0-R','J-J0']*2)
 for line in text(11).splitlines():
  if line.startswith(('Cold &','Warm &')):
   cond=line.split('&')[0].strip();r=get(11,condition=cond,comparison=next(contrasts));compare(11,cond+r['comparison'],'&'.join(line.split('&')[2:]),[r[k] for k in ['n','mean','ci95_low','ci95_high']])
 for n,line in object_lines(14):
  r=get(14,object=n);compare(14,n,line,[r[k] for k in ['graph_selected_gap','in_batch_miss','batch_failure','no_return','later_horizon_success']])
 for code,line in re.findall(r'(?m)^(Bt|M|Bn|P|Cb|Pi|Cc|Pd)\s*&\s*(.*?)\\\\',text(15),re.S):
  o=OBJ[code]
  rr=[r for r in rows(15) if r['object']==o];pred=[r['threshold'] for r in rr]+[r[k] for k in ['predicted_return','selected_valid','any_top50','selection_error'] for r in rr];compare(15,o,line,pred)
 for o,line in object_lines(16):
  rr=[get(16,object=o,grasps=m) for m in [20,50,100]];compare(16,o,line,[v for r in rr for v in [r['selected_return_percent'],r['graph_percent']]])
 for o,line in object_lines(17):
  pred=[]
  for n in [1000,2500,5000,8000]:
   rs=get(17,object=o,budget=n,arm='sum');rg=get(17,object=o,budget=n,arm='reg');pred += [rs['success_percent'],rg['success_percent'],rs['graph_percent']]
  compare(17,o,line,pred)
 # Table 18: measurement aggregates, not new measurements.
 for line in text(18).splitlines():
  m=re.match(r'\$N\{=\}([12])\$ &',line)
  if m:
   r=get(18,N=int(m[1]));compare(18,m[1],line.split('&',1)[1],[r[k] for k in ['successes','attempts','execution_seconds_mean','execution_seconds_sd','no_return','pick_fail','place_fail','position_mm_mean','position_mm_sd','yaw_deg_mean','yaw_deg_sd']])
 # Paired generation intervals: published N1/2/3/all and per-object gradient/regularizer contributions.
 for line in text(12).splitlines():
  m=re.match(r'(1|2|3|All) &',line)
  if m:
   n=m[1] if m[1]!='All' else 'ALL';rr=[get(12,panel='generation',N=n,rank=x) for x in ['sum','reg']];compare(12,n,line.split('&',1)[1],[rr[0]['n']]+[r[k] for r in rr for k in ['mean','ci95_low','ci95_high']])
 for line in text(13).splitlines():
  if not re.match(r'(Bt|M|Bn|P|Cb|Pi|Cc|Pd|All) &',line):continue
  if '\\mbox' in line:
   parts=re.split(r'&\s*(Bt|M|Bn|P|Cb|Pi|Cc|Pd)\s*&',line)
   # Easier: each object block has n and two three-number contrasts.
   for code,seg in re.findall(r'(Bt|M|Bn|P|Cb|Pi|Cc|Pd|All)\s*&\s*(.*?)(?=&\s*(?:Bt|M|Bn|P|Cb|Pi|Cc|Pd)\s*&|\\multicolumn|\\\\|$)',line):
    rr=[get(13,panel='paired_N1',object=OBJ[code],comparison=x) for x in ['gradient_contribution','regularizer_contribution']];compare(13,code,seg,[rr[0]['n']]+[r[k] for r in rr for k in ['mean','ci95_low','ci95_high']])
  else:
   o=OBJ[line.split('&')[0].strip()];pred=[]
   for n in [1,2,3]:
    rr=[r for r in rows(13) if r['panel']=='bottleneck' and r['object']==o and r['N']==str(n)];d={r['arm']:r for r in rr}
    pred += [d['sum']['n']]+[d[x]['Cmin50'] for x in ['sum','reg','jh','smax']] if d else [0]
   compare(13,o,line.split('&',1)[1],pred)
 for i in range(1,9):
  rr=list(csv.DictReader((a.out/f'supplement_S{i}.csv').open()));assert len(rr)==72 and all(int(r['n'])==10 and 0<=float(r['SV'])<=100 for r in rr)
 report=dict(numeric_cells_checked=sum(counts.values()),cells_by_table=counts,failures=fail,bootstrap_from_released_queries=True,scope='Numeric comparisons of retained publication cells plus 72-cell/ten-query structure for each supplementary matrix; Tables 1/8 saved evaluated summaries, Table18 physical aggregates')
 (a.out/'published_value_check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2));assert not fail,'Published value mismatch'
if __name__=='__main__':main()
