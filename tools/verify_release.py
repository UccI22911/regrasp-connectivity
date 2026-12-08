#!/usr/bin/env python3
"""Verify released file bytes, scientific snapshots and statistical units."""
from pathlib import Path
import argparse,hashlib,json,gzip,collections
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def load(name):
 p=ROOT/'data'/name;return json.loads(gzip.decompress(p.read_bytes()) if p.suffix=='.gz' else p.read_text())
def main():
 q=argparse.ArgumentParser();q.add_argument('--workspace',type=Path);a=q.parse_args();checks={}
 for rel,h in json.loads((ROOT/'provenance/source_sha256.json').read_text()).items():assert sha(ROOT/'science'/rel)==h,rel
 checks['frozen_scientific_files']=len(json.loads((ROOT/'provenance/source_sha256.json').read_text()))
 p=ROOT/'provenance/release_file_sha256.json'
 if p.exists():
  d=json.loads(p.read_text())
  for rel,h in d.items():assert sha(ROOT/rel)==h,rel
  checks['release_files']=len(d)
 controls=load('generation_controls.json.gz');assert len(controls)==5443 and len({r['query_id'] for r in controls})==5443
 n=0
 for r in controls:
  assert len(r['cross'])==4
  for row in list(r['controls'].values())+list(r['cross'].values()):
   c=row['counts'];ids=row['selected_indices'];assert len(c)==len(ids)==50 and len(set(ids))==50 and all(0<=i<1000 for i in ids)
   assert all(type(v) is int and v>=0 for v in c)
   assert abs(row['SV50']-2*sum(v>0 for v in c))<1e-10
   assert abs(row['Cmin50']-sum(c)/50)<1e-10
   assert row['S50']==int(any(v>0 for v in c));n+=1
 checks.update(registered_queries=5443,cross_cells=4*len(controls),N1_queries=sum(r['N']==1 for r in controls),checked_candidate_count_rows=n)
 assert checks['N1_queries']==4758
 s=load('verified_horizon.json.gz');assert len(s)==5443
 for r in s:
  assert set(r['outcomes'])=={'sum','reg','smax'}
  for x in r['outcomes'].values():
   v=x['visited_horizons'];assert 1<=v<=3 and x['analytical_candidates']==50*v
   assert (x['returned_N']==v) if x['success'] else (x['returned_N'] is None and v==3)
   assert len(r['stages'])>=v
   assert [z['N'] for z in r['stages'][:v]]==list(range(1,v+1))
 checks['final_method_queries']=len(s)*3
 assert len(load('jh_n1.json.gz'))==4758 and len(load('jh_n23.json.gz'))==685
 t=load('trajectory.json.gz');assert (t['registered'],t['eligible'],t['excluded'],t['complete_queries'])==(104,80,24,104)
 cold={r['query'] for r in t['cells'] if r['condition']=='Cold'};warm={r['query'] for r in t['cells'] if r['condition']=='Warm'};assert len(cold)==80 and len(warm)==53
 for r in t['cells']:
  assert [c['step'] for c in r['checkpoints']]==[5,10,15,20]
  assert r['final_length'] is None if not r['final_exec'] else r['final_length']>0
 checks.update(Cold_queries=len(cold),Warm_queries=len(warm),physical_data_level='aggregate measurements only')
 if a.workspace:
  manifest=json.loads((ROOT/'provenance/input_sha256.json').read_text())
  for rel,info in manifest.items():assert sha(a.workspace/rel)==info['sha256'],rel
  checks['input_files']=len(manifest)
 print(json.dumps(dict(passed=True,checks=checks),indent=2))
if __name__=='__main__':main()
