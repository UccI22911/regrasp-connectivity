"""Query-level summaries and paired comparisons with SHA-bound completion."""
from __future__ import annotations
import argparse,collections
from .common import *
ARMS=('sum','reg','grad','noise','initial','jh')
METRICS=('SV50','Cmin50','Zero50','S50')
def paired_interval(values,samples=10000):
    import numpy as np
    values=np.asarray(values,dtype=float)
    if len(values)<2:return None
    rng=np.random.default_rng(20261122);boot=[]
    for first in range(0,samples,128):
        idx=rng.integers(len(values),size=(min(128,samples-first),len(values)))
        boot.extend(values[idx].mean(axis=1).tolist())
    return np.quantile(boot,[.025,.975]).tolist()
def completed_summary(root,m,deep=False):
    root=Path(root);c=read(root/'completion.json')
    assert c['manifest_id']==m['id'] and c['final_audit_pass'] and c['queries']==len(m['tasks'])==4758
    for name in ['summary','analysis','decision']:assert c[name+'_sha256']==digest(root/(name+'.json'))
    s=read(root/'summary.json');a=read(root/'analysis.json');d=read(root/'decision.json')
    assert all(x['manifest_id']==m['id'] for x in [s,a,d]) and s['final_audit_pass'] and s['complete_queries']==4758
    assert a['summary_sha256']==d['summary_sha256']==c['summary_sha256'] and d['analysis_sha256']==c['analysis_sha256'] and d['state']=='complete'
    assert set(a['query_result_sha256'])=={t['id'] for t in m['tasks']} and set(c['host_audits'])==set(HOSTS)
    for host in HOSTS:
        assert c['host_audits'][host]==digest(root/f'host_audit_{host}.json');validate_host_audit(root,m,host)
    if deep:
        validate(root,full=True)
        from .science import check_controls
        for t in m['tasks']:
            p=root/('verified_'+t['verification_host'])/t['id'];prep=root/'prepared'/t['id']
            assert audited(p,m,deep=True) and audited(prep,m,deep=True)
            assert a['query_result_sha256'][t['id']]==digest(p/'result.json')
            check_reference(t);check_controls(t)
    return s

def summarize(root=ROOT,final=False):
    root=Path(root);m=validate(root,full=final)
    with lock(root/'summary.lock',blocking=True),lock(root/'transfer.lock',blocking=True,shared=True):
        if (root/'completion.json').exists():return completed_summary(root,m,deep=final)
        return _summarize(root,m,final)
def _summarize(root,m,final):
    results=[];bindings={}
    for t in m['tasks']:
        p=root/('verified_'+t['verification_host'])/t['id']
        if not audited(p,m,deep=final):continue
        r=read(p/'result.json')
        assert (r['manifest_id'],r['task'],r['object'],r['query'],r['N'],r['assigned_host'])==(m['id'],t['id'],t['object'],t['query'],1,t['verification_host'])
        assert set(r['rows'])==set(ARMS)
        for arm,row in r['rows'].items():
            ids=row['selected_indices'];assert len(ids)==len(set(ids))==50 and all(type(i) is int and 0<=i<1000 for i in ids)
            for key,v in metrics(row['counts']).items():assert abs(row[key]-v)<1e-10
            assert row['provenance']==('new' if arm=='jh' else 'reference')
        if final:
            from .science import check_controls,select
            import numpy as np
            prep=root/'prepared'/t['id'];assert audited(prep,m,deep=True) and r['prepared']==read(prep/'prepared.json')
            assert read(p/'checks.json')['prepared_complete_sha256']==digest(prep/'complete.json')
            old=check_controls(t);check_reference(t)
            for arm in ARMS[:-1]:
                assert r['rows'][arm]['counts']==old['controls'][arm]['counts'] and r['rows'][arm]['selected_indices']==old['controls'][arm]['selected_indices']
            with np.load(prep/'jh.npz') as z:
                assert r['rows']['jh']['selected_indices']==select(z['final_common']).tolist()==z['selected_indices'].tolist()
                assert z['history_planar'].shape==(11,1000,1,3) and z['history_skeleton'].shape==(11,1000,1)
            assert len(read(p/'checks.json')['counts'])==50
        results.append(r);bindings[t['id']]=digest(p/'result.json')
    rows=[]
    for obj in ['ALL',*m['objects']]:
        rr=[r for r in results if obj=='ALL' or r['object']==obj]
        expected=sum(obj=='ALL' or t['object']==obj for t in m['tasks'])
        for arm in ARMS:
            row=dict(object=obj,N=1,arm=arm,n=len(rr),registered_queries=expected)
            for key in METRICS:row[key]=sum(r['rows'][arm][key] for r in rr)/len(rr)*(100 if key=='S50' else 1) if rr else None
            rows.append(row)
    work=collections.defaultdict(lambda:dict(new_generation_seconds=0.,new_scoring_seconds=0.,new_analytical_seconds=0.,new_analytical_checks=0))
    reused=collections.defaultdict(lambda:dict(reference_verification_seconds=0.,reference_reused_candidate_checks=0))
    for r in results:
        pp=r['prepared'];g=work[pp['host']+'/'+pp['backend']];g['new_generation_seconds']+=pp['generation_seconds'];g['new_scoring_seconds']+=pp['scoring_seconds']
        row=r['rows']['jh'];v=work[row['verification_host']+'/cpu'];v['new_analytical_seconds']+=row['verification_seconds'];v['new_analytical_checks']+=50
        for arm in ARMS[:-1]:
            row=r['rows'][arm];v=reused[arm+'/'+row['verification_host']+'/'+row['verification_backend']]
            v['reference_verification_seconds']+=row['verification_seconds'] or 0.;v['reference_reused_candidate_checks']+=50
    reused_generation=collections.defaultdict(lambda:dict(generation_seconds=0.,scoring_seconds=0.,queries=0))
    task_map={t['id']:t for t in m['tasks']}
    for r in results:
        t=task_map[r['task']];old=read(REF/'tasks'/t['id']/'generated.json');control=read(t['controls_prepared_path'])
        for arm in ['sum','reg']:
            x=old['arms'][arm];v=reused_generation[arm+'/'+old['host']+'/cuda:0'];v['generation_seconds']+=x['generation_seconds'];v['queries']+=1
        for arm in ['grad','noise']:
            x=control['controls'][arm];v=reused_generation[arm+'/'+x['host']+'/'+x['backend']];v['generation_seconds']+=x['generation_seconds'];v['queries']+=1
    complete=len(results)==len(m['tasks'])==4758
    if final:
        assert complete
        for host in HOSTS:validate_host_audit(root,m,host)
    s=dict(manifest_id=m['id'],utc=utc(),complete_queries=len(results),expected_queries=4758,rows=rows,host_work=dict(work),reference_reuse_work=dict(reused),reference_generation_work=dict(reused_generation),final_audit_pass=bool(final and complete),online_end_to_end_seconds=None,IK_calls=None,RRT_calls=None)
    atomic(root/'summary.json',s)
    if not final:return s
    paired=[]
    for obj in ['ALL',*m['objects']]:
        rr=[r for r in results if obj=='ALL' or r['object']==obj]
        for arm in ARMS[:-1]:
            for metric in METRICS:
                values=[(r['rows']['jh'][metric]-r['rows'][arm][metric])*(100 if metric=='S50' else 1) for r in rr]
                paired.append(dict(object=obj,N=1,first='jh',second=arm,metric=metric,n=len(values),mean_difference=sum(values)/len(values) if values else None,query_bootstrap_95=paired_interval(values)))
    atomic(root/'analysis.json',dict(manifest_id=m['id'],summary_sha256=digest(root/'summary.json'),query_result_sha256=bindings,paired=paired,bootstrap=dict(unit='query',samples=10000,seed=20261122,interval=.95,multiplicity_adjusted=False)))
    atomic(root/'decision.json',dict(manifest_id=m['id'],summary_sha256=digest(root/'summary.json'),analysis_sha256=digest(root/'analysis.json'),state='complete',scope='N1 matched truncated generator; ordinary ranking; analytical verification only'))
    atomic(root/'completion.json',dict(manifest_id=m['id'],queries=4758,final_audit_pass=True,summary_sha256=digest(root/'summary.json'),analysis_sha256=digest(root/'analysis.json'),decision_sha256=digest(root/'decision.json'),host_audits={h:digest(root/f'host_audit_{h}.json') for h in HOSTS},utc=utc()))
    return s

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--final',action='store_true');a=p.parse_args();print(summarize(a.root,a.final)['complete_queries'])
if __name__=='__main__':main()
