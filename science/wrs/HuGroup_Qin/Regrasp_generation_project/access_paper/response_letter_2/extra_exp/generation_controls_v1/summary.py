"""Query-paired aggregation, with no candidate-level pseudoreplication."""
from __future__ import annotations
import argparse, collections
from pathlib import Path
from .common import *

METRICS=('SV50','Cmin50','S50')
CONTROL_CONTRASTS=[('sum','noise'),('sum','initial'),('grad','initial'),('sum','grad'),('reg','sum')]
CROSS_CONTRASTS=[('sum/reg','sum/sum'),('reg/reg','reg/sum'),('reg/sum','sum/sum'),('reg/reg','sum/reg')]

def paired_interval(values,samples=10000):
    import numpy as np
    values=np.asarray(values,dtype=float)
    if len(values)<2:return None
    rng=np.random.default_rng(20261121);boot=[]
    for first in range(0,samples,128):
        idx=rng.integers(len(values),size=(min(128,samples-first),len(values)))
        boot.extend(values[idx].mean(axis=1).tolist())
    return np.quantile(boot,[.025,.975]).tolist()

def contrast_values(records,family,first,second,metric):
    factor=100. if metric=='S50' else 1.
    if first=='interaction':
        return [factor*((r['cross']['reg/reg'][metric]-r['cross']['reg/sum'][metric])-(r['cross']['sum/reg'][metric]-r['cross']['sum/sum'][metric])) for r in records]
    return [factor*(r[family][first][metric]-r[family][second][metric]) for r in records]

def completed_summary(root,m,deep=False):
    c=read(root/'completion.json')
    assert c['manifest_id']==m['id'] and c['final_audit_pass']
    assert (c['queries'],c['control_queries'],c['cross_groups'])==(5443,4758,21772)
    for name in ['summary','analysis','decision']:assert c[name+'_sha256']==digest(root/(name+'.json')),('Changed final report',name)
    s=read(root/'summary.json');a=read(root/'analysis.json');d=read(root/'decision.json')
    assert all(x['manifest_id']==m['id'] for x in [s,a,d])
    assert s['final_audit_pass'] and (s['complete_queries'],s['control_queries'],s['cross_groups'])==(5443,4758,21772)
    assert a['summary_sha256']==d['summary_sha256']==c['summary_sha256']
    assert d['analysis_sha256']==c['analysis_sha256'] and d['state']=='complete'
    assert set(a['query_result_sha256'])=={t['id'] for t in m['tasks']}
    assert set(c['host_audits'])==set(HOSTS)
    for host in HOSTS:
        assert c['host_audits'][host]==digest(root/f'host_audit_{host}.json')
        validate_host_audit(root,m,host)
    if deep:
        for t in m['tasks']:
            p=root/('verified_'+t['verification_host'])/t['id']
            assert audited(p,m,deep=True) and audited(root/'prepared'/t['id'],m,deep=True)
            assert a['query_result_sha256'][t['id']]==digest(p/'result.json')
            check_reference(t)
    return s

def summarize(root=ROOT,final=False):
    root=Path(root);m=validate(root,full=final)
    with lock(root/'summary.lock',blocking=True),lock(root/'transfer.lock',blocking=True,shared=True):
        # A monitoring/partial call must never replace SHA-bound final files.
        if (root/'completion.json').exists():return completed_summary(root,m,deep=final)
        return _summarize(root,m,final)

def _summarize(root,m,final):
    results=[];bindings={}
    for t in m['tasks']:
        p=root/('verified_'+t['verification_host'])/t['id']
        if not audited(p,m,deep=final):continue
        r=read(p/'result.json')
        assert r['manifest_id']==m['id'] and (r['task'],r['object'],r['query'],r['N'])==(t['id'],t['object'],t['query'],t['N'])
        assert r['assigned_host']==t['verification_host']
        assert set(r['cross'])=={'sum/sum','sum/reg','reg/sum','reg/reg'}
        assert set(r['controls'])==({'sum','reg','grad','noise','initial'} if t['N']==1 else set())
        for family in ['controls','cross']:
            for row in r[family].values():
                counts=row['counts'];ids=row['selected_indices']
                assert len(ids)==50 and len(set(ids))==50 and all(type(i) is int and 0<=i<1000 for i in ids),(t['id'],'Invalid top50 IDs')
                for key,value in metrics(counts).items():assert abs(row[key]-value)<1e-10,(t['id'],key)
        if final:
            prepared=root/'prepared'/t['id']
            assert audited(prepared,m,deep=True)
            assert r['prepared']==read(prepared/'prepared.json')
            assert read(p/'checks.json')['prepared_complete_sha256']==digest(prepared/'complete.json')
            check_reference(t)
        results.append(r);bindings[t['id']]=digest(p/'result.json')
    rows=[]
    for family,arms in [('controls',['sum','reg','grad','noise','initial']),('cross',['sum/sum','sum/reg','reg/sum','reg/reg'])]:
        for obj in m['objects']:
            for n in ([1] if family=='controls' else [1,2,3]):
                rr=[r for r in results if r['object']==obj and r['N']==n]
                for arm in arms:
                    row=dict(family=family,object=obj,N=n,arm=arm,n=len(rr))
                    for metric in METRICS:
                        row[metric]=(sum(r[family][arm][metric] for r in rr)/len(rr)*(100 if metric=='S50' else 1)) if rr else None
                    rows.append(row)
    ncontrols=sum(r['N']==1 for r in results)
    complete=len(results)==5443 and ncontrols==4758
    host_work=collections.defaultdict(lambda:dict(new_candidate_checks=0,analytical_seconds=0.,gpu_generation_seconds=0.,gpu_scoring_seconds=0.))
    for r in results:
        for family in ['controls','cross']:
            for row in r[family].values():
                host=row['verification_host'];host_work[host]['new_candidate_checks']+=row['new_analytical_checks']
                host_work[host]['analytical_seconds']+=row['verification_seconds'] or 0.
        p=r['prepared'];host=p['scoring']['host'];host_work[host]['gpu_scoring_seconds']+=p['scoring']['seconds']
        for arm,row in p['controls'].items():
            if arm!='initial':host_work[row['host']]['gpu_generation_seconds']+=row['generation_seconds']
    summary=dict(manifest_id=m['id'],utc=utc(),complete_queries=len(results),expected_queries=5443,control_queries=ncontrols,expected_control_queries=4758,
                 cross_groups=4*len(results),new_control_groups=3*ncontrols,rows=rows,host_work=dict(host_work),final_audit_pass=bool(final and complete))
    if final:
        assert complete
        for host in HOSTS:validate_host_audit(root,m,host)
    atomic(root/'summary.json',summary)
    if not final:return summary
    paired=[]
    for family,contrasts in [('controls',CONTROL_CONTRASTS),('cross',CROSS_CONTRASTS+[('interaction',None)])]:
        for obj in ['ALL',*m['objects']]:
            for n in ([1] if family=='controls' else ['pooled',1,2,3]):
                rr=[r for r in results if (obj=='ALL' or r['object']==obj) and (n=='pooled' or r['N']==n)]
                for first,second in contrasts:
                    for metric in METRICS:
                        values=contrast_values(rr,family,first,second,metric)
                        paired.append(dict(family=family,object=obj,N=n,first=first,second=second,metric=metric,n=len(values),mean_difference=sum(values)/len(values) if values else None,query_bootstrap_95=paired_interval(values)))
    atomic(root/'analysis.json',dict(manifest_id=m['id'],summary_sha256=digest(root/'summary.json'),query_result_sha256=bindings,paired=paired,
           bootstrap=dict(unit='query',samples=10000,seed=20261121,interval=.95,multiplicity_adjusted=False)))
    atomic(root/'decision.json',dict(manifest_id=m['id'],summary_sha256=digest(root/'summary.json'),analysis_sha256=digest(root/'analysis.json'),state='complete',
           scope='Matched N1 controls and fixed-N saved-batch cross-ranking; no RRT or outer-horizon end-to-end claim'))
    atomic(root/'completion.json',dict(manifest_id=m['id'],final_audit_pass=True,queries=5443,control_queries=4758,cross_groups=21772,
           summary_sha256=digest(root/'summary.json'),analysis_sha256=digest(root/'analysis.json'),decision_sha256=digest(root/'decision.json'),
           host_audits={host:digest(root/f'host_audit_{host}.json') for host in HOSTS},utc=utc()))
    return summary

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--final',action='store_true');a=p.parse_args()
    print(summarize(a.root,a.final)['complete_queries'])
if __name__=='__main__':main()
