from __future__ import annotations
import argparse, collections
from .common import *

def inspect_query(root,t,m,deep=False):
    import numpy as np
    q=query_folder(root,t);assert audited(q,m,deep);r=read(q/'result.json')
    assert (r['manifest_id'],r['task'],r['object'],r['query'],r['graph_N'])==(m['id'],t['id'],t['object'],t['query'],t['N'])
    assert r['online_end_to_end_seconds'] is None and set(r['outcomes'])==set(ARMS)
    previous=None;expected_arms=list(ARMS);observed={};work=[]
    assert [s['N'] for s in r['stages']]==list(range(1,len(r['stages'])+1)) and 1<=len(r['stages'])<=3
    for s in r['stages']:
        n=s['N'];p=verification_folder(root,t,n);pp=stage_folder(root,t,n)
        assert s['verified_complete']==str(p/'complete.json') and s['sha256']==digest(p/'complete.json')
        assert audited(p,m,deep) and audited(pp,m,deep)
        v=read(p/'result.json');spec=read(pp/'prepared.json')
        assert v['manifest_id']==m['id'] and v['task']==t['id'] and v['N']==n
        assert list(v['rows'])==expected_arms==spec['active_arms']
        assert v['prepared_complete_sha256']==digest(pp/'complete.json')
        assert not v['h_used_for_decision'] and not v['graph_N_used_for_decision'] and v['RRT_calls']==0
        dep=None if n==1 else dict(path=str(verification_folder(root,t,n-1)/'complete.json'),sha256=digest(verification_folder(root,t,n-1)/'complete.json'))
        assert v['previous']==spec['previous']==dep
        for arm,row in v['rows'].items():
            stat=metrics(row['counts'])
            for k,value in stat.items():assert row[k]==value,(t['id'],n,arm,k)
            ids=row['selected_indices'];assert len(ids)==50 and len(set(ids))==50 and all(type(i) is int and 0<=i<1000 for i in ids)
            batch=row['batch'];assert batch==spec['batches'][arm]
            if row['provenance']=='reused_reference':
                assert n==t['N'] and batch['manifest_id']==REF_ID
                assert batch['path']==str(REF/'tasks'/t['id']/(arm+'.npz')) and batch['sha256']==t['reference'][arm+'.npz']
                old=read(REF/'tasks'/t['id']/'result.json')['rows'][arm]
                assert row['counts']==old['counts'] and ids==old['selected_indices']
            else:
                assert n!=t['N'] and batch['manifest_id']==m['id'] and batch['path']==str(pp/(arm+'.npz'))
            if deep:
                assert digest(batch['path'])==batch['sha256']
                with np.load(batch['path']) as z:
                    assert z['history_planar'].shape==(11,1000,n,3)
                    assert ids==np.argsort(z['final_common'],kind='stable')[:50].tolist()==z['selected_indices'].tolist()
            work.append(dict(task=t['id'],object=t['object'],graph_N=t['N'],N=n,arm=arm,
                             generation_host=row['generation']['host'],generation_backend=row['generation']['backend'],
                             verification_host=row['verification_host'],verification_backend=row['verification_backend'],
                             provenance=row['provenance'],generation_seconds=row['generation']['generation_seconds'],
                             verification_seconds=row['verification_seconds'],logical_first_pass_checks=stat['logical_first_pass_checks']))
            if stat['S50'] or n==3:
                observed[arm]=dict(success=stat['S50'],returned_N=n if stat['S50'] else None,visited_horizons=n,
                                   generated_candidates=1000*n,update_steps=10*n,analytical_candidates=50*n,
                                   stop_reason='analytically_verified' if stat['S50'] else 'N_max_budget_exhausted',
                                   returned_candidate_index=ids[stat['first_valid_rank']-1] if stat['S50'] else None,
                                   returned_batch=batch if stat['S50'] else None)
        previous=v;expected_arms=active_after(v,n+1) if n<3 else []
    assert not expected_arms and observed==r['outcomes'],(t['id'],'Incorrect stopping or unvisited successor')
    return r,work

def interval(values,seed=20261122,draws=10000):
    import numpy as np
    v=np.asarray(values,dtype=float)
    if not len(v):return dict(n=0,mean=None,ci95=None)
    rng=np.random.default_rng(seed);boot=[]
    for i in range(0,draws,200):
        index=rng.integers(0,len(v),size=(min(200,draws-i),len(v)));boot.extend(v[index].mean(axis=1).tolist())
    return dict(n=len(v),mean=float(v.mean()),ci95=np.quantile(boot,[.025,.975]).tolist())

def paired(queries,objects):
    out=[]
    for obj in [*objects,'All']:
        for graph_n in [1,2,3,'All']:
            qs=[q for q in queries if (obj=='All' or q['object']==obj) and (graph_n=='All' or q['graph_N']==graph_n)]
            for a,b in [('reg','sum'),('smax','sum')]:
                for metric,scale in [('success',100),('visited_horizons',1),('analytical_candidates',1),('returned_N',1)]:
                    values=[]
                    for q in qs:
                        aa=q['outcomes'][a][metric];bb=q['outcomes'][b][metric]
                        if aa is not None and bb is not None:values.append(scale*(aa-bb))
                    out.append(dict(object=obj,graph_N=graph_n,contrast=a+' - '+b,metric=metric,**interval(values)))
    return out

def group_rows(queries,objects):
    rows=[]
    for obj in [*objects,'All']:
        for graph_n in [1,2,3,'All']:
            qs=[q for q in queries if (obj=='All' or q['object']==obj) and (graph_n=='All' or q['graph_N']==graph_n)]
            for arm in ARMS:
                rr=[q['outcomes'][arm] for q in qs];n=len(rr);success=sum(x['success'] for x in rr)
                mean=lambda key:sum(x[key] for x in rr)/n if n else None
                rows.append(dict(object=obj,graph_N=graph_n,arm=arm,queries=n,successes=success,success_percent=100*success/n if n else None,
                                 returned_N1=sum(x['returned_N']==1 for x in rr),returned_N2=sum(x['returned_N']==2 for x in rr),returned_N3=sum(x['returned_N']==3 for x in rr),
                                 exhausted=n-success,mean_returned_N=sum(x['returned_N'] for x in rr if x['success'])/success if success else None,
                                 mean_visited_horizons=mean('visited_horizons'),mean_generated_candidates=mean('generated_candidates'),
                                 mean_analytical_candidates=mean('analytical_candidates'),mean_update_steps=mean('update_steps'),online_end_to_end_seconds=None))
    return rows

def summarize(root=ROOT,final=False):
    root=Path(root);m=validate(root,full=final)
    if (root/'completion.json').exists():
        c=read(root/'completion.json');assert c['manifest_id']==m['id'] and c['final_audit_pass']
        for name in ['summary','analysis','decision']:assert c[name+'_sha256']==digest(root/(name+'.json'))
        return read(root/'summary.json')
    queries=[];work=[]
    for t in m['tasks']:
        if audited(query_folder(root,t),m):
            if final:r,w=inspect_query(root,t,m,True);work.extend(w)
            else:r=read(query_folder(root,t)/'result.json')
            queries.append(r)
    s=dict(manifest_id=m['id'],complete_queries=len(queries),total_queries=5443,complete_method_queries=3*len(queries),
           total_method_queries=16329,final_audit_pass=False,rows=group_rows(queries,m['objects']),utc=utc())
    if not final:atomic(root/'summary.json',s);return s
    assert len(queries)==5443
    atomic(root/'monitor_status.json',dict(manifest_id=m['id'],state='final_audit',complete_queries=5443,utc=utc()))
    from .dispatch import audit_paths
    host_audits={}
    for host in HOSTS:
        a=read(root/f'host_audit_{host}.json');assert a['manifest_id']==m['id'] and a['all_paths_sha_pass']
        assert set(a['completion_sha256'])==audit_paths(root,m,host)
        for path,sha in a['completion_sha256'].items():assert digest(root/path)==sha
        host_audits[host]=digest(root/f'host_audit_{host}.json')
    # Full raw reference hashes, not just its completion marker.
    reference_manifest()
    for t in m['tasks']:reference_path(t,True)
    # Reject results for successors that the actual decision rule never visits.
    byid={t['id']:t for t in m['tasks']};query_byid={q['task']:q for q in queries}
    expected={stage_id(byid[q['task']],s['N']) for q in queries for s in q['stages']}
    for ns in ['prepared','verified_local','verified_remote']:
        actual={p.parent.name for p in (root/ns).glob('*/complete.json')}
        owned={stage_id(t,s['N']) for t in m['tasks'] if ns=='prepared' or ns=='verified_'+t['verification_host']
               for s in query_byid[t['id']]['stages']}
        assert actual==owned,(ns,'Extra or missing visited stages')
    totals=collections.defaultdict(lambda:dict(method_stages=0,generation_seconds=0.,verification_seconds=0.))
    for w in work:
        key=(w['provenance'],w['generation_host'],w['generation_backend'],w['verification_host'],w['verification_backend'])
        a=totals[key];a['method_stages']+=1;a['generation_seconds']+=w['generation_seconds'];a['verification_seconds']+=w['verification_seconds']
    s.update(final_audit_pass=True,visited_query_stages=len(expected),visited_method_stages=len(work),
             host_work=[dict(zip(['provenance','generation_host','generation_backend','verification_host','verification_backend'],k),**v) for k,v in totals.items()])
    analysis=dict(manifest_id=m['id'],query_count=5443,bootstrap=dict(draws=10000,seed=20261122,unit='pose pair',confidence=.95,multiplicity_adjusted=False),
                  paired=paired(queries,m['objects']),online_end_to_end_seconds=None,RRT_calls=0,IK_calls=None,
                  interpretation='Graph-solvable cohort. First successful tested N under finite candidate budgets. Component timings are not measured online latency.')
    atomic(root/'query_outcomes.json',dict(manifest_id=m['id'],queries=queries))
    atomic(root/'stage_work.json',dict(manifest_id=m['id'],rows=work))
    atomic(root/'summary.json',s);atomic(root/'analysis.json',analysis)
    decision=dict(manifest_id=m['id'],final_audit_pass=True,summary_sha256=digest(root/'summary.json'),analysis_sha256=digest(root/'analysis.json'),
                  claims=['analytical verified increasing-horizon search on the original graph-solvable cohort'],
                  not_measured=['online wall-clock latency','RRT/full-motion success','global minimum N','whole-test-set coverage'],utc=utc())
    atomic(root/'decision.json',decision)
    atomic(root/'completion.json',dict(manifest_id=m['id'],final_audit_pass=True,queries=5443,method_queries=16329,
           summary_sha256=digest(root/'summary.json'),analysis_sha256=digest(root/'analysis.json'),decision_sha256=digest(root/'decision.json'),
           query_outcomes_sha256=digest(root/'query_outcomes.json'),stage_work_sha256=digest(root/'stage_work.json'),host_audits=host_audits,utc=utc()))
    atomic(root/'monitor_status.json',dict(manifest_id=m['id'],state='complete',final_audit_pass=True,utc=utc()))
    return s
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--final',action='store_true');a=p.parse_args()
    print(json.dumps({k:v for k,v in summarize(a.root,a.final).items() if k not in ['rows','host_work']},indent=2))
if __name__=='__main__':main()
