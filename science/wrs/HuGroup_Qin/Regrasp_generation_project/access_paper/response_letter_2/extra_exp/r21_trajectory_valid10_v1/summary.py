from .common import *
import collections
import numpy as np

def summarize(final=False):
    m=read(ROOT/'manifest.json');rows=[];done=[];excluded=[];counts=collections.Counter();audited=0
    for root in (BASE,EXT,ROOT):
        source=read(root/'manifest.json')
        if root!=ROOT:
            c=read(root/'completion.json');assert c['final_audit_pass'] and c['manifest_id']==source['id'] and c['summary_sha256']==digest(root/'summary.json')
        for t in source['tasks']:
            d=root/'tasks'/t['id'];f=d/'complete.json'
            if not f.exists():continue
            c=read(f);assert c['manifest_id']==source['id'] and c['result_sha256']==digest(d/'result.json') and c['artifact_sha256']==digest(d/'artifact_hashes.json')
            hashes=read(d/'artifact_hashes.json')['files']
            if final:
                for path,h in hashes.items():assert digest(d/path)==h,(t['id'],path)
            audited+=len(hashes);r=read(d/'result.json');key=(r['object'],r['pair_id']);done.append(key)
            if r['qualification']['qualified']:counts[r['object']]+=1
            else:excluded.append(dict(object=r['object'],pair_id=r['pair_id'],reason=r['qualification']['reason'],cohort=root.name))
            if root==ROOT:assert r['qualification']['qualified'],('Prescreen and worker disagree',key,r['qualification'])
            rows+=r['rows']
    assert len(done)==len(set(done));assert len(rows)==len({(r['object'],r['pair_id'],r['condition'],r['arm']) for r in rows})
    group=[]
    for obj in m['config']['objects']:
        for cond in ('Cold','Warm'):
            for arm in ('C','R','J0','J'):
                rr=[r for r in rows if r['object']==obj and r['condition']==cond and r['arm']==arm]
                lengths=[r['final_length'] for r in rr if r['final_exec']]
                group.append(dict(object=obj,condition=cond,arm=arm,n=len(rr),first_found=sum(r['first_found'] for r in rr),success=sum(r['final_exec'] for r in rr),mean_success_length=None if not lengths else float(np.mean(lengths))))
    passed=bool(final and len(done)==104 and all(counts[o]==10 for o in m['config']['objects']))
    out=dict(manifest_id=m['id'],utc=utc(),registered_queries=104,complete_queries=len(done),eligible_complete_queries=sum(counts.values()),eligible_per_object=dict(counts),excluded=excluded,complete_cells=len(rows),rows=group,final_audit_pass=passed,audited_artifact_count=audited)
    atomic(ROOT/'summary.json',out)
    if final:
        assert passed
        comparisons=[]
        for obj in m['config']['objects']:
            for cond in ('Cold','Warm'):
                for a,b in (('J0','C'),('J0','R'),('J','J0')):
                    aa={r['pair_id']:r for r in rows if r['object']==obj and r['condition']==cond and r['arm']==a};bb={r['pair_id']:r for r in rows if r['object']==obj and r['condition']==cond and r['arm']==b}
                    ids=aa.keys()&bb.keys();good=[i for i in ids if aa[i]['final_exec'] and bb[i]['final_exec']];d=np.array([aa[i]['final_length']-bb[i]['final_length'] for i in good]);ci=None
                    if len(d)>1:
                        rng=np.random.default_rng(42);ci=np.quantile(d[rng.integers(len(d),size=(10000,len(d)))].mean(axis=1),[.025,.975]).tolist()
                    comparisons.append(dict(object=obj,condition=cond,comparison=a+'-'+b,n=len(ids),common_success=len(good),mean_difference=None if len(d)==0 else float(d.mean()),bootstrap95=ci))
        analysis=dict(manifest_id=m['id'],input_summary_sha256=digest(ROOT/'summary.json'),query_paired=comparisons,limitations=['Qualification screening is independent of method outcomes','Warm sample size may be below ten','Pair lengths use only common successes','Bootstrap by query; intervals exploratory'])
        atomic(ROOT/'analysis.json',analysis)
        atomic(ROOT/'decision.json',dict(manifest_id=m['id'],input_summary_sha256=analysis['input_summary_sha256'],analysis_sha256=digest(ROOT/'analysis.json'),next_stage='none_automatic'))
        atomic(ROOT/'completion.json',dict(manifest_id=m['id'],final_audit_pass=True,summary_sha256=analysis['input_summary_sha256'],analysis_sha256=digest(ROOT/'analysis.json'),utc=utc()))
    return out
