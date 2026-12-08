from .common import *
ROOT=COMBINED
import numpy as np

def analyze(m,summary,rows):
    assert summary['final_audit_pass'];contrasts=[]
    for obj in m['config']['objects']:
        for condition in ('Cold','Warm'):
            rr=[r for r in rows if r['object']==obj and r['condition']==condition]
            for a,b in [('J0','C'),('J0','R'),('J','J0')]:
                aa={r['pair_id']:r for r in rr if r['arm']==a};bb={r['pair_id']:r for r in rr if r['arm']==b};ids=sorted(aa.keys()&bb.keys());good=[i for i in ids if aa[i]['final_exec'] and bb[i]['final_exec']]
                diff=[aa[i]['final_length']-bb[i]['final_length'] for i in good];ci=None
                if len(diff)>1:
                    x=np.array(diff);rng=np.random.default_rng(42);means=x[rng.integers(len(x),size=(10000,len(x)))].mean(1);ci=np.quantile(means,[.025,.975]).tolist()
                contrasts.append(dict(object=obj,condition=condition,comparison=a+'-'+b,common_queries=len(ids),a_only_success=sum(aa[i]['final_exec'] and not bb[i]['final_exec'] for i in ids),b_only_success=sum(bb[i]['final_exec'] and not aa[i]['final_exec'] for i in ids),common_success=len(good),length_delta=None if not diff else sum(diff)/len(diff),query_bootstrap95=ci,refinement_available_queries=sum(aa[i]['refinement_available'] and bb[i]['refinement_available'] for i in ids)))
    result=dict(manifest_id=m['id'],input_summary_sha256=digest(ROOT/'summary.json'),query_paired=contrasts,limits=['Exploratory registered80 queries,10/object; original5 retained and added5 selected independent of outcomes','Finite stochastic RRT budget is not proof of path absence','No continuous-refinement claim for missing independent beta','Joint trajectory optimization/replanning/candidate selection contributions separated in per-mid checkpoint records','No universal shortest-path, lambda optimum or physical robustness claim'])
    atomic(ROOT/'analysis.json',result)
    lines=['# 20抓取轨迹最终配对分析','', '输入summary SHA256: '+result['input_summary_sha256'],'','|物体|启动|比较|共同n|仅A成功|仅B成功|共同成功|长度A-B(m)|查询bootstrap95%|','|---|---|---|---:|---:|---:|---:|---:|---|']
    for r in contrasts:lines.append('|'+ '|'.join(str(r[k]) for k in ('object','condition','comparison','common_queries','a_only_success','b_only_success','common_success','length_delta','query_bootstrap95'))+'|')
    lines+=['','必须结合每mid连续收益、重规划收益、抓取切换与梯度记录解释；不把总缩短归因于J梯度。','',*result['limits']];(ROOT/'analysis.md').write_text('\n'.join(lines)+'\n')
    atomic(ROOT/'decision.json',dict(manifest_id=m['id'],input_summary_sha256=result['input_summary_sha256'],analysis_sha256=digest(ROOT/'analysis.json'),next_stage='none_automatic',reason='All registered20-grasp queries audited; report mechanism and query-paired results without outcome-based tuning.'))
    atomic(ROOT/'completion.json',dict(manifest_id=m['id'],final_audit_pass=True,summary_sha256=result['input_summary_sha256'],analysis_sha256=digest(ROOT/'analysis.json'),utc=utc()))
