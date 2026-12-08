from .common import *

def summarize(final=False):
    cm=read(COMBINED/'manifest.json');allrows=[];done=[];excluded=[];source_completion=[]
    for root,expected in [(BASE,cm['base_manifest_id']),(ROOT,cm['extension_manifest_id'])]:
        m=read(root/'manifest.json');assert m['id']==expected
        if (root/'completion.json').exists():
            c=read(root/'completion.json');assert c['final_audit_pass'] and c['manifest_id']==m['id'] and c['summary_sha256']==digest(root/'summary.json')
            source_completion.append(str(root))
        for t in m['tasks']:
            d=root/'tasks'/t['id'];f=d/'complete.json'
            if not f.exists():continue
            c=read(f);assert c['manifest_id']==m['id'] and c['result_sha256']==digest(d/'result.json') and c['artifact_sha256']==digest(d/'artifact_hashes.json')
            if final:
                for path,h in read(d/'artifact_hashes.json')['files'].items():assert digest(d/path)==h
            r=read(d/'result.json');done.append((r['object'],r['pair_id']));allrows+=r['rows']
            if not r['qualification']['qualified']:excluded.append(dict(object=r['object'],pair_id=r['pair_id'],reason=r['qualification']['reason']))
    assert len(done)==len(set(done));assert len(allrows)==len({(r['object'],r['pair_id'],r['condition'],r['arm']) for r in allrows})
    base=read(BASE/'manifest.json');groups=[]
    for obj in base['config']['objects']:
        for cond in ('Cold','Warm'):
            for arm in ('C','R','J0','J'):
                rr=[r for r in allrows if r['object']==obj and r['condition']==cond and r['arm']==arm];lengths=[r['final_length'] for r in rr if r['final_exec']]
                groups.append(dict(object=obj,condition=cond,arm=arm,n=len(rr),success=sum(r['final_exec'] for r in rr),first_found=sum(r['first_found'] for r in rr),success_lengths=lengths,mean_success_length=None if not lengths else sum(lengths)/len(lengths)))
    out=dict(manifest_id=cm['id'],utc=utc(),registered_queries=80,pose_pairs_per_object=10,complete_queries=len(done),eligible_complete_queries=len(done)-len(excluded),excluded=excluded,complete_cells=len(allrows),rows=groups,final_audit_pass=bool(final and len(done)==80 and len(source_completion)==2))
    atomic(COMBINED/'summary.json',out)
    lines=['# 8物体×10pose pairs，20抓取轨迹实验','',f'登记80，完整{len(done)}，资格排除{len(excluded)}，共同完整有效{len(done)-len(excluded)}。原40和追加40按唯一查询统计。','', '|物体|启动|方法|共同完整n|当前成功|首次成功|成功长度均值(m)|','|---|---|---|---:|---:|---:|---:|']
    for r in groups:
        length='-' if r['mean_success_length'] is None else f"{r['mean_success_length']:.5f}"
        lines.append(f"|{r['object']}|{r['condition']}|{base['arm_names'][r['arm']]}|{r['n']}|{r['success']}|{r['first_found']}|{length}|")
    lines+=['','长度优势只用共同成功查询配对；失败长度缺失，实际有效分母不等于登记10。']
    (COMBINED/'summary.md').write_text('\n'.join(lines)+'\n')
    if final:
        assert out['final_audit_pass']
        from .analysis import analyze
        analyze(dict(cm,config=base['config']),out,allrows)
    return out
