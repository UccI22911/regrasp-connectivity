from .common import *
import collections,csv,io,math

def summarize(final=False):
    m=validate(full=False);rows=[];complete=[];excluded=[];pending=[];files=0
    for t in m['tasks']:
        if not ready(t,m):pending.append(t['id']);continue
        d=ROOT/'tasks'/t['id'];r=read(d/'result.json');c=read(d/'complete.json');assert c['artifact_sha256']==digest(d/'artifact_hashes.json')
        if final:
            for f,h in read(d/'artifact_hashes.json')['files'].items():
                assert digest(d/f)==h,(t['id'],f)
        files+=len(read(d/'artifact_hashes.json')['files']);complete.append(t['id'])
        if not r['qualification']['qualified']:excluded.append(dict(task=t['id'],object=t['object'],reason=r['qualification']['reason']))
        rows+=r['rows']
    aggregate=[]
    for obj in m['config']['objects']:
        for condition in ('Cold','Warm'):
            for arm in ('C','R','J0','J'):
                rr=[r for r in rows if r['object']==obj and r['condition']==condition and r['arm']==arm]
                group=dict(object=obj,condition=condition,arm=arm,n=len(rr),success=sum(r['final_exec'] for r in rr),first_found=sum(r['first_found'] for r in rr),refinement_available=sum(r['refinement_available'] for r in rr),success_lengths=[r['final_length'] for r in rr if r['final_exec']])
                aggregate.append(group)
    out=dict(manifest_id=m['id'],utc=utc(),registered_queries=40,complete_queries=len(complete),eligible_complete_queries=len(complete)-len(excluded),excluded=excluded,pending=pending,complete_cells=len(rows),rows=aggregate,final_audit_pass=bool(final and len(complete)==40),audited_artifact_count=files)
    atomic(ROOT/'summary.json',out)
    lines=['# 20抓取冷热启动轨迹实验','',f'登记40；完整{len(complete)}；共同完整有效{len(complete)-len(excluded)}；资格排除{len(excluded)}；完整方法组{len(rows)}。未完成不得作最终比较。','', '|物体|启动|方法|共同完整n|当前成功|首次成功|可细化n|成功长度均值(m)|','|---|---|---|---:|---:|---:|---:|---:|']
    for r in aggregate:
        vals=r['success_lengths'];length='-' if not vals else f'{sum(vals)/len(vals):.5f}'
        lines.append(f"|{r['object']}|{r['condition']}|{m['arm_names'][r['arm']]}|{r['n']}|{r['success']}|{r['first_found']}|{r['refinement_available']}|{length}|")
    lines+=['','长度最终比较需共同成功查询逐条配对；上表单组成功均值不是配对优势。Cracker Box使用原独立查询修复物理模式后的校准；各物体权重及来源见manifest/spec。']
    atomic(ROOT/'summary_metadata.json',dict(summary_sha256=digest(ROOT/'summary.json')));(ROOT/'summary.md').write_text('\n'.join(lines)+'\n')
    if final:
        from .analysis import analyze
        analyze(m,out,rows)
    return out
if __name__=='__main__':
    import sys
    print(summarize('--final' in sys.argv)['complete_queries'])
