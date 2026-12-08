from .common import *
import collections,copy

def prepare():
    assert not (ROOT/'manifest.json').exists()
    order=read(ROOT/'candidate_order.json');screen=read(ROOT/'screening_complete.json')
    assert screen['candidate_order_sha256']==digest(ROOT/'candidate_order.json')
    old=[read(r/'manifest.json') for r in (BASE,EXT)]
    for row,root,m in zip(order['source_manifests'],(BASE,EXT),old):
        assert row['sha256']==digest(root/'manifest.json') and row['id']==m['id']
    import r21_bottle_g200_bootstrap
    r21_bottle_g200_bootstrap.install()
    import run_r21_allmode_g20_v2 as G
    tasks=[]
    for group in screen['objects']:
        obj=group['object'];oldtasks=[t for m in old for t in m['tasks'] if t['object']==obj]
        eligible=collections.Counter()
        for root,m in zip((BASE,EXT),old):
            for t in (t for t in m['tasks'] if t['object']==obj):
                r=read(root/'tasks'/t['id']/'result.json')
                if r['qualification']['qualified']:eligible[t['host']]+=1
        _,pos,rot,_,_=G.Q.load_nodes(obj)
        template=read(oldtasks[0]['spec'])
        for q in [x for x in group['attempts'] if x['accepted']]:
            host=next(h for h in ('local','remote') if eligible[h]<5)
            eligible[host]+=1;i,j=q['i'],q['j'];tid=f"{obj}_q{q['pair_id']}"
            spec=copy.deepcopy(template);spec.update(id=tid,pair_id=q['pair_id'],i=i,j=j,host=host,query=dict(pair_id=q['pair_id'],i=i,j=j),pair=dict(init_pos=pos[i].tolist(),init_rotmat=rot[i].tolist(),goal_pos=pos[j].tolist(),goal_rotmat=rot[j].tolist()))
            target=ROOT/'specs'/f'{tid}.json';atomic(target,spec)
            tasks.append(dict(id=tid,host=host,object=obj,pair_id=q['pair_id'],spec=str(target),spec_sha256=digest(target)))
        assert eligible['local']==5 and eligible['remote']==5,(obj,eligible)
    assert len(tasks)==24 and len({t['id'] for t in tasks})==24
    m=copy.deepcopy(old[0]);m.pop('id');m['tasks']=tasks;m['registered_queries']=len(tasks);m['expected_max_cells']=len(tasks)*8
    m['inputs'].update({str(ROOT/'candidate_order.json'):digest(ROOT/'candidate_order.json'),str(ROOT/'screening_complete.json'):digest(ROOT/'screening_complete.json'),str(PRIOR/'summary.json'):digest(PRIOR/'summary.json')})
    m['sources'].update({str(p.resolve()):digest(p) for p in Path(__file__).parent.iterdir() if p.suffix in ('.py','.md')})
    m['registration_extension']=dict(previous_manifests=order['source_manifests'],previous_registered=80,previous_eligible=56,new_queries=24,target_eligible_per_object=10,screened_without_method_outcomes=True,screening_sha256=digest(ROOT/'screening_complete.json'))
    m['id']=identity(m);atomic(ROOT/'manifest.json',m)
    print('REGISTERED',len(tasks),'local',sum(t['host']=='local' for t in tasks),'remote',sum(t['host']=='remote' for t in tasks),flush=True)
if __name__=='__main__':prepare()
