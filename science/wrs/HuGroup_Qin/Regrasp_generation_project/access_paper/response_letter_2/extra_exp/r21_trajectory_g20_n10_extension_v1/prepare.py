from .common import *
import copy,collections,numpy as np

def select(queries,excluded,seed):
    pairs={tuple(sorted((int(x['i']),int(x['j'])))) for x in excluded};ids={int(x['pair_id']) for x in excluded}
    pool=[(int(pid),q) for pid,q in sorted(queries,key=lambda x:int(x[0])) if int(pid) not in ids and tuple(sorted((int(q['i']),int(q['j'])))) not in pairs]
    order=np.random.default_rng(seed).permutation(len(pool));chosen=[];seen=set()
    for ix in order:
        pid,q=pool[int(ix)];key=tuple(sorted((int(q['i']),int(q['j']))))
        if key not in seen:chosen.append(dict(q,pair_id=pid));seen.add(key)
        if len(chosen)==5:break
    assert len(chosen)==5;return chosen

def prepare():
    if (ROOT/'manifest.json').exists():return validate()
    import r21_bottle_g200_bootstrap
    r21_bottle_g200_bootstrap.install()
    import run_r21_allmode_g20_v2 as G
    base=read(BASE/'manifest.json');assert base['registered_queries']==40
    for f,h in {**base['sources'],**base['inputs']}.items():assert digest(f)==h,f
    tasks=[];selection=[];inputs=dict(base['inputs']);inputs[str(BASE/'manifest.json')]=digest(BASE/'manifest.json')
    for oi,obj in enumerate(base['config']['objects']):
        original=[t for t in base['tasks'] if t['object']==obj];assert len(original)==5
        specs=[read(t['spec']) for t in original];ref=read(specs[0]['beta_source']['path']) if False else read(BASE/obj/'manifest.json')
        excluded=ref['queries']['calibration']+ref['queries']['test']
        added=select(G.B.n1_queries(obj),excluded,20261119+oi)
        _,positions,rotations,_,_=G.Q.load_nodes(obj)
        for qi,q in enumerate(added):
            host='remote' if original[qi]['host']=='local' else 'local';pid=q['pair_id'];tid=f'{obj}_q{pid}'
            assert tid not in {x['id'] for x in base['tasks']}
            s=copy.deepcopy(specs[0]);s.update(id=tid,pair_id=pid,i=int(q['i']),j=int(q['j']),host=host,query=q,
                pair=dict(init_pos=positions[int(q['i'])].tolist(),init_rotmat=rotations[int(q['i'])].tolist(),goal_pos=positions[int(q['j'])].tolist(),goal_rotmat=rotations[int(q['j'])].tolist()))
            target=ROOT/'specs'/f'{tid}.json';atomic(target,s)
            tasks.append(dict(id=tid,host=host,object=obj,pair_id=pid,spec=str(target),spec_sha256=digest(target)))
        selection.append(dict(object=obj,original_test_ids=[x['pair_id'] for x in original],calibration_excluded_ids=[x['pair_id'] for x in ref['queries']['calibration']],additional_test_ids=[x['pair_id'] for x in added],selection_seed=20261119+oi))
    sources=dict(base['sources']);sources.update({str(f.resolve()):digest(f) for f in Path(__file__).parent.iterdir() if f.suffix in ('.py','.md')})
    m=dict(base,sources=sources,inputs=inputs,tasks=tasks,registration_extension=dict(user_authorized='2026-11-19:10 pose pairs per object',base_root=str(BASE),base_manifest_id=base['id'],selection=selection,rule='Original5 retained; extra5/object sampled without replacement using fixed seeds from graphN1 query list, excluding original calibration/test IDs and unordered endpoint pairs; no outcome or geometry screening; exclusion does not trigger replacement.',combined_registered_queries=80),registered_queries=40,expected_max_cells=320)
    m.pop('id');m['id']=identity(m);atomic(ROOT/'manifest.json',m)
    combined=dict(scientific_protocol=base['objective_version'],registered_queries=80,pose_pairs_per_object=10,max_method_cells=640,base_root=str(BASE),base_manifest_id=base['id'],extension_root=str(ROOT),extension_manifest_id=m['id'],selection=selection)
    combined['id']=identity(combined);atomic(COMBINED/'manifest.json',combined)
    return m
if __name__=='__main__':
    m=prepare();print('registered additional',len(m['tasks']),'combined80',m['id'])
