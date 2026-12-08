"""Freeze a random order before independently screening query eligibility."""
from .common import *
import collections, copy, gc
import numpy as np

def freeze():
    assert not (ROOT/'candidate_order.json').exists(), 'candidate order already frozen'
    ROOT.mkdir(parents=True,exist_ok=True)
    from r21_trajectory_g20_v1.runtime import dependencies
    G,_,_,_=dependencies()
    manifests=[read(p/'manifest.json') for p in (BASE,EXT)]
    for root,m in zip((BASE,EXT),manifests):
        c=read(root/'completion.json')
        assert c['final_audit_pass'] and c['manifest_id']==m['id'] and c['summary_sha256']==digest(root/'summary.json')
    summary=read(PRIOR/'summary.json')
    assert summary['final_audit_pass'] and summary['complete_queries']==80
    prior_excluded={(x['object'],int(x['pair_id'])) for x in summary['excluded']}
    entries=[]
    for oi,obj in enumerate(manifests[0]['config']['objects']):
        old=[t for m in manifests for t in m['tasks'] if t['object']==obj]
        prior_valid=sum((obj,int(t['pair_id'])) not in prior_excluded for t in old)
        assert len(old)==10
        ref=read(BASE/obj/'manifest.json')
        exclusion=ref['queries']['calibration']+ref['queries']['test']
        excluded_ids={int(q['pair_id']) for q in exclusion}|{int(t['pair_id']) for t in old}
        excluded_pairs={tuple(sorted((int(q['i']),int(q['j'])))) for q in exclusion}
        for t in old:
            q=read(t['spec']);excluded_pairs.add(tuple(sorted((int(q['i']),int(q['j'])))))
        candidates=[(int(pid),q) for pid,q in sorted(G.B.n1_queries(obj),key=lambda x:int(x[0]))
                    if int(pid) not in excluded_ids and tuple(sorted((int(q['i']),int(q['j'])))) not in excluded_pairs]
        order=np.random.default_rng(20261120+oi).permutation(len(candidates));seen=set();ranked=[]
        for idx in order:
            pid,q=candidates[int(idx)];key=tuple(sorted((int(q['i']),int(q['j']))))
            if key in seen:continue
            seen.add(key);ranked.append(dict(pair_id=pid,i=int(q['i']),j=int(q['j'])))
        entries.append(dict(object=obj,prior_valid=prior_valid,need=10-prior_valid,seed=20261120+oi,candidates=ranked))
    order=dict(version=1,utc=utc(),source_manifests=[dict(path=str(r/'manifest.json'),sha256=digest(r/'manifest.json'),id=m['id']) for r,m in zip((BASE,EXT),manifests)],prior_summary_sha256=digest(PRIOR/'summary.json'),selection='fixed random permutation before screening; no replacement of prior observations',objects=entries)
    atomic(ROOT/'candidate_order.json',order)
    print('FROZEN',[(x['object'],x['need'],len(x['candidates'])) for x in entries],flush=True)

def screen():
    install()
    import torch
    torch.set_num_threads(1)
    from r21_trajectory_g20_v1.runtime import context
    rank=read(ROOT/'candidate_order.json'); assert digest(PRIOR/'summary.json')==rank['prior_summary_sha256']
    assert not (ROOT/'screening_complete.json').exists()
    partial=ROOT/'screening_progress.json';stored=read(partial)['objects'] if partial.exists() else []
    done={x['object'] for x in stored}
    def progress(**kw):pass
    with context('local',progress) as (G,V,E):
        for entry in rank['objects']:
            obj=entry['object'];need=entry['need']
            if obj in done:continue
            if need==0:
                stored.append(dict(object=obj,need=0,attempts=[]));atomic(partial,dict(objects=stored));continue
            _,positions,rotations,_,_=G.Q.load_nodes(obj)
            def pair(q):
                i,j=q['i'],q['j'];return dict(init_pos=positions[i],init_rotmat=rotations[i],goal_pos=positions[j],goal_rotmat=rotations[j])
            with C.gpu_lease('local'):scene=G.R.make_scene(obj,pair(entry['candidates'][0]),'cuda')
            attempts=[];accepted=0
            for q in entry['candidates']:
                pa=pair(q);scene['pair']=pa
                audit=E.check_pair(scene['ctx']['obj_cm'],scene['ctx']['robot'].body.lnk_list[0].cmodel,pa)
                masks=None;reason='fixed_endpoint_object_environment_collision'
                if audit['valid']:
                    masks=[]
                    for name in ('init','goal'):
                        G.reset_robot(scene);masks.append(G.grasp_mask(scene,pa[name+'_pos'],pa[name+'_rotmat']))
                    reason='no_endpoint_grasp' if not all(x.any() for x in masks) else 'direct_shared' if (masks[0]&masks[1]).any() else ''
                record=dict(**q,rank=len(attempts)+1,accepted=not bool(reason),reason=reason,endpoint_audit=audit,endpoint_masks=None if masks is None else [x.astype(int).tolist() for x in masks])
                attempts.append(record);accepted+=record['accepted']
                print(obj,record['rank'],q['pair_id'],reason or 'ACCEPT',f'{accepted}/{need}',flush=True)
                atomic(ROOT/'current_screen.json',dict(object=obj,need=need,attempts=attempts,utc=utc()))
                if accepted==need:break
            assert accepted==need,(obj,accepted,need)
            stored.append(dict(object=obj,need=need,attempts=attempts));atomic(partial,dict(objects=stored))
            G.reset_robot(scene);del scene;gc.collect();torch.cuda.empty_cache()
    atomic(ROOT/'screening_complete.json',dict(utc=utc(),candidate_order_sha256=digest(ROOT/'candidate_order.json'),objects=stored))
    print('SCREEN_COMPLETE',sum(x['need'] for x in stored),flush=True)

if __name__=='__main__':
    import sys
    {'freeze':freeze,'screen':screen}[sys.argv[1]]()
