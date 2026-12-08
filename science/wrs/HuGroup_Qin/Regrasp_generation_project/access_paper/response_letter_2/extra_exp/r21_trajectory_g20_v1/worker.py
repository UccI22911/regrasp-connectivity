from .common import *
import argparse,gc,json,os,pickle,socket,time

def run(host,tid):
    m=worker_manifest(host);t=next(t for t in m['tasks'] if t['id']==tid);assert t['host']==host
    assert digest(t['spec'])==t['spec_sha256'];s=read(t['spec']);d=ROOT/'tasks'/tid;d.mkdir(parents=True,exist_ok=True)
    def progress(**kw):atomic(d/'progress.json',dict(manifest_id=m['id'],host=socket.gethostname(),pid=os.getpid(),utc=utc(),**kw))
    with lock(d/'worker.lock',False):
        if ready(t,m):return
        from .runtime import context,score_probe
        import numpy as np,torch
        torch.set_num_threads(1)
        started=time.monotonic()
        with context(host,progress) as (G,V,E):
            pair={k:np.asarray(v,dtype=np.float64) for k,v in s['pair'].items()}
            with gpu_lease(host):scene=G.R.make_scene(s['object'],pair,'cuda')
            cfg=dict(m['config']);obj=s['object'];pid=s['pair_id']
            # Initial geometric and assembler physical poses must agree for ALL modes.
            for si,(pos,rot) in enumerate(scene['modes']):
                p=torch.tensor([[0.,.3,0.]],dtype=torch.float32,device='cuda')
                mid=scene['planner']._assemble_poses(p[:,None],np.array([[si]]))[0,0].detach().cpu().numpy()
                wp,wr=G.S.M.world_of(np.array([si]),np.array([0.]),np.array([.3]),np.array([0.]),scene['modes'])
                expected=np.r_[wp[0],wr[0][:,:2].reshape(6)]
                np.testing.assert_allclose(mid,expected,rtol=1e-5,atol=1e-5)
            audit=E.check_pair(scene['ctx']['obj_cm'],scene['ctx']['robot'].body.lnk_list[0].cmodel,pair)
            atomic(d/'endpoint_validity.json',audit)
            if not audit['valid']:
                qualification=dict(qualified=False,reason='fixed_endpoint_object_environment_collision');stable=initial=endpoints=warm=None
            else:
                progress(phase='initial_geometry',object=obj,query=pid)
                # Existing helper writes under root/object/qID; point its root to
                # this query-local working tree so no worker shares status/cache.
                work=d/'work';(work/obj).mkdir(parents=True,exist_ok=True)
                folder,stable,initial,endpoints,qualification=G.prepare_query(work,scene,obj,s['query'],cfg)
                atomic(d/'qualification.json',qualification)
                warm=None
                if qualification['qualified']:
                    with gpu_lease(host):atomic(folder/'initial_scores.json',score_probe(scene,initial,stable))
                    progress(phase='warm_preparation',object=obj,query=pid)
                    warm=G.prepare_warm(scene,stable,initial,endpoints,obj,pid,cfg,folder)
                    rows=[]
                    for condition in ('Cold','Warm'):
                        if condition=='Warm' and warm is None:continue
                        for arm in G.ARMS:
                            progress(phase='cell',object=obj,query=pid,condition=condition,arm=arm)
                            cell=folder/f'{condition}_{arm}'
                            G.run_cell(scene,stable,initial,endpoints,warm if condition=='Warm' else None,condition,arm,s['beta'],obj,pid,cfg,cell)
                            row=read(cell/'result.json');row.update(manifest_id=m['id'],host=socket.gethostname(),backend='cuda_optimization_cpu_planning',beta_source=s['beta_source'])
                            atomic(cell/'result.json',row);rows.append(row);gc.collect();torch.cuda.empty_cache()
                    G.audit_query(folder,stable,initial,warm,cfg)
                else:rows=[]
            if not audit['valid']:rows=[]
            reason=qualification.get('reason','')
            if not qualification['qualified'] and not reason:
                reason='no_endpoint_grasp' if min(qualification['endpoint_counts'])==0 else 'direct_shared'
            qualification['reason']=reason;atomic(d/'qualification.json',qualification)
            result=dict(manifest_id=m['id'],task=tid,object=obj,pair_id=pid,host=socket.gethostname(),qualification=qualification,warm_success=None if not qualification['qualified'] else warm is not None,rows=rows,physical_worker_seconds=time.monotonic()-started)
            # Commit hashes cover EVERY durable path and diagnostic, not just JSON rows.
            paths={str(p.relative_to(d)):digest(p) for p in sorted(d.rglob('*')) if p.is_file() and p.suffix in ('.json','.npz','.pickle') and p.name not in ('progress.json','result.json','complete.json')}
            # Include cell results/complete markers which have generic names.
            paths.update({str(p.relative_to(d)):digest(p) for p in sorted((d/'work').rglob('*.json'))})
            atomic(d/'artifact_hashes.json',dict(manifest_id=m['id'],files=paths))
            atomic(d/'result.json',result)
            atomic(d/'complete.json',dict(manifest_id=m['id'],result_sha256=digest(d/'result.json'),artifact_sha256=digest(d/'artifact_hashes.json'),utc=utc()))
            progress(phase='complete',qualified=qualification['qualified'])
        gc.collect();torch.cuda.empty_cache()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('host',choices=HOSTS);p.add_argument('task');a=p.parse_args()
    try:run(a.host,a.task)
    except ResourceStop as e:print('RESOURCE_PROTECTION',str(e),flush=True);raise SystemExit(75)
