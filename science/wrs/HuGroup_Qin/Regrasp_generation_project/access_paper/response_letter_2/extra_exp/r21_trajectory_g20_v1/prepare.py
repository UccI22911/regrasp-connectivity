from .common import *
import pickle,sys

def prepare():
    with lock(ROOT/'prepare.lock'):
        if (ROOT/'manifest.json').exists():return validate()
        import r21_bottle_g200_bootstrap
        r21_bottle_g200_bootstrap.install()
        import run_r21_allmode_g20_v2 as G
        import r21_direct_grasp_experiment,r21_fixed_endpoint_screen,r21_headless_motion
        objman=G.manifests(ROOT);inputs={};tasks=[]
        old=read(OLD/'config.json')
        for oi,obj in enumerate(G.OBJECTS):
            om=objman[obj]
            beta=om['calibration']['lambda_ext'];beta_source=om['calibration']
            if obj=='cracker_box' and beta is None:
                repair=ROOT/'calibration_repair/cracker_box/calibration.json';cal=read(repair)
                assert cal['queries']==10 and cal['valid_queries']>0 and cal['beta']>0,'Independent Cracker calibration repair not complete'
                beta=cal['beta'];beta_source=dict(path=str(repair),sha256=digest(repair),rule=cal['rule']);inputs[str(repair)]=digest(repair)
                for q in om['queries']['calibration']:
                    f=Path(om['reference_manifest']['path']).parent/f"cracker_box_calibration_q{q['pair_id']}_initialization.json";inputs[str(f)]=digest(f)
            inputs.update({v['path']:v['sha256'] for v in om['inputs'].values()})
            for k in ('raw','reference_manifest','calibration'):inputs[om[k]['path']]=om[k]['sha256']
            _,positions,rotations,_,_=G.Q.load_nodes(obj)
            for qi,q in enumerate(om['queries']['test']):
                tid=f"{obj}_q{q['pair_id']}";host='local' if (qi+oi)%2==0 else 'remote'
                spec=dict(id=tid,object=obj,pair_id=q['pair_id'],i=int(q['i']),j=int(q['j']),host=host,
                    pair=dict(init_pos=positions[int(q['i'])].tolist(),init_rotmat=rotations[int(q['i'])].tolist(),goal_pos=positions[int(q['j'])].tolist(),goal_rotmat=rotations[int(q['j'])].tolist()),
                    beta=beta,beta_source=beta_source,query=q)
                target=ROOT/'specs'/f'{tid}.json';atomic(target,spec)
                tasks.append(dict(id=tid,host=host,object=obj,pair_id=q['pair_id'],spec=str(target),spec_sha256=digest(target)))
        # Reuse the audited physical assets/input identities, never prior outcomes.
        previous=read(EXTRA/'results/r21_motion_g20_n1_v1/manifest.json')
        for path,h in previous['inputs'].items():
            if '/results/r21_' not in path and Path(path).exists():inputs[path]=digest(path)
        for name in ('nova2_spheres.json','bottle_spheres.json'):inputs[str(EXTRA/name)]=digest(EXTRA/name)
        # Imported project sources plus direct callbacks; explicit old filenames
        # are rehashed now in the NEW version, never overwriting old snapshots.
        paths={Path(x) for x in old['sources'] if Path(x).suffix=='.py'}
        project=EXTRA.parents[2]
        for mod in list(sys.modules.values()):
            f=getattr(mod,'__file__',None)
            if f and Path(f).is_file() and str(Path(f).resolve()).startswith(str(project)) and Path(f).suffix=='.py':paths.add(Path(f).resolve())
        paths.update(Path(x) for x in previous['sources'] if Path(x).exists() and Path(x).suffix=='.py' and '/r21_staged_study' not in x and '/r21_motion_pilot_v1/' not in x)
        paths.update(Path(__file__).parent.glob('*.py'));paths.add(Path(__file__).parent/'SETUP.md')
        # Physical assets previously SHA-frozen include mesh, grasp and IK files.
        for f in list(inputs):
            assert digest(f)==inputs[f],f
        sources={str(f.resolve()):digest(f) for f in sorted(paths)}
        cfg={k:v for k,v in old.items() if k not in ('sources','version')};cfg.update(version=VERSION,reuse='NO old computed paths or outcomes',reference='original40 query/seed/model/calibration only')
        m=dict(version=VERSION,hosts=HOSTS,config=cfg,sources=sources,inputs=inputs,tasks=tasks,registered_queries=40,expected_max_cells=320,objective_version='paper-pairwise-qsum-v1',arm_names=dict(C='B',R='random',J0='J_seq',J='J_lambda'),visualization='Durable all attempted paths, pre/post checkpoint joint/TCP arrays, mid poses, grasp masks/shared sets, scores/gradients and failure reasons.')
        m['id']=identity(m);atomic(ROOT/'manifest.json',m)
        for idx,(f,h) in enumerate(sources.items()):
            dst=ROOT/'source'/f'{idx:03d}_{Path(f).name}';dst.parent.mkdir(exist_ok=True);dst.write_bytes(Path(f).read_bytes())
        return m
if __name__=='__main__':
    m=prepare();print('frozen',m['id'],len(m['sources']),len(m['inputs']),len(m['tasks']),flush=True)
