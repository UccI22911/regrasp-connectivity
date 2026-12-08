#!/usr/bin/env python3
"""Resumable, query-atomic workers for the frozen non-R2-1 paper rerun."""
from __future__ import annotations
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import socket
import sys
import time

HERE = Path(__file__).resolve().parent
PROJ = HERE.parents[2]
OLD = PROJ / 'access_paper/response_letter/extra_exp'
sys.path.insert(0, str(OLD))
import lib as L
import _common as C
import numpy as np
import torch
from paper_sequence_objective import install, VERSION
from r21_native_memory import configure_headless_memory


def atomic(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    with tmp.open('w') as f:
        json.dump(value, f, indent=2, allow_nan=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x))
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def read(path):
    return json.loads(Path(path).read_text())


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


from paper_worker_families import PaperFamilies

class Worker(PaperFamilies):
    def __init__(self, root, task):
        self.root, self.task = Path(root), task
        self.out = self.root / 'tasks' / task['id']
        self.out.mkdir(parents=True, exist_ok=True)
        self.manifest = read(self.root / 'manifest.json')
        identity={k:v for k,v in task.items() if k not in ('id','host')}
        expected=task['family']+'_'+task['object']+'_'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
        if expected != task['id']:
            raise RuntimeError('Task definition identity changed')
        self.manifest_sha = hashlib.sha256((self.root / 'manifest.json').read_bytes()).hexdigest()
        patches=read(self.root/'source_overrides.json').get('files',{}) if (self.root/'source_overrides.json').exists() else {}
        for path, digest in self.manifest['source_hashes'].items():
            digest=patches.get(path,{}).get('sha256',digest)
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
                raise RuntimeError('Frozen source changed: ' + path)
        self.obj = task['object']
        self.device = torch.device('cuda:0')
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA unavailable; refusing silent CPU fallback')
        self.gpu_slots = int(os.environ.get('JOINT_GPU_SLOTS', '1'))
        self.query, self.phase = None, 'loading'
        self.progress()

    def progress(self, **extra):
        atomic(self.out / 'progress.json', dict(task=self.task['id'], family=self.task['family'],
               object=self.obj, host=socket.gethostname(), pid=os.getpid(), utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
               query=self.query, phase=self.phase, **extra))

    @contextlib.contextmanager
    def gpu(self):
        # One lease encompasses a complete GPU optimization. CPU IK checking is
        # outside the lease, allowing other workers to use the GPU meanwhile.
        locks = self.root / ('gpu_leases_' + socket.gethostname())
        locks.mkdir(exist_ok=True)
        acquired = None
        while acquired is None:
            for i in range(self.gpu_slots):
                f = open(locks / f'{i}.lock', 'a')
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    acquired = f
                    break
                except BlockingIOError:
                    f.close()
            if acquired is None:
                time.sleep(.25)
        try:
            yield
        finally:
            torch.cuda.empty_cache()
            fcntl.flock(acquired, fcntl.LOCK_UN)
            acquired.close()

    def wrap(self, planner):
        original = planner._optimize_N_steps
        def optimize(*args, **kwargs):
            self.phase = 'gpu_optimization'
            self.progress(N=int(args[2]), batch=int(args[3]), iterations=int(args[4]))
            with self.gpu():
                out = original(*args, **kwargs)
            self.phase = 'verification'
            self.progress(N=int(args[2]))
            return out
        planner._optimize_N_steps = optimize
        return planner

    def save(self, key, row):
        if self.task['family'] == 'one_step' and hasattr(self, 'exact_count_cache'):
            row = dict(row, verification_implementation=self.verification_implementation,
                       verification_cache_calls=self.exact_count_cache.calls,
                       verification_pose_checks=self.exact_count_cache.pose_checks)
        if hasattr(self, 'optimization_origin_host'):
            row = dict(row, optimization_origin_host=self.optimization_origin_host,
                       optimization_origin_device=self.optimization_origin_device,
                       scoring_and_verification_host=socket.gethostname())
        atomic(self.out / 'results' / (key + '.json'), dict(
            objective_version=VERSION, manifest_sha256=self.manifest_sha, source_patch_sha256=hashlib.sha256((self.root/'source_overrides.json').read_bytes()).hexdigest() if (self.root/'source_overrides.json').exists() else None,
            task=self.task['id'], object=self.obj, host=socket.gethostname(),
            device=torch.cuda.get_device_name(), completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), row=row))
        self.progress(saved=key)

    def done(self, key):
        path = self.out / 'results' / (key + '.json')
        if not path.exists():
            return False
        r = read(path)
        assert r['manifest_sha256'] == self.manifest_sha and r['objective_version'] == VERSION
        return True

    def load(self, key):
        return read(self.out / 'results' / (key + '.json'))['row']

    def context(self, m=20, pose_budget=None, density=None):
        if pose_budget is not None:
            paths = L.nll_paths(self.obj)
        else:
            paths = L.nll_paths(self.obj, k=m)
        if density:
            ebm = C.load_ebm_for_object(self.obj, self.device)
            h = C.load_threshold(self.obj)
            ref = C.load_grasp_candidates(self.obj, top_n=200, grasp_role='table_I_known')
            idx = density['module'].pool_idx(ref, m, density['mode'], density['seed'])
            grasps = L.take_grasps(ref, idx)
            self.keep = set(map(int, idx))
            self.poses = None
        else:
            pack = L.load_pickle(paths['flat'])
            dim = int(pack['meta'].get('feat_dim', pack['features'].shape[-1]))
            raw = L._E().load_raw_data(pack['meta']['data_path'], ratio=None,
                                      data_range=int(pack['meta']['data_range']))
            self.poses = [(np.asarray(it[0][0], float).reshape(3), np.asarray(it[0][1], float).reshape(3,3)) for it in raw]
            ckpt = (HERE / 'results/r35' / self.obj / f'ebm_b{pose_budget}.pth') if pose_budget else paths['ckpt']
            ebm = C.load_ebm_model(str(ckpt), self.device, input_dim=dim)
            thr = Path(L.EXTRA_OLD) / 'results' / f'{self.obj}_g{m}_nll_pair_threshold' / f'best_threshold_{self.obj}_g{m}_nll_pair.pickle'
            use_special = self.task['family'] == 'grasp_budget' and thr.exists()
            h = float(L.load_pickle(str(thr if use_special else paths['thr']))['best_threshold'])
            grasps = C.load_plan_grasp_candidates(self.obj, top_n=m)
            if pose_budget:
                self.labels = np.asarray(pack['grouped_labels'])[:, :m]
            del raw, pack
        self.ebm, self.h, self.grasps = ebm, h, grasps
        self.obj_cm, self.fs, self.robot, self.reasoner = L.setup_hard(self.obj, grasps)

    def planner(self, lam=.5, agg='sum', skeleton='random'):
        return self.wrap(L.make_planner(self.ebm, self.h, self.fs, self.grasps, self.device,
                                       self.obj, lambda_reg=lam, agg=agg, skeleton_mode=skeleton))

    def endpoints(self, rec):
        if 'init' in rec:
            def one(x): return C.make_T(np.asarray(x['pos']), np.asarray(x['rot']))
            return one(rec['init']), one(rec['goal'])
        return C.make_T(*self.poses[int(rec['i'])]), C.make_T(*self.poses[int(rec['j'])])

    def base_plan(self, planner, rec):
        C.set_init_seed(0)
        T0,T1 = self.endpoints(rec)
        t0 = time.perf_counter()
        nret, last = None, None
        for n in range(1,6):
            opt = planner._optimize_N_steps(planner._transform_to_9d(T0), planner._transform_to_9d(T1), n,
                       1000,10,.3,L.WORKSPACE,.1,verbose=False)
            last = L.record_batch(planner,opt,T0,T1)
            del opt
            L.empty_cuda()
            if np.all(last['best_seg_min'] < self.h):
                nret = n
                break
        dt = time.perf_counter() - t0
        row = {k:v for k,v in rec.items() if k not in ('init','goal')}
        row.update(r_ret=int(nret is not None), n_ret=nret, v_sel=0,s_1=0,s_50=0,gen_time=dt)
        if nret is not None:
            hd = L.alg2(planner,last,T0,T1,self.reasoner,self.obj_cm)
            row.update(v_sel=int(hd['v_sel']),s_1=int(L.sk_get({'s_k':hd['s_k']},1)),s_50=int(L.sk_get({'s_k':hd['s_k']},50)))
        return row

    def run_base(self):
        self.context(m=self.task.get('m',20))
        planner = self.planner()
        cont = module('joint_continue',HERE/'run_r22_continue.py')
        for rec in self.task['records']:
            self.query = rec['pair_id']
            key = f'p{self.query}'
            if not self.done(key+'_base'):
                self.save(key+'_base',self.base_plan(planner,rec))
            if self.task['family']=='base_continue' and not self.done(key+'_continue'):
                base = self.load(key+'_base')
                row = dict(pair_id=self.query,need=int(not base['v_sel']), n_next=None,pass_h=0,v_next=0)
                if not base['v_sel']:
                    row['n_next'] = int(base['n_ret'])+1 if base['n_ret'] else 6
                    row['pass_h'],row['v_next'] = cont.one(planner,self.h,self.reasoner,self.obj_cm,*self.endpoints(rec),row['n_next'])
                self.save(key+'_continue',row)

    def run_ablation(self):
        self.context()
        grad = module('paper_gradient', HERE/'paper_multistep_controls.py')
        p, scorer = self.planner(.5), self.planner(0.)
        for rec in self.task['records']:
            self.query = rec['pair_id']
            for name in ('langevin','tau0','k0','random'):
                key=f'p{self.query}_grad_{name}'
                if self.done(key): continue
                row=grad.one_arm(p,scorer,*self.endpoints(rec),self.h,self.reasoner,self.obj_cm,name=name)
                self.save(key,dict(**rec,arm=name,lambda_reg=.5,**row))

    def run_fixed(self):
        self.context()
        planners={'reg':self.planner(.5),'lam0':self.planner(0.)}
        for rec in self.task['records']:
            self.query = rec['pair_id']
            for name,p in planners.items():
                key=f'n{rec["N"]}_p{self.query}_{name}'
                if self.done(key): continue
                C.set_init_seed(0)
                row=L.plan_fixed_n_top50(p,*self.endpoints(rec),rec['N'],L.PLAN_PAPER,self.reasoner,self.obj_cm,top_k=50)
                self.save(key,dict(**rec,arm=name,**row))

    def run_modes(self):
        self.context()
        mod=module('joint_modes',OLD/'e4d_mode_init/run.py')
        planner=self.planner()
        seed=self.task['seed']
        for rec in self.task['records']:
            self.query=rec['query_id']
            key=f's{seed}_q{self.query}'
            if self.done(key): continue
            planar,rand,cov=mod.make_inits(int(planner.K),1000,seed*10000+self.query)
            row=dict(rec,seed=seed,S=int(planner.K),S3=int(planner.K)**3,B=1000)
            for name,sk in [('rand',rand),('cov',cov)]:
                torch.manual_seed(seed*10000+self.query)
                torch.cuda.manual_seed_all(seed*10000+self.query)
                r=mod.plan_init(planner,*self.endpoints(rec),mod.CFG,sk,planar,self.reasoner,self.obj_cm,50)
                row.update({name+'_'+k:v for k,v in r.items()})
            row.update(recovered=int(not row['rand_sh'] and row['cov_sh']),reverse=int(row['rand_sh'] and not row['cov_sh']))
            self.save(key,row)

    def run_density(self):
        mod=module('joint_density',OLD/'e2_onestep_density/run.py')
        t=self.task
        self.context(t['m'],density=dict(module=mod,mode=t['mode'],seed=t['seed']))
        planner=self.planner(skeleton='enumerate')
        cfg=dict(batch_size=200*int(planner.K),iterations=20,lr=.3,noise_scale=.1)
        for rec in t['records']:
            self.query=rec['query_id']
            key=f'q{self.query}'
            if self.done(key): continue
            C.set_init_seed(0)
            row=mod.plan_one(planner,C.make_T(np.asarray(rec['init_pos']),np.asarray(rec['init_rotmat'])),
                             C.make_T(np.asarray(rec['goal_pos']),np.asarray(rec['goal_rotmat'])),
                             self.h,cfg,self.reasoner,self.obj_cm)
            row.update(query_id=self.query,solvable_m=rec['solvable_m'],m=t['m'],mode=t['mode'],seed=t['seed'])
            self.save(key,row)

    def run_pose_budget(self):
        mod=module('joint_pose_budget',HERE/'paper_pose_budget_support.py')
        budget=self.task['budget']
        self.context(pose_budget=budget)
        planner=self.planner(0.)
        feas=mod.sets_of(self.labels[:budget])
        h,f1=mod.calibrate(planner,self.poses,feas,42+budget)
        self.h=h
        atomic(self.out/'calibration.json',dict(h=h,f1=f1,seed=42+budget))
        for rec in self.task['records']:
            self.query=rec['pair_id']
            key=f'p{self.query}'
            if self.done(key): continue
            # Historical driver omitted RNG seeding; freeze a query-specific seed
            # for a reproducible two-host rerun, independent of scheduling order.
            C.set_init_seed(42+self.query)
            T0,T1=self.endpoints(rec)
            start=time.perf_counter()
            returned=None
            for n in range(1,6):
                opt=planner._optimize_N_steps(planner._transform_to_9d(T0),planner._transform_to_9d(T1),n,
                                              1000,10,.3,mod.P.WORK,.1,verbose=False)
                hist=opt['history']
                returned=mod.P.energy_sequence(planner,hist['planar_params'][-1],np.asarray(hist['skeleton_indices'][-1]),
                                                hist['losses'][-1],T0,T1,h,50)
                del opt
                L.empty_cuda()
                if returned is not None: break
            elapsed=time.perf_counter()-start
            gi,gj=mod.sets_of(self.labels[[int(rec['i']),int(rec['j'])]])
            valid=int(returned is not None and mod.P.analytical_ok(returned,gi,gj,self.grasps,self.reasoner,self.obj_cm))
            row=dict(rec,shr=valid,ebm_N='' if returned is None else len(returned)-2,t_e=elapsed,
                     offgrid=int(valid and not rec['dh']),rng_seed=42+self.query,h=h)
            self.save(key,row)

    def run(self):
        family=self.task['family']
        if family=='one_step':
            # Validation-only acceleration; generation source/cache stays unchanged.
            from paper_exact_count_cache import install_one_step_cache, VERSION as cache_version
            helper = HERE / 'paper_exact_count_cache.py'
            overlays = read(self.root / 'source_overrides.json')['files']
            expected = overlays[str(helper)]['sha256']
            if hashlib.sha256(helper.read_bytes()).hexdigest() != expected:
                raise RuntimeError('Exact-count cache source changed')
            origin = os.environ.get('PAPER_GENERATION_ORIGIN')
            with contextlib.ExitStack() as stack:
                if origin:
                    route = read(self.root/'execution_routing.json')['overrides'][self.task['id']]
                    if route['generation_origin_host'] != origin or route['host'] != os.environ.get('PAPER_EXEC_HOST'):
                        raise RuntimeError('Migrated execution routing mismatch')
                    portable = HERE/'paper_portable_generation.py'
                    if hashlib.sha256(portable.read_bytes()).hexdigest() != overlays[str(portable)]['sha256']:
                        raise RuntimeError('Portable cache loader source changed')
                    from paper_portable_generation import install_portable_generation
                    stack.enter_context(install_portable_generation(origin))
                    self.optimization_origin_host = origin
                    self.optimization_origin_device = route['generation_origin_device']
                cache = stack.enter_context(install_one_step_cache(L))
                self.exact_count_cache = cache
                self.verification_implementation = cache_version
                self.run_one_step()
        elif family=='cross_ee': self.run_cross_ee()
        elif family in ('base_continue','grasp_budget'): self.run_base()
        elif family=='ablation': self.run_ablation()
        elif family=='fixed_regularizer': self.run_fixed()
        elif family=='mode_coverage': self.run_modes()
        elif family=='density_history': self.run_density()
        elif family=='pose_budget': PaperFamilies.run_pose_budget(self)
        else: raise ValueError(family)
        self.phase='complete'
        self.progress()
        atomic(self.out/'complete.json',dict(task=self.task['id'],manifest_sha256=self.manifest_sha,
               host=socket.gethostname(),results=len(list((self.out/'results').glob('*.json'))),
               utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--task',required=True)
    args=parser.parse_args()
    torch.set_num_threads(1)
    configure_headless_memory()
    install(L,C)
    Worker(args.root,read(Path(args.root)/'definitions'/(args.task+'.json'))).run()


if __name__=='__main__': main()
