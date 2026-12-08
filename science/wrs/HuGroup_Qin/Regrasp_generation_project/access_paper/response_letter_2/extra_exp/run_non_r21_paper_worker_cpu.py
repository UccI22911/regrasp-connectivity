#!/usr/bin/env python3
"""Authorized CPU backend: same whole-query arms and exact CUDA noise stream."""
import argparse
import ctypes
import datetime
import gc
import hashlib
import json
import socket
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint
import run_non_r21_paper_worker as W

VERSION='cpu-fp32-cuda-noise-v1'


class Recompute(torch.nn.Module):
    """Recompute frozen EBM activations in backward to bound CPU RAM use."""
    def __init__(self,model):
        super().__init__()
        self.model=model
    def forward(self,x):
        if torch.is_grad_enabled() and x.requires_grad:
            return checkpoint(self.model,x,use_reentrant=False,preserve_rng_state=False)
        return self.model(x)


class Worker(W.Worker):
    def __init__(self,root,task):
        if task['family']!='ablation': raise ValueError('CPU backend only validated for the 1000x10 multi-step ablation protocol')
        self.root,self.task=W.Path(root),task
        self.out=self.root/'tasks'/task['id']
        self.out.mkdir(parents=True,exist_ok=True)
        self.manifest=W.read(self.root/'manifest.json')
        identity={k:v for k,v in task.items() if k not in ('id','host')}
        expected=task['family']+'_'+task['object']+'_'+hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
        if expected!=task['id']: raise RuntimeError('Task identity changed')
        self.manifest_sha=hashlib.sha256((self.root/'manifest.json').read_bytes()).hexdigest()
        patches=W.read(self.root/'source_overrides.json').get('files',{}) if (self.root/'source_overrides.json').exists() else {}
        execution=self.root/'cpu_backend/execution_config.json'
        self.backend_config_sha=hashlib.sha256(execution.read_bytes()).hexdigest() if execution.exists() else 'validation_pilot'
        if execution.exists():
            for path,digest in W.read(execution)['files'].items():
                digest=patches.get(path,{}).get('sha256',digest)
                if hashlib.sha256(W.Path(path).read_bytes()).hexdigest()!=digest:
                    raise RuntimeError('CPU backend source changed: '+path)
        for path,digest in self.manifest['source_hashes'].items():
            digest=patches.get(path,{}).get('sha256',digest)
            if hashlib.sha256(W.Path(path).read_bytes()).hexdigest()!=digest: raise RuntimeError('Frozen source changed: '+path)
        noise_root=self.root/'cpu_backend'
        contract=W.read(noise_root/'noise_contract.json')
        if hashlib.sha256((noise_root/'cuda_matched_noise.npz').read_bytes()).hexdigest()!=contract['sha256']:
            raise RuntimeError('Noise bank changed')
        self.noise=np.load(noise_root/'cuda_matched_noise.npz')
        self.obj=task['object']
        self.device=torch.device('cpu')
        self.gpu_slots=0
        self.query,self.phase=None,'loading_cpu'
        self.progress(backend=VERSION)

    def context(self,*args,**kwargs):
        super().context(*args,**kwargs)
        self.ebm=Recompute(self.ebm)
        gc.collect()
        libc=ctypes.CDLL(None)
        if hasattr(libc,'malloc_trim'): libc.malloc_trim(0)

    def wrap(self,planner):
        optimize=planner._optimize_N_steps
        def run(*args,**kwargs):
            n,batch,iterations=int(args[2]),int(args[3]),int(args[4])
            if batch!=1000 or iterations not in (0,10) or n not in range(1,6):
                raise ValueError('Unsupported CPU noise protocol')
            self.phase='cpu_optimization'
            self.progress(backend=VERSION,N=n,batch=batch,iterations=iterations)
            samples=self.noise['n'+str(n)]
            cursor=0
            original=torch.randn_like
            def noise_like(tensor,*extra,**kw):
                nonlocal cursor
                if tuple(tensor.shape)!=(1000,n,3) or tensor.device.type!='cpu' or extra or kw:
                    raise ValueError('Unexpected noise draw')
                out=torch.from_numpy(samples[cursor].copy())
                cursor+=1
                return out
            torch.randn_like=noise_like
            try:
                out=optimize(*args,**kwargs)
                assert cursor==iterations
            finally:
                torch.randn_like=original
            self.phase='verification'
            self.progress(backend=VERSION,N=n)
            return out
        planner._optimize_N_steps=run
        return planner

    def save(self,key,row):
        W.atomic(self.out/'results'/(key+'.json'),dict(
            objective_version=W.VERSION,manifest_sha256=self.manifest_sha,source_patch_sha256=hashlib.sha256((self.root/'source_overrides.json').read_bytes()).hexdigest() if (self.root/'source_overrides.json').exists() else None,task=self.task['id'],
            object=self.obj,host=socket.gethostname(),device='cpu',numeric_backend=VERSION,
            backend_config_sha256=self.backend_config_sha,
            rng_backend='bitwise-matched-native-CUDA-seed42',timing_backend='cpu; report separately from GPU timings',
            completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),row=row))
        self.progress(saved=key,backend=VERSION)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--root',required=True)
    p.add_argument('--task',required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    W.configure_headless_memory()
    W.install(W.L,W.C)
    Worker(a.root,W.read(W.Path(a.root)/'definitions'/(a.task+'.json'))).run()
