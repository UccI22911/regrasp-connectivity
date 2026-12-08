"""Read explicitly migrated immutable generation caches, without regenerating.

The source host is an audited routing field, never inferred or relabelled.
All candidate arrays and losses are loaded unchanged from their original NPZ.
"""
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import numpy as np


@contextmanager
def install_portable_generation(origin):
    import paper_worker_families as families
    original = families.load_generation

    def load(root, task, query, role, arm, steps):
        directory = Path(root)/'generation_cache'/origin/task
        stem = f'p{query}_{role}_{arm}'
        meta, data = directory/(stem+'.json'), directory/(stem+'.npz')
        m = json.loads(meta.read_text())  # Missing migrated arrays fail closed.
        expected = dict(version=families.CACHE_VERSION, task=task, query=query,
                        role=role, arm=arm, seed=42+query, batch_size=1000,
                        iterations=steps, host=origin,
                        manifest_sha256=hashlib.sha256((Path(root)/'manifest.json').read_bytes()).hexdigest(),
                        source_sha256=hashlib.sha256(Path(families.__file__).read_bytes()).hexdigest())
        if any(m.get(k) != v for k, v in expected.items()):
            raise RuntimeError('Migrated generation identity mismatch: '+str(meta))
        if hashlib.sha256(data.read_bytes()).hexdigest() != m['data_sha256']:
            raise RuntimeError('Migrated generation hash mismatch: '+str(data))
        with np.load(data) as z:
            pp, sk, loss = z['planar'], z['skeleton'], z['losses']
        if pp.shape != (steps+1,1000,1,3) or sk.shape != (steps+1,1000,1) or loss.shape != (steps+1,1000):
            raise RuntimeError('Migrated generation shape mismatch')
        return dict(history=dict(planar_params=list(pp), skeleton_indices=list(sk),
                                 losses=list(loss))), float(m['generation_wall_seconds'])

    families.load_generation = load
    try:
        yield
    finally:
        families.load_generation = original
