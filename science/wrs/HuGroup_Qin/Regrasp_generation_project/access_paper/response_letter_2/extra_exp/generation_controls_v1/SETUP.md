# Matched update controls and cross-ranking, dual-host pipeline

Status: code preparation only. No formal run starts on import, test, or `prepare --plan`.
`code_smoke` runs four isolated real-data diagnostics under an explicitly supplied
reports directory. Its outputs cannot satisfy formal launch preconditions and
never enter the 5443-query cohort.

## Frozen science

Reference: `results/table14_fixedN_20261121_v2`, canonical manifest identity
`ca453adaa82005f00a120a1f735f0e01a4f8c03c0136edea461a397c248f89df`.
Retain all 5443 registered queries, endpoints, graph_N, 10k models, FPS20 grasps,
explicit paper-pairwise-qsum-v1 objective, B1000, 10 updates, eta=.3 and sigma=.1(1-k/10).
The native routine differentiates **the batch mean**. It subtracts the sampled
noise, clamps x/y, and **wraps yaw modulo 2*pi**. `C.set_init_seed(0)` uses NumPy
initialization seed 0 and Torch/CUDA Langevin seed **42**. These details are read
from the hash-validated frozen implementation, not inferred from prose.
Never change or patch the reference scientific files or original results.

Required controls use all 4758 N1 queries. Call the exact frozen native optimizer
with `update='grad'` and `update='nograd'` for gradient-only and noise-only.
Both branches still consume the same noise draws and perform the same native
loss/backward calls. In noise-only, the computed gradient is discarded from
the update. Gradient-only ignores the drawn noise. Initial arrays and final RNG
fingerprints must equal the reference. No-update reuses reference history[0].
Keep all 11 history states and all 1000 final candidates. No rescaling the
batch-mean gradient, extra updates, early return, or outcome-driven selection.

Recommended cross-ranking covers all 5443 queries at their registered N1/2/3.
Reuse the ordinary and balanced source batches. Common ordinary top50 counts
are reused by their original manifest/batch/index identities. Balanced ranking
uses saved balanced scores on the balanced batch and newly evaluated balanced
scores on the ordinary batch. Stable argsort, top50. Verify every newly selected
candidate using the same exact full shared-grasp/IK/collision predicate. Never
round coordinates, filter by EBM energies, or replace failed queries.

## Host allocation

Generation and new scoring remain on WRS-A6000, the reference GPU host. This
keeps matched controls on the same GPU/backend as the frozen ordinary arm.
The local machine and SSH host concurrently perform CPU analytical verification,
assigned deterministically by alternating IDs within each object/N stratum.
Both hosts therefore contribute CPU work while remote CUDA feeds the pipeline.
The local GPU is not scheduled by this version. A future dual-GPU generation
variant would require matching same-host reference generation and a new protocol.

Remote: reserve CPU0, max19 combined workers, at most3 CUDA workers, original
shared GPU lease locks, 4GiB free GPU reserve plus 1.5GiB admission working budget.
Local: reserve CPU0/1, max22 CPU workers. Both: MemAvailable >=12GiB with 1GiB
per-start admission allowance. All numerical-library threads are one. Never
resume, stop, replace or attach to older experiments. Resource exit75 is an
incomplete interruption with retry, not a scientific failure. Other errors stop
that task for attention. Workers checkpoint each verified candidate.

## Identity, transfer and completion

New independent result root: `results/generation_controls_20261121_v1`.
`prepare --freeze` audits the completed reference, freezes source/input hashes
and per-task reference artifacts, and snapshots new code. It refuses overwrite.
Remote writes `prepared/` and `verified_remote/`; local writes `verified_local/`.
Pull copies only remote-owned namespaces with rsync atomic updates, no deletion.
Both hosts retain actual host/backend timings and reference-vs-new work separately.
All generated arrays, selected indices, per-candidate counts, checkpoints and
errors remain saved. No visualization or scientific data is cleaned up.

Transfer renames are protected by a local lock. Dispatch can keep using previously
audited work during a pull and audits new completed folders after transfer. A
corrupt completed folder raises an attention error instead of waiting forever.
Restart discovery checks OS command arguments and PID birth times, including the
short interval before a new child writes its live record. Smoke live records use
their own directory. Stale interruption records cannot determine a new PID's exit.
Completion is published after the host SHA audit passes.

Dispatch requires manifest-bound host preflight and smoke passes. Remote smoke
replays the ordinary reference at full budget on Bottle and Cracker N1 and checks
all history arrays, scores and RNG. Local/remote CPU smoke rechecks reference
selected counts at N1/2/3. Smoke outputs are separate and never count as formal.

Final completion requires 5443/5443 query results, 4758 complete control queries,
21772 cross-ranking groups, both host SHA audits, all transferred artifact hashes,
and reference SHA validation. Summary, query-paired bootstrap analysis, decision
and completion bind each other's SHA. Candidates are averaged within query.
Bootstrap 10000 draws, seed20261121, 95% unadjusted intervals, retain empty groups.
No RRT or executed-motion success is measured here.
Aggregation is serialized. Once a valid completion exists, monitoring calls
verify and reuse the bound final reports without rewriting them. A repeated
`summary --final` also reaudits raw task and reference paths. Host audits must
cover exactly their assigned folders. The verifier checks every ranking against
its saved score array and original batch identity, and aggregation rejects
duplicate or out-of-range selected IDs.

## Commands, from extra_exp using the wrs Python

1. `python -m generation_controls_v1.tests`
2. `python -m generation_controls_v1.prepare --plan`
3. `python -m generation_controls_v1.prepare --freeze`
4. `python -m generation_controls_v1.ops sync-code`
5. `python -m generation_controls_v1.ops preflight`
6. `python -m generation_controls_v1.ops smoke`
7. `python -m generation_controls_v1.ops launch`
8. `python -m generation_controls_v1.ops status`

Only `launch` starts formal services, and it requires both audited preflights and
smoke passes. `sync-code` transfers new code/manifest only, not old frozen data.
The `pull` service periodically attempts final aggregation after both host audits
arrive. Transport failures do not stop available local verification work.
