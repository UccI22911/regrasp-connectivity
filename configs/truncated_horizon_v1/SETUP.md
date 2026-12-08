# Matched N2/N3 truncated-generator supplement

Authorized in the current chat on 2026-11-23 to fill Table 13(b).
Independent code: truncated_horizon_v1. Results: results/truncated_horizon_20261123_v1.
Do not alter any old source, manifest, result, service or visualization array.

Retain every original fixed-N2/N3 query from table14_fixedN_20261121_v2,
canonical manifest ca453adaa82005f00a120a1f735f0e01a4f8c03c0136edea461a397c248f89df.
All 627 N2 and 58 N3 queries, 685 total, remain at their assigned N. No sampling,
geometry filtering, replacements or horizon continuation. Preserve original IDs.
Reuse SHA-bound ordinary, balanced and smooth-max generated batches and counts.
Keep all eight objects and empty groups in reports.

Only new generation is the existing frozen paper_sequence_objective Jseq_h
branch: separate adjacent-pair strict energy_sum<h log-sum-exp terms, then sum
across all N+1 edges. Empty active sets retain constant zero and zero gradient.
Use identical 10k-pose models, FPS20 pool, h, B1000, 10 native batch-mean Langevin
updates, eta .3, noise .1(1-k/10), seed0/CUDA42, clipping and native yaw modulo.
No h-driven stopping or candidate acceptance, no new Jh ranking or cross grid.
Save all 11 history states, all 1000 candidates, own/common scores and top50 IDs.
Assert exact initialization and final RNG equality with the original ordinary arm.
All 50 final candidates selected by stable ordinary Jseq are analytically checked
using the original full shared-grasp/IK/collision predicate. No RRT/full motion.

New generation remains only on original WRS-A6000, same GPU and PyTorch, up to
3 leases on original BASE GPU locks. Remote reserves CPU0, GPU4GiB plus1.5GiB
admission margin, and MemAvailable12GiB. Remote total at most19 workers including
3 GPU workers. Local reserves CPU0/1, at most22 CPU verifiers, MemAvailable12GiB.
Assignment alternates deterministically within object/N groups, balancing total
343 local and342 remote. Preserve old services. Resource exit75 retries.

Freeze refuses manifest overwrite and binds new code, unchanged scientific
sources, original source manifest, reference cores, exact paths and all inputs.
Independent smoke includes full-budget N2/N3 new generation and reference replay,
matched RNG, reference CPU checks and direct-vs-cache validation on both hosts.
Smoke results never count in the formal denominator.

Explicit commands with /home/lqin/miniconda3/envs/wrs/bin/python:
-m truncated_horizon_v1.tests
-m truncated_horizon_v1.prepare --plan, then --freeze
-m truncated_horizon_v1.ops sync-code, preflight, smoke, launch, status
Only launch starts three new services truncated-horizon-v1-{local,remote,pull}-20261123.
Remote prepared/verified arrays and exact SHA audit return to local atomically.

Completion requires 685 complete results, both exact-path host SHA audits,
unchanged reference/input/code checks and final_audit_pass. Bind summary,
analysis, decision and completion SHAs and every query result. Never overwrite
completed summaries with partial reads. Query is the statistical unit: first
average 50 candidate Cmin/validity values inside each query, then equal query
weights. Report S.V., Cmin50, Zero50, query S50 and all Jh-minus-reference paired
contrasts for every object/N group plus totals, with 10000 query bootstrap draws,
seed20261123, 95% unadjusted intervals. Retain unfavorable and null results.
Separate new generation, new scoring, new CPU verification and reused reference
component times by real host/backend. Missing IK count/RRT/online latency are null.
Do not automatically expand to other experiments or modify manuscript before audit.
