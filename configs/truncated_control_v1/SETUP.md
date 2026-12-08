# Matched 20-grasp N1 truncated-generator control

Authorized 2026-11-22 in the current chat. This independent supplement changes
only the generating objective to the already frozen `Jseq_h` branch. No older
scientific file, result, service, or visualization array is modified.

## Science

- Retain all 4758 N=1 queries from `table14_fixedN_20261121_v2`, canonical manifest
  `ca453adaa82005f00a120a1f735f0e01a4f8c03c0136edea461a397c248f89df`.
  Preserve endpoints, pair IDs, objects and original source manifest identity.
  No sampling, eligibility filtering, replacements or geometry/outcome selection.
- Same 10k-pose models, canonical FPS20 grasps, B1000, ten updates, native batch
  mean gradient, eta .3, noise .1(1-k/10), NumPy seed0, CUDA seed42, x/y clipping
  and yaw modulo 2*pi. New generation remains on the original WRS-A6000 host.
- Use `paper_sequence_objective.planner_class` via the original once-per-process
  adapter. Jh uses separate adjacent-pair truncated log-sum-exp terms and then
  sums them. The comparison is strictly energy_sum < the original frozen h.
  Empty active sets retain the existing exactly zero cost/gradient convention.
  No renormalization, changed h, gate-based acceptance or early stopping.
- Save all 11 history states, 1000 candidate planar/skeleton arrays, own scores,
  final ordinary scores, stable top50 indices, threshold and RNG fingerprints.
  Assert exact initialization and final RNG equality with each ordinary reference.
- Rank Jh-generated candidates ONLY by ordinary Jseq. Verify all 50 using the
  identical full shared-grasp/IK/collision predicate, without energy prefiltering.
  No Jh selector, generation x ranking extension, N2/N3, RRT or full-motion claim.
- Ordinary/balanced controls are reused from the frozen fixed-N reference. The
  completed gradient/noise/initial controls are reused by original task/manifest
  and result SHA from `generation_controls_20261121_v1` (manifest
  `5c5077e3b0cc4443c0ea685394f6490d34fc670be71195281ca585fb02225f10`).
  Each reused record remains identified as reference work, never new generation.

## Operations and preservation

New code `truncated_control_v1`; result root
`results/truncated_control_20261122_v1`. Freeze source, model, threshold, grasp,
query and reference-result hashes before preflight. Freeze refuses overwrite.
Original arrays and all new diagnostic/visualization arrays remain saved.

New CUDA generation runs only on remote A6000, at most three GPU leases using
the existing BASE GPU locks. Remote retains CPU0, GPU4GiB plus1.5GiB admission
headroom, MemAvailable12GiB and at most19 total generation/verification workers.
Local retains CPU0/1 and MemAvailable12GiB, with at most22 CPU verification workers.
Query ownership alternates by original ID within each object. Do not control any
older service or process. Resource exit75 retries and is not scientific failure.

Remote owns prepared and verified_remote. Local owns verified_local. Atomic
pulls retain complete remote arrays and path hashes. Manifest-bound preflight,
reference replay and full-budget Jh smoke checks on both hosts precede launch.
Smoke uses isolated namespaces and never counts as a formal query result.

## Statistics and completion

Each query first averages its 50 candidates. Report all eight objects plus the
query-weighted total, denominators, S.V., mean Cmin, Zero50 and query S50. Report
Jh minus each of ordinary, balanced, gradient-only, noise-only and initialization
with 10000-query-bootstrap 95% unadjusted intervals, seed20261122. Keep negative,
zero and favorable effects. Do not treat candidates as independent observations.

Separate new generation, ordinary rescoring and new CPU verification by actual
host/backend from reused reference work. IK call counts and RRT/full-motion
readouts are unmeasured, not inferred from analytical candidate checks.
Completion requires4758/4758 results, exact assigned host path sets, both host
SHA audits, deep prepared/result and all reference/input/source path validation,
and SHA binding among summary, analysis, decision and completion. Do not rewrite
final reports after completion. No automatic manuscript editing or other runs.

## Explicit commands

Use `/home/lqin/miniconda3/envs/wrs/bin/python` from extra_exp:
`-m truncated_control_v1.tests`, then `prepare --plan`, `prepare --freeze`,
`ops sync-code`, `ops preflight`, `ops smoke`, `ops launch`, `ops status`.
Only the explicit launch command starts the three new formal services.
