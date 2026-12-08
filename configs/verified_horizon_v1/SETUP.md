# Verification-driven increasing-horizon evaluation

Authorized 2026-11-22. Independent supplement. Never edit prior results or frozen science.

## Scientific protocol

- Retain the 5443 original graph-solvable registrations from table14_fixedN_20261121_v2.
  No new queries, filtering, replacement or selection. Eight objects. Graph N is an
  analysis label only and is never supplied to the stopping rule.
- All three reference generators are retained: sum (ordinary J_seq), reg (lambda=.5),
  smax (alpha=1). Every method starts at N=1. At a visited N generate B1000 with ten
  native updates, then select common ordinary-J_seq stable top50. Check all 50 to
  retain complete analytical readouts. Return the first ranked passing candidate
  if any passes. Otherwise increase N. N_max=3, then report budget exhaustion.
- No h gate. The frozen constructor still loads h as a model dependency, but its
  value and predicted gate are never read by the decision rule. Verification is
  the exact shared-grasp/IK/collision chain predicate, not RRT/full-motion success.
- This is a full-top50 verification implementation, matching the existing fixed-N
  routine. Also save the logical first-pass rank. Do not equate that rank with
  actual measured checks: all 50 are evaluated at each visited N.
- Reuse each visited reference stage by its original manifest, query, N, arm,
  arrays, selected indices, counts and artifact hashes. No copied/relabelled old
  batches. Generate missing visited stages only. Unvisited stages stay uncomputed.
- Exact native batch-mean gradients, yaw modulo 2pi, x/y clipping, initialization
  seed0, CUDA noise seed42, 10k models, FPS20 grasps, eta=.3, sigma=.1(1-k/10),
  workspace and objective paper-pairwise-qsum-v1 are unchanged.
- Each horizon resets the original per-arm seeds. Stage initialization does not
  depend on another method's stopping or execution order. No warm starts.

## Work accounting and reporting

- All 5443 queries x three methods have one final outcome. Stages form contiguous
  prefixes from N=1. Save every visited stage, all candidate arrays, all 11 history
  states, counts, returned candidate identity, stop reason and source identities.
- Report final analytical success, returned N among successes, visited horizons,
  50-times-visited candidate-check workload, 1000-times-visited generated-candidate
  workload and ten-times-visited update workload. Include all object/graph-N groups.
- Report new generation/verification and reused reference timings separately with
  actual host/backend. Reused batch timings plus new stage timings are accumulated
  component work, not measured online end-to-end wall time. Online latency is null.
  First-pass rank is a counterfactual early-stop workload diagnostic only.
- Query is the paired/bootstrap unit. Bootstrap10000, seed20261122, 95% unadjusted
  intervals. Failed return-N is missing. Keep empty groups and unfavorable results.
- This cohort is conditioned on graph solvability. Do not claim overall-test-set
  coverage, global minimum N, off-grid coverage or full robot-motion success.

## Dual-host operation

Remote A6000 performs new generation on the same frozen GPU/backend. CPU checking
uses both hosts: local max22 workers on CPUs2..23, remote max19 combined workers on
CPUs1..19, at most3 GPU leases. Reserve MemAvailable12GiB, remote free GPU4GiB plus
1.5GiB start allowance. Original shared GPU lease locks remain in use. No old
service/experiment is restarted, stopped or attached. Exit75 is resource retry.

Each query's CPU owner alternates within its original object/graph-N stratum.
Remote owns prepared and verified_remote, local owns verified_local. A dedicated
bidirectional sync transfers local verification outcomes back to the remote
scheduler, enabling the next horizon only after actual analytical failure.
All writes are atomic. Completion requires all queries, both host path audits,
full reference/input/source SHA validation and summary/analysis/decision binding.
No experiment launches on import, plan, or tests. Separate preflight and real-data
smoke must pass on both machines before explicit launch.
