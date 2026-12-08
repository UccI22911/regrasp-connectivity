# Reproduction guide

## Three distinct operations

1. **Numerical table regeneration.** `tools/reproduce_tables.py` reads retained measurements/query records and computes the CSV readouts. Table 7 is recomputed from released held-out energies/labels. Tables 1 and 8 use the retained evaluated summaries. Table 18 is a physical measurement summary. These differences are explicit in `TABLES.md`.
2. **Scientific reruns.** Release assets supply model checkpoints, source inputs, meshes, WRS runtime and complete saved generation/motion artifacts. `science/` supplies scientific implementations and `configs/` the run setups. Generation/search have a portable serial wrapper. Training and original motion workers retain their own documented interfaces.
3. **Hardware repetition.** Physical success and placement errors require a robot, the measured setup and new trials. A CPU readout does not repeat them. The individual Table 18 trial ledger was not found in the archive.

## Environment

The provided pinned requirements describe the Linux/Python 3.11 environment used to test this release's CPU aggregation and portable generation/checking. Original GPU and framework details remain in each generated record and original manifests. For strict CUDA replication, use the recorded GPU, Torch/CUDA stack and random streams. Moving to CPU or another GPU is a functional rerun, not a claim of bitwise identity. Model checkpoints are trusted research inputs; do not load arbitrary external pickle/checkpoint files.

The publication's two model families have different split units. The 20k-pose/200-grasp diagnostic models split poses before expanding over grasps. The 10k-pose/20-grasp models use `random_split` on the expanded records (70/10/20, seed42), as retained in the original training launcher. Poses can appear in multiple record splits for that family. `tools/evaluate_single_pose.py` reconstructs the exact held-out record IDs used for Table 7.

## Assets and immutable snapshots

`provenance/release_assets.json` pins download filenames, sizes and SHA256. The default `fetch_assets.py` call downloads only inputs/models and runtime geometry (~0.7 GB compressed). `--all` additionally downloads complete generation/motion result archives (~9.4 GB total compressed). The two fixed-N parts are independent tar archives extracted into the same workspace. None exceeds 2 GB. Optional artifacts include every retained joint/TCP path and optimizer history in the released motion cohorts, not just examples used in figures.

`materialize.py` overlays the scientific source snapshots in a separate workspace and replaces only three historical absolute path prefixes in Python files. It records before/after hashes in `portable_paths.json`. It does not rewrite original manifests or silently change scientific parameters. Frozen byte hashes continue to apply to the original `science/` files, not their path-adapted working copies. Never run a historical dispatcher against the author's original machine paths.

The oldest `non_r21_paper_20261117` manifest predates its recorded source patches. `source_overrides.json` preserves that history. Several superseded orchestration scripts named by that manifest no longer exist; they are not represented as recovered files. The actual final objective, worker-family implementation, query definitions and result records used for the published placement-budget/end-effector tables are included. Modern generation/search/Jh and motion scientific snapshots were checked against the frozen run inputs. SSH-side final workers were also compared by SHA256.

## Generation and verification

See README for commands. Default formal settings are batch1000, ten updates, learning rate0.3, noise0.1, 20 grasps and ordinary stable top50 selection. The frozen yaw modulo and native batch-mean gradient are preserved. Each search stage finishes all 50 analytical checks; only their actual outcomes determine stopping or increasing N, up to3. `graph_N` only groups the original graph-solvable cohort.

For a small functional test, use a new output directory and `--device cpu --candidates 2 --updates 1 --verify-top 1`. Such a smoke run is labelled non-formal and is never included in the paper denominator. Formal CPU runs may differ from original CUDA streams. `--verify-top 0` generates and scores without analytical validation and therefore cannot establish success.

For `initial`, the wrapper records the native initial batch without updates. For `grad` and `noise` it calls the same native optimizer branches as the original controls. For `jh`, strict per-edge `energy_sum < h` truncation, constant-zero empty active sets and their zero gradients come from the frozen objective module. All generators are selected using the ordinary score, independently of the generation score.

## Training and historical diagnostic entry points

Paths below are relative to a materialized workspace, under `wrs/HuGroup_Qin/Regrasp_generation_project`.

- `train/energy_model_train.py`: network/training implementation.
- `extra_experimenets/train_bottle_g5_contrastive_nll.py`: 10k family launcher (uses `--help` for object, flat-data and checkpoint arguments).
- `access_paper/response_letter/extra_exp/e1c_qpair/run.py`: pair-score evaluation and 20k pose-disjoint training, NLL option `--loss nll`.
- `access_paper/response_letter/extra_exp/e1b_pairwise/run.py`: matched composed/pairwise models.
- `access_paper/response_letter/extra_exp/e2_grasp_density/run.py`: random/FPS grasp-subset diagnostics.
- `access_paper/response_letter/extra_exp/e1d_threshold/run.py`: cached threshold replay.
- `access_paper/response_letter_2/extra_exp/paper_worker_families.py`: final pose-budget/cross-EE scientific worker families. The released per-task definitions identify exact queries, arms and budgets.

Run historical entry points in a new independent workspace/output tree. Their original command-line interfaces and configuration files are retained; their old machine-specific dispatch/service commands are not the portable interface. A complete retraining campaign is more expensive than table regeneration and was not rerun as part of packaging.

### Run a retained placement-budget or cross-end-effector task

The original worker depended on machine-wide source audits and post-run support-module names. `run_historical_task.py` supplies a separate operational initializer, output identity and in-memory relocation of absolute paths in pickle metadata. It directly calls the preserved `PaperFamilies.run_pose_budget` or `run_cross_ee` scientific routines. It never rewrites source input pickles or claims new output is an original frozen result.

```bash
python tools/run_historical_task.py --list-family pose_budget
# Choose an exact task ID printed above. This example is included in the release:
python tools/run_historical_task.py --workspace ../regrasp-work \
  --task pose_budget_big_screwer_0014e54887dd --check-only
python tools/run_historical_task.py --workspace ../regrasp-work \
  --task pose_budget_big_screwer_0014e54887dd --device cuda:0 \
  --out ../runs/pose-budget-task
# --list-family cross_ee lists the separate end-effector task IDs.
```

`--check-only` verifies module/path dependencies without running formal queries. Full tasks retain their fixed candidates, updates, query seeds and analytical checks. Current historical-worker wrapper bytes and the support-module rename are explicitly identified in `provenance/historical_worker_sources.json`; their original source-override history is not presented as a recovered byte-identical earlier dispatcher. This release tests the adapter imports and path handling, not a repeat of the complete historical GPU campaign.

### Example: train a 10k-pose/20-grasp model in the independent workspace

The original launcher defaults to a smaller historical smoke setting, so specify the released 10k/20-grasp flat data explicitly. Keep the output checkpoint outside the supplied model directory.

```bash
# Set W to the independent workspace created by fetch_assets/materialize.
W=/absolute/path/to/regrasp-work
P="$W/wrs/HuGroup_Qin/Regrasp_generation_project"
WANDB_MODE=disabled PYTHONPATH="$W" python \
  "$P/extra_experimenets/train_bottle_g5_contrastive_nll.py" \
  --flat_data "$P/extra_experimenets/results/hardneg_data/bottle_flat_n10000_g20_fps0_se2ik_nll.pickle" \
  --model_save_path /absolute/path/to/new-output/bottle-n10k-g20.pth \
  --train_split 0.7 --val_split 0.1 --batch_size 1024 --num_epochs 100 \
  --early_stop_patience 20 --temperature 0.5 --learning_rate 0.001 \
  --weight_decay 0.0001 --seed 42
```

Use the corresponding object-named flat file to train another object. The example disables online experiment tracking; it does not require a tracking-service account. A retraining run is separate from evaluating the archived checkpoint.

## Motion experiment

The full implementation is `r21_trajectory_g20_v1/worker.py`, with geometry, update, planning and v4 physical-acceptance routines in the same package. Read its released `SETUP.md` and the three original cohort manifests before use. Original results are separated into 40 initial, 40 extension registrations and 24 eligible additions. All 104 registrations, including 24 exclusions, remain preserved. The final analysis uses 80 eligible Cold and 53 common-initialization Warm query units.

The motion source uses per-query task folders and checkpoint artifact files; it can be inspected/replayed from the full optional archives. Re-executing a motion worker requires its original model geometry, beta calibration and IK/RRT stack. It is not the same experiment as the generation-only portable wrapper. The wrapper never labels analytical acceptance as full motion success.

## Intervals, missing values and time

Publication confidence intervals use10000 query bootstrap draws without multiplicity adjustment. Seeds:20261121 generation controls,20261122 verification search,20261119 motion. Candidates/grasps are not independent resampling units. Every method in a motion length comparison uses the same common-success query subset. Failed lengths stay absent; n=1 intervals are unavailable. `--bootstrap 0` produces quick point estimates and blank intervals.

Elapsed GPU generation, scoring, CPU analytical validation and complete motion planning are separate components. Saved component sums are not online end-to-end latency. Timing records remain in source artifacts; the release does not replace them with the time taken to load cached results.
