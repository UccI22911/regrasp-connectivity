# Differentiable Shared-Grasp Connectivity for Regrasp Object Pose Planning

Code, model/data assets and recorded results for **Differentiable Shared-Grasp Connectivity Metric for Regrasp Object Pose Planning**, Liang Qin, Weiwei Wan and Kensuke Harada, accepted by IEEE Access (manuscript Access-2026-61567).

[Project page and videos](https://ucci22911.github.io/) · [Versioned data/model downloads](https://github.com/UccI22911/regrasp-connectivity/releases/tag/v1.0.1) · [Reproduction guide](docs/REPRODUCIBILITY.md) · [Table-to-experiment map](docs/TABLES.md)

The implementation learns single-pose grasp feasibility energies, composes them into shared-grasp connectivity scores, generates intermediate object poses, and verifies the resulting grasp connections. The generation experiments separate the score used to update candidates from the score used to select candidates for analytical checking. The motion experiment additionally performs IK, collision checking and RRT planning.

## Reproduce the reported tables on a CPU

```bash
python -m venv .venv
# Linux/macOS
. .venv/bin/activate
python -m pip install -r requirements-tables.txt
python tools/verify_release.py
python tools/reproduce_tables.py --out outputs --bootstrap 10000
python tools/check_reported_values.py --out outputs
```

This regenerates numerical CSV readouts for **Tables 1–18 and Supplementary Tables S1–S8**. These commands use the released per-query records, saved test-set energies and historical evaluation readouts. They do not retrain models or claim to repeat physical trials. `reference_tables/` contains the publication typesetting for comparison; the aggregation program never reads it. Missing lengths remain missing. Candidate counts are averaged within a query before queries receive equal weight. Confidence intervals resample queries.

## Run the native generator and analytical checker

A separate workspace keeps the released snapshots immutable. The default downloads contain the model checkpoints, datasets, grasp/pose libraries, meshes and WRS runtime. Full recorded generation and motion artifacts are optional downloads.

```bash
python -m pip install -r requirements-science.txt
python tools/fetch_assets.py --workspace ../regrasp-work
python tools/materialize.py --workspace ../regrasp-work
python tools/run_generation.py --workspace ../regrasp-work \
  --query bottle_q0000 --arm reg --device cuda:0 --out ../runs/bottle-reg
# Verification-driven N=1,2,3 search on the same registered query:
python tools/run_generation.py --workspace ../regrasp-work \
  --query bottle_q0000 --arm reg --device cuda:0 --search --out ../runs/bottle-search
```

Historical placement-budget and cross-end-effector task families have a separate serial adapter, `tools/run_historical_task.py`, documented in the guide.

The default is 20 grasps, 1000 candidates, ten native updates, and ordinary stable top-50 ranking followed by all 50 analytical checks. `--arm` selects `sum`, `reg`, `smax`, `jh`, `grad`, `noise`, or `initial`. `--device cpu` supports functional testing. Exact original CUDA output depends on the recorded GPU/PyTorch environment and random stream. Each run writes into a new output directory and does not launch the original cluster services. See the guide for training, historical diagnostics and motion experiments.

## What is preserved

- `science/`: scientific source snapshots in their original WRS-relative layout. `provenance/source_sha256.json` checks their original bytes.
- `configs/` and `provenance/`: frozen experiment setups, original manifests, completion records, provenance and source/input SHA-256 checksums.
- `data/`: per-query analytical counts, cross-ranking selections, verification-driven outcomes, motion checkpoints/mechanisms and saved diagnostic readouts.
- Release assets: models, input data, WRS runtime/geometry, and the full saved generation and motion result directories, including joint/TCP paths. Each asset is smaller than 2 GB and SHA-256 bound.
- `tools/`: portable entry points, table reaggregation, release verification and published-value checks.

The two model families use different retained training splits: the 20k-pose models use pose-disjoint splits, while the 10k-pose models split expanded pose–grasp records. Table 7's released test energies were recomputed from the latter checkpoints and their exact held-out record IDs. The distinction is documented in the final manuscript and reproduction guide.

Physical Table 18 is an aggregate record of hardware measurements. Its individual trial ledger was not located in the retained archive. We release those aggregates and link the demonstration videos rather than synthesize trial data. Tables 1 and 8 retain their evaluated summaries; their original evaluation/training code and model/data assets are provided for independent reruns. Other legacy diagnostic caches and task records are identified in the table map.

## Citation and licenses

Please cite the paper by its title and authors; publication DOI will be added when assigned. The new release tools are MIT licensed. Original WRS code retains its MIT notice in `WRS_LICENSE`. Numerical records are released under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original notices on third-party assets remain applicable. See [LICENSE](LICENSE) and [THIRD_PARTY.md](THIRD_PARTY.md).
