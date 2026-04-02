# Fault Diagnosis Mainline

This repository's current mainline is the reproducible cross-condition fault-diagnosis pipeline built around:

- primary heads: `risk + fault`
- optional auxiliary head: `condition` via `--condition_aux`
- canonical ranking metric: `fault_macro_f1`
- required secondary review focus: file-level B behavior and B-class hard files
- auxiliary metric only: `risk_auc`

For formal `liegroup_v1` comparisons, the canonical multi-head definition is `risk + fault` with `condition_aux` disabled. New comparisons must keep the same LOCO condition split and must log fixed `test_condition_id` and `val_condition_id`.

## Start Here

1. [QUICK_START_INDEX.md](QUICK_START_INDEX.md): current mainline commands and run checklist.
2. [DOCUMENTATION_INDEX.md](DOCUMENTATION_INDEX.md): map of the docs that still matter for handoff.
3. [docs/PRODUCT_MAINLINE_V1.md](docs/PRODUCT_MAINLINE_V1.md): frozen mainline policy and acceptance gates.
4. [docs/TASK_AND_CHECKPOINT_CONTRACT_V1.md](docs/TASK_AND_CHECKPOINT_CONTRACT_V1.md): runtime contract and checkpoint compatibility rules.
5. [docs/REMOTE_LOCAL_HANDOFF_STATE_20260401.md](docs/REMOTE_LOCAL_HANDOFF_STATE_20260401.md): actual remote host/workspace state and historical-remote-result handoff notes.
6. [docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md](docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md): latest experiment-artifact handoff bundle and representative copied files.
6. [docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md](docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md): compact latest-artifact handoff bundle with copied remote evidence.

## Current Mainline Rules

- Use `experiments/train.py` as the training entrypoint.
- Formal product-line runs are evaluated under fixed LOCO condition splits.
- Formal comparisons must use the same `test_condition_id` and `val_condition_id` across paired runs.
- Formal matrix baselines are full dataset, 30-50 epochs, and at least 3 seeds per config.
- Formal training runs are executed on the remote git-managed workspace, not from this local machine unless explicitly requested.
- Before a formal remote run, local and remote commit ids must match and be logged with the command.
- This README describes the current canonical product-line registry only; historical strongest remote LOCO runs should be labeled separately as `Historical Best Remote LOCO Candidate` and must not be mixed into the active registry by default.

## Canonical Artifact Surface

Treat the per-run archive under `experiments/runs/<run_name>/` as the canonical artifact surface for new runs.

Required handoff artifacts per run:

- `config.json`
- `outputs/overall_metrics.csv`
- `outputs/splits/`
- `outputs/task_contract.json`
- `checkpoints/manifest.json`
- training log captured with the run command and commit id

Notes:

- `outputs/data_manifest.json` is part of the runtime contract path for current code and should be kept when present.
- Historical runs may be missing `outputs/task_contract.json` and `checkpoints/manifest.json`; that is warning-compatible, not a reason to rewrite history.
- Older remote LOCO peaks can be cited as historical references, but they are not part of the canonical artifact surface unless they are explicitly re-registered under the current product-line rules.

## Non-Canonical Artifact Surface

Do not treat these local surfaces as the source of truth for handoff or model comparison:

- root `checkpoints/*.pth`
- root `checkpoints/risk_index_small_*`
- root `experiments/outputs/*`
- root `experiments/reports/*`
- root `experiments/logs/*`
- root `experiments/tmp_*`
- `docs/snapshots/*` unless you explicitly need a dated historical snapshot
- local `*.bundle`, ad hoc `cmd.txt`, and other scratch files in the repo root

These locations are useful for debugging or local validation, but they are not the canonical run archive for the current mainline.

## Core Commands

Create or update the environment:

```bash
pip install -r requirements.txt
```

Inspect the current training interface:

```bash
python experiments/train.py --help
```

Example local smoke run for the current mainline shape:

```bash
python experiments/train.py \
  --data_source cwru \
  --task multi \
  --feature_spec liegroup_v1 \
  --split_mode leave_one_condition_out \
  --test_condition_id load3_rpm1730 \
  --val_condition_id load2_rpm1750 \
  --cwru_input_mode as_is \
  --allow_cwru_train \
  --init_mode backbone_only \
  --epochs 1 \
  --batch_size 32
```

Example matrix workflow helpers:

```bash
python tools/run_experiment_matrix.py --plan experiments/matrix/loco_multi_template.json --dry_run
python tools/summarize_matrix_runs.py --runs_root experiments/runs --run_prefix quick_loco_multi --out_dir experiments/reports
```

## Key References

- [docs/CURRENT_MAINLINE_BASELINE_20260310.md](docs/CURRENT_MAINLINE_BASELINE_20260310.md): dated baseline snapshot and known rejected branches; use it to understand historical strongest remote LOCO candidates, not to override the current canonical registry.
- [docs/FAST_ITERATION_WORKFLOW.md](docs/FAST_ITERATION_WORKFLOW.md): quick matrix-run loop and contract checks.
- [docs/OUTPUT_SPEC_LIEGROUP_V1.md](docs/OUTPUT_SPEC_LIEGROUP_V1.md): lie-group output spec for the data pipeline.
- [docs/README_experiment.md](docs/README_experiment.md): legacy classic-ML experiment path; not the mainline training route.
- [docs/archive/README.md](docs/archive/README.md): archived cleanup notes and older project-history material; use only for context.

## Scope Boundary

This repository owns model code, data loading, experiment execution, and reproducibility artifacts. Upstream data generation and label provenance must remain traceable through manifests and contracts rather than being reconstructed from ad hoc local outputs.

Last updated: 2026-04-01
