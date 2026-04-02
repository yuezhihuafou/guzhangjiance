# Quick Start Index

Use this page for the current handoff path. The canonical mainline is `task=multi` on CWRU with primary heads `risk + fault`, fixed LOCO condition splits, and `fault_macro_f1` as the ranking metric.

## Before You Run Anything

1. Decide whether this is a local smoke/debug run or a formal remote run.
2. For formal comparisons, keep the same `test_condition_id` and `val_condition_id` across runs.
3. For formal `liegroup_v1` runs, keep `condition_aux` off.
4. Plan to review file-level B behavior in addition to top-line metrics.

## Environment

```bash
pip install -r requirements.txt
```

Optional help check:

```bash
python experiments/train.py --help
```

## Current Mainline Smoke Run

Use local runs for validation only unless explicitly told to run formal training here.

```bash
python experiments/train.py \
  --data_source cwru \
  --task multi \
  --feature_spec liegroup_v1 \
  --run_role baseline \
  --acceptance_gate gate_b_diagnosis \
  --split_mode leave_one_condition_out \
  --test_condition_id load3_rpm1730 \
  --val_condition_id load2_rpm1750 \
  --cwru_input_mode as_is \
  --allow_cwru_train \
  --init_mode backbone_only \
  --epochs 1 \
  --batch_size 32 \
  --workers 0
```

Notes:

- Replace the condition ids with the fixed pair used by the comparison you are reproducing.
- Keep `--condition_aux` off for the canonical `liegroup_v1` mainline.
- `--init_mode backbone_only` is the canonical transfer-init path.

## Stage A / Stage B Shape

Stage A pretrain on `sound_api_cache`:

```bash
python experiments/train.py \
  --data_source sound_api_cache \
  --task risk \
  --feature_spec liegroup_v1 \
  --run_role stageA_pretrain \
  --acceptance_gate gate_a_product \
  --cache_dir datasets/sound_api/cache_npz \
  --sound_split_mode leave_one_condition_out \
  --test_condition_id cond_3 \
  --val_condition_id cond_2 \
  --epochs 1 \
  --batch_size 8
```

Stage B transfer on CWRU:

```bash
python experiments/train.py \
  --data_source cwru \
  --task multi \
  --feature_spec liegroup_v1 \
  --run_role stageB_transfer \
  --acceptance_gate gate_b_diagnosis \
  --split_mode leave_one_condition_out \
  --test_condition_id load3_rpm1730 \
  --val_condition_id load2_rpm1750 \
  --cwru_input_mode as_is \
  --allow_cwru_train \
  --init_checkpoint_dir experiments/runs/<stageA_run>/checkpoints \
  --init_mode backbone_only \
  --epochs 1 \
  --batch_size 32
```

## Matrix Workflow

Dry run the matrix plan:

```bash
python tools/run_experiment_matrix.py --plan experiments/matrix/loco_multi_template.json --dry_run
```

Run with resume:

```bash
python tools/run_experiment_matrix.py --plan experiments/matrix/loco_multi_template.json --resume
```

Summarize runs:

```bash
python tools/summarize_matrix_runs.py \
  --runs_root experiments/runs \
  --run_prefix quick_loco_multi \
  --out_dir experiments/reports
```

## Handoff Artifact Checklist

For a new run, collect these from `experiments/runs/<run_name>/`:

- `config.json`
- `outputs/overall_metrics.csv`
- `outputs/splits/`
- `outputs/task_contract.json`
- `checkpoints/manifest.json`
- run log with commit id and command

Current code also writes `outputs/data_manifest.json`; keep it with the run when present.

## What Not To Hand Off As Canonical

Do not hand off these local surfaces as the authoritative result:

- root `checkpoints/*.pth`
- root `experiments/outputs/*`
- root `experiments/reports/*`
- root `experiments/logs/*`
- root `experiments/tmp_*`
- root `*.bundle`

They are useful as local working outputs, not as the formal artifact surface.

## Review Priorities

1. `fault_macro_f1`
2. file-level B behavior and known hard B files
3. `risk_auc` only as supporting context

## Where To Read Next

- [README.md](README.md)
- [DOCUMENTATION_INDEX.md](DOCUMENTATION_INDEX.md)
- [docs/PRODUCT_MAINLINE_V1.md](docs/PRODUCT_MAINLINE_V1.md)
- [docs/TASK_AND_CHECKPOINT_CONTRACT_V1.md](docs/TASK_AND_CHECKPOINT_CONTRACT_V1.md)
- [docs/FAST_ITERATION_WORKFLOW.md](docs/FAST_ITERATION_WORKFLOW.md)

Last updated: 2026-04-01
