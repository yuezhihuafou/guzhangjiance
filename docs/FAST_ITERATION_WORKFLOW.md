# Fast Iteration Workflow

## Goal

Provide a single repeatable path for:

1. launching a matrix run quickly
2. resuming interrupted runs
3. checking run health + contract artifacts

## Files Added

- matrix runner: `tools/run_experiment_matrix.py`
- run summary + contract check: `tools/summarize_matrix_runs.py`
- LOCO template plan: `experiments/matrix/loco_multi_template.json`

## Quick Start

### 1) Dry-run commands

```bash
python tools/run_experiment_matrix.py --plan experiments/matrix/loco_multi_template.json --dry_run
```

### 2) Start matrix run (with resume)

```bash
python tools/run_experiment_matrix.py --plan experiments/matrix/loco_multi_template.json --resume
```

### 3) Summarize and validate outputs

```bash
python tools/summarize_matrix_runs.py --runs_root experiments/runs --run_prefix quick_loco_multi --out_dir experiments/reports
```

## Plan JSON Notes

Key fields in `loco_multi_template.json`:

- `common_args`: common CLI flags for all jobs
- `variants`: per-config extra flags
- `seeds`: seed list
- `epochs`: shared epoch count
- `done_relpath`: file used by `--resume` to detect completed runs

You can duplicate the template for other tasks:

- CWRU risk
- sound_api_cache risk
- pretrain StageA / finetune StageB matrices

## Contract Gate

`summarize_matrix_runs.py` checks each run for:

- `outputs/task_contract.json`
- `checkpoints/manifest.json`
- contract warning count

Rows with missing/invalid contract artifacts are marked `status=warn` in:

- `experiments/reports/<run_prefix>_run_health.csv`
- `experiments/reports/<run_prefix>_summary.md`
