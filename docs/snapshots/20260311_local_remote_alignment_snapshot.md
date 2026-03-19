# Local/Remote Alignment Snapshot (2026-03-11)

## Purpose

Track a reproducible snapshot that aligns key code/report artifacts between:

- Local workspace: `D:\guzhangjiance`
- Server workspace: `/remote/workspace`

## Local Git Context

- Branch: `backup/2026-02-27-local-state`
- Commit: `dbe9f270b5c33c593e63106c90ec894147fce5f4`

## Remote Git Context

- `/remote/workspace` is currently not a git repo (no `.git` detected).
- Alignment is therefore tracked by file hashes below.

## Hash-Verified Aligned Files

- `dl/data_loader.py`
  - `37bb44aa399601beb736a2472f23983178fb13ac8ffe85f7c3d8dee503e6c69f`
- `experiments/train.py`
  - `3c0125ca77cc371ff9c3c9e9ac9be0264425b27fe28593d000352f966263620a`
- `tools/report_cwru_multi_seed.py`
  - `f071d14794a0d4c2581854e64dad4fa003a4242764d71d0389f2512828873a2a`
- `docs/MULTIHEAD_TASK_IO_REPORT_20260311.md`
  - `d3fd1f6b247d8131aeedd6c68687ad36c1a302bfeed322766ee75e9f5083da3f`
- `docs/CURRENT_BEST_CANDIDATE_MULTI_SEED_REPORT_20260311.md`
  - `5d4fb9dc1ac3edc7c770d60ae7f97e4733152bbe14bd0c731357ea748ffc232d`

## Experiment Artifact Snapshot

Run root:

- `experiments/runs/20260311_loco_full*`

Core result tables:

- `experiments/runs/20260311_loco_full/multi_seed_run_metrics.csv`
- `experiments/runs/20260311_loco_full/multi_seed_summary.csv`
- `experiments/runs/20260311_loco_full/multi_seed_b_file_per_run.csv`
- `experiments/runs/20260311_loco_full/multi_seed_b_file_summary.csv`
- `experiments/runs/20260311_loco_full/multi_seed_b_hard_files.csv`
