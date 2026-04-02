# Latest Experiment Artifact Handoff (2026-04-02)

## Purpose

This document is the compact handoff entry for the latest experiment artifacts
that should accompany the current mainline handoff.

It does not replace the current canonical registry. It packages three distinct
artifact groups that should stay separate during handoff:

- the current canonical product-line bundle from 2026-03-20
- the latest remote formal family inspected directly from the remote run archive
- the historical strongest remote LOCO family worth preserving

## Handoff Bundle Location

Small, git-friendly artifact copies are stored under:

- `docs/handoff_artifacts/20260402/canonical_20260320/`
- `docs/handoff_artifacts/20260402/latest_formal_20260318/`
- `docs/handoff_artifacts/20260402/historical_best_remote_20260310/`

The source of truth for full run directories remains on the remote host.

## 1. Current Canonical Product-Line Bundle

Summary/report files were copied from the local synchronized 2026-03-20
snapshot set:

- `product_dual_gate_summary_20260320.md`
- `product_dual_gate_detailed_20260320.md`
- `product_dual_gate_summary_20260320.csv`
- `product_dual_gate_stageA_runs_20260320.csv`
- `product_dual_gate_stageB_runs_20260320.csv`
- `product_dual_gate_hard_b_files_20260320.csv`
- `product_dual_gate_integrity_checks_20260320.csv`

Representative run artifacts were copied from the remote product workspace:

- StageA rep:
  - remote source: `/remote/product_workspace/experiments/runs/20260320_product_stageA_e60_xjtu_hi_s42_e60`
  - copied files: `config.json`, `overall_metrics.csv`, `task_contract.json`, `data_manifest.json`, `checkpoint_manifest.json`
- StageB rep:
  - remote source: `/remote/product_workspace/experiments/runs/20260320_product_stageB_e50_xjtu_hi_backbone_only_s42_e50`
  - copied files: `config.json`, `overall_metrics.csv`, `task_contract.json`, `data_manifest.json`, `checkpoint_manifest.json`, `test_conditions.json`, `val_conditions.json`

Conclusion kept for handoff:

- current active registry winner: `xjtu_hi_backbone_only`
- summary: `fault_macro_f1 = 0.8552 +/- 0.0071`
- summary: `B_file_f1 = 0.7807 +/- 0.0265`
- representative StageB rep config confirms:
  - `feature_spec = liegroup_v1`
  - `cwru_input_mode = as_is`
  - `split_mode = leave_one_condition_out`
  - `test_condition_id = load3_rpm1730`
  - `val_condition_id = load2_rpm1750`
  - `init_mode = backbone_only`

## 2. Latest Remote Formal Family Inspected Directly

Remote source runs:

- `/remote/workspace/experiments/runs/20260318_stageB_loco_from_risk42_s42_e30`
- `/remote/workspace/experiments/runs/20260318_stageB_loco_from_risk42_s43_e30`
- `/remote/workspace/experiments/runs/20260318_stageB_loco_from_risk42_s44_e30`

Representative copied artifacts:

- `config.json`
- `overall_metrics.csv`
- `fault_metrics.csv`
- `per_condition_metrics.csv`
- `test_conditions.json`
- `val_conditions.json`

Observed summary from the inspected family:

- family: `20260318_stageB_loco_from_risk42`
- 3-seed mean `fault_macro_f1 = 0.826451`
- seeds:
  - `s42 = 0.838964`
  - `s43 = 0.838992`
  - `s44 = 0.801397`
- representative copied run config confirms:
  - `cwru_input_mode = raw_harmonic`
  - `split_mode = leave_one_condition_out`
  - `test_condition_id = load3_rpm1730`
  - `val_condition_id = load2_rpm1750`
  - `init_mode = backbone_only`

Why this bundle exists:

- it is the latest formal remote StageB family directly inspected from the
  remote run archive
- it is not the current active registry winner
- it helps the next owner understand the latest directly inspected remote
  continuation point

Important limitation:

- this family predates the newer runtime contract requirement in its copied
  representative run
- the copied representative bundle does not include `task_contract.json`,
  `data_manifest.json`, or `checkpoints/manifest.json`
- it should be treated as latest inspected formal evidence, not as the
  canonical-active registry

## 3. Historical Best Remote LOCO Bundle

Remote source family:

- `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed42_e30`
- `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed43_e30`
- `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed44_e30`

Representative copied artifacts:

- `config.json`
- `overall_metrics.csv`
- `stream_overall_metrics.csv`
- `stream_summary.md`
- `test_conditions.json`
- `val_conditions.json`

Observed summary from the inspected family:

- family: `20260310_fileagg_longpretrain`
- 3-seed mean `fault_macro_f1 = 0.855133`
- representative copied seed: `seed43`
- representative copied run `fault_macro_f1 = 0.861834`
- representative copied stream summary includes:
  - `fault_majority_acc_post_onset = 0.884615`
  - `detection_rate = 1.0`
  - `false_alarm_stream_rate = 0.0`

Handoff role:

- `Historical Best Remote LOCO Candidate`
- preserved as a historical high-value LOCO reference
- not a replacement for the current canonical product-line registry

## Usage Rule

When handing off the project, use these bundles in this order:

1. `canonical_20260320`
2. `latest_formal_20260318`
3. `historical_best_remote_20260310`

This keeps the current active registry, the latest directly inspected remote
formal family, and the strongest historical remote LOCO family clearly
separated.
