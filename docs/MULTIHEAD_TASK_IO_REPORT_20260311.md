> LEGACY / HISTORICAL NOTE
>
> This document is preserved as a dated task-IO snapshot for earlier LOCO runs.
> It is not the canonical description of the current formal mainline.
>
> For current handoff and formal-mainline definitions, use:
> - `docs/OWNER_HANDOFF_MAINLINE.md`
> - `docs/COMPARISON_PROTOCOL_LOCO.md`
> - `docs/ARTIFACT_SPEC.md`
>
> Important mismatch: this note describes a shared backbone with three heads,
> while the current formal mainline fixes the primary heads to `risk + fault`.

# Multi-Head Task IO And Model Snapshot (2026-03-11)

## Scope

This note documents the current `task=multi` CWRU setup used in the latest LOCO
comparison runs (`3 configs x 3 seeds`).

## Input

- Dataset: `cwru_processed` (processed CWRU windows).
- Split protocol: `leave_one_condition_out`.
- Fixed fair split for this report:
  - `test_condition_id=load3_rpm1730`
  - `val_condition_id=load2_rpm1750`
- Sample tensor shape to backbone: `(2, L)` where `L=2048`.
- Input mode for this benchmark:
  - `raw_backbone`: `cwru_input_mode=raw`
  - `harm_backbone`: `cwru_input_mode=raw_harmonic`
  - `raw_strict_full`: `cwru_input_mode=raw`

## Output

Shared backbone with three heads:

- `risk` head: binary (`0=normal`, `1=fault`)
- `fault` head: 4-class (`0=Normal`, `1=B`, `2=IR`, `3=OR`)
- `condition` head: auxiliary condition classification (open-set in LOCO, not a
  primary selection metric)

Main reporting metrics:

- `fault_macro_f1` (primary)
- B-file metrics (file-level majority decision on class `B`)
- `risk_auc` (secondary sanity metric)

## Model And Train Recipe

- Backbone: `ResNet18_1D` via `build_backbone(...)`.
- Head: `MultiTaskHead`.
- Model scale: `base` (`embedding_dim=512`).
- Epochs: `30`.
- Batch size: `128`.
- Optimizer: `AdamW`.
- Scheduler: `cosine`.
- Multi-loss weights:
  - `risk=1.0`
  - `fault=1.0`
  - `condition=0.5`

## Current Behavior Summary

- Risk branch is near-saturated on this split (`risk_auc` close to `1.0`).
- Main separability comes from fault branch differences (`fault_macro_f1` and B
  files).
- Current error concentration is narrow: only a small number of B files remain
  unstable across seeds/configs.

## Generated Artifacts

- Aggregate seed summary:
  - `experiments/runs/20260311_loco_full/multi_seed_summary.csv`
- B-file summary:
  - `experiments/runs/20260311_loco_full/multi_seed_b_file_summary.csv`
- B hard files:
  - `experiments/runs/20260311_loco_full/multi_seed_b_hard_files.csv`
