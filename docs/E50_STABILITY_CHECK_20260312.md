# E50 Stability Check (2026-03-12)

## Goal

Validate whether the config ranking from the 30-epoch matrix is stable when
extended to 50 epochs, under the same fixed LOCO split and 3 seeds.

## Protocol

- Split: `leave_one_condition_out`
- Fixed IDs:
  - `test_condition_id=load3_rpm1730`
  - `val_condition_id=load2_rpm1750`
- Seeds: `42/43/44`
- Configs:
  - `raw_backbone`
  - `harm_backbone`
  - `raw_strict_full`
- Epochs compared:
  - `e30`: `20260311_loco_full_*_e30`
  - `e50`: `20260312_loco_full_*_e50`

## Ranking Stability

Ranking by mean `fault_macro_f1`:

- e30: `raw_backbone > raw_strict_full > harm_backbone`
- e50: `raw_backbone > raw_strict_full > harm_backbone`

Conclusion: **ranking is stable**.

## Key Numbers (mean over 3 seeds)

- `raw_backbone`
  - fault_macro_f1: `0.8506 -> 0.8488` (delta `-0.0018`)
  - B_file_f1: `0.8182 -> 0.8353` (delta `+0.0171`)
- `raw_strict_full`
  - fault_macro_f1: `0.8386 -> 0.8296` (delta `-0.0090`)
  - B_file_f1: `0.7900 -> 0.8063` (delta `+0.0163`)
- `harm_backbone`
  - fault_macro_f1: `0.8186 -> 0.8190` (delta `+0.0004`)
  - B_file_f1: `0.7540 -> 0.7533` (delta `-0.0007`)

## B Hard Files Stability

- e30 hard B files: `2`
- e50 hard B files: `2`
- Same hard file set remains:
  1. `12k_Drive_End_Bearing_Fault_Data/B/021/225_3.mat`
  2. `12k_Fan_End_Bearing_Fault_Data/B/014/289_3.mat`

## Result Files

- e50 summary:
  - `experiments/runs/20260312_loco_full_e50/multi_seed_b_file_summary.csv`
- e30 vs e50 comparison:
  - `experiments/runs/20260312_loco_full_e50/e30_vs_e50_stability.csv`
