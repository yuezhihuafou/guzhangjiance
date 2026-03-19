# Current Best Candidate Multi-Seed Report (2026-03-11)

## Experiment Matrix

- Dataset: CWRU processed full data.
- Task: `multi`.
- Split mode: `leave_one_condition_out`.
- Fixed split for fair comparison:
  - `test_condition_id=load3_rpm1730`
  - `val_condition_id=load2_rpm1750`
- Epochs: `30`.
- Seeds: `42, 43, 44`.
- Configs:
  - `raw_backbone` (`cwru_input_mode=raw`, `init_mode=backbone_only`)
  - `harm_backbone` (`cwru_input_mode=raw_harmonic`, `init_mode=backbone_only`)
  - `raw_strict_full` (`cwru_input_mode=raw`, `init_mode=strict_full`)

## Aggregate Result (mean +/- std over 3 seeds)

- `raw_backbone`
  - `fault_macro_f1 = 0.8506 +/- 0.0081`
  - `fault_acc = 0.8143 +/- 0.0113`
  - `B_file_f1 = 0.8182 +/- 0.0000`
  - `B_file_recall = 0.9000`
  - `B_file_precision = 0.7500`
  - `risk_auc = 1.0000`

- `raw_strict_full`
  - `fault_macro_f1 = 0.8386 +/- 0.0122`
  - `fault_acc = 0.7977 +/- 0.0157`
  - `B_file_f1 = 0.7900 +/- 0.0253`
  - `B_file_recall = 0.9333`
  - `B_file_precision = 0.6891`
  - `risk_auc = 1.0000`

- `harm_backbone`
  - `fault_macro_f1 = 0.8186 +/- 0.0069`
  - `fault_acc = 0.7643 +/- 0.0157`
  - `B_file_f1 = 0.7540 +/- 0.0069`
  - `B_file_recall = 0.8667`
  - `B_file_precision = 0.6710`
  - `risk_auc = 0.9997`

## Selection

Primary criterion is `fault_macro_f1`, with B-file behavior as tie-break.

- **Current best candidate: `raw_backbone`**
  - Highest mean `fault_macro_f1`
  - Best B-file F1 among the three configs
  - No tradeoff on `risk_auc`

## B Hard Files (file-level majority)

Total unique B files in test condition: `10`.

- Always correct across all 9 runs: `8`
- Ever misclassified: `2`

Observed hard files:

1. `12k_Drive_End_Bearing_Fault_Data/B/021/225_3.mat`
   - missed in `8/9` runs
   - typical confusion target: `IR`
2. `12k_Fan_End_Bearing_Fault_Data/B/014/289_3.mat`
   - missed in `1/9` run
   - confusion target: `OR`

## Deliverables

- Overall seed report:
  - `experiments/runs/20260311_loco_full/multi_seed_report.md`
- Per-run aggregate csv:
  - `experiments/runs/20260311_loco_full/multi_seed_run_metrics.csv`
- Config-level aggregate csv:
  - `experiments/runs/20260311_loco_full/multi_seed_summary.csv`
- B-file per-run csv:
  - `experiments/runs/20260311_loco_full/multi_seed_b_file_per_run.csv`
- B hard file csv:
  - `experiments/runs/20260311_loco_full/multi_seed_b_hard_files.csv`
