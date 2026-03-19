# Current Best Candidate Multi-Seed Report (2026-03-10)

## Purpose

This note formalizes the current best-performing LOCO candidate into a
multi-seed report so it can be discussed as a tracked result rather than a
single favorable run.


## Scope And Caveat

- Scope of this report:
  - fixed StageA initialization from
    `/remote/workspace/runs/20260310_fileagg_longpretrain/stageA_xjtu_hi_base_seed42_e20`
  - StageB LOCO window finetune repeated with `seed42/43/44`
- Important caveat:
  - this is a formal multi-seed report for the downstream CWRU multi-head
    finetune stage
  - it is not yet a full end-to-end multi-seed report for both StageA and
    StageB together


## Fixed Recipe

### StageA

- run:
  - `/remote/workspace/runs/20260310_fileagg_longpretrain/stageA_xjtu_hi_base_seed42_e20`
- role:
  - XJTU HI long pretrain for backbone initialization
- result:
  - `test_mae = 0.13470665`
  - `test_rmse = 0.18105651`

### StageB

- task:
  - `cwru`, `multi`, `leave_one_condition_out`
- fixed settings:
  - `fault_agg_mode = window`
  - `batch_size = 32`
  - `epochs = 30`
  - `optimizer = adamw`
  - `lr = 1e-3`
  - `scheduler = cosine`
  - `init_backbone_only = true`
  - `init_checkpoint_dir = runs/20260310_fileagg_longpretrain/stageA_xjtu_hi_base_seed42_e20/checkpoints`
- repeated seeds:
  - `42`, `43`, `44`


## Per-Seed Results

| seed | run | risk_auc | risk_balanced_acc | fault_acc | fault_macro_f1 | detection_rate | false_alarm_stream_rate | median_detection_delay_sec | fault_majority_acc_post_alarm |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 42 | `stageB_cwru_multi_loco_window_pretrain20_seed42_e30` | 1.000000 | 1.000000 | 0.823220 | 0.854444 | 1.000000 | 0.000000 | 0.170667 | 0.884615 |
| 43 | `stageB_cwru_multi_loco_window_pretrain20_seed43_e30` | 1.000000 | 1.000000 | 0.833230 | 0.861834 | 1.000000 | 0.000000 | 0.170667 | 0.884615 |
| 44 | `stageB_cwru_multi_loco_window_pretrain20_seed44_e30` | 1.000000 | 1.000000 | 0.814551 | 0.849120 | 1.000000 | 0.000000 | 0.170667 | 0.884615 |


## Aggregate Summary

- `risk_auc = 1.000000 +- 0.000000`
- `risk_balanced_acc = 1.000000 +- 0.000000`
- `fault_acc = 0.823667 +- 0.009348`
- `fault_macro_f1 = 0.855133 +- 0.006385`
- `detection_rate = 1.000000 +- 0.000000`
- `false_alarm_stream_rate = 0.000000 +- 0.000000`
- `median_detection_delay_sec = 0.170667 +- 0.000000`
- `fault_majority_acc_post_alarm = 0.884615 +- 0.000000`


## Comparison To The Previous Formal LOCO Baseline

From the earlier formal report in `/remote/workspace/SESSION_LOG.md`:

- previous LOCO formal baseline:
  - `fault_macro_f1 = 0.839201 +- 0.035964`
- current long-pretrain candidate:
  - `fault_macro_f1 = 0.855133 +- 0.006385`

Interpretation:

- the long-pretrain candidate improves LOCO `fault_macro_f1` by about `+0.0159`
  absolute
- the seed variance is much tighter in the current downstream multi-seed check
- streaming behavior remains unchanged at the deployment-critical level:
  - no false alarms
  - full detection coverage
  - same median delay


## Decision

- `window + StageA long pretrain` is now a formally backed current-best
  candidate for the LOCO path
- `file_chunk` remains outside the mainline
- the strongest single downstream checkpoint in this branch is currently:
  - `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed43_e30`


## Recommended Usage

- If a conservative external reference is needed:
  - keep citing `20260310_multitask_finalize` as the older established baseline
- If continuing internal experiments from the strongest available recipe:
  - use the long-pretrain branch
  - prefer `seed43` as the next checkpoint for ablations
- If this branch is to replace the old reference baseline entirely:
  - the remaining missing step is a full end-to-end multi-seed check that also
    varies StageA pretraining seed
