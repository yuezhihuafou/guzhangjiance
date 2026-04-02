> LEGACY / HISTORICAL NOTE
>
> This document is preserved as a March 2026 baseline snapshot. It is not the
> current owner-facing source of truth for the formal mainline.
>
> For handoff and current mainline rules, use:
> - `docs/OWNER_HANDOFF_MAINLINE.md`
> - `docs/COMPARISON_PROTOCOL_LOCO.md`
> - `docs/ARTIFACT_SPEC.md`
>
> Important mismatch: this note still reflects the older three-head `risk +
> fault + condition` discussion in parts of the text.

# Current Mainline Baseline (2026-03-10)

## Purpose

This note consolidates the current project mainline after multiple rounds of
multi-task transfer experiments. The goal is to answer four questions clearly:

1. What is the stable baseline we trust today?
2. What is the current best-performing candidate worth continuing from?
3. Which branches have already been tested and should not be treated as mainline?
4. What repo/runtime caveats should be remembered before starting new work?


## Project State Summary

- The project currently has two active lines:
  - XJTU / `sound_api_cache` pretraining (`task=hi` and `task=risk`)
  - CWRU multi-task finetuning (`task=multi`, heads: `risk + fault + condition`)
- Recent work from 2026-03-06 to 2026-03-10 is centered on the CWRU multi-task
  transfer path, not on the older single-head risk-only line.
- The mainline decision at the moment is:
  - keep `window` aggregation for the fault head
  - keep XJTU pretraining
  - do not merge `file_chunk` into the mainline


## Stable Reporting Baseline

This is the baseline that already has repeatability evidence and should be used
as the official reference point when discussing project status.

### Stage A

- Run: `/remote/workspace/runs/20260306_multitask/stageA_xjtu_hi_pretrain_seed42_e3`
- Role: XJTU HI pretraining for backbone initialization

### Stage B

- Random split:
  - Run: `/remote/workspace/runs/20260310_multitask_finalize/final_cwru_multi_random_pretrained_seed42_e10`
  - Config source: `config.json` in the run directory
- LOCO split:
  - Run: `/remote/workspace/runs/20260310_multitask_finalize/final_cwru_multi_loco_pretrained_seed42_e10`
  - Config source: `config.json` in the run directory

### Stable Conclusions

From `/remote/workspace/SESSION_LOG.md`:

- Formal 30-epoch x 3-seed report:
  - random:
    - `risk_auc = 1.000000 +- 0.000000`
    - `risk_balanced_acc = 1.000000 +- 0.000000`
    - `fault_macro_f1 = 0.998168 +- 0.000604`
    - `condition_mode = closed_set`
  - loco:
    - `risk_auc = 1.000000 +- 0.000000`
    - `risk_balanced_acc = 0.999648 +- 0.000610`
    - `fault_macro_f1 = 0.839201 +- 0.035964`
    - `condition_mode = open_set_auxiliary`

This is currently the safest "reported baseline" because it is backed by
multi-seed evidence rather than a single favorable run.


## Current Best Candidate To Continue From

This is the strongest practical candidate for the next round of work. It now
has a formal StageB multi-seed report under a fixed StageA checkpoint, so it
is no longer just a single favorable run.

### Stage A Long Pretrain

- Run: `/remote/workspace/runs/20260310_fileagg_longpretrain/stageA_xjtu_hi_base_seed42_e20`
- Config highlights:
  - `data_source = sound_api_cache`
  - `task = hi`
  - `batch_size = 16`
  - `epochs = 20`
  - `optimizer = adamw`
  - `lr = 1e-3`
  - `scheduler = cosine`
- Result:
  - `test_mae = 0.1347`
  - `test_rmse = 0.1811`

### Stage B LOCO Window Finetune

- Run: `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed42_e30`
- Config highlights:
  - `data_source = cwru`
  - `task = multi`
  - `split_mode = leave_one_condition_out`
  - `fault_agg_mode = window`
  - `batch_size = 32`
  - `epochs = 30`
  - `init_checkpoint_dir = runs/20260310_fileagg_longpretrain/stageA_xjtu_hi_base_seed42_e20/checkpoints`
  - `init_backbone_only = true`
- Output metrics:
  - `risk_auc = 1.0`
  - `risk_balanced_acc = 1.0`
  - `fault_macro_f1 = 0.854444`
  - `fault_eval_level = window`
  - `condition_mode = open_set_auxiliary`
- Streaming metrics:
  - `detection_rate = 1.0`
  - `false_alarm_stream_rate = 0.0`
  - `median_detection_delay_sec = 0.170667`
  - `fault_majority_acc_post_alarm = 0.884615`

### Formalized Multi-Seed Status

- See:
  - `docs/CURRENT_BEST_CANDIDATE_MULTI_SEED_REPORT_20260310.md`
- Under fixed StageA initialization
  (`stageA_xjtu_hi_base_seed42_e20`), StageB `seed42/43/44` gives:
  - `risk_auc = 1.000000 +- 0.000000`
  - `risk_balanced_acc = 1.000000 +- 0.000000`
  - `fault_macro_f1 = 0.855133 +- 0.006385`
  - `detection_rate = 1.000000 +- 0.000000`
  - `false_alarm_stream_rate = 0.000000 +- 0.000000`
  - `fault_majority_acc_post_alarm = 0.884615 +- 0.000000`

### Why This Is The Best Candidate

- It outperforms the shorter-pretrain LOCO seed42 baseline on fault stability.
- It preserves strong streaming behavior.
- It stays on the `window` aggregation path that remains reliable.

### Why It Is Not Yet The Official Baseline

- The new multi-seed evidence only varies the downstream StageB seed.
- StageA pretraining seed is still fixed at `seed42`, so this is not yet a full
  end-to-end multi-seed promotion of the whole pipeline.


## Explicitly Rejected Or Not-Mainline Branches

These branches have already been tested and should not be treated as current
mainline.

### FileChunk Aggregation

From `/remote/workspace/SESSION_LOG.md` and the corresponding run directories:

- `stageB_cwru_multi_loco_filechunk_pretrain3_seed42_e30`
  - sample:
    - `risk_auc = 0.8571`
    - `fault_macro_f1 = 0.2223`
  - stream:
    - `detection_rate = 0.0`
    - `fault_majority_acc_post_alarm = 0.0`
- `stageB_cwru_multi_loco_filechunk_pretrain20_seed42_e30`
  - sample:
    - `risk_auc = 0.9531`
    - `fault_macro_f1 = 0.4138`
  - stream:
    - `detection_rate = 1.0`
    - `false_alarm_stream_rate = 1.0`
    - `fault_majority_acc_post_alarm = 0.4615`

Decision:

- `file_chunk` is not suitable for the mainline under the current recipe.
- The current root-level `experiments/outputs/*.csv` snapshot reflects a bad
  `file_chunk` state and must not be mistaken for the mainline baseline.

### Fault Head Extras That Did Not Help

From `/remote/workspace/SESSION_LOG.md`:

- subgroup balance only:
  - `fault_macro_f1 = 0.8198`
- subgroup balance + consistency(0.01):
  - `fault_macro_f1 = 0.6196`

Decision:

- current subgroup weighting / consistency settings are not a mainline win


## Known Bottleneck

The current bottleneck is not risk detection collapse. It is fault-head
instability on a small hard subset under LOCO.

From `/remote/workspace/SESSION_LOG.md`:

- persistent hard file:
  - `12k_Drive_End_Bearing_Fault_Data/B/021/225_3.mat`
- secondary hard file:
  - `12k_Fan_End_Bearing_Fault_Data/B/021/293_3.mat`
- shared signature:
  - `B`, diameter `0.5334`, `load3_rpm1730`

Interpretation:

- the remaining problem is targeted file-level ambiguity in the B class
- the project is no longer in an "architecture unknown" phase


## Operational Notes

- Server runtime:
  - reachable via SSH
  - Python virtual environment exists at `/remote/workspace/.venv`
  - GPU: `NVIDIA GeForce RTX 4060, 8188 MiB`
- Server repo caveat:
  - `/remote/workspace` is a working directory but not a git repository
- Local repo caveat:
  - local git worktree is dirty
  - source code changes and generated outputs are currently mixed together


## Practical Recommendation

If resuming work today, use this rule:

- official reference baseline:
  - `20260310_multitask_finalize` multi-seed conclusions
- practical current-best branch:
  - `20260310_fileagg_longpretrain`
  - formalized in `docs/CURRENT_BEST_CANDIDATE_MULTI_SEED_REPORT_20260310.md`
- practical starting checkpoint for the next experiment:
  - `20260310_fileagg_longpretrain/stageA_xjtu_hi_base_seed42_e20`
  - `20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed43_e30`
- do not resume from:
  - root-level `experiments/outputs`
  - any `file_chunk` branch
  - subgroup-balance / consistency-loss branches


## Suggested Next Cleanup

Before running new experiments, do one of these first:

1. Promote the current best candidate to a formal multi-seed report.
2. Sync the server working directory back into a real git-tracked snapshot.
3. Build a targeted analysis set for the two hard B files instead of adding more
   aggregation tricks.
