# CWRU Streaming Validation Summary

## Setup
- run_dir: `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed44_e30`
- split_mode: `leave_one_condition_out`
- seed: `44`
- alarm_window / votes: `5` / `3`
- risk_threshold / direction: `0.5` / `normal`

## Overall
- n_streams: `26`
- detection_rate: `1.000000`
- false_alarm_stream_rate: `0.000000`
- mean_pre_fault_alarm_rate: `0.000000`
- median_detection_delay_sec: `0.17066666666666666`
- mean_post_fault_alarm_coverage: `0.982967`
- fault_majority_acc_post_onset: `0.884615`
- fault_majority_acc_post_alarm: `0.884615`

## Coverage
- n_fault_files: `39`
- n_normal_files: `1`
- skipped_no_normal: `13`

## By Fault Type

| fault | n_streams | detection_rate | pre_alarm_rate | median_delay_sec | post_alarm_coverage | fault_acc_post_alarm |
|---|---:|---:|---:|---:|---:|---:|
| B | 7 | 1.000000 | 0.000000 | 0.17066666666666666 | 0.982926 | 0.714286 |
| IR | 7 | 1.000000 | 0.000000 | 0.17066666666666666 | 0.982968 | 0.857143 |
| OR | 12 | 1.000000 | 0.000000 | 0.17066666666666666 | 0.982990 | 1.000000 |

## Notes
- This protocol is pseudo-streaming: same-condition healthy prefix + single fault file.
- CWRU does not provide real degradation onset, so the transition point is synthetic.
- When healthy and fault sampling rates cannot match, the stream is skipped by default.
