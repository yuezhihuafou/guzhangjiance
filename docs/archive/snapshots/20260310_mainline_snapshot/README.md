# 20260310 Mainline Snapshot

## Snapshot Intent

This directory is a traceable local snapshot that aligns:

- the current dirty local workspace state
- the remote working directory state on `/remote/workspace`
- the key run configs / metrics used to describe the current mainline

It exists because the server working directory is not a git repository, while
the local repository is dirty and contains both source changes and generated
artifacts.


## Remote Runtime

- host: `wsq-System-Product-Name`
- user: `<remote_user>`
- workdir: `/remote/workspace`
- python env: `/remote/workspace/.venv`
- GPU: `NVIDIA GeForce RTX 4060, 8188 MiB, driver 535.230.02`


## Core Code Parity Check

The following core files were checked by SHA256 on both local and remote, and
the hashes match exactly:

| file | sha256 |
|---|---|
| `dl/data_loader.py` | `a95312cd3ef6d265090e9fe51526f880db650f26ddf838c9fe8ab31065fb7057` |
| `dl/sound_api_cache_dataset.py` | `8872a762610b619538b47ef36c7592446920f59a68a45712fba2774502a9b489` |
| `dl/sound_data_loader.py` | `9a1437c1b26d39e2a089814c7f3eea364f305ceb73b75cec165421883029b07c` |
| `experiments/train.py` | `ad75e91978cc2fa11c014b15954dd79072bdd7c1e6acb2308fa603d6a6672459` |
| `tools/load_sound.py` | `71d13ac79d62dfcd8da1aeafc7407ee05ab762399e4c1e10ca52e2f541fa1c2b` |
| `cmd.txt` | `c5ad94e44ef7c253bc4ea7e7e8b58f4be222519a035b1dc3fb6e72997923e6ed` |

Interpretation:

- local and remote are aligned on the current core training/data-loading code
- the traceability gap is operational / version-control related, not a silent
  code divergence in the mainline files above


## Local Dirty Workspace Note

Local git status at snapshot time:

```text
## backup/2026-02-27-local-state...origin/backup/2026-02-27-local-state [ahead 2]
 M checkpoints/backbone.pth
 M checkpoints/risk_head.pth
 D cwru_processed
 M dl/data_loader.py
 M dl/sound_api_cache_dataset.py
 M dl/sound_data_loader.py
 M experiments/outputs/metrics.csv
 M experiments/outputs/risk_predictions.csv
 M experiments/train.py
 M tools/load_sound.py
 ?? checkpoints/multi_head.pth
 ?? cmd.txt
 ?? docs/CURRENT_MAINLINE_BASELINE_20260310.md
 ?? docs/DEVICE_ONBOARDING_TEMPLATE.md
 ?? docs/snapshots/
 ?? experiments/outputs/condition_metrics.csv
 ?? experiments/outputs/fault_metrics.csv
 ?? experiments/outputs/overall_metrics.csv
 ?? experiments/outputs/per_condition_metrics.csv
 ?? experiments/outputs/per_domain_metrics.csv
 ?? experiments/outputs/risk_condition_metrics.csv
 ?? experiments/outputs/risk_domain_metrics.csv
 ?? experiments/outputs/risk_metrics.csv
 ?? experiments/outputs/risk_score_direction.txt
 ?? experiments/outputs/risk_threshold.txt
 ?? experiments/outputs/semantic_check.json
 ?? experiments/outputs/splits/
 ?? experiments/runs/
 ?? experiments/tmp_data/
 ?? skills/
 ?? tools/cmd.sh
 ?? tools/eval_cwru_streaming.py
 ?? "数据标签.pdf"
```

Interpretation:

- the local repo is not clean enough to serve as an implicit source of truth
- root-level generated artifacts should not be used as mainline evidence without
  checking the run directory they came from


## Files Captured In This Snapshot

- `remote_SESSION_LOG_20260310.md`
- `stageA_xjtu_hi_base_seed42_e20_config.json`
- `stageA_xjtu_hi_base_seed42_e20_overall_metrics.csv`
- `stageB_cwru_multi_loco_window_pretrain20_seed42_e30_config.json`
- `stageB_cwru_multi_loco_window_pretrain20_seed42_e30_overall_metrics.csv`
- `stageB_cwru_multi_loco_window_pretrain20_seed42_e30_stream_summary.md`
- `stageB_cwru_multi_loco_window_pretrain20_seed43_e30_config.json`
- `stageB_cwru_multi_loco_window_pretrain20_seed43_e30_overall_metrics.csv`
- `stageB_cwru_multi_loco_window_pretrain20_seed43_e30_stream_summary.md`
- `stageB_cwru_multi_loco_window_pretrain20_seed44_e30_config.json`
- `stageB_cwru_multi_loco_window_pretrain20_seed44_e30_overall_metrics.csv`
- `stageB_cwru_multi_loco_window_pretrain20_seed44_e30_stream_summary.md`
- `final_cwru_multi_loco_pretrained_seed42_e10_config.json`
- `final_cwru_multi_loco_pretrained_seed42_e10_overall_metrics.csv`
- `final_cwru_multi_random_pretrained_seed42_e10_config.json`
- `final_cwru_multi_random_pretrained_seed42_e10_overall_metrics.csv`


## How To Use This Snapshot

- Use [`CURRENT_MAINLINE_BASELINE_20260310.md`](../../CURRENT_MAINLINE_BASELINE_20260310.md)
  for the project-level narrative.
- Use [`CURRENT_BEST_CANDIDATE_MULTI_SEED_REPORT_20260310.md`](../../CURRENT_BEST_CANDIDATE_MULTI_SEED_REPORT_20260310.md)
  for the formalized long-pretrain candidate report.
- Use this directory for evidence and run-level traceability.
- Do not use root-level `experiments/outputs` as the only source of truth.
