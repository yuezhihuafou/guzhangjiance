# SESSION LOG

This log tracks major runs and evaluations under /remote/workspace.
## 2026-03-05 21:01:27 +0800
- user: <remote_user>
- pwd: /remote/workspace
- command: `bootstrap`
- result: workspace initialized
- metrics: n/a

## 2026-03-05 21:01:57 +0800
- user: <remote_user>
- pwd: /remote/workspace
- command: `smoke-check`
- result: completed
- metrics: project_smoke=SKIPPED

## 2026-03-05 21:15:23 +0800
- user: <remote_user>
- pwd: /remote/workspace
- command: `sync-project-and-required-data`
- result: completed
- metrics: cwru_processed+cache_npz ready


## 2026-03-05 GPU环境与语义统一烟测
- Account: <remote_user>
- Workdir: /remote/workspace
- GPU: NVIDIA GeForce RTX 4060, Driver 535.230.02, CUDA 12.2
- Env: /remote/workspace/.venv, torch 2.4.1+cu121 (cuda available: true)

### Commands
1) Semantic check
- python experiments/train.py --data_source sound_api_cache --task risk --cache_dir datasets/sound_api/cache_npz --index_path datasets/sound_api/cache_npz/index.jsonl --risk_semantics unified_binary --eval_protocol leave_one_domain_out --test_domain cwru --semantic_check_only --no_archive --workers 4

2) GPU smoke train (1 epoch)
- python experiments/train.py --data_source sound_api_cache --task risk --cache_dir datasets/sound_api/cache_npz --index_path datasets/sound_api/cache_npz/index.jsonl --risk_semantics unified_binary --use_condition_weight --eval_protocol leave_one_domain_out --test_domain cwru --epochs 1 --batch_size 64 --workers 8 --calibrate_threshold --no_archive

### Key paths
- semantic_check: /remote/workspace/experiments/outputs/semantic_check.json
- overall metrics: /remote/workspace/experiments/outputs/overall_metrics.csv
- per-condition: /remote/workspace/experiments/outputs/per_condition_metrics.csv
- per-domain: /remote/workspace/experiments/outputs/per_domain_metrics.csv
- threshold: /remote/workspace/experiments/outputs/risk_threshold.txt

### Key metrics
- sound_api_cache: AUC=0.9617, PR-AUC=0.9846, BalancedAcc=0.8769, NormalRecall=0.8220
- cwru (leave-one-domain test): AUC=0.3363, BalancedAcc=0.2771, NormalRecall=0.0092

## 2026-03-05 跨域失败原因定位（继续）
- 使用 checkpoint: /remote/workspace/experiments/runs/smoke_unified_risk_server/checkpoints

### 关键诊断
1) CWRU 上分数方向反转
- CWRU eval_only: AUC=0.3485, PR-AUC=0.9531, test分布 fault=5020 normal=217
- 同一批预测计算: AUC(1-p)=0.6515
- CWRU 预测均值: normal mean prob=0.8026, fault mean prob=0.4608（方向相反）

2) 仅调阈值不足，方向反转才有改善
- 直接用 p 做阈值扫描: best balanced_acc=0.4152
- 用 1-p 做阈值扫描: best balanced_acc=0.7017, normal_recall=0.9816

3) 源域方向正常
- sound_api_cache eval_only: AUC=0.9607
- 预测均值: normal=0.1348, fault=0.8268（方向正确）

4) 数据模态差异显著
- sound_api NPZ: x shape=(2,3000), 通道语义为 log1p(volume)+density
- CWRU processed: signals shape=(34909,2048)，单通道；loader 中复制成双通道

5) 标签/分布差异大
- sound_api bearing标签结构: all_fault=1784, all_normal=12, mixed=749 (total=2545)
- sound_api 样本故障占比约 0.699
- CWRU 样本故障占比约 0.959

6) 架构本身不是主要瓶颈
- 在 CWRU 上 allow_cwru_train 跑 1 epoch 可到 Test AUC≈1.0（随机切分协议下）
- 说明 backbone/head 能拟合 CWRU，但跨域协议下泛化失败

## 2026-03-06 CWRU 声音能量曲线接入与验证
- 数据上传: /remote/workspace/datasets/cwru/声音能量曲线数据 (11 xlsx, 94 sheets)
- 新增 train 参数: --sound_data_dir, --sound_metadata_path
- sound loader 已支持 risk 二值语义与小样本分层切分（确保 val/test 含负类）

### 语义检查
- command: python experiments/train.py --data_source sound --task risk --sound_data_dir 'datasets/cwru/声音能量曲线数据' --sound_metadata_path datasets/cwru/cwru_processed/metadata.json --risk_semantics unified_binary --semantic_check_only --no_archive
- split: train=63(val 14/test 17)
- risk_binary: train(0:1,1:62) val(0:1,1:13) test(0:2,1:15)

### checkpoint 验证（eval_only）
- checkpoint: /remote/workspace/experiments/runs/smoke_unified_risk_server/checkpoints
- command: python experiments/train.py --data_source sound --task risk --sound_data_dir 'datasets/cwru/声音能量曲线数据' --sound_metadata_path datasets/cwru/cwru_processed/metadata.json --risk_semantics unified_binary --eval_only --checkpoint_dir experiments/runs/smoke_unified_risk_server/checkpoints --no_archive
- metrics: Acc=0.8824, AUC=0.4000, PR-AUC=0.8606, BalancedAcc=0.5000, NormalRecall=0.0
- 反向分数检查: AUC(1-p)=0.6000（仍有方向问题）

## 2026-03-06 CWRU声音曲线继续对齐
- 已将 sound 流水线改为默认 log1p(volume)+density（与 sound_api 语义一致）
- 新增 CLI:
  - --sound_data_dir
  - --sound_metadata_path
  - --sound_log1p_volume / --no_sound_log1p_volume
- 风险任务小样本分层切分已启用，保证 val/test 含正常类
- 抑制 openpyxl 默认样式 warning（日志降噪）

### 结果（eval_only, checkpoint=smoke_unified_risk_server）
- 数据源: sound (CWRU 声音能量曲线)
- Test: Acc=0.8824, AUC=0.3333, PR-AUC=0.8440, BalancedAcc=0.5000, NormalRecall=0.0
- 反向分数: AUC(1-p)=0.6667（仍存在方向反转）

## 2026-03-06 风险分数方向自动校准（已实现）
- 代码改动:
  - experiments/train.py: 新增 risk postprocess 校准（direction+threshold）
  - outputs 新增 risk_score_direction.txt
  - eval_only / 训练后测试 / leave-one-domain CWRU 均应用相同后处理

### CWRU processed 对照（checkpoint: smoke_unified_risk_server）
- 无方向校准(--no_calibrate_sign):
  - AUC=0.3485, BalancedAcc≈0.3718, NormalRecall≈0.736
- 启用方向校准(默认):
  - direction=inverted, threshold=0.8200
  - AUC=0.6515, BalancedAcc=0.6956, NormalRecall=0.8940

### CWRU 声音曲线(sound) 对照（94样本）
- 无方向校准(--no_calibrate_sign):
  - AUC=0.3333
- 启用方向校准(默认):
  - direction=inverted
  - AUC=0.6667

结论: 方向反转由自动校准机制可稳定识别并修正，CWRU 测试指标明显改善。

## 2026-03-06 方向校准机制验证（精确对照）
### CWRU processed (checkpoint: smoke_unified_risk_server)
- no_calibrate_sign:
  - direction=normal, threshold=0.9900
  - acc=0.3523, auc=0.3485, pr_auc=0.9531, balanced_acc=0.4152, normal_recall=0.4839
- calibrate_sign(default):
  - direction=inverted, threshold=0.8200
  - acc=0.5137, auc=0.6515, pr_auc=0.9818, balanced_acc=0.6956, normal_recall=0.8940

### CWRU 声音能量曲线 sound (94样本)
- no_calibrate_sign:
  - direction=normal, threshold=0.0100
  - acc=0.8824, auc=0.3333, pr_auc=0.8440, balanced_acc=0.5000, normal_recall=0.0000
- calibrate_sign(default):
  - direction=inverted, threshold=0.0100
  - acc=0.1765, auc=0.6667, pr_auc=0.9216, balanced_acc=0.5333, normal_recall=1.0000

说明: 方向校准显著修复了 AUC 排序；但声音小样本场景阈值/类别极不平衡仍导致 Acc/F1 波动，后续需做小样本目标域微调或更稳健校准策略。

## 2026-03-06 Cross-domain root-cause + adapt
- checkpoint: /remote/workspace/checkpoints/risk_index_small_horizon10_50ep
- eval1 data: /remote/workspace/datasets/cwru/cwru_processed
- eval1 metrics: AUC=0.8511, BalancedAcc=0.7755, NormalRecall=0.9585, direction=inverted, th=0.0100
- eval2 data: /remote/workspace/datasets/cwru/声音能量曲线数据 (log1p on)
- eval2 metrics: AUC=0.8000, BalancedAcc=0.5667, NormalRecall=1.0000, Acc=0.2353
- eval3 data: /remote/workspace/datasets/cwru/声音能量曲线数据 (no log1p)
- eval3 metrics: AUC=0.7667, BalancedAcc=0.5333, NormalRecall=1.0000, Acc=0.1765
- adaptation run: /remote/workspace/runs/20260306_opt_stage1/adapt_sound_headonly_ckpt0210e50
- adaptation metrics(sound): AUC=0.7333, BalancedAcc=0.7000, NormalRecall=1.0000, Acc=0.4706
- note: sound per-condition currently all unknown; need metadata condition mapping fix for condition-level alignment.

## 2026-03-06 Stage2 alignment (sound)
- code update: /remote/workspace/dl/sound_data_loader.py
  - metadata-based condition_id mapping (load_rpm)
  - risk sample_weight (sqrt(inv_class*inv_condition), clip[0.5,3.0])
  - sound dataset now returns meta(bearing_id,t,condition_id,domain_id,sample_weight)
- semantic check: /remote/workspace/runs/20260306_opt_stage2/sound_semantic_check.json
  - condition_id distributed across 4 load/rpm groups (no longer unknown-only)
- eval-only baseline (log1p on): AUC=0.8000, BalancedAcc=0.5667, Acc=0.2353
- adapt head-only v2: /remote/workspace/runs/20260306_opt_stage2/adapt_sound_headonly_v2
  - sound: AUC=0.7333, BalancedAcc=0.7000, Acc=0.4706
  - cwru: AUC=0.7538, BalancedAcc=0.6792
- adapt full v2: /remote/workspace/runs/20260306_opt_stage2/adapt_sound_full_v2
  - sound: AUC=0.7500, BalancedAcc=0.7000, Acc=0.4706
  - cwru: AUC=0.8244, BalancedAcc=0.7015, NormalRecall=0.9770
- note: sound test set is tiny (17); prioritize balanced_acc/normal_recall and multi-seed stability over single-run AUC.

## 2026-03-06 Stage3 split tweak (risk minority retention)
- tweak: ensure at least 2 minority samples remain in train when class count >=4
- semantic(check): train normal=2, val normal=1, test normal=1
- eval-only baseline(log1p): AUC=0.8000, BalancedAcc=0.5667 (similar to stage2)
- adapt full v3: sound AUC=0.6667, BalancedAcc=0.4667, normal_recall=0.0000
- cross-domain cwru degraded: AUC=0.1064, normal_recall=0.0000
- diagnosis: tiny val set caused unstable calibration (direction switched to normal, th=0.20).
- action: keep stage2 full-v2 as current best; add multi-seed + more robust calibration rule next.

## 2026-03-06 Stage3 stabilization (fixed direction)
- code update: /remote/workspace/experiments/train.py
  - new CLI: --risk_score_direction {auto,normal,inverted}
  - support fixed direction + threshold calibration (avoid tiny-val direction flip)
- run: /remote/workspace/runs/20260306_opt_stage3/adapt_sound_full_v4_fixedinv
- config: init_checkpoint=risk_index_small_horizon10_50ep, risk_score_direction=inverted
- sound metrics: AUC=0.8667, BalancedAcc=0.7000, Acc=0.4375, NormalRecall=1.0000
- cwru metrics: AUC=0.7456, BalancedAcc=0.7073, NormalRecall=0.9217
- note: fixed direction removed stage3-v3 collapse; remaining variance still high due tiny target split.

## 2026-03-06 Seed stability (3 seeds, stage3 code)
- runs root: /remote/workspace/runs/20260306_opt_seed
- compared configs: auto direction vs fixed inverted direction
- auto (seed42/43/44) mean:
  - sound: AUC=0.5556, BalancedAcc=0.5778, Acc=0.7917, NormalRecall=0.3333
  - cwru: AUC=0.3609, BalancedAcc=0.5668, NormalRecall=0.3196
- fixed inverted (seed42/43/44) mean:
  - sound: AUC=0.8778, BalancedAcc=0.6889, Acc=0.4167, NormalRecall=1.0000
  - cwru: AUC=0.7857, BalancedAcc=0.7189, NormalRecall=0.9376
- conclusion: fixed inverted direction is significantly more stable and safer for cross-domain/generalization under tiny target-val settings.

## 2026-03-06 Multi-Task Transfer Smoke
- StageA-XJTU-HI metrics: runs/20260306_multitask/stageA_xjtu_hi_pretrain_seed42_e3/outputs/overall_metrics.csv (test_mae=0.1490, test_rmse=0.1958)
- StageB-CWRU-multi-random metrics: runs/20260306_multitask/stageB_cwru_multi_random_seed42_e3/outputs/overall_metrics.csv (risk_auc=1.0000, risk_balanced_acc=1.0000, fault_macro_f1=0.9882, condition_macro_f1=0.7869)
- StageB-CWRU-multi-loco metrics: runs/20260306_multitask/stageB_cwru_multi_loco_seed42_e3/outputs/overall_metrics.csv (risk_auc=1.0000, risk_balanced_acc=0.9989, fault_macro_f1=0.8429, condition_macro_f1=0.0000)

## 2026-03-10 Pretrain ablation (LOCO, 3 seeds)
- pretrained: risk_auc_mean=1.000000, risk_balanced_acc_mean=1.000000, fault_macro_f1_mean=0.853657, fault_macro_f1_std=0.004582
- scratch: risk_auc_mean=0.999997, risk_balanced_acc_mean=0.999946, fault_macro_f1_mean=0.839535, fault_macro_f1_std=0.014847

## 2026-03-10 Formal multi-task report (30 epochs x 3 seeds)
- random: risk_auc=1.000000 +- 0.000000, risk_balanced_acc=1.000000 +- 0.000000, fault_macro_f1=0.998168 +- 0.000604, condition_mode=closed_set
- loco: risk_auc=1.000000 +- 0.000000, risk_balanced_acc=0.999648 +- 0.000610, fault_macro_f1=0.839201 +- 0.035964, condition_mode=open_set_auxiliary

## 2026-03-10 LOCO streaming validation
- protocol: healthy_prefix + fault_file, fixed threshold + 5/3 vote alarm
- coverage: 26 evaluated 12k streams, 13 skipped 48k streams (no same-rate healthy prefix)
- detection_rate: 1.000000 +- 0.000000
- false_alarm_stream_rate: 0.000000 +- 0.000000
- mean_pre_fault_alarm_rate: 0.000000 +- 0.000000
- median_detection_delay_sec: 0.170667 +- 0.000000
- mean_post_fault_alarm_coverage: 0.982967 +- 0.000000
- fault_majority_acc_post_onset: 0.935897 +- 0.044412
- fault_majority_acc_post_alarm: 0.935897 +- 0.044412

## 2026-03-10 B fault instability analysis
- sample-level B recall stays above IR/OR across 3 seeds; instability is file-level majority flip, not class-wide collapse
- persistent hard file: 12k_Drive_End_Bearing_Fault_Data/B/021/225_3.mat
- secondary hard file: 12k_Fan_End_Bearing_Fault_Data/B/021/293_3.mat
- shared signature: B, diameter 0.5334, load3_rpm1730; risk head remains strong, fault head boundary is unstable

## 2026-03-10 fault head optimization and scale check
- baseline (base, LOCO, pretrained, seed42, 10ep): fault_macro_f1=0.8366, streaming_fault_acc_post_alarm=0.9615
- subgroup balance only: fault_macro_f1=0.8198, streaming_fault_acc_post_alarm=0.8846
- subgroup balance + consistency(0.01): fault_macro_f1=0.6196, streaming_fault_acc_post_alarm=0.9231
- conclusion: current subgroup weighting / consistency recipe does not improve the hard B subset under LOCO
- stageA pretrain uses current full cache index: 282794 rows from datasets/sound_api/cache_npz/index.jsonl
- large scale check: stageA_hi_large test_mae=0.1479, stageB_loco_large fault_macro_f1=0.8476, streaming_fault_acc_post_alarm=0.9231
- conclusion: model expansion alone gives limited benefit and is not the first bottleneck

## 2026-03-10 FileChunk + LongPretrain
- StageA 长预训练：`runs/20260310_fileagg_longpretrain/stageA_xjtu_hi_base_seed42_e20`
  - `test_mae=0.1347`, `test_rmse=0.1811`
- StageB LOCO + file_chunk + pretrain3：`runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_filechunk_pretrain3_seed42_e30`
  - sample: `risk_auc=0.8571`, `fault_macro_f1=0.2223`
  - stream: `detection_rate=0.0`, `false_alarm_stream_rate=0.0`, `fault_majority_acc_post_alarm=0.0`
- StageB LOCO + file_chunk + pretrain20：`runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_filechunk_pretrain20_seed42_e30`
  - sample: `risk_auc=0.9531`, `fault_macro_f1=0.4138`
  - stream: `detection_rate=1.0`, `false_alarm_stream_rate=1.0`, `fault_majority_acc_post_alarm=0.4615`
- StageB LOCO + window + pretrain20：`runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed42_e30`
  - sample: `risk_auc=1.0000`, `fault_macro_f1=0.8544`
  - stream: `detection_rate=1.0`, `false_alarm_stream_rate=0.0`, `fault_majority_acc_post_alarm=0.8846`
- 结论：长预训练有效；当前 `file_chunk` 聚合仍不适合并入主线，真实工况流式误报失稳。
