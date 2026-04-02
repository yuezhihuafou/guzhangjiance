# 当前基线注册表

## 说明

这份注册表只登记当前仓库里对交接最重要的 baseline 状态。状态分为：

- `canonical-active`：当前正式主线正在使用
- `canonical-control`：当前正式对照基线，必须保留
- `historical-reference`：可引用，但不是当前正式主线
- `rejected-nonmainline`：明确不并入当前主线

另外补充一个交接时必须区分的口径：

- `Historical Best Remote LOCO Candidate / 历史最强远端结果`：指远端 `/remote/workspace/runs` 中历史上表现最强、且仍可复述的 LOCO 候选，可作为历史峰值、远端续跑入口或背景对照；默认不改变 current canonical product-line registry。

## 1. 当前正式主线赢家

### 名称

- `xjtu_hi_backbone_only`

### 状态

- `canonical-active`

### 来源

- StageA 计划：`experiments/matrix/product_stageA_liegroup_20260320_gpu_remote.json`
- StageB 计划：`experiments/matrix/product_stageB_liegroup_20260320_gpu_remote.json`
- 汇总依据：`experiments/reports/remote_snapshots_20260320/product_dual_gate_detailed_20260320.md`

### 口径

- StageA：`sound_api_cache / XJTU`
- StageA task：`hi`
- StageB：`CWRU`
- StageB task：`multi`
- StageB transfer：`init_mode=backbone_only`
- feature：`liegroup_v1`
- StageB input：`cwru_input_mode=as_is`
- LOCO：`test_condition_id=load3_rpm1730`
- LOCO：`val_condition_id=load2_rpm1750`

### 当前登记指标

- `fault_macro_f1 = 0.8552 +- 0.0071`
- `B_file_f1 = 0.7807 +- 0.0265`
- `risk_auc = 1.0000`

### 备注

- 当前 promotion decision 指向它。
- 当前已知 hard B files 仍包括 `225_3.mat` 与 `293_3.mat`。

## 2. 当前正式预训练对照项

### 名称

- `xjtu_risk_backbone_only`

### 状态

- `canonical-control`

### 口径

- 与当前正式主线完全相同的 StageB LOCO 切分
- 唯一主要差别是 StageA task 改为 `risk`

### 当前登记指标

- `fault_macro_f1 = 0.8532 +- 0.0073`
- `B_file_f1 = 0.7600 +- 0.0483`
- `risk_auc = 1.0000`
- StageA `risk_balanced_acc = 0.9159`
- StageA `risk_auc = 0.9781`

### 备注

- 它是当前最重要的“预训练任务替代方案”对照。
- 目前略逊于 `xjtu_hi_backbone_only`，但差距不大，后续新矩阵仍应保留。

## 3. 当前 scratch 对照

### 名称

- `scratch`

### 状态

- `canonical-control`

### 当前登记指标

- `fault_macro_f1 = 0.8226 +- 0.0174`
- `B_file_f1 = 0.7717 +- 0.0154`
- `risk_auc = 0.9999`

### 备注

- scratch 是正式对照基线，不能因为预训练当前领先就移除。
- 任何新的预训练路线都必须至少和它做同切分、同 seed 的比较。

## 4. 历史稳定参考线

### 名称

- `20260310_multitask_finalize`

### 状态

- `historical-reference`

### 口径

- 2026-03-10 的稳定多 seed 报告
- 当时的讨论仍包含三头背景

### 代表指标

- LOCO：`fault_macro_f1 = 0.839201 +- 0.035964`
- LOCO：`risk_auc = 1.000000`

### 备注

- 它仍可用作历史说明。
- 但它不应替代当前 2026-03-20 的 canonical product baseline 注册。

## 5. 历史当前最佳候选分支

### 名称

- `20260310_fileagg_longpretrain`

### 状态

- `historical-reference`

### 口径

- StageA：XJTU `hi` long pretrain
- StageB：LOCO `window` finetune
- 不是当前 product-line canonical 注册入口，但仍是历史重要节点

### 代表指标

- `fault_macro_f1 = 0.855133 +- 0.006385`
- `risk_auc = 1.000000`

### 备注

- 它证明了 `window + long pretrain` 的价值。
- 但当前正式 product-line registry 已由 2026-03-20 dual-gate 口径接管。
- 2026-04-01 直接核查远端 `/remote/workspace/runs` 后，它仍可标记为 `Historical Best Remote LOCO Candidate`：多 seed mean `fault_macro_f1 = 0.855133 +- 0.006385`，高于同批其他可复述 LOCO family mean。
- 远端也存在更高的单 seed LOCO 点，例如 `20260312_loco_full_raw_backbone_s43_e50` 的 `fault_macro_f1 = 0.867011`；但该 family 的三 seed mean 为 `0.848816`，且历史产物未提供当前 canonical 所要求的 B-file 口径，因此不应把单点峰值直接写成当前登记赢家。

## 6. 已拒绝的非主线方向

### 名称

- `file_chunk`

### 状态

- `rejected-nonmainline`

### 原因

- 在 LOCO 下 fault 指标和流式行为都不稳定
- 已被现有文档明确排除出主线

## 7. 不应作为当前正式默认路径的兼容项

### 名称

- `strict_full`
- 历史三头 `multi_head` 复用
- `condition_aux=true` 的 StageB 正式 liegroup 路线

### 状态

- `rejected-nonmainline`

### 备注

- 这些路径可保留用于兼容、审计或探索。
- 但它们不是当前 formal canonical default。

## 当前接手建议

交接时优先看 current canonical product-line registry；只有在需要历史峰值、旧远端续跑起点或背景对照时，再单独引用 `Historical Best Remote LOCO Candidate`。

如果接下来只保留一个最小工作集，请默认带上这三组：

1. `xjtu_hi_backbone_only`
2. `xjtu_risk_backbone_only`
3. `scratch`

它们构成当前仓库最清晰、最公平、最可复现的正式比较组。
