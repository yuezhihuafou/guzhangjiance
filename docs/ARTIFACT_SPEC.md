# Artifact 规范

## 目的

这份文档定义当前主线下哪些产物是 canonical，哪些只是非 canonical 参考。

## Artifact 分类

### 一类：canonical 主产物

这是正式 run 的源事实。正式评审、复现实验、handoff 交接都应优先指向它。

### 二类：canonical 派生产物

这是由 canonical 主产物汇总出来的报表或注册表，本身不是训练源事实，但可作为正式摘要。

### 三类：non-canonical 产物

这类内容可以帮助 debug、审计或快速浏览，但不能直接当作正式 promotion 证据。

## canonical 主产物

### 目录形态

当前正式 run 应该落在：

- `experiments/runs/<run_name>/`

最小结构应包含：

```text
experiments/runs/<run_name>/
  config.json
  checkpoints/
    manifest.json
    backbone.pth
    <task_head>.pth
  outputs/
    overall_metrics.csv
    task_contract.json
    data_manifest.json
    splits/
      ...
```

### 新正式 run 的必需文件

所有新的正式 run 必须至少具备：

- `config.json`
- `outputs/overall_metrics.csv`
- `outputs/task_contract.json`
- `outputs/data_manifest.json`
- `checkpoints/manifest.json`
- `outputs/splits/*`
- 训练日志

这里的 contract 文件意义如下：

- `outputs/task_contract.json`
  - 记录任务定义、multi head 形态、split 信息、warnings
- `outputs/data_manifest.json`
  - 记录数据来源、split 摘要、source hash、完整性信息
- `checkpoints/manifest.json`
  - 记录 checkpoint 的模型签名、head 签名、contract 引用

### StageA 常见补充文件

对于 `sound_api_cache` 上的 `risk` run，通常还应有：

- `outputs/risk_condition_metrics.csv`
- `outputs/risk_domain_metrics.csv`
- `outputs/per_condition_metrics.csv`
- `outputs/per_domain_metrics.csv`
- `outputs/risk_predictions.csv`
- `outputs/risk_threshold.txt`
- `outputs/risk_score_direction.txt`

### StageB 常见补充文件

对于 `CWRU` 上的 `multi` run，通常还应有：

- `outputs/risk_metrics.csv`
- `outputs/fault_metrics.csv`
- `outputs/per_condition_metrics.csv`
- `outputs/risk_threshold.txt`
- `outputs/risk_score_direction.txt`

只有在 `condition_aux=true` 的兼容 run 中，才会额外出现：

- `outputs/condition_metrics.csv`

但这不改变它是否属于当前 formal canonical mainline。

## canonical 派生产物

以下内容可以作为正式摘要，但前提是它们来自 canonical 主产物：

- `experiments/reports/*.csv`
- `experiments/reports/*.md`
- `experiments/runs/<matrix_root>/multi_seed_*.csv`
- `experiments/runs/<matrix_root>/multi_seed_*.md`

使用条件：

- 原始 run 目录仍可追溯
- 汇总脚本与输入 run 集合清晰
- 固定切分、公平比较条件可复核

## non-canonical 产物

### 根级输出目录

以下目录不能当正式 run 目录：

- `experiments/outputs/*`

原因：

- 它是工作区级共享输出
- 容易被后一次本地运行覆盖
- 当前仓库里它本身就不是稳定的正式主线来源

### 临时目录

以下目录默认都视为非 canonical：

- `experiments/tmp_runs/*`
- `experiments/tmp_data/*`
- `experiments/tmp_reports/*`

即使其中某些 run 结构完整，也只应作为：

- 合同格式示例
- smoke 结果
- 本地验证样本

不能直接提升为正式主线结论。

### 快照与拷贝件

以下内容应视为“派生快照”，不是源事实：

- `experiments/reports/remote_snapshots_*/*`

它们适合：

- 快速阅读结果
- 写 handoff 或摘要

但若要做正式复核，仍应回到完整 run 目录和对应 commit。

### 历史兼容 run

历史 run 允许缺少新合同文件，但只能按“兼容历史”处理：

- 缺失 `outputs/task_contract.json`
- 缺失 `outputs/data_manifest.json`
- 缺失 `checkpoints/manifest.json`

这类 run 可以引用，但不应被当作“当前新正式运行规范已满足”的证据。

## canonical 使用规则

### 可直接用于正式评审

满足以下条件的 run 可直接进入正式评审：

1. 位于 `experiments/runs/<run_name>/`
2. 关键 contract/manifest 文件齐全
3. split 信息可复核
4. 训练日志可追溯
5. commit 可追溯

### 只能用于参考

满足以下任一条件时，只能当参考：

1. 产物位于 `experiments/outputs/*`
2. 产物位于 `tmp_*`
3. 缺少关键 contract/manifest
4. 只有摘要，没有原始 run 目录
5. 本地 smoke/debug 生成

## 当前 handoff 的执行口径

在当前仓库里，推荐的默认判断方式是：

- 要谈正式结论，先找 `experiments/runs/<run_name>/`
- 要谈矩阵汇总，回溯到对应 canonical runs
- 看到根级 `experiments/outputs/*`，默认按 non-canonical 处理
