# 主线交接说明

## 目的

这份文档给下一位维护者一个可直接执行的中文交接口径。它只描述仓库当前认可的主线，不为历史分支背书。

## 一句话主线

当前正式主线是两阶段流水线：

1. StageA：在 `sound_api_cache / XJTU` 上做上游预训练。
2. StageB：在 `CWRU` 上做 `risk + fault` 诊断迁移。

正式比较以固定 LOCO 切分、公平对比和远端 git 托管运行为前提。

## 当前冻结决策

### 任务与数据边界

- StageA 只使用 `sound_api_cache / XJTU`。
- StageA 允许任务：`hi`、`risk`。
- StageA 不允许 `task=multi`。
- StageB 只使用 `CWRU`。
- StageB 正式任务固定为 `task=multi`。

### 正式模型定义

- 当前正式模型形态：`single backbone + risk/fault heads`。
- `condition_aux` 在代码层仍有兼容能力，但不属于当前正式 canonical StageB 主线。
- 对 `feature_spec=liegroup_v1` 的正式 StageB，代码已显式禁止 `condition_aux=true`。
- StageB 正式迁移只允许 `--init_mode backbone_only`。

### 正式输入与聚合口径

- 正式产品线特征固定为 `feature_spec=liegroup_v1`。
- 正式 StageB 输入固定为 `--cwru_input_mode as_is`。
- `fault_agg_mode=window` 是当前主线。
- `file_chunk` 已被验证为非主线，不得当成当前正式候选。

### 指标优先级

- 主排序指标：`fault_macro_f1`
- 必看次级指标：B 类 hard files / 文件级 B 行为
- 辅助指标：`risk_auc`

这里要强调两点：

- `risk_auc` 在当前 CWRU LOCO 下接近饱和，不能作为主排序依据。
- 主线当前真正的瓶颈不是 risk 检不出来，而是 LOCO 下少量 B 类文件的 fault 头不稳定。

## 当前正式公平比较口径

### StageB LOCO 固定切分

当前仓库内正式产品矩阵和汇总报告使用的是同一组固定条件：

- `split_mode=leave_one_condition_out`
- `test_condition_id=load3_rpm1730`
- `val_condition_id=load2_rpm1750`

不同运行之间若这两个条件不一致，就不能作为当前主线的公平比较。

### StageA 当前正式矩阵口径

当前正式 StageA 产品矩阵使用：

- `sound_split_mode=leave_one_condition_out`
- `condition_policy=xjtu_3cond`
- `test_condition_id=cond_3`
- `val_condition_id=cond_2`

StageA 的作用是提供上游初始化和产品域检测参考，不是当前正式 fault 诊断结论本体。

## 当前登记中的正式候选

本节只记录当前 canonical product-line registry 的正式排序，不覆盖远端 `/remote/workspace/runs` 中所有历史 LOCO 最强结果。

根据 `experiments/reports/remote_snapshots_20260320/product_dual_gate_detailed_20260320.md`，当前已登记的正式候选排序为：

1. `xjtu_hi_backbone_only`
2. `xjtu_risk_backbone_only`
3. `scratch`

当前 promotion decision 是：

- `xjtu_hi_backbone_only`

对应摘要指标：

- `fault_macro_f1 = 0.8552 +- 0.0071`
- `B_file_f1 = 0.7807 +- 0.0265`
- `risk_auc = 1.0000`

这说明：

- 当前正式主线更偏向 `StageA hi pretrain -> StageB backbone_only transfer`
- `xjtu_risk_backbone_only` 是紧跟的正式对照项
- `scratch` 仍应保留为正式基线对照，不能删除

## 当前已知 hard files

截至 2026-03-20 的主线 hard files 重点仍然集中在 B 类：

- `12k_Drive_End_Bearing_Fault_Data/B/021/225_3.mat`
- `12k_Fan_End_Bearing_Fault_Data/B/021/293_3.mat`

接手人后续做分析时，优先判断这些文件的 majority flip、混淆方向和 seed 稳定性，不要继续把主要精力放在 risk 指标上。

## 远端运行原则

- 正式训练只在远端主机执行。
- 本地机器默认只做 smoke、debug、脚本验证。
- 正式运行前，必须确认本地与远端 repo commit 一致。
- 正式运行必须在 git 托管的远端工作区中进行，不能从临时拷贝目录直接跑。

## 产物口径

最新一轮用于交接的小型实验产物包入口见 `docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md`。它补充了当前 canonical registry、最新直接核验的远端 formal family 和历史 strongest remote LOCO family 的代表文件。

### canonical 主产物

新的正式 run 至少要有：

- `config.json`
- `outputs/overall_metrics.csv`
- `outputs/task_contract.json`
- `outputs/data_manifest.json`
- `checkpoints/manifest.json`
- `outputs/splits/*`
- 训练日志

### 非 canonical 产物

以下内容不能直接当作正式比较依据：

- 根级 `experiments/outputs/*`
- `experiments/tmp_runs/*`
- `experiments/tmp_data/*`
- 仅保留摘要、不保留完整 run 目录的快照报告
- 缺少 contract/manifest 的历史 run

当前交接还额外准备了一份“小型最新产物包”，用于让下一位维护者在不先登录远端的情况下看到关键结果文件：

- `docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md`
- `docs/handoff_artifacts/20260402/`

## 历史分支如何使用

- 历史三头 `risk + fault + condition` 结果只能作为背景参考。
- 历史结果不能直接和当前 dual-head formal mainline 混成同一张 promotion 表。
- `strict_full`、`file_chunk`、旧 `multi_head` 兼容路径可以保留做兼容或审计，但不是当前正式默认路径。
- 若远端核查发现更强或更稳定的历史 LOCO 结果，应单列为 `Historical Best Remote LOCO Candidate / 历史最强远端结果`；它可以作为历史峰值说明或续跑入口，但不直接进入当前 promotion 表。

## 接手时的最低核对清单

1. 先确认要讨论的是 canonical formal run，还是历史/调试产物。
2. 先确认当前讨论对象是 current canonical product-line registry，还是 `Historical Best Remote LOCO Candidate`；两者必须分开引用、分开表述。
3. 再确认 StageB 是否仍是固定 LOCO：`load3_rpm1730` / `load2_rpm1750`。
4. 确认当前 run 是否输出了 `task_contract.json`、`data_manifest.json`、`checkpoints/manifest.json`。
5. 排名时先看 `fault_macro_f1`，再看 B 类文件级行为，最后才看 `risk_auc`。
6. 若运行涉及远端正式训练，先核对 commit，再启动矩阵。
