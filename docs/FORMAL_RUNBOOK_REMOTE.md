# 远端正式运行手册

## 适用范围

这份手册只用于当前正式主线：

- StageA：`sound_api_cache / XJTU`
- StageB：`CWRU`
- 正式模型：`risk + fault`
- 正式比较：固定 LOCO、公平比较、远端 git 托管运行

本地默认只做 smoke、debug、脚本验证，不做正式结论运行。

当前已核实的远端信息：

- host: `<remote_host>`
- user: `<remote_user>`
- 当前与本地 `HEAD` 对齐的 product workspace：`/remote/product_workspace`
- 其他历史 workspace：`/remote/mainline_workspace`、`/remote/harm_workspace`
- 历史 run 归档：`/remote/workspace/runs`、`/remote/workspace/experiments/runs`

这些历史 run 目录在交接里应按“证据库”处理，不应与当前 canonical product-line registry 混成同一个 active 榜单。

## 硬性规则

### 运行位置

- 正式 run 必须在远端主机执行。
- 远端工作区必须是 git 管理目录。
- 不允许在 ad-hoc 拷贝目录中启动正式实验。

### 代码一致性

正式启动前必须同时记录本地与远端 commit：

```bash
git rev-parse HEAD
git -C <remote_repo> rev-parse HEAD
```

如果两边 commit 不一致，先同步代码，再运行。

2026-04-01 当前已核实：

- 本地 `HEAD = b66ad5d`
- `/remote/product_workspace = b66ad5d`

当前偏好的同步方式是：

1. 本地整理为明确 commit。
2. 通过 `git bundle` 传到远端。
3. 远端检出目标 commit 或分支。
4. 再开始正式实验。

### 命令与 commit 绑定

正式运行时，命令和 commit 必须一起落日志。最低要求：

- 运行命令全文
- 本地 commit
- 远端 commit
- 远端 repo 路径
- 运行时间

## StageA 正式矩阵

当前 StageA 正式矩阵计划文件：

- `experiments/matrix/product_stageA_liegroup_20260320_gpu_remote.json`

当前固定口径：

- `data_source=sound_api_cache`
- `feature_spec=liegroup_v1`
- `sound_split_mode=leave_one_condition_out`
- `condition_policy=xjtu_3cond`
- `test_condition_id=cond_3`
- `val_condition_id=cond_2`
- variants：`xjtu_hi`、`xjtu_risk`

远端建议流程：

```bash
python tools/run_experiment_matrix.py --plan experiments/matrix/product_stageA_liegroup_20260320_gpu_remote.json --dry_run
python tools/run_experiment_matrix.py --plan experiments/matrix/product_stageA_liegroup_20260320_gpu_remote.json --resume
```

## StageB 正式矩阵

当前 StageB 正式矩阵计划文件：

- `experiments/matrix/product_stageB_liegroup_20260320_gpu_remote.json`

当前固定口径：

- `data_source=cwru`
- `task=multi`
- `feature_spec=liegroup_v1`
- `cwru_input_mode=as_is`
- `split_mode=leave_one_condition_out`
- `test_condition_id=load3_rpm1730`
- `val_condition_id=load2_rpm1750`

当前矩阵 variants：

- `scratch`
- `xjtu_hi_backbone_only`
- `xjtu_risk_backbone_only`

远端建议流程：

```bash
python tools/run_experiment_matrix.py --plan experiments/matrix/product_stageB_liegroup_20260320_gpu_remote.json --dry_run
python tools/run_experiment_matrix.py --plan experiments/matrix/product_stageB_liegroup_20260320_gpu_remote.json --resume
```

## 运行前检查单

### 目录与环境

1. 进入远端 git 工作区。
2. 激活远端 Python 环境。
3. 确认 GPU、数据路径、计划文件路径可用。

### 主线约束

1. StageA 不跑 `task=multi`。
2. StageB 正式迁移只允许 `--init_mode backbone_only`。
3. StageB 正式 `liegroup_v1` 不允许 `condition_aux=true`。
4. StageB 正式输入固定 `--cwru_input_mode as_is`。
5. 正式 fault 聚合口径为 `window`。

### 公平性

1. 保持相同 LOCO 切分。
2. 固定 `test_condition_id` 与 `val_condition_id`。
3. 不允许随机窗口级跨 condition 混合后再宣称 LOCO 结果。

## 运行后检查单

每个正式 run 至少检查这些文件是否存在：

- `config.json`
- `outputs/overall_metrics.csv`
- `outputs/task_contract.json`
- `outputs/data_manifest.json`
- `checkpoints/manifest.json`
- `outputs/splits/*`

对矩阵运行，额外建议汇总：

```bash
python tools/summarize_matrix_runs.py --runs_root experiments/runs --run_prefix <run_prefix> --out_dir experiments/reports
```

如果目标是项目交接而不是完整复制全部大 run，优先补一份小型产物包到本地文档区，参考 `docs/LATEST_EXPERIMENT_ARTIFACT_HANDOFF_20260402.md`。

如果是 StageB promotion 或正式汇报，还应补齐：

- 多 seed 汇总表
- B 类 hard files 汇总
- integrity / leakage checks

如果需要做项目交接，而不是继续深跑，请至少额外带回一份“小型产物包”到本地仓库，内容应包括：

- 当前 canonical summary/detailed csv/md
- 当前要交接的最新 remote formal family 的 `config.json` 与 `overall_metrics.csv`
- 历史 strongest remote LOCO candidate 的 `config.json`、`overall_metrics.csv`、必要时带 `stream_summary.md`

## 评审时必须带的材料

- `config.json`
- `overall_metrics.csv`
- split dumps
- `task_contract.json`
- `data_manifest.json`
- `checkpoints/manifest.json`
- 训练日志

缺任一关键材料时：

- 可以做调试记录
- 不能直接作为正式 promotion 结论

## 禁止事项

- 不要把本地 smoke run 当正式 run。
- 不要把根级 `experiments/outputs/*` 当正式 run 目录。
- 不要跳过 commit 对齐就直接在远端启动正式矩阵。
- 不要把不同 LOCO 条件组合的 run 当成可直接横向比较。
- 不要把历史三头 run 与当前双头 canonical run 混成同一主线榜单。
