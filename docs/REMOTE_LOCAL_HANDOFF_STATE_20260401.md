# 远端与本地交接状态（2026-04-01）

## 目的

这份文档用于把“当前本地主线口径”和“远端真实结果/目录现状”放到同一个交接页面里，避免下一位维护者只看到本地文档，或者只盯远端历史高点。

## 当前结论

- 当前本地仓库 `git rev-parse --short HEAD` 为 `b66ad5d`。
- 远端正式 product workspace `/remote/product_workspace` 的 commit 也是 `b66ad5d`。
- 这意味着：当前本地交接材料与 2026-03-20 product-line canonical workspace 是对齐的。

## 远端主机与目录

远端主机：

- host: `<remote_host>`
- user: `<remote_user>`

已核实存在的关键目录：

- `/remote/workspace`
- `/remote/workspace/experiments/runs`
- `/remote/workspace/runs`
- `/remote/mainline_workspace`
- `/remote/product_workspace`
- `/remote/harm_workspace`

远端 git workspace commit：

- `/remote/mainline_workspace`: `a35273e`
- `/remote/product_workspace`: `b66ad5d`
- `/remote/harm_workspace`: `cb60f1e`

## 如何理解这三类远端目录

### 1. 当前正式 product-line workspace

- 路径：`/remote/product_workspace`
- 角色：当前 canonical product-line 口径对应的远端 git workspace
- 用途：后续如果延续当前正式主线，应优先从这里继续

### 2. 其他 git workspace

- `/remote/mainline_workspace`
- `/remote/harm_workspace`

它们是历史并行线或专题线的远端 git workspace，可用于审计、复查和历史复现，但不应默认覆盖当前 canonical product-line registry。

### 3. 历史 run 归档目录

- `/remote/workspace/runs`
- `/remote/workspace/experiments/runs`

这些目录包含大量历史 run，里面既有重要高价值结果，也有旧口径、随机切分或缺少当前 contract/manifest 的历史产物。它们是“历史证据库”，不是“当前 active registry”。

## 当前 canonical 结果与历史远端强结果的分层

### 当前 canonical-active

当前交接默认采用 2026-03-20 dual-gate product-line registry：

- active: `xjtu_hi_backbone_only`
- control: `xjtu_risk_backbone_only`
- control: `scratch`

正式对外口径仍以这组 registry 为准，详见：

- `docs/OWNER_HANDOFF_MAINLINE.md`
- `docs/CURRENT_BASELINES_REGISTRY.md`

### Historical Best Remote LOCO Candidate

远端直接核查后，当前最适合保留为“历史最强远端 LOCO 候选”的 family 是：

- family: `20260310_fileagg_longpretrain`
- 代表 run：
  - `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed42_e30`
  - `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed43_e30`
  - `/remote/workspace/runs/20260310_fileagg_longpretrain/stageB_cwru_multi_loco_window_pretrain20_seed44_e30`
- 多 seed mean: `fault_macro_f1 = 0.855133`

它应被理解为：

- 历史峰值说明
- 旧远端续跑入口
- 与当前 canonical registry 并列保存的历史重要节点

它不应被理解为：

- 当前 active promotion winner
- 自动覆盖 2026-03-20 product-line registry 的依据

## 远端中更高分但不能直接混入主线的结果

远端存在明显更高的 `fault_macro_f1`，但不能直接混入当前 formal LOCO 主线：

### random split 结果

例如：

- `/remote/workspace/runs/20260310_multitask_report/report_cwru_multi_random_pretrained_seed42_e30`

对应 family：

- `report_cwru_multi_random_pretrained`
- 三 seed mean `fault_macro_f1 = 0.998168`

这类结果的问题不是“分数不真”，而是“切分口径不同”。它们属于 `random`，不是当前 formal LOCO。

### 单点峰值高于 family mean 的 LOCO 结果

例如：

- `/remote/workspace/experiments/runs/20260312_loco_full_raw_backbone_s43_e50`
- 单点 `fault_macro_f1 = 0.867011`

但对应 family：

- `20260312_loco_full_raw_backbone`
- 三 seed mean `fault_macro_f1 = 0.848816`

因此交接时不应只拿单个 seed 峰值代替 family 结论。

## 交接建议

接手人讨论结果时，默认按下面顺序说：

1. 先说明当前 active registry 是 2026-03-20 product-line canonical。
2. 再说明远端仍保存更强的历史 LOCO 候选 `20260310_fileagg_longpretrain`。
3. 明确 `random split` 高分不进入当前 formal LOCO 比较。
4. 如果要续跑正式主线，默认从 `/remote/product_workspace` 接续。
5. 如果要做历史复查或找旧峰值，从 `/remote/workspace/runs` 和 `/remote/workspace/experiments/runs` 追溯。
