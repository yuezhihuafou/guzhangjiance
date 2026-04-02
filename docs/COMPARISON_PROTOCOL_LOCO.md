# LOCO 对比协议

## 目的

这份文档定义当前主线下什么叫“公平比较”。它主要约束 StageB 的 CWRU 诊断比较。

## 适用对象

适用于以下 run：

- `data_source=cwru`
- `task=multi`
- `split_mode=leave_one_condition_out`

不适用于：

- random split
- `sound_api_cache` 上的 StageA 预训练 run
- 历史三头与当前双头口径混合对比

## 当前 canonical LOCO 切分

当前正式产品线与远端 2026-03-20 汇总使用固定条件：

- `test_condition_id=load3_rpm1730`
- `val_condition_id=load2_rpm1750`

只有在这两个条件固定一致时，当前主线下的 StageB 运行才可直接横向比较。

## 对比时必须保持不变的项

除非某项本身就是实验变量，否则以下字段必须保持一致：

- `data_source=cwru`
- `task=multi`
- `split_mode=leave_one_condition_out`
- `test_condition_id=load3_rpm1730`
- `val_condition_id=load2_rpm1750`
- `feature_spec=liegroup_v1`
- `cwru_input_mode=as_is`
- 数据版本与源目录
- 训练 epoch 档位
- seed 集合

正式主线默认也要求：

- `fault_agg_mode=window`
- `condition_aux=false`

## 当前允许比较的主要 config 家族

在当前正式产品矩阵里，合理的横向对比对象是：

- `scratch`
- `xjtu_hi_backbone_only`
- `xjtu_risk_backbone_only`

它们比较的是初始化来源，不是切分口径本身。

## 排名规则

### 主排序

首先按多 seed 的 `fault_macro_f1` 排序。

### 次排序

若主指标接近，则依次看：

1. B 类文件级指标，例如 `B_file_f1`
2. B 类 hard files 的 miss 数与混淆方向
3. seed 间方差与稳定性

### 辅助指标

`risk_auc` 只作为辅助 sanity check，不作为主排序依据。

原因很简单：

- 当前 CWRU LOCO 下 risk 指标接近饱和
- 真正拉开差距的是 fault 头和 B 类 hard files

## 最低统计要求

正式矩阵基线最少满足：

- 全量数据
- `30-50` epochs
- 每个配置至少 `3` 个 seeds

只跑单 seed 的结果：

- 可以做快速筛选
- 不能直接升级为正式 baseline 结论

## 漏泄与完整性检查

正式比较必须检查：

1. `split_mode` 唯一且一致
2. `test_condition_id` 唯一且一致
3. `val_condition_id` 唯一且一致
4. `train/val/test` 不存在 index overlap
5. `train/val/test` 不存在 `relative_path` overlap
6. `split_source_hash` 一致

如果这些检查没有通过，就不能宣称是公平 LOCO 对比。

## 不允许的比较方式

### 条件不一致还直接比

以下情况不允许写成同一张主线排名表：

- 不同 `test_condition_id`
- 不同 `val_condition_id`
- random split 和 LOCO split 混排

### 任务定义不一致还直接比

以下情况只能做背景说明，不能直接当主线 promotion：

- 历史 `risk + fault + condition` 三头结果
- 当前 `risk + fault` 双头正式主线结果
- `condition_aux=true` 的兼容/探索性 run

### 非主线聚合口径

`file_chunk` 可以保留为探索分支，但当前不能与 `window` 并列宣称为正式主线候选。

## 报告时必须带的内容

每次正式 LOCO 比较至少报告：

- 配置定义
- seed 列表
- `fault_macro_f1`
- B 类文件级指标
- hard B files
- `risk_auc`
- 固定切分信息
- 完整性检查结果

## 当前已登记的结论

基于 2026-03-20 的 dual-gate 汇总，当前 canonical 排序为：

1. `xjtu_hi_backbone_only`
2. `xjtu_risk_backbone_only`
3. `scratch`

但这个结论只对当前固定 LOCO 条件组成立，不能外推为“所有 condition 组合都如此”。
