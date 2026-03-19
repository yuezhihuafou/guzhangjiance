# 多头任务输入输出与当前模型概览（2026-03-10）

## 目的

这份文档说明三件事：

1. 多头任务现在吃什么输入
2. 多头任务吐什么输出
3. 当前模型已经做到什么程度、主线押在哪条路上


## 一句话概括

当前多头任务是一个 **共享 1D 骨干 + 三个任务头** 的 CWRU 多任务模型：

- `risk`：健康 / 故障二分类
- `fault`：故障类型四分类
- `condition`：工况分类（在 LOCO 下仅作辅助任务）

主线结论：

- 继续用 `window` 粒度:
  - 已经证明比 `file_chunk` 更稳定
- 继续用 XJTU 预训练初始化骨干
- 不把 `file_chunk` 聚合并入主线


## 任务定义

当前 `task=multi` 仅支持 CWRU。

三个头的标签定义如下：

### 1. risk 头

- 类型：二分类
- 标签语义：
  - `0 = normal`
  - `1 = fault`
- 构造方式：
  - `fault_label == 0 -> risk = 0`
  - `fault_label > 0 -> risk = 1`

### 2. fault 头

- 类型：四分类
- 标签语义：
  - `0 = Normal`
  - `1 = B`
  - `2 = IR`
  - `3 = OR`

### 3. condition 头

- 类型：工况分类
- 标签来源：
  - 由 `load_hp + rpm` 组合成 `condition_id`
  - 再映射为类别索引
- 备注：
  - 在 `leave_one_condition_out`（LOCO）评估下，condition 本质上是
    open-set，不能作为主结论，只能作为辅助头


## 输入数据

### 样本形态

每个样本输入骨干前的张量形态为：

- `x: (2, L)`

其中：

- `2` 是双通道
- `L` 是时序长度，当前 CWRU 主线默认是 `2048`

### 通道含义

主线假设输入是双通道振动序列：

- 来自 CWRU 预处理后的 `signals.npy`
- 若底层原始数据只有单通道，加载器会扩成双通道兼容格式

### 标准化

- 使用训练集统计量做按通道 `Z-score`
- 同一套 `mean/std` 复用于 val / test


## 模型结构

### 骨干

- 结构：`ResNet18_1D_Backbone`
- 构造入口：`build_backbone(...)`
- 当前主线规模：`model_scale=base`
- 当前主线 embedding 维度：`512`

规模与 embedding 对应关系：

- `base -> 512`
- `large -> 768`
- `xlarge -> 1024`

### 多头输出

骨干输出共享 embedding，之后接三路线性头：

- `risk_fc: Linear(embedding_dim, 1)`
- `fault_fc: Linear(embedding_dim, 4)`
- `condition_fc: Linear(embedding_dim, n_condition_classes)`

### 输出张量

模型单次前向输出：

- `risk`: `(B,)`
  - 二分类 logit
- `fault`: `(B, 4)`
  - 四分类 logits
- `condition`: `(B, C_cond)`
  - 工况分类 logits


## 训练目标

当前主线默认 loss 权重：

- `risk = 1.0`
- `fault = 1.0`
- `condition = 0.5`

解释：

- `risk` 和 `fault` 是主任务
- `condition` 主要帮助骨干学习工况差异，但在 LOCO 下不是最终主指标


## 评估口径

### random split

- `risk`、`fault`、`condition` 都可以按闭集口径看
- 当前结果已接近饱和

### LOCO split

- 主结论只看 `risk` 和 `fault`
- `condition` 视为 open-set auxiliary，不作为主模型优劣结论

### streaming 验证

额外用 pseudo-stream 协议评估：

- healthy prefix + 单个 fault file
- 固定阈值 + 连续投票告警
- 输出检测率、误报率、检测延迟、告警后 fault majority 准确率


## 当前模型表现（对同事可讲的版本）

### 稳定参考线（多 seed 正式结果）

来自 2026-03-10 的正式多 seed 汇总：

- random：
  - `risk_auc = 1.000`
  - `fault_macro_f1 ≈ 0.998`
  - `condition` 闭集表现很强
- LOCO：
  - `risk_auc = 1.000`
  - `risk_balanced_acc ≈ 0.9996`
  - `fault_macro_f1 ≈ 0.839 +- 0.036`
  - `condition` 在 LOCO 下不作为主结论

### 当前最佳候选（单 seed 更强版本）

`window + long pretrain20 + LOCO` 的当前最佳候选：

- `risk_auc = 1.000`
- `risk_balanced_acc = 1.000`
- `fault_macro_f1 = 0.854`
- streaming:
  - `detection_rate = 1.000`
  - `false_alarm_stream_rate = 0.000`
  - `median_detection_delay_sec = 0.171`
  - `fault_majority_acc_post_alarm = 0.885`

解释：

- risk 头已经非常稳
- 现在的主要剩余问题不是“检不出来故障”
- 而是 LOCO 下 fault 头对少数 B 类硬文件仍有边界不稳


## 当前已知瓶颈

项目当前最核心的技术瓶颈：

- B 类少数文件在 LOCO 下存在 file-level majority flip
- 这不是 risk 头失效
- 也不是 fault 全类别一起崩
- 而是少数硬文件主导了当前不稳定性

因此当前阶段更像：

- 已经进入“ targeted error analysis ”阶段
- 而不是继续大面积试新结构的阶段


## 已验证但不推荐并入主线的方向

### 1. `file_chunk` fault 聚合

结果显示：

- sample 侧 fault 指标明显下降
- streaming 侧误报 / 告警后 fault 准确率也失稳

结论：

- 当前 `file_chunk` 配方不适合并入主线

### 2. subgroup balance / consistency loss

结果显示：

- 当前配方没有带来 fault 头净收益

结论：

- 暂不作为主线默认项
