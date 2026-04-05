# AllTracker V2 改造报告

## 1. 背景与目标

本次改造的目标不是重写一个全新的点跟踪系统，而是在保留 **AllTracker 原有 tracking/refinement 主体** 的前提下，吸收 **MegaFlow** 中已经被验证有效的前端建模思想，形成一个新的 `AllTracker V2` 骨架。

整体思路是：

- 保留 AllTracker 在高分辨率 dense tracking 上已经比较成熟的部分
- 引入 MegaFlow 在 backbone、粗匹配初始化、多层特征融合上的优势
- 先把“结构接入”和“训练/评测链路打通”做好，再进入后续训练和效果验证

本报告只描述：

- 参考了 MegaFlow 的哪些设计
- 修改了 AllTracker 的哪些模块
- 最终代码层面产出了什么

本报告 **不包含训练结果和指标分析**。

---

## 2. 参考了 MegaFlow 的哪些设计

这次改造吸收 MegaFlow 的内容，主要集中在前端特征提取与粗匹配初始化，而不是直接照搬整个 MegaFlow 架构。

### 2.1 DINOv2 Backbone 思路

参考来源：

- `megaflow/model/layers/vision_transformer.py`
- `megaflow/model/layers/attention.py`
- `megaflow/model/layers/block.py`
- `megaflow/model/layers/patch_embed.py`
- `megaflow/model/layers/mlp.py`
- `megaflow/model/layers/drop_path.py`
- `megaflow/model/layers/layer_scale.py`
- `megaflow/model/layers/swiglu_ffn.py`

吸收点：

- 使用 **DINOv2 ViT-B/14 reg4** 作为 frozen backbone
- 使用 ViT 中间层输出而不是只拿最后一层
- 使用 patch token 特征作为后续 dense feature 构建的输入

在本项目中，最终采用的是：

- `DINOv2-B/14 reg4`
- 中间层索引 `[2, 5, 8, 11]`
- 默认冻结 DINO 主干参数

### 2.2 DPT-style 多层特征融合思路

参考来源：

- `megaflow/model/flow_head.py`

吸收点：

- 从多个 ViT 中间层抽取特征
- 先进行通道投影，再进行不同尺度的 resize
- 使用 DPT/RefineNet 风格的多尺度逐级融合
- 最终输出到下游 refinement 所需的空间分辨率

在本项目中，没有原样复制 `MegaFlow` 的完整 `FlowFeature`，而是根据 AllTracker 的需要做了一个更简化的版本：

- `SimpleDPTHead`
- 输出目标是 `1/8` 分辨率
- 输出通道为 `dim * 2`，以适配 AllTracker 原有的 `flowfeat/ctxfeat` 切分逻辑

### 2.3 Global Correlation Softmax 粗初始化

参考来源：

- `megaflow/model/matching.py`

吸收点：

- 使用全局相关矩阵做 softmax
- 从全局匹配结果得到初始 dense flow
- 避免完全从 zero-init 开始迭代

这个设计被拆成两层使用：

1. 在原始 `AllTracker V1` 中，作为 `A1 warm-start` 的可选开关
2. 在 `AllTracker V2` 中，作为默认开启的 coarse initialization 方式

---

## 3. 保留了 AllTracker 的哪些核心部分

虽然引入了 MegaFlow 的前端思想，但 `V2` 的主体仍然是 AllTracker 的 tracking/refinement 体系。

保留部分包括：

- `RelUpdateBlock`
- `CorrBlock`
- `flow_head`
- `visconf_head`
- `upsample_weight`
- 原有的 convex upsampling 逻辑
- 原有的 sliding window / long-video forward 路径
- 原有的 tracking supervision 和微调脚本框架

也就是说，`V2` 的本质不是 “MegaFlow 替换 AllTracker”，而是：

**AllTracker refinement 内核 + MegaFlow 风格前端/初始化**

---

## 4. 对 AllTracker 动了什么

### 4.1 在原始 AllTracker 中加入 `A1 warm-start`

修改文件：

- `nets/blocks.py`
- `nets/alltracker.py`

改动内容：

- 新增 `coords_grid`
- 新增 `global_correlation_softmax`
- 在 `forward_window()` 中增加 `use_global_init` 开关
- 当开关打开时，用全局 softmax 匹配结果初始化 `flows8`
- 对已有 prior 的 sliding-window 状态保留兼容逻辑，而不是粗暴覆盖全部 flow 状态

作用：

- 给原始 AllTracker 增加一个最小侵入式的 warm-start baseline
- 方便做 `A0` vs `A1` 的直接对比

### 4.2 新增 `AllTracker V2`

新增文件：

- `nets/alltracker_v2.py`

改动内容：

- 新建 `NetV2` 类
- `NetV2` 继承原始 `Net`
- 删除原始的 `cnn/dot_conv/fnet/cnet` backbone 路径
- 新增 `self.dino`
- 新增 `self.dpt_head`
- 重写 `get_fmaps()`，使其走 `DINOv2 -> 中间层 -> DPT fusion -> 1/8 dense features`
- 保留原始 `forward()` / `forward_window()` / `forward_sliding()` 主流程

这意味着：

- AllTracker 的 refinement 主体不变
- 只替换了 backbone 与 dense feature 生成方式

### 4.3 新增简化版 DPT Head

新增文件：

- `nets/dpt_head.py`

包含：

- `ResidualConvUnit`
- `FeatureFusionBlock`
- `SimpleDPTHead`
- `custom_interpolate`

设计目标：

- 不直接照搬 MegaFlow 全量 head
- 做一个更适合 AllTracker 当前结构的轻量版融合头
- 输出尺寸直接对齐 AllTracker 原始 refinement 的 `1/8` 分辨率

### 4.4 vendor 一套最小 DINOv2 层实现

新增目录：

- `nets/dinov2_layers/`

包含：

- `__init__.py`
- `attention.py`
- `block.py`
- `drop_path.py`
- `layer_scale.py`
- `mlp.py`
- `patch_embed.py`
- `swiglu_ffn.py`
- `vision_transformer.py`

这样做的原因是：

- 避免运行时依赖 `/media/megaflow`
- 避免依赖 `torch.hub.load('facebookresearch/dinov2', ...)` 的在线拉取路径
- 让 `AllTracker V2` 变成仓库内自包含的实现

---

## 5. V1 -> V2 的权重迁移方案

### 5.1 新增 partial load 逻辑

位置：

- `nets/alltracker_v2.py`

新增方法：

- `load_v1_compatible_state_dict()`

策略：

只从 V1 权重中加载与原 refinement 内核直接对应的部分：

- `update_block.*`
- `flow_head.*`
- `visconf_head.*`
- `upsample_weight.*`
- `time_emb`

不会从 V1 迁移的部分：

- `cnn.*`
- `dot_conv.*`
- `fnet.*`
- `cnet.*`
- `dino.*`
- `dpt_head.*`

理由：

- V1 与 V2 的 backbone 完全不同
- 但 refinement 内核和输出头是兼容的
- 这样可以最大限度保留 AllTracker 的已有 tracking inductive bias

---

## 6. 训练与评测脚本改动

### 6.1 `train_finetune_pore.py`

修改文件：

- `train_finetune_pore.py`

新增能力：

- 支持 `--model_version v1|v2`
- 支持 `--init_from_v1`
- 支持 `--dino_ckpt_path`
- 支持 `--freeze_dino`
- 支持 `--use_global_init`

行为变化：

- 当 `model_version=v2` 时，实例化 `NetV2`
- 当 `init_from_v1=True` 时，优先使用 partial load 逻辑
- 支持单卡 `GPU0` 上直接运行 V2 微调

### 6.2 `eval_poretrack3d.py`

修改文件：

- `eval_poretrack3d.py`

新增能力：

- 支持 `--model_version v1|v2`
- 支持 `--init_from_v1`
- 支持 `--dino_ckpt_path`
- 支持 `--use_global_init`

行为变化：

- 能直接加载 `V2` checkpoint
- 也能用原始 AllTracker 权重做 V2 的 partial-init 评测
- 因此同一套评测脚本即可比较 V1 与 V2

---

## 7. 新增权重与依赖处理

新增目录：

- `pretrained/`

新增文件：

- `pretrained/dinov2_vitb14_reg4_pretrain.pth`

用途：

- 本地保存官方 `DINOv2-B/14 reg4` 预训练权重
- 让 V2 backbone 不依赖在线动态下载

这样当前仓库已经具备：

- 本地 backbone 代码
- 本地 backbone 权重
- 本地 V2 模型定义
- 本地训练/评测入口

即：**V2 路径在仓库内已经是闭环的**。

---

## 8. 当前代码层面的最终状态

截至目前，代码层面的改造已经形成以下结构：

### 原始路径仍然保留

- `nets/alltracker.py`
- 原始 `V1` 训练/评测仍然能跑

### `A1` 基线已存在

- 原始 AllTracker + `global_correlation_softmax warm-start`

### `V2` 路径已存在

- `nets/alltracker_v2.py`
- `nets/dpt_head.py`
- `nets/dinov2_layers/`
- `pretrained/dinov2_vitb14_reg4_pretrain.pth`

### 训练/评测入口已经统一

- `train_finetune_pore.py` 同时支持 `v1/v2`
- `eval_poretrack3d.py` 同时支持 `v1/v2`

---

## 9. 一句话总结

本次改造不是把 MegaFlow 整体替换进 AllTracker，而是：

**以 AllTracker 为主体，吸收 MegaFlow 在 DINOv2 backbone、DPT-style 多层融合、global softmax 粗匹配初始化上的优点，构建出一个新的 AllTracker V2 代码路径。**

从代码结构上看，当前仓库已经完成了：

- `A1 warm-start baseline`
- `AllTracker V2 scaffold`
- `V1 -> V2 partial init`
- `V2` 的训练/评测闭环

后续如果继续推进，就不再是“怎么把结构接进去”，而是“如何把这个 V2 训练到真正超过原始 AllTracker”。
