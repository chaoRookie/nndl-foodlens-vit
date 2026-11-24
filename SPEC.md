> ⚠️ **【提交课程作业前需删除】** 本文件为开发期架构设计说明书（M0 拍板记录），正式打包提交课程作业前请删除本文件及 `AGENTS.md`、`CLAUDE.md`、`.claude/`。

# FoodLens 主线一（ViT + Transformer 解码器）设计说明书（SPEC）

- **总架构师**：肥肥（冯浩岩）
- **仓库位置**：本地 `~/神网课设/nndl课程设计-foodlens-vit/` ｜ 私有 GitHub `chaoRookie/nndl-foodlens-vit`
- **日期**：2026-11-23
- **状态**：M0 拍板完成，待总架构师签字后启动 M1

---

## 1. 范围与出处边界

- **老师 / 课件硬性规定（课件第 56 页）**：数据集用 Food-500 Cap；五种结构至少新实现两种（主线一为「视觉 Transformer + Transformer 解码器」）；五个指标至少用三个。
- **当前范围**：聚焦主线一（食物图像描述生成）。结构化输出（任务二）与强化学习（选做一）的创新点暂搁置，仅在仓库架构层面预留无痛扩展接口。
- **不污染原则**：所有可调超参集中在 `config.py`；开发过程中严禁 AI 私自改动已定超参或隐瞒实现假设。

---

## 2. 已拍板的全部架构与超参决定

### 2.1 手写范围与预训练权重
| 项目 | 拍板值 | 来源 |
|---|---|---|
| 手写范围 | **编码器 + 解码器全部手写**，写权重映射脚本灌入官方预训练 `ViT-B/16` 参数（0 黑盒 Transformer 调用） | 肥肥拍板（M0-1B） |
| 预训练权重来源 | `timm` 的 `vit_base_patch16_384`（ImageNet-21K 预训练 + ImageNet-1K 384 微调），同时保留 2D 位置编码插值函数兼容 224 权重 | 肥肥拍板（M0-5A）+ CPTR 表 3 |
| 是否传 `<CLS>` 给解码器 | `keep_cls_token = False`（编码器内保留 `<CLS>` 对齐官方权重，出口去掉第 0 位，交 576 块给解码器；`config.py` 留开关） | 肥肥拍板 + CPTR 图 1 |
| 微调策略 | `384×384` 输入 + **全程端到端微调** | 肥肥拍板（M0-3B）+ CPTR 第 3.1 节 |

### 2.2 数据、切分与词表
| 项目 | 代码名 | 拍板值 | 来源 |
|---|---|---|---|
| 数据集 | `dataset` | Food-500 Cap（官方训练 19,877 / 官方测试 4,938） | 课件第 56 页 |
| 验证集切分 | `val_ratio` / `split_seed` | **514 类按类别分层切分，每类精确切 10%**（训练 17,880 / 验证 1,997 / 测试 4,938，比例约 `7.2 : 0.8 : 2`，测试集冻结只跑一次）；切分种子 `split_seed = 42` 锁死不动 | 肥肥拍板 + 开题报告第 3、5.8 节 |
| 切词规则 | `tokenizer` | 英文转小写按单词切、数字一位一位切、标点单独算一个（兼容未来任务二 JSON 数字） | 开题报告第 5.2 节 |
| 词表最低词频 | `min_word_freq` | `2`（仅统计训练集；本机实测全量训练集对应 3,001 词 + 4 特殊记号 = 3,005 词） | 肥肥拍板（M0-5B） |
| 特殊记号 | `special_tokens` | `<pad>`、`<unk>`、`<bos>`、`<eos>` | CPTR 图 1 + 通用实践 |
| 句子最大词数 | `max_len` | `43`（不含 `<bos>`/`<eos>`；本机实测覆盖 99% 以上句子，99% 分位为 42 词） | 肥肥拍板 |
| 照片尺寸与增强 | `image_size` / `random_hflip` / `random_crop` | `384×384` + 按 `timm` 配套均值方差归一化；训练开启**随机水平翻转 + 安全随机裁剪**（默认 `scale=(0.8, 1.0)` 可调） | 肥肥拍板 |

### 2.3 模型结构（编码器 + 解码器）
| 项目 | 代码名 | 拍板值 | 来源 |
|---|---|---|---|
| 编码器规格 | `patch_size` / `enc_layers` / `d_model` / `enc_heads` | `16` / `12` / `768` / `12`（Pre-Norm + 末层 LayerNorm，对齐官方 `ViT-B/16`） | CPTR 第 2.1、3.1 节 + ViT 表 1 |
| 解码器规格 | `dec_layers` / `dec_heads` | `4` 层、`12` 头、`D = 768`、正弦位置编码 | 肥肥拍板（M0-4）+ CPTR 第 2.2、3.1 节 |
| 解码器层规范化 | `dec_pre_norm` | `True`（**Pre-Norm**：`x + 子层(Norm(x))`，与编码器统一；留开关可切 Post-Norm） | 肥肥拍板 |
| FFN 中间宽度与激活 | `dec_ffn_dim` / `dec_act` | `3072` / `gelu` | 肥肥拍板 + CPTR 公式 3 |
| Dropout | `dropout` | `0.1` | 肥肥拍板 |
| 词嵌入与输出层共享 | `tie_weights` | `True`（开启权重共享） | 肥肥拍板 |

### 2.4 训练、生成与评测超参（默认对齐 CPTR 原论文起步，全部集中在 `config.py` 可调）
| 项目 | 代码名 | 拍板默认值 | 来源 |
|---|---|---|---|
| 优化器与学习率 | `optimizer` / `enc_lr` / `dec_lr` | `adam` / 统一 `3e-5`（`config.py` 支持拆开微调） | 肥肥拍板（M0-5C）+ CPTR 第 3.1 节 |
| 批大小与轮数 | `batch_size` / `epochs` | `40` / `9` 轮（第 8、9 轮各 `× 0.5`） | 肥肥拍板 + CPTR 第 3.1 节 |
| 标签平滑 | `label_smoothing` | `0.1`（正确词目标留 `0.90`，分出 `0.10`） | 肥肥拍板 |
| 梯度截断上限 | `grad_clip` | `None`（先不开，遇 loss 突跳时一键开 `5.0`） | 肥肥拍板 |
| 混合精度开关 | `use_bf16` | `False`（先用 FP32，5090 显存紧或慢时一键切 `True`） | 肥肥拍板 |
| 生成策略与束宽 | `decode_mode` / `beam_size` | `beam` / `3`（另保留 `greedy` 快速模式） | 肥肥拍板 + CPTR 第 3.1 节 |
| 评测指标与挑优 | `metrics` / `best_metric` | `BLEU@4`、`ROUGE-L`、`CIDEr-D`（`pycocoevalcap`）；按验证集 `CIDEr-D` 存 `best.pt` + 存 `last.pt` | 开题报告 + 肥肥拍板 |
| 训练随机种子 | `train_seed` | 默认 `42`（单次运行填 1 个整数，命令行 `--seed` 一键切换，结题对比可跑 3 种子报均值±标准差） | 肥肥拍板 |

---

## 3. 仓库文件树与未来扩展规矩（跨会话持久约定）

### 任务一（8 个核心文件 + 测试）
```text
config.py      参数总表（全部超参、路径与开关）
data.py        514 类分层 10% 切分、词表、Dataset 与 DataLoader
encoder.py     全手写 ViT-B/16 编码器 + timm 预训练权重重排灌入与 2D 位置编码插值
decoder.py     全手写 4 层 12 头 Transformer 解码器（Pre-Norm、因果掩码、交叉注意力、束搜索/贪心生成）
train.py       端到端训练循环、验证生成、按 CIDEr-D 保存 best.pt 与 last.pt
metrics.py     调用 pycocoevalcap 计算 BLEU@4 / ROUGE-L / CIDEr-D
infer.py       单独推理脚本（读权重、喂照片、吐出句子）
main.py        总入口（--smoke 单批冒烟 / --train 正式训练 / --eval 评估）
tests/         M1–M5 独立里程碑验收脚本
```

### 未来扩展规矩（任务二 & 选做一：地基不动，只加新文件）
- **共用不动地基**：`encoder.py`、`decoder.py`（模型本体 100% 复用）。
- **任务二（结构化 JSON 膳食记录）时新增**：
  - `data_json.py`：读取任务二 3,258 道菜与 JSON 标签（`max_len = 420`）。
  - `metrics_json.py`：计算 JSON 合法率、原料 F1 与 5 项营养 MSE/MAE。
- **选做一（强化学习 SCST）时新增**：
  - `train_scst.py`：读取任务一 `best.pt`，执行贪心句 vs 抽样句的 CIDEr-D 策略梯度微调。

---

## 4. M1–M5 里程碑与硬验收标准（一块一块做，过不了绝不进下一块）

| 里程碑 | 负责模块 | 验收硬标准（须贴实测输出给总架构师签收） |
|---|---|---|
| **M1 · 数据与词表** | `config.py`, `data.py`, `tests/test_m1_data.py` | 514 类每类精确切 10%；训练+验证=19,877 无重叠；词表仅用训练集构建；抽 1 批输出 `(B, 3, 384, 384)` 与 `(B, T)`，并把一条编号还原回英文句子人工核对 |
| **M2 · 全手写 ViT 编码器** | `encoder.py`, `tests/test_m2_encoder.py` | 灌入 `timm` `vit_base_patch16_384` 权重报 **0 缺少、0 多余**；与 `timm` 官方前向输出逐元素最大误差 `< 1e-4`；输入 `(B, 3, 384, 384)` 输出 `(B, 576, 768)`；`meta` 设备前向无设备错位报错 |
| **M3 · 全手写解码器** | `decoder.py`, `tests/test_m3_decoder.py` | 输出形状 `(B, T, vocab_size)`；权重共享验证（嵌入与输出层指向同一张参数）；**防偷看测试通过**（修改靠后位置输入词，前面所有位置输出完全不变）；贪心与束宽 3 生成跑通；`meta` 设备前向通过 |
| **M4 · 单批闭环冒烟** | `train.py`, `infer.py`, `main.py`, `tests/test_m4_smoke.py` | 在 Mac mini 上取 1 批真实图片连训 40 步：第 1 步 loss 接近 `ln(vocab_size)`；40 步内 loss 单调明显下降并能背出该批句子；保存并重载 `best.pt` 结果一致 |
| **M5 · 评测与双机就绪** | `metrics.py`, `requirements.txt`, `tests/test_m5_metrics.py` | `BLEU@4 / ROUGE-L / CIDEr-D` 在样例上算通；推送 GitHub；在 Windows 11（RTX 5090 D v2）拉取仓库开跑全量训练并产出验证集三项指标与不同照片的对比句子 |
