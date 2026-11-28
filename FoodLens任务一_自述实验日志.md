# FoodLens 任务一实验日志

记录做 FoodLens 任务一（ViT-B/16 + 4 层 Transformer 解码器）的过程、遇到的问题、改法和实测结果。

- 环境：写代码和测解码耗时用 Mac mini（MPS）；训练和验证集评测用 WSL2 上的 RTX 5090 D v2 24 GB。Python 3.12，PyTorch `2.15.0+cu132`，OpenJDK `11.0.33.1`，代码 `4b29c87`，种子 2026。
- 当前基线：用 `baseline_ep15` 的 `epoch_13.pt`（基线 E13）。`val_loss` 最低在 E10（3.4928），8 项生成指标全在 E13 最高，CIDEr-D 71.02（E10 为 63.65）。
- 测试集：4,938 张还没出过分，所有调参都看 1,976 张验证集，最后再测。

---

## 一、模型结构

任务一：食物图片 → 一句英文描述（菜名、配菜、颜色、容器、位置）。

不用 `nn.Transformer`、`nn.MultiheadAttention`、`F.scaled_dot_product_attention`，从 `Conv2d` 切块和注意力公式写起，后面要取交叉注意力热图、做 KV Cache。视觉编码器用 12 层 ViT-B/16（86,090,496 参数），加载 `timm` 的 `vit_base_patch16_384` ImageNet 预训练权重参与微调；解码器用 4 层 Pre-Norm Transformer（39,152,640 参数），从头随机初始化。总参数量 125,243,136。

代码分五块：`data.py`（数据与分词）、`encoder.py`（视觉编码器）、`decoder.py`（解码器与束搜索）、`train.py`（训练循环）、`infer.py` 与 `metrics.py`（推理与评测）。张量流见图 1。

![模型结构和注意力张量形状](figures/fig1_architecture.png)

数据形状：`images [B, 3, 384, 384]` → `memory [B, 576, 768]` → `logits [B, T, 1750]`。训练时序列错一位（`<bos>`=2，`<eos>`=3），因果掩码加 padding 掩码；推理从 `<bos>` 开始，beam 3，`PTBTokenizer` 分词后算分。

---

## 二、数据检查

Food-500 Cap 共 24,815 张图（占盘约 3.00 GB），官方划分为 19,877 条训练池和 4,938 条测试集，没有验证集。

### 1. 类名归一和跨集重复图

对训练池类名去重得到 514 个，和测试集对不上。检查后首尾无多余空格，差异全在大小写：19 组同名菜有大小写混写（18 组各有 2 种写法，例如 `Bacon_Explosion` 27 条、`Bacon_explosion` 23 条；`cafe_liegeois` 有 3 种写法），多出 20 个类名；测试集也有同类情况（如 `Huangqiao_sesame_cake`）。在 `data.py` 的 `normalize_category`（第 32 行）统一转小写并去空白后，两边都对齐到 494 类。

合并后看单类样本数：472 类 40 条，3 类 39 条；合并过的 19 类里 5 类 50 条、14 类 45 条，共多出 120 条，怀疑有重复图。

我把 24,815 张原图字节拉下来算 SHA-256（`image_content_hash`，`data.py` 第 133 行，不解码，避免重编码影响）。结果：
1. 训练池和测试集有 126 条原图字节完全一致，其中 120 条类名（小写后）和英文描述也完全相同，对上多出的 120 条；另 6 条类名不同。
2. 删掉这 126 条后，训练池内部还有 14 组（28 张，1 组同类、13 组跨类）重复图；测试集内部 0 重复。

`split_records`（`data.py` 第 184–247 行）的处理规则：
- 测试集 4,938 张一张不删；从训练池删掉 126 条跨集重复图，索引记在 `artifacts/split.json` 的 `test_leaked_indices`，剩余 19,751 条（485 类 × 40 + 9 类 × 39）。
- 训练池内部的 14 组（28 张）重复图按组固定进训练集（`pinned` 集合）。
- 其余样本按类 10% 四舍五入抽验证集（种子 2026），494 类每类 4 张，得到 17,775 条训练集和 1,976 条验证集。

| 统计项 | 原始官方标注 | 转小写归并后 | 去跨集重复并切分 |
|---|---:|---:|---:|
| 类别数 | 514 | 494 | 494 |
| 训练池记录数 | 19,877 | 19,877 | 19,751（删 126 条） |
| 单类样本数分布 | 混杂 | 50 / 45 / 40 / 39 | 485 类 × 40 + 9 类 × 39 |
| 与测试集同图数 | 126 | 126 | 0 |
| 训练池内部重复 | 未查 | 未查 | 14 组（28 张全进训练） |
| 训练集 / 验证集 | 未切分 | 17,882 / 1,995 | **17,775 / 1,976** |
| 测试集 | 4,938 | 4,938 | 4,938 |

### 2. 图片读取和裁剪

全量解码 24,815 张图，坏图 0 张，图文错行 0 条。跑 15 轮训练时，`train.log` 出现 8 次 `PIL/TiffImagePlugin.py` 告警（`Corrupt EXIF data. Expecting to read 4 bytes but only got 0.`），是几张图 EXIF 头截断，不影响像素读取。`load_image`（`data.py` 第 122–130 行）统一先做 `ImageOps.exif_transpose` 纠偏再 `.convert("RGB")`，外层留异常捕获写 `artifacts/bad_images.log`。

像素预处理对齐 `timm`：抗锯齿双三次插值缩放到 `384 × 384`，均值和标准差 `(0.5, 0.5, 0.5)`。随机裁剪收到面积 0.8–1.0、宽高比 3/4–4/3，水平翻转 0.5。ImageNet 常用的 0.08 下限可能把描述里提到的勺子、青柠裁掉。

### 3. 词表大小和训练集长度过滤

菜名多语种、有生僻词形（如 `tabbouleh`、`pugliese`、`asparaguses`），用 `tokenizers` 库的 WordPiece。词表只用训练集句子拟合（转小写、`[a-z0-9]+` 预切分去标点、`min_freq=2`、续接前缀 `##`，特殊位 `<pad>=0, <unk>=1, <bos>=2, <eos>=3`）。

早期在去重前的 17,882 条训练句（4,155 个整词）上扫过几档词表大小：

| 词表大小 | 平均正文子词长 | 99% 分位长 | >43 子词占比 | 零频子词数 |
|---:|---:|---:|---:|---:|
| 500 | 31.16 | 64 | 12.36%（2,210 条） | 10 |
| 1,000 | 24.44 | 50 | 2.77%（495 条） | 57 |
| 1,500 | 22.22 | 45 | 1.28%（228 条） | 125 |
| **1,750（选用）** | 21.56 | 44 | 1.02%（182 条） | 169 |
| 2,000 | 21.02 | 43 | 0.82%（146 条） | 241 |
| 5,412（合到底） | 18.91 | 38 | 0.35%（62 条） | 1,541 |

500 和 1,000 档序列明显长；1,750 档已能把 `asparaguses` 拆成词根加词尾，比 2,000 档平均只长 0.54 个子词，零频子词少 72 个。选 1,750，在去重后的 17,775 条训练集上重新拟合，保存为 `artifacts/tokenizer.json`。用这份词表编码三个集合：训练集和测试集 `<unk>` 各 0 个；验证集 3 个（`#4137`、`#4382`、`#7742` 里的数字 `6`、`11`、`16`）。正文最大子词长度：训练 74、验证 59、测试 60。

只在训练集删掉正文超过 43 子词的句子（`filter_long_captions`，`data.py` 第 390 行；加 `<bos>`/`<eos>` 最长 45）。不截断，避免学到半句就结束；验证和测试不过滤。

训练样本数有三个口径：
1. 17,775 条：切分后的训练集总数。
2. 17,594 条：删掉 181 条（1.02%，上表 182 是去重前集合的计数）超长句后的实际数据集大小。
3. 549 批 / 轮（17,568 条 / 轮）：`batch_size=32`、`drop_last=True`，每轮跳过末尾 26 条，下轮洗牌重抽。15 轮共 8,235 步。

---

## 三、编码器和解码器

编码器用 384 输入、16×16 切块，经 `PatchEmbedding`（`encoder.py` 第 18 行）的 stride-16 卷积投影到 `[B, 576, 768]`（224 输入是 196 块）。拼接第 0 位可学习 `[CLS]` 成 577 个位置，加 `[1, 577, 768]` 位置编码；12 头自注意力，每头 64 维，点积缩放 1/8（第 52–81 行）；输出切片 `x[:, 1:, :]` 去掉 `[CLS]`，只传 576 个图块给解码器（第 172–181 行）。

接入 `timm` 权重（`convert_timm_state_dict`，第 245 行）遇到两处问题：
- `timm` 把 QKV 合并成 `[2304, 768]`，按行三等分并去掉分类头，152 个源张量映射到 198 个；另外 `timm` 的 `LayerNorm eps` 是 `1e-6`（PyTorch 默认 `1e-5`），开始漏改了。
- 和 `timm` 对输出时最大差 `9.813e-4`，超过我设的 `1e-5`。原因是 `timm` 默认开了 `fused_attn`，浮点归约顺序不同。关掉后用 FP32 重比，差值 0.0。

解码器 4 层 Pre-Norm（12 头、FFN 3072、Dropout 0.1、`eps=1e-5`），词嵌入乘 $\sqrt{768}$ 后加正弦位置编码，输入嵌入与输出分类头共享 `[1750, 768]` 权重且无偏置，`<pad>` 行固定全零。每层先做 $T \times T$ 掩码自注意力（`build_self_attention_mask`，`decoder.py` 第 40–47 行，因果掩码与 padding 掩码按位或），再以 576 个图块为 K/V 做 $T \times 576$ 交叉注意力。自注意力加了空行保护：整行全被屏蔽时先不填 `-inf`，softmax 后把该行置 0，避免 NaN。

推理参数：beam 3，最多 50 步，屏蔽 `<pad>/<unk>/<bos>`，正文不足 5 个子词时屏蔽 `<eos>`。搜索时按累计对数概率留前 3 条，终局排序除以 $L^{0.6}$（$L$ 含 `<eos>`）。

---

## 四、9 轮和 15 轮训练

评测指标：BLEU@1–4、ROUGE-L、METEOR、CIDEr-D、SPICE，`PTBTokenizer` 分词，分值 ×100（单图 CIDEr-D 可超过 100）。选模看 CIDEr-D，平分依次看 BLEU@4、`val_loss`、较早轮次（`rank_epoch_results`），因为它降低高频套话的权重。

### 1. 9 轮对照（`baseline_ep9`）

先按 CPTR 默认周期跑了 9 轮（4,941 步，前 247 步线性预热到 `3e-5`，E8、E9 学习率减半至 `1.5e-5` 和 `7.5e-6`）。E7→E8→E9 的 CIDEr-D 是 49.87 → 54.53（+4.66）→ 58.17（+3.64），学习率降到四分之一后还在涨。判断是 9 轮不够，E8 开始衰减太早。

### 2. 15 轮主实验（`baseline_ep15`）

其余配置不变，改为 15 轮（8,235 步，前 412 步预热，E14、E15 减半学习率），纯 FP32 训练。单轮耗时 E1–E9 约 3.1 分钟，E10 以后 248–524 秒，原因未查明（明细见备查二）。同在第 9 轮，`baseline_ep15` 的 CIDEr-D 是 60.34，比 `baseline_ep9` 高 2.17。

![Food-500 Cap 验证集 15 轮 val_loss 与 CIDEr-D 曲线](figures/fig2_loss_vs_cider.png)

E10 之后：`val_loss` 在 E10 最低（3.4928），之后升到 3.6498。`best.pt` 按 `val_loss` 存，停在 E10（CIDEr-D 63.65）。我把 E1–E15 都做了生成评测（中途断过一次，用 `eval_resume.log` 缓存续上）：8 项指标全在 E13 最高，CIDEr-D 71.02，比 E10 高 7.37。

| 实验 / 轮次 | `train_loss` | `val_loss` | BLEU@4 | ROUGE-L | METEOR | CIDEr-D | SPICE | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 训练集共识基线 | — | — | 1.42 | 19.61 | 8.40 | 11.41 | 4.49 | 固定输出训练集 TF-IDF 中心句 |
| 零样本 BLIPDec | — | — | 2.61 | 20.33 | 8.71 | 13.62 | — | 原文表 4 |
| 开题参考线 | — | — | ≥2.61 | ≥20.33 | — | 20.00 | — | 开题目标 |
| `baseline_ep9` E9 | 3.2526 | 3.5326 | 6.86 | 30.80 | 13.15 | 58.17 | 17.33 | 9 轮最高 |
| `baseline_ep15` E10 | 3.0641 | **3.4928** | 7.08 | 31.00 | 13.94 | 63.65 | 18.59 | `val_loss` 最低（`best.pt`） |
| **`baseline_ep15` E13（基线）** | 2.6734 | 3.5602 | **7.62** | **31.50** | **14.61** | **71.02** | **19.08** | 8 项生成指标最高 |

> 注：训练集共识基线早期未套 `PTBTokenizer` 时测得 BLEU@4 / ROUGE-L / CIDEr-D 为 1.08 / 15.25 / 9.20；原文表 4 列名为 ROUGE 和 CIDEr。E14、E15 数据见备查二。

做了 2,000 次配对 Bootstrap（`stats_audit.json`）：E13 − E10 的 CIDEr-D 95% CI 是 `[+4.53, +10.35]`；E13 − E14 是 `+0.58`，`[-1.86, +3.20]`，分不出差别。E14、E15 的 `train_loss` 继续降到 2.3835，`val_loss` 升到 3.6498，生成分下降，开始过拟合了。

E10 到 E13 `val_loss` 涨、生成分也涨，我猜有两个原因：一是 `val_loss` 用 Teacher Forcing 算单步，推理是 beam search 连续生成，两者目标不同；二是带 0.1 平滑时目标词最优概率约 0.900057，模型对菜名超过这个值后损失反而升。第二条还没查（见第七节）。

---

## 五、解码参数和抽样结果

### 1. 解码参数对比（固定基线 E13）

| 解码配置 | 平均正文子词长 | BLEU@1 | BLEU@4 | ROUGE-L | METEOR | CIDEr-D | SPICE | 默认组 − 该组（CIDEr-D 95% CI） |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `greedy` | 17.42 | 36.10 | 7.22 | 31.53 | 14.44 | 67.35 | 18.30 | +3.66 `[+1.09, +6.25]` |
| `beam=3, α=0.0` | 16.43 | 34.03 | 7.22 | 31.27 | 14.27 | 69.77 | 19.02 | +1.24 `[+0.36, +2.07]` |
| **`beam=3, α=0.6`（默认）** | 17.31 | 35.60 | 7.62 | 31.50 | 14.61 | **71.02** | **19.08** | 基准 |
| `beam=3, α=1.0` | 18.48 | 37.22 | 7.92 | 31.53 | 14.92 | 70.69 | 18.89 | +0.33 `[-0.85, +1.55]` |

> 注：最右列差值按未舍入分数计算。

- `greedy` → `beam=3, α=0.6`：平均句长接近（17.42 vs 17.31），CIDEr-D +3.66，SPICE +0.78。
- `α=0.0`：平均句长缩到 16.43，CIDEr-D −1.24，猜是无长度惩罚时偏向短句。
- `α=1.0`：平均长到 18.48，BLEU@4（7.92）和 METEOR（14.92）更高；CIDEr-D 70.69，比 0.6 低 0.33，区间跨 0。先继续用 0.6。

### 2. 抽样结果和样本 #3

按种子 2026 抽了基线 E13 的 30 条看（`select_qualitative_samples`，`metrics.py` 第 317 行）：CIDEr-D 最高 10、随机 10、最低 10，明细在备查三。

| 抽样组（各 10 条） | CIDEr-D 均值 | SPICE 均值 | 主菜写对 | 跨语种近义 | 主菜偏或错 | 相邻同词重复 | 句内短语重复 |
|---|---:|---:|---:|---:|---:|---:|---:|
| top 10 | 573.11 | 59.80 | 10 | 0 | 0 | 0 | 0 |
| random 10 | 49.63 | 16.81 | 3 | 1 | 6 | 1 | 1 |
| bottom 10 | 0.01 | 13.43 | 3 | 0 | 7 | 0 | 2 |

几条典型例子：
- `#10170`（`ikan_goreng`）：参考句 `"A serve of ikan goreng prepared using deep fried fish"`，输出把 `serve` 换成 `plate`，单图 CIDEr-D 833.24。`#8958`（`fruit_curd`）把 `small bottle` 写成 `jar`、漏了 `light`。
- `#7992`（德语烤猪肘 `eisbein`）：输出 `"a large chunk of pork knuckle with a golden crispy skin served with some potato wedges and rosemary on the side"`。菜名写成英文 `pork knuckle`，脆皮、薯角、迷迭香也写到了；字面重合少，BLEU@4 0.00，CIDEr-D 27.63。
- `#63`（干鲍鱼 `abalone`）：输出 `"a bowl of an apple dumpling with a piece of dried dried dried seaweed and some french fries"`，把鲍鱼认成苹果团子，还连续输出三个 `dried`。
- 长参考句几例：`#18848`（`tonkotsu_ramen`）、`#12873`（`olivier_salad`）、`#8797`（`fried_chicken`）主菜名写对了，但参考句逐项列了七八种配料，模型只写大意，CIDEr-D 0.01–0.02。`#1817`（`bandeja_paisa`）认成 `currywurst`，句内出现两次 `beef`，CIDEr-D 0.00。

训练期固定样本记录（`capture_probe_snapshot`，`train.py` 第 302–356 行）一直追踪验证集 `#3`（丹麦菜 `aebleflaesk`，参考句 `"Some AEbleflaesk with light yellow apple puree topped with thin fried pork belly slices and a piece of rye bread underneath."`），保存每轮生成句和最后一层 12 头平均交叉注意力热图到 `probe_trace.json`。

![验证样本 #3（aebleflaesk）交叉注意力热图](figures/fig3_probe_attention.png)

`#3` 各轮记录（图 3）：
- E0：全是子词复读，第 1 步 `24 × 24` 网格最大权重 0.0223，注意力熵 5.82。
- E3：复读消失，开始写出面包片。
- E13：输出 `"on the wooden table there is a piece of butter cake with a few small pieces of bread on top and some green onions on the bottom"`，把苹果泥认成 `butter cake`，漏了培根，生成 `bread` 时最大权重格 `(10, 4)`=0.0368。
- E15：输出 `"on the square plate is a piece of bread with red bacon on top"`，生成 `bacon` 时权重最大的格是 `(13, 15)`=0.0485，位置在红肉片上。这张图 E15 比 E13 好，选模还是看全验证集。

---

## 六、四个工程问题

### 1. 束搜索 KV Cache

现象：第一版 Beam Search 推理慢，576 个图像块特征在 50 步里不变，但 4 层跨模态 K/V 线性投影和自注意力历史每步都在重算。
改法：在 `decoder.py`（第 259–297、372–374、471–562 行）加两级缓存。循环前 `prepare_cache` 一次算完 4 层图像跨模态 `(K, V)`（FP32 下单图 13.5 MiB，`batch_size=32` 占 432 MiB）；`decode_step` 每次只喂最新 1 个 token。束裁剪重排时，`select_kv_cache` 按 `parent_idx` 对 `self_kv` 做 `index_select`，防止历史串到别的候选上，跨模态缓存按 `owner_idx` 对齐。
结果：FP64 下开关缓存逐步得分最大差 `2.776e-16`。5090 上 128 张验证图（batch 32，beam 3）两种方式生成结果一致，端到端 7.155s → 5.963s（1.20×），大头在 ViT。单独在 MPS 上测解码 20 步：236.89ms → 123.81ms（1.91×）。之后默认开缓存。

### 2. PyTorch 标签平滑往 `<pad>` 列分概率

现象：`F.cross_entropy(..., ignore_index=0, label_smoothing=0.1)` 只忽略目标为 `<pad>` 的行，正常行里第 0 列（`<pad>`）仍参与 `log_softmax` 分母；加上输入输出权重共享且 `<pad>` 向量全零，第 0 列 logit 恒为 0，并分走 `0.1 / 1750` 的平滑质量。
改法：在 `train.py`（第 52–69 行）写 `label_smoothed_cross_entropy`，算 `log_softmax` 前把第 0 列置 `-inf`，把 0.1 平滑质量只分给其余 1,749 个词。
结果：固定张量上和 FP64 手算一致，和 PyTorch 内置平滑差 0.0266。15 轮都用手写版；内置版没重训对照。

### 3. 按有效子词数归一的梯度累积

现象：微批各自求均值再除以步数时，短句微批里单个词的梯度权重会偏大。
改法：`train_step`（`train.py` 第 150–155、178–204 行）先统计整批 32 条的有效目标子词总数 $N_{\text{total}}$，`split_micro_batches` 顺手裁掉微批右侧全 `<pad>` 列，各微批算 `loss_sum / N_total` 再反传。
结果：FP64、关 Dropout 对比“4 条一次反传”和“2+2 累积”，更新后参数差在 `1e-14` 量级。任务一 batch 32 直接放得下（5090 峰值 18.17 GB），`grad_accum_steps=1`；任务二长序列再开 4。

### 4. Mac arm64 上跑 SPICE 崩溃

Mac 上 SPICE 的三个问题：
1. `/usr/bin/java` 是空壳，`which java` 能找到但执行报错。在 `metrics.py` 的 `ensure_java_on_path`（第 31–56 行）加真实执行检测，自动查找 `~/.local/jdk-11/bin` 和 Homebrew `openjdk@11`。
2. `pycocoevalcap` 原版下载 Stanford CoreNLP 的脚本链接 404。写 `ensure_spice_models`（第 68–93 行）从 Maven Central 拉取 `stanford-corenlp-3.6.0.jar` 和 `stanford-corenlp-3.6.0-models.jar` 到 `~/.cache/foodlens/spice-lib`。
3. 包齐后 SPICE 仍崩，报错栈指向 `lmdbjni`（原包装器传了 `-cache`，老 JNI 库不支持 macOS arm64）。在 `_compute_spice_score`（第 172–210 行）直接用临时目录调 `java -jar -Xmx8G spice-1.0.jar <in> -out <out> -subset -silent`，去掉 `-cache` 走内存模式；同时在 METEOR 的 `finally` 块（第 247–260 行）补 `terminate()` 和 `wait()` 清理子进程。

改完 Mac 和 WSL2 都能跑完 8 项指标。

---

## 七、待办

1. 处理重复词：
   - 现象：`#63` 连出三个 `dried`，`#16731` 出现两次 `sliced onions`。
   - 现有代码：`decoder.py` 里有 `no_repeat_ngram_size`，还没透到 `config.py` 命令行参数；另外 `no_repeat_ngram_size=3` 只能拦三元组第二次出现，拦不住首次三连同词。
   - 下一步：补相邻同词去重，直接用基线 E13 跑 `no_repeat_ngram_size = 0 / 3 / 4` 验证集对比，看是否误伤合法叠词菜名或拉低 CIDEr-D。
   - 对照：把结果和队友的 ResNet-50 + GRU（共用同一份 `split.json` 和 `tokenizer.json`）放到同表对比。
2. 查 E10 和 E13 的无平滑 NLL：拿 `epoch_10.pt` 和 `epoch_13.pt` 在验证集跑一遍前向，看去平滑 NLL 和目标词预测概率分布，核对第四节关于 0.900057 的猜测。
3. 细粒度菜名错误（试 SCST）：随机 10 条错 6 条。下一步从基线 E13 试 SCST 微调，IDF 固定用 17,594 条训练句计算（不按单批参考句现场算），看菜名准确率变化。
4. 任务二迁移与多模态评审：任务二输出原料列表和五项营养数值 JSON，序列上限扩到 420。复用基线 E13 的 ViT 权重，开 `grad_accum_steps=4`（微批 8），与 LoRA 微调 Qwen2.5-VL-3B 同口径比 JSON 合法率、原料 F1 和数值 MSE；另接多模态评委模型与 100 条人工盲审算等级相关系数。
5. 最后测一次测试集：`evaluate_checkpoint` 要传测试集 dataset 和 `allow_test_seal_break=True`。

---

## 备查

### 备查一：15 轮主实验超参数与测试备忘

| 类别 | 配置项 | 取值 | 说明 |
|---|---|---|---|
| 数据与分词 | `image_size / patch_size` | `384 / 16` | 双三次抗锯齿缩放，均值和标准差 `(0.5, 0.5, 0.5)` |
| 数据与分词 | `train_crop_scale / hflip_prob` | `(0.8, 1.0) / 0.5` | 宽高比 `3/4` 到 `4/3` |
| 数据与分词 | `vocab_size / max_caption_tokens` | `1,750 / 43` | WordPiece，`min_freq=2`，仅训练集过滤 >43 |
| 编码器 | `enc_num_layers / enc_num_heads / embed_dim` | `12 / 12 / 768` | FFN 3072，`eps=1e-6`，Dropout `0.0`，出口去 `[CLS]` |
| 解码器 | `dec_num_layers / dec_num_heads / dec_ffn_dim` | `4 / 12 / 3072` | Pre-Norm，`eps=1e-5`，Dropout `0.1`，共享词嵌入与输出层 |
| 优化器 | `optimizer / enc_lr / dec_lr` | `AdamW / 3e-5 / 3e-5` | `betas=(0.9, 0.999)`，`weight_decay=0.01`（Norm/bias/嵌入免除） |
| 训练步数 | `epochs / batch_size / grad_accum_steps` | `15 / 32 / 1` | 纯 FP32，549 步/轮，共 8,235 步，前 412 步线性预热 |
| 衰减与正则 | `lr_decay_epochs / lr_decay_factor` | `(14, 15) / 0.5` | 梯度裁剪 `1.0`，去 `<pad>` 列标签平滑 `0.1` |
| 推理 | `decode_strategy / beam_size / length_penalty_alpha` | `beam / 3 / 0.6` | 最短正文 5，最多 50 步，`no_repeat_ngram_size=0`，`use_cache=True` |

测试入口：`pytest -v tests/`（63 项，含一项 AST 检查，禁止调用 `nn.Transformer`、`nn.MultiheadAttention`、`F.scaled_dot_product_attention`）。

### 备查二：全轮次得分表

#### 1. `baseline_ep15`（验证集 1,976 张，原始分 × 100）

| 轮次 | 累计步数 | 学习率 | `train_loss` | `val_loss` | BLEU@1 | BLEU@2 | BLEU@3 | BLEU@4 | ROUGE-L | METEOR | CIDEr-D | SPICE | 耗时（秒） |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E0 | 0 | — | — | 7.7017 | — | — | — | — | — | — | — | — | — |
| E1 | 549 | 3.0e-5 | 5.8453 | 5.0292 | 23.02 | 10.26 | 5.02 | 2.19 | 20.27 | 7.03 | 9.27 | 7.50 | 189.1 |
| E2 | 1,098 | 3.0e-5 | 4.7793 | 4.4861 | 28.50 | 13.59 | 6.92 | 3.56 | 24.66 | 9.50 | 19.23 | 10.05 | 188.3 |
| E3 | 1,647 | 3.0e-5 | 4.3772 | 4.1581 | 28.71 | 14.09 | 7.27 | 3.64 | 26.24 | 10.30 | 25.11 | 11.76 | 188.6 |
| E4 | 2,196 | 3.0e-5 | 4.0593 | 3.9065 | 28.74 | 14.63 | 7.94 | 4.18 | 27.06 | 10.76 | 30.95 | 12.84 | 188.4 |
| E5 | 2,745 | 3.0e-5 | 3.8207 | 3.7621 | 31.12 | 16.45 | 9.34 | 5.29 | 28.14 | 11.43 | 37.35 | 14.24 | 187.9 |
| E6 | 3,294 | 3.0e-5 | 3.6339 | 3.6531 | 30.81 | 16.31 | 9.41 | 5.38 | 28.47 | 11.88 | 43.25 | 15.01 | 188.6 |
| E7 | 3,843 | 3.0e-5 | 3.4783 | 3.5904 | 31.62 | 17.42 | 10.32 | 6.13 | 29.68 | 12.42 | 50.15 | 16.13 | 187.5 |
| E8 | 4,392 | 3.0e-5 | 3.3346 | 3.5320 | 31.35 | 17.56 | 10.54 | 6.39 | 30.35 | 12.88 | 55.94 | 17.64 | 186.0 |
| E9 | 4,941 | 3.0e-5 | 3.1951 | 3.5108 | 32.43 | 18.20 | 11.02 | 6.69 | 30.60 | 13.28 | 60.34 | 17.89 | 190.2 |
| E10 | 5,490 | 3.0e-5 | 3.0641 | **3.4928** | 33.82 | 19.17 | 11.68 | 7.08 | 31.00 | 13.94 | 63.65 | 18.59 | 518.5 |
| E11 | 6,039 | 3.0e-5 | 2.9288 | 3.5101 | 34.52 | 19.63 | 11.86 | 7.19 | 31.36 | 14.18 | 66.94 | 19.01 | 523.5 |
| E12 | 6,588 | 3.0e-5 | 2.7977 | 3.5325 | 34.23 | 19.52 | 11.86 | 7.31 | 31.26 | 14.15 | 67.89 | 19.02 | 292.3 |
| **E13** | 7,137 | 3.0e-5 | 2.6734 | 3.5602 | **35.60** | **20.11** | **12.24** | **7.62** | **31.50** | **14.61** | **71.02** | **19.08** | 332.9 |
| E14 | 7,686 | 1.5e-5 | 2.5002 | 3.6096 | 35.26 | 20.00 | 12.13 | 7.42 | 31.42 | 14.50 | 70.44 | 19.01 | 248.1 |
| E15 | 8,235 | 7.5e-6 | 2.3835 | 3.6498 | 34.37 | 19.34 | 11.62 | 7.07 | 31.04 | 14.31 | 69.11 | 18.88 | 250.0 |

#### 2. `baseline_ep9`（4,941 步，预热 247 步，E8、E9 衰减）

| 轮次 | 学习率 | `train_loss` | `val_loss` | BLEU@1 | BLEU@2 | BLEU@3 | BLEU@4 | ROUGE-L | METEOR | CIDEr-D | SPICE |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| E1 | 3.0e-5 | 5.6953 | 4.9296 | 25.93 | 11.66 | 5.60 | 2.52 | 22.67 | 7.95 | 11.09 | 7.93 |
| E2 | 3.0e-5 | 4.7082 | 4.4379 | 29.19 | 14.24 | 7.44 | 3.68 | 24.88 | 9.64 | 19.84 | 10.48 |
| E3 | 3.0e-5 | 4.3438 | 4.1566 | 28.43 | 14.01 | 7.39 | 3.76 | 26.09 | 10.16 | 24.30 | 11.49 |
| E4 | 3.0e-5 | 4.0808 | 3.9349 | 29.59 | 15.35 | 8.38 | 4.43 | 27.09 | 10.80 | 31.98 | 12.78 |
| E5 | 3.0e-5 | 3.8513 | 3.7876 | 31.16 | 16.53 | 9.39 | 5.39 | 28.32 | 11.51 | 37.63 | 13.86 |
| E6 | 3.0e-5 | 3.6705 | 3.6596 | 30.62 | 16.55 | 9.59 | 5.47 | 28.81 | 11.92 | 43.48 | 15.15 |
| E7 | 3.0e-5 | 3.5068 | 3.5987 | 31.69 | 17.39 | 10.14 | 5.93 | 29.50 | 12.34 | 49.87 | 15.77 |
| E8 | 1.5e-5 | 3.3487 | 3.5531 | 30.97 | 17.34 | 10.40 | 6.36 | 30.24 | 12.65 | 54.53 | 16.90 |
| **E9** | 7.5e-6 | 3.2526 | 3.5326 | 32.69 | 18.40 | 11.19 | 6.86 | 30.80 | 13.15 | **58.17** | 17.33 |

备忘：评测 JSON 里 `git.dirty=true`，因为训练机上有几个临时统计脚本没提交。权重每个约 500 MB，在 5090 机器上；每轮 `predictions.jsonl` 存在 `frozen_raw_data/`。

### 备查三：基线 E13 的 30 条抽样记录

来自 `qualitative_samples.json`（种子 2026）。

| 组别 | 编号 | 类别 | CIDEr-D | SPICE | 主菜 | 漏写 | 多写 / 替换 | 复读 |
|---|---:|---|---:|---:|---|---|---|---|
| top | 10170 | `ikan_goreng` | 833.24 | 62.50 | 对 | — | `serve`→`plate` | 无 |
| top | 13395 | `pasta_al_pomodoro` | 611.27 | 55.56 | 对 | `green spices` | `parsley leaves` | 无 |
| top | 8958 | `fruit_curd` | 595.36 | 21.05 | 对 | `light / small` | `bottle`→`jar` | 无 |
| top | 14031 | `pizza_pugliese` | 579.93 | 58.82 | 对 | `shredded onions` | `cheese` | 无 |
| top | 17628 | `strawberry_ice_cream` | 577.42 | 84.21 | 对 | `white` | 复数 `strawberries` | 无 |
| top | 723 | `applesauce_cake` | 532.49 | 76.19 | 对 | `embedded` | `on the top` | 无 |
| top | 6538 | `corn_tortilla` | 521.80 | 60.00 | 对 | `yellow / round` | `light brown` | 无 |
| top | 14251 | `pork_knuckles_and_ginger_stew` | 503.26 | 69.57 | 对 | 带骨修饰 | `a lot of meat` | 无 |
| top | 14149 | `pommes_dauphine` | 490.20 | 66.67 | 对 | `big` | `golden surface` | 无 |
| top | 18312 | `tabbouleh` | 486.17 | 43.48 | 对 | `bulgur wheat` | — | 无 |
| random | 17195 | `spinach_soup` | 129.51 | 35.71 | 对 | 褐色汤底、猪肉丝 | 清汤、鸡蛋 | 无 |
| random | 1460 | `bacon_sandwich` | 107.19 | 9.09 | 对 | 番茄片、沙拉酱 | 煎蛋、木板 | 无 |
| random | 1467 | `bacon_sandwich` | 58.59 | 16.00 | 偏 | 煎蛋卷、水果 | `denver sandwich` | 无 |
| random | 7992 | `eisbein` | 27.63 | 8.00 | 近义 | `brown gravy` | `pork knuckle` | 无 |
| random | 63 | `abalone` | 39.65 | 18.18 | 错 | 干鲍、海参、扇贝 | 苹果团子、海苔、薯条 | `dried` ×3 |
| random | 2573 | `blackberry_pie` | 80.23 | 26.67 | 对 | 树莓、奶油、巧克力 | `blueberries` | `blueberries` ×2 |
| random | 14550 | `pot_roast` | 2.93 | 8.33 | 错 | 炖牛肉、方碗 | 猪脚姜炖菜 | 无 |
| random | 957 | `avocado_bread` | 42.61 | 30.77 | 错 | 牛油果面包 | `tostadas` | 无 |
| random | 4241 | `cassoulet` | 7.66 | 15.38 | 错 | 白芸豆炖猪肉 | `brown stew chicken` | 无 |
| random | 19582 | `whitebait` | 0.28 | 0.00 | 错 | 炸银鱼桶 | 炸茄子、白酱碗 | 无 |
| bottom | 1817 | `bandeja_paisa` | 0.00 | 16.67 | 错 | 米饭、红豆、`arepa`、牛油果 | `currywurst` | `beef` ×2 |
| bottom | 11926 | `mi_quang` | 0.00 | 5.13 | 错 | 广南面、鱼饼、虾 | 猎人炖鸡、炸豆腐 | 无 |
| bottom | 13471 | `pasteis_de_bacalhau` | 0.00 | 0.00 | 错 | 马介休球 | `crab cakes` | 无 |
| bottom | 3446 | `butadon` | 0.00 | 11.54 | 错 | 日式猪肉盖饭 | `kakuni`、牛肉片 | 无 |
| bottom | 4163 | `carrot_salad` | 0.00 | 15.38 | 错 | 胡萝卜沙拉 | `succotash` | 无 |
| bottom | 8797 | `fried_chicken` | 0.01 | 30.77 | 对 | 三格酱料与芝麻 | 笼统韩式炸鸡盒 | 无 |
| bottom | 18848 | `tonkotsu_ramen` | 0.01 | 13.95 | 对 | 鱼饼、五花肉、海苔 | `white meat`、生菜 | 无 |
| bottom | 12873 | `olivier_salad` | 0.02 | 24.24 | 对 | 玉米、黄瓜、银叉（原拼 `oliveier`） | `green beans` | 无 |
| bottom | 16731 | `sicilian_orange_salad` | 0.02 | 16.67 | 错 | 甜橙沙拉、薄荷叶 | `ceviche` | `sliced onions` ×2 |
| bottom | 16407 | `sesame_chicken` | 0.02 | 0.00 | 错 | 芝麻炸鸡、米饭 | `mongolian beef` | 无 |

### 备查四：代码位置索引

| 文件 | 函数 / 类 | 行号 | 用途 |
|---|---|---|---|
| `data.py` | `normalize_category` | 32 | 类名转小写、去空白 |
| `data.py` | `load_image` / `image_content_hash` | 122–133 | EXIF 纠偏读图与原始字节 SHA-256 |
| `data.py` | `split_records` | 184–247 | 去 126 条跨集重复、14 组锁训练、按类 10% 抽验证 |
| `data.py` | `filter_long_captions` | 390 | 训练集过滤正文 >43 子词 |
| `encoder.py` | `PatchEmbedding` / `MultiHeadSelfAttention` | 18, 52–81 | 16×16 切块与 12 头自注意力 |
| `encoder.py` | `ViTEncoder.forward` / `convert_timm_state_dict` | 172–181, 245 | 去 `[CLS]` 输出 576 块、`timm` 权重拆解 |
| `decoder.py` | `build_self_attention_mask` | 40–47 | 因果掩码与 padding 掩码合并 |
| `decoder.py` | `prepare_cache` / `select_kv_cache` / `beam_search_decode` | 259–297, 372–374, 471–562 | 跨模态预投影、束重排缓存与束搜索 |
| `train.py` | `label_smoothed_cross_entropy` | 52–69 | 排除 `<pad>` 列的标签平滑 |
| `train.py` | `train_step` / `split_micro_batches` | 150–155, 178–204 | 按整批有效子词归一的梯度累积 |
| `train.py` | `capture_probe_snapshot` | 302–356 | 固定样本 `#3` 生成与交叉注意力热图记录 |
| `metrics.py` | `ensure_java_on_path` / `ensure_spice_models` / `_compute_spice_score` | 31–56, 68–93, 172–210 | 本地 JDK 11 寻路、Maven 拉包与 SPICE 去 `-cache` 运行 |
| `metrics.py` | `rank_epoch_results` / `select_qualitative_samples` / `evaluate_checkpoint` | 299–314, 317, 591–645 | 选模排序、30 条抽样与验证/测试评测入口 |
