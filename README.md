# FoodLens 任务一（ViT-B/16 + 4 层 Transformer 解码器）

基于手写 ViT-B/16 视觉编码器与 4 层 Pre-Norm Transformer 解码器的美食图像英文描述生成实现（Food-500 Cap 数据集，125,243,136 参数）。

## 目录内容

- `config.py` / `data.py` / `encoder.py` / `decoder.py` / `train.py` / `infer.py` / `metrics.py` / `main.py`：完整可运行源码（含简明中文注释，不调用 `nn.Transformer`、`nn.MultiheadAttention`、`F.scaled_dot_product_attention`）。
- `artifacts/`：切分与词表文件（`split.json` 为 494 类分层切分与 126 条跨集重复图记录；`tokenizer.json` 为 1,750 词 WordPiece 词表）。
- `frozen_raw_data/`：完整实验原始记录。
  - `baseline_ep15/`：15 轮主实验训练日志 `train.log`、评测总表 `eval/all_epochs_eval.json`、统计检验 `eval/stats_audit.json`、共识基线 `eval/consensus_baseline.json`、4 组解码消融 `eval/ablations/`、E1–E15 逐轮预测原句 `predictions.jsonl` 与 30 条抽样 `qualitative_samples.json`，以及样本 `#3` 逐轮注意力追踪 `probe_trace.json`。
  - `baseline_ep9/`：9 轮对照实验训练日志、评测总表与逐轮预测原句。
- `FoodLens任务一_自述实验日志.md`：从数据清洗、模型实现、训练选模、解码对比到工程排错的完整实验日志。
- `figures/`：架构图、15 轮曲线图、样本 `#3` 注意力热图、消融柱状图及 E9–E15 交互雷达图（`fig5_rpg_radar_e9_e15.html`）。

## 验证集主要结果（1,976 张，统一 `PTBTokenizer`，分值 ×100）

| 模型 / 配置 | `val_loss` | `BLEU@1` | `BLEU@4` | `ROUGE-L` | `METEOR` | `CIDEr-D` | `SPICE` |
|---|---:|---:|---:|---:|---:|---:|---:|
| 训练集共识基线 | — | 25.92 | 1.42 | 19.61 | 8.40 | 11.41 | 4.49 |
| `baseline_ep9` E9（`epoch_09.pt`） | 3.5326 | 32.69 | 6.86 | 30.80 | 13.15 | 58.17 | 17.33 |
| `baseline_ep15` E10（`epoch_10.pt`） | **3.4928** | 33.82 | 7.08 | 31.00 | 13.94 | 63.65 | 18.59 |
| **`baseline_ep15` E13（`epoch_13.pt`，默认 `beam=3, α=0.6`）** | 3.5602 | 35.60 | 7.62 | 31.50 | 14.61 | **71.02** | **19.08** |
| `epoch_13.pt` + `greedy` | 3.5602 | 36.10 | 7.22 | 31.53 | 14.44 | 67.35 | 18.30 |
| `epoch_13.pt` + `beam=3, α=0.0` | 3.5602 | 34.03 | 7.22 | 31.27 | 14.27 | 69.77 | 19.02 |
| `epoch_13.pt` + `beam=3, α=1.0` | 3.5602 | **37.22** | **7.92** | **31.53** | **14.92** | 70.69 | 18.89 |

## 运行与复现

### 1. 安装依赖

需要 Python 3.12+ 与 OpenJDK 11（SPICE / METEOR 评测依赖 Java）：

```bash
pip install torch torchvision timm tokenizers datasets pillow pycocoevalcap
```

### 2. 直接基于冻结预测文件复算基线 E13 全套 8 项指标（无需 `.pt` 权重）

```bash
python -c '
import json, metrics
rows = [json.loads(line) for line in open("frozen_raw_data/baseline_ep15/eval/epoch_13/predictions.jsonl")]
refs = {r["index"]: r["ground_truth"] for r in rows}
preds = {r["index"]: r["prediction"] for r in rows}
print(metrics.evaluate_captions(refs, preds, use_ptb=True)["scaled_scores"])
'
```

### 3. 训练 15 轮主实验（纯 FP32，随机种子 2026）

```bash
python main.py train --device cuda --num-workers 8 --epochs 15 --lr-decay-epochs 14 15 --output-dir runs/baseline_ep15
```

### 4. 加载权重做验证集评测或单图推理

基线权重 `epoch_13.pt`（约 500 MB）因体积较大暂未上传至本分支，如需权重文件可联系获取；复核全部 8 项指标可直接用上方第 2 条命令读取 `frozen_raw_data/baseline_ep15/eval/epoch_13/predictions.jsonl` 离线重算。

```bash
# 验证集全量评测
python main.py eval --checkpoint runs/baseline_ep15/epoch_13.pt --split val --device cuda --eval-out runs/baseline_ep15/eval/epoch_13

# 单张图片推理
python main.py infer --checkpoint runs/baseline_ep15/epoch_13.pt --images /path/to/food.jpg --device cuda
```
