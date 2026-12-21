# FoodLens 选做一 · 验证记录

2026-12-21。训练机为 RTX 5090 D v2 24 GB。全部评分使用验证集，官方测试集保留。工程问题与处理证据见[问题日志](../工程日志/issues_grpo.md)。

## 运行与复查

训练机 WSL 的实验根目录为 ~/foodlens-grpo，基线位于同级 nndl-foodlens-vit 目录。运行时激活 ~/foodlens-env，设置 PYTHONPATH 为实验目录下的 dep，PATH 包含 ~/.local/jdk-11/bin，关闭 TOKENIZERS_PARALLELISM。依赖为 PyTorch 2.15.0+cu132、torchvision 0.29.2、pyarrow 27.0.0、tokenizers 0.22.2、pycocoevalcap 1.2、OpenJDK 11。parquet 目录为七份原 train 分片。按顺序执行以下命令。

```bash
python -m grpo.run probe
python -m grpo.run E2 --pilot
python -m grpo.run E1a
python -m grpo.run E1b
python -m grpo.run E2
python -m grpo.audit runs/grpo/full
python -m grpo.classify
python -m grpo.diagnose
python -m grpo.export
```

已有完整训练状态时，训练命令从最后保存的样本位置继续，已完成一轮则只重新评测。全新实验指定另外的 --output 路径。运行结果保存在 runs/grpo/full 下，各组 state.pt 含训练参数、优化器和随机状态，model.pt 可用于原有推理入口。分类头包含在 E2 的训练状态中。完整采样句、奖励与各步数值位于各组 batches 目录。原始日志、逐图预测与评分摘要另在本目录留存。

## 人工验收

100 张图片各对应四句匿名描述。只向评审提供本机的盲评压缩包。先记录可辨认配菜总数，再读描述。每张图片的排名允许并列。图像不清楚时可标未知。统计主菜、虚构、配菜、语言与配对偏好。盲评前勿查看对照映射。实际打分由人工完成。

从仓库根目录执行以下命令可复查自动分数，第二行在本机已保留配对映射且收到填写后的表格时执行。

```bash
python -m grpo.review --base results_grpo/E0
python -m grpo.review --base results_grpo/E0 --ratings results_grpo/blind/盲评.csv
```

从新环境重建盲评包时，在第一行末尾增加 --parquet 和七份原 train 分片所在目录。抽样清单和匿名排序种子固定。对已有目录拒绝覆盖，避免丢失人工答案。

## 数据说明

- [自动评测与配对区间](summary.json)使用 2,000 次同图重采样。置信区间只反映验证图抽样，不包含不同训练种子的波动。
- [完整批次审计](audit.json)检查索引、候选数量、更新次数与数值。no_positive 包括全负、全中性及负分与中性混合的组，不与其余分类相加。
- [分类头输出](E2/classifier.json)保存前五个类别和描述字面命中情况。
- [推理权重校验值](model_hashes.json)用于核对导出的三个模型。
- 训练日志中 updates 每行依次为含 KL 的策略损失、分类交叉熵、有效词元平均 KL 估计、裁剪前梯度范数、当前与采样时对数概率平均绝对差。

## 正式对照结果

全部使用束宽 3，禁重关闭。标准菜名按完整词序列核对，不包含别名。重复指同一句中出现相同的连续三词片段。

| 配置 | CIDEr-D | BLEU@4 | METEOR | SPICE | 标准名命中 | 重复句数 |
|---|---:|---:|---:|---:|---:|---:|
| E0 第 13 轮 | 71.02 | 7.62 | 14.61 | 19.08 | 817 | 166 |
| E1a 单项奖励 | 78.53 | 8.77 | 15.56 | 20.08 | 796 | 513 |
| E1b 加主菜规则 | 72.31 | 7.23 | 14.72 | 19.38 | 911 | 379 |
| E2 加辅助分类 | 73.19 | 7.88 | 14.95 | 19.72 | 926 | 519 |

E1a 相对 E0 的 CIDEr-D 差为 +7.52，配对 95% 区间为 [+4.60, +10.51]，同时少命中 21 条标准菜名。E1b 相对 E1a 新增 203 条、失去 88 条字面命中，净增 115 条。CIDEr-D 下降 6.23。E2 相对 E1b 净增 15 条命中，CIDEr-D 增加 0.89，区间为 [−1.41, +3.39]，没有足够证据表明分类头提高了这一指标。

三组均满足 CIDEr-D 降幅不超过 2 分的条件。人工事实准确性尚未验收，保留 E0。不能从字面命中推断主菜识别正确率，不能将参考句未写的内容一概判为虚构。E0 与三组新模型的比较包括额外训练的影响。

[独立诊断](diagnostics.json)使用验证集另测三词元和四词元禁重。三词元禁重的 E1a 得 80.08，E2 得 75.79、标准菜名命中 928 条。四组均未检出重复三词片段，仍有相邻同词。该诊断不替代上表的原始对照。

## 第二轮等步数对照

老师的题目说明第 58 页要求强化学习优化指定指标或综合奖励并与交叉熵比较，未指定 SCST。开题中的 SCST 已按确认后的等步数设计执行，见[决策 D13](../工程日志/decisions_grpo.md)。未使用官方测试集。

| 模型 | CIDEr-D | BLEU@4 | METEOR | SPICE | 标准名命中 | 三词重复 | 相邻同词 |
|---|---:|---:|---:|---:|---:|---:|---:|
| E3 继续交叉熵 | 71.18 | 7.53 | 14.96 | 19.34 | 842 | 193 | 93 |
| E4 SCST | 67.26 | 7.40 | 13.81 | 18.04 | 779 | 336 | 22 |
| E5 80% GRPO 加 20% 交叉熵 | 73.39 | 7.80 | 14.99 | 19.74 | 878 | 231 | 86 |
| E6 在 E5 上加 0.1 倍分类损失 | 74.23 | 8.05 | 15.05 | 20.03 | 889 | 213 | 105 |

按验证图配对重采样 2,000 次，E6 对 E3 的 CIDEr-D 差 +3.05，95% 区间 [+0.76,+5.38]。E6 对 E4 差 +6.97，区间 [+4.25,+9.79]。E6 对 E5 差 +0.83，区间 [−1.50,+3.04]。E1a 对 E3 差 +7.35，区间 [+4.50,+10.40]。同一训练种子下，E1a 文本指标占优，E6 比 E1a 多命中 93 条标准名且少 300 条三词重复，相邻同词则多 73 条。保留多维指标，不仅按分数选择。E4 未通过预设分数条件，其他方案仍需人工验收。

[训练审计](audit_second.json)核对七次新增训练的顺序和更新次数。E3 无采样，E4 的 positive、negative、tie 以每次更新中的图像为单位，另外五组按每张图的八条菜名奖励统计。第二轮日志 updates 第六列是逐词交叉熵，无对应损失时记 0。训练入口版本 921bde4。模型在训练机 ~/foodlens-grpo/second/runs/grpo/full 各组目录，见[推理权重校验值](model_hashes_second.json)。

从训练机 second 目录运行，使用上一层的 dep 依赖。下列命令复核已有结果。训练状态已完整时跳过更新并重新评测。

```bash
for m in E3 E4 E5 E6; do
  python -m grpo.run "$m" --base ../../nndl-foodlens-vit/runs/baseline_ep15 --root ../parquet
done
python -m grpo.audit ../runs/grpo/full runs/grpo/full
python -m grpo.export --base ../../nndl-foodlens-vit/runs/baseline_ep15/epoch_13.pt --modes E3 E4 E5 E6
```

第二轮盲评及计分使用原命令追加 --second，输入文件为 blind_second/盲评.csv。两轮映射和评分结果独立。两个盲评包的排序只在各自包内有效。

## 最终候选盲评

沿用 selection.json 的 100 张图。E0 为基线，E6 和 E1a 分别作为综合及传统指标候选。匿名位置按种子 20261223 平衡随机分配，排名只在同图内比较。计分时沿用原有方法，增加 --finalists 参数。解盲映射在本地 key_finalists.json。主菜和虚构项目需要真人确认。

```bash
python -m grpo.review --base results_grpo/E0 --finalists --ratings results_grpo/blind_finalists/盲评.csv
```
