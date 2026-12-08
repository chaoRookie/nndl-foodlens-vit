> [!WARNING]
> **【提交代码作业前需删除】** 本文件属于 `工程日志/`，专门记录任务二在数据体检、模型构建、训练调试与评测过程中**真实发现的问题、排查发现链与最终解决办法**，供课程设计报告与答辩 PPT 使用；打包提交纯代码压缩包前请一并删除整个 `工程日志/` 目录。

# FoodLens 任务二 · 工程日志 / 问题排查与解决（issues_task2）

> [!NOTE]
> **记录原则**：按时间顺序编号（`T2-ISSUE-01`、`T2-ISSUE-02`……），只记录在本机真实数据与真实命令中查证过的现象、数字与样本 ID，完整保留「**最初现象 → 排查发现过程 → 根本原因 → 最终解决 → 验证结果**」，绝不编造或事后补写未经验证的解释。

---

## 双人独立数据体检发现链总览（2026-12-07）

在编写任务二任何一行代码之前，我们对教学云平台下发的 `nutrition5k-student-v1` 全量 **3,258 条标注与 3,258 张图像** 执行了两轮独立只读体检：① 派派完成基础 schema、词表兼容性、分项总重差异与数值分布全扫；② 独立派出 Codex（`gpt-6.2-sol`，`reasoningEffort: high`）完成 7 项深度复检（含全部 5,305,653 个无序图像对感知哈希与目视复核、Atwater 能量审计、分布偏移 KS 检验与像素质量检查）。所有发现全部回流驱动了 T2-M0 架构设计：

```
+----------------- [ 任务二双人独立体检发现链（3,258 样本） ] ------------------+
|                                                                               |
| 1  第一步：基础完整性全扫（派派初检）                                         |
|    零坏图零缺失；查出 53.9% 分项之和不等于总重、1 条                          |
|    3,051g 极值、词表缺 11 字符                                                |
| │                                                                             |
| 2  第二步：530 万图像对近重复筛查（GPT 6.2 Sol）                              |
|    完全重复为 0；感知哈希与目视复核查出 6                                     |
|    对跨划分高相似图像（含 1 对标注冲突）                                      |
| │                                                                             |
| 3  第三步：营养学与物理一致性审计（GPT 6.2 Sol）                              |
|    183 道 fish 100% 偏离 4P+9F+4C（中位 +86.8 kcal，相关                      |
|    0.9843）；9 条超 100% 覆盖                                                 |
| │                                                                             |
| 4  第四步：分布偏移、词表外与拍摄质量（GPT 6.2 Sol）                          |
|    val 更重更复杂（KS 0.141-0.206）；val/test 含 5/3 种                       |
|    OOV 食材；34 图含边带                                                      |
| │                                                                             |
| 5  第五步：全部回流驱动架构与评测契约（M0 定稿）                              |
|    不设求和与能量硬约束、训练过滤极端样本留档、纳入分层切片与跨划分敏感性对照 |
|                                                                               |
+-------------------------------------------------------------------------------+
```

---

## T2-ISSUE-01 · 2026-12-07｜53.9% 样本分项重量之和不等于整盘总重，且 9 条样本可见之和略超 100%

- **最初现象**：首轮全量扫描 3,258 条任务二标注时，核对每道菜的 `sum(items[].weight_g)` 与顶层 `total_weight_g`，发现差值大于 0.5g 的样本多达 **1,755 条（53.9%）**，中位差 1.8g、P95 差 71.0g、最大差达 **714.9g**。
- **排查发现过程**：
  1. 派派初检查看 `metadata.visible_item_mass_coverage`（可见食材质量覆盖率），最低值低至 `0.0744`（如 `train dish_1564503219` 可见 `items` 仅列 `bacon 18.0g`，而整盘 `total_weight_g = 242.0g`）。
  2. GPT 6.2 Sol 按标注中的十进制数重算全部 3,258 条样本：可见食材重量和 **小于 / 等于 / 大于** 整盘重量的样本数分别为 **1,762 / 1,487 / 9**；覆盖率 `< 90%` 有 **507 条**，`< 20%` 有 **16 条**（`train` 11 条、`val` 1 条、`test` 4 条，如 `val 1565972429` 为 `145.4 / 831g`、`test 1566920365` 为 `156.1 / 871g`）。
  3. 进一步查出 **9 条覆盖率大于 100%** 的样本（`train` 8 条：`1563391922` 104.1/104、`1563393341` 119.1/119、`1563827454` 248.1/248、`1556575273` 154/152、`1556575386` 154/152、`1556575446` 154/152、`1556575499` 154/152、`1556575558` 154/151；`test` 1 条：`1556575327` 154/152）；同时全集 `metadata.mass_warning` 均为 `false`，且有 58 条记录存储覆盖率与重算值相差超过 0.1 个百分点。
- **根本原因**：`items` 仅记录俯拍画面中**可见**的食材列表，而顶层 `total_weight_g` 及热量/营养素对应整盘食物（含酱汁、汤底、被遮挡底料等不可见成分）；另有极少数样本受上游四舍五入或称重误差影响导致分项之和略高于总重。
- **最终解决**：写入 M0 架构红线（`T2-M0-01`）——在 B2 模型中将分项重量回归头与全局整盘 5 维回归头**完全解耦独立监督**，严禁强行令 `sum(items[].weight_g) = total_weight_g`；同时在统一评测器（`T2-M0-06`）中单列「可见覆盖率 `< 20%`」诊断切片。
- **验证结果**：已锁定写入 [SPEC_TASK2.md](../SPEC_TASK2.md) 与 [decisions_task2.md](decisions_task2.md)，待 T2-M1 / T2-M3 代码落地后单元测试覆盖。

---

## T2-ISSUE-02 · 2026-12-07｜183 道含精确标签 `fish` 的菜品存在系统性热量与宏量营养素偏差

- **最初现象**：在拟定物理不变量检查时，原计划评估是否将能量守恒公式（`4×蛋白 + 9×脂肪 + 4×碳水 = total_calories_kcal`）作为辅助约束；GPT 6.2 Sol 对全量 3,258 条样本跑完 Atwater 审计后，发现存在大量高额正向偏差（绝对误差 `> 50 kcal` 达 **177 条**，相对误差 `> 50%` 达 **48 条**，最大绝对误差 **297.6 kcal**、最大相对误差 **112.82%**）。
- **排查发现过程**：
  1. 确认全集 `protein_g + fat_g + carbohydrate_g > total_weight_g` 的物理矛盾样本为 **0 条**。
  2. 按绝对误差与相对误差排序 Top-10，发现前 10 名全部含有 `fish`（例如 `train 1562963517` 含 `fish 285.4g`，绝对误差 297.6 kcal / 53.85%；`test 1562790824` 含 `fish 256.8g`，绝对误差 287.9 kcal / 65.87%）。
  3. 进一步分组统计：全集 **183 道含精确标签 `fish` 的菜品 100% 全部是 Atwater 估算高于标注热量**，偏差中位数 **+86.8 kcal**（其余 3,075 道菜仅 **+3.0 kcal**）；`fish` 占全集绝对误差 `> 50 kcal` 的 **150/177**，占相对误差 `> 50%` 的 **48/48**；含 `fish` 子集内，带符号偏差与 `fish` 克重的皮尔逊相关系数高达 **0.9843**。唯一单食材 `fish` 样本 `train 1557861605` 标注 `39g / 35.1 kcal / P=7.2g / F=5.1g / C=0g`，而 Atwater 公式给出 `74.7 kcal`。
- **根本原因**：上游 Nutrition5k 食材营养对照表中 `fish` 条目的热量与宏量系数存在系统性不一致（上游具体录入原因未查明）。
- **最终解决**：在 M0 架构中**明确禁止**把 `4P + 9F + 4C = kcal` 当成硬训练约束或推理覆写公式（`T2-M0-01`），让全局 5 维回归头各自直接拟合标注；同时在评测报告中新增「含 `fish` vs 不含 `fish`」诊断切片（`T2-M0-06`），避免模型误差归因混淆。
- **验证结果**：已锁定写入 [SPEC_TASK2.md](../SPEC_TASK2.md) 与 [decisions_task2.md](decisions_task2.md)，待 T2-M3 实现切片评测。

---

## T2-ISSUE-03 · 2026-12-07｜跨划分高相似图像与标注冲突（6 对跨划分候选，含 1 对草莓标注矛盾）

- **最初现象**：文件 SHA-256 与解码 RGB 像素 SHA-256 核查确认三划分间完全重复图像为 **0 对**，但标注文本比对发现 `test` 中有 **59/506（11.66%）** 条与 `train` 存在完全相同的 `target_text`，触发进一步近重复图像审计。
- **排查发现过程**：
  1. GPT 6.2 Sol 对全量 **5,305,653** 个无序图像对计算 8×8 dHash、16×16 dHash、16×16 aHash、低频 DCT 感知哈希、32×32 灰度平均绝对像素差（`G`）及 16×16 RGB 通道差（`R`），并对 `G ≤ 6` 或 `R ≤ 6` 的全部 **63** 个跨划分候选逐对目视复核。
  2. 确认 **6 对优先记录的跨划分高相似图像**：
     - 4 对 `train/test` 外观与构图高度一致且完整标注相同：`1558110245/1558110297`（浆果 51g，`D=1, G=0.605`）、`1558641211/1558641200`（胡萝卜 8g，`D=9, G=2.012`）、`1558717886/1558717604`（苹果 142g，`D=2, G=3.683`）、`1559844611/1559844458`（葡萄，`D=7, G=4.594`）。
     - 1 对 `train/test` 外观高度一致但标注冲突：`1559844506/1559844490`（`D=5, G=3.052`，两图均清晰可见切开的草莓，但 `train` 标草莓 47g + 橘子 52g，`test` 无草莓项、橘子 99g，整盘同为 180g）。
     - 1 对 `val/test` 高度相似：`1564160161/1564160043`（`D=11, G=4.143`，贝果/餐盘/勺子位置一致，标注 97g vs 98g）。
  3. 另在 `train` 内部查出显著冲突样本对 `1558640294/1558640373`（两种 dHash 距离均为 0，`G = 0.570`，两图均见葡萄，但前者漏标葡萄 92g，整盘从 276g/105.9 kcal 变为 184g/42.4 kcal）。
- **根本原因**：Nutrition5k 原始采集包含对同一餐盘连续或渐进加菜拍摄序列，官方切分按 `dish_id` 分割时未完全按拍摄序列隔离，且个别样本存在上游人工标注差异。
- **最终解决**：为保证与全班同学及队友微调分支在官方考卷上完全公平可比，**绝不篡改官方 `val` 与 `test` 样本**；将上述跨划分高相似 ID 清单固化记录进 `artifacts/split_task2.json`，并在 `task2/metrics.py` 中附加「剔除高相似样本后的敏感性对照切片」（`T2-M0-06`），主报表与敏感性结果并列报告。
- **验证结果**：已锁定写入 [SPEC_TASK2.md](../SPEC_TASK2.md) 与 [decisions_task2.md](decisions_task2.md)，待 T2-M1 固化进 `split_task2.json`。

---

## T2-ISSUE-04 · 2026-12-07｜训练集存在极端异常标注 `dish_1560974769`（3,051g / 3,943.3 kcal / 碳水 844.6g）

- **最初现象**：全量数值分布扫描中，全集 P99 总重为 `700.0g`、热量为 `918.2 kcal`，`val` 最大总重 `1,102g`、`test` 最大 `871g`，而 `train` 最大值突然飙升至 **`3,051.0g` / `3,943.3 kcal` / 碳水 `844.6g`**。
- **排查发现过程**：
  1. 派派精准定位到 `train dish_1560974769`，其可见食材仅列 `white rice 2,991.0g`（整盘 `3,051.0g`）。
  2. GPT 6.2 Sol 复查原图与统计影响：原图可见普通分量米饭与绿叶菜（视觉分量远小于 3 公斤）；排除该单条样本后，`train` 碳水总体标准差从 **`23.309g` 骤降至 `15.876g`**（单条抬高 46.8%），热量总体标准差从 **`223.080 kcal` 降至 `209.617 kcal`**。
- **根本原因**：上游数据集中单条样本重量录入异常（疑似多写一位或单位录入失误，具体上游来源未查明）。
- **最终解决**：肥肥拍板执行 **`O1` + `S1` + `L1`**（`T2-M0-05`）——训练端显式将 `dish_1560974769` 列入 `artifacts/split_task2.json` 的 `train_excluded_outliers` 名单不参与主线训练，配合 `log1p` 变换与 Huber 损失稳健回归；同时在消融组 3 保留「不过滤（2,338 条）vs 过滤（2,337 条）」受控实验量化其真实影响。
- **验证结果**：已锁定写入 [SPEC_TASK2.md](../SPEC_TASK2.md) 与 [decisions_task2.md](decisions_task2.md)，待 T2-M1 / T2-M5 实现与对比验证。

---

## T2-ISSUE-05 · 2026-12-07｜任务一词表不兼容、验证集分布偏移、词表外食材与 34 张边带图像

- **最初现象**：检查任务一资产复用边界与三划分分布一致性时，同时暴露出四项直接影响任务二设计与评测的数据特征。
- **排查发现过程**：
  1. **旧词表不兼容**：核查任务一 `artifacts/tokenizer.json`（1,750 词），发现缺少 11 个 JSON 必需字符与数字（`{ } [ ] : , " . _ 6 8`），且任务二 `target_text` 字符长达 `138–686`（P99 = 516），远超任务一 `max_len = 50`。
  2. **验证集分布偏移**：GPT 6.2 Sol 对比三划分均值发现 `val` 显著更重、热量更高、食材更多——总重 `train 213.6g / val 243.3g / test 198.9g`，热量 `247.7 / 296.3 / 256.0 kcal`，食材数 `3.58 / 4.29 / 3.49`；经验分布 KS 距离 `train→val` 为 **`0.141–0.206`**，远高于 `train→test`（`0.021–0.054`）；如 `salmon` 在 `val` 提及占比 3.55%（`train` 0.61%、`test` 0.74%）。
  3. **词表外（OOV）食材**：全集 158 种唯一食材名零大小写/空白/单复数冲突（去括号唯一重合为 `spinach (cooked)` / `spinach (raw)`）；`val` 存在 5 种训练未见名（`pepperoni`, `pilaf`, `sandwiches`, `toast`, `tortilla`，覆盖 32/414 道菜，占提及 1.91%，4 道菜全 OOV），`test` 存在 3 种训练未见名（`bread`, `pilaf`, `tuna salad`，覆盖 9/506 道菜，占提及 0.51%，2 道菜全 OOV）。
  4. **边带拍摄图像**：全集无全黑、全白或极低方差废图（最低灰度标准差 32.431），但有 **34 张图（`train` 23 / `val` 5 / `test` 6）**边缘存在连续 ≥ 5% 宽或高的近黑（≤ 5）或近白（≥ 250）边带（最宽 `train 1562704665` 98 px、`val 1562783605` 97 px、`test 1565811061` 94 px）。
- **根本原因**：任务二（Nutrition5k 营养预测）与任务一（Food-500 Cap 文本描述）域结构不同；Nutrition5k 官方划分在菜品组合与拍摄装置边缘分布上存在天然划分差异。
- **最终解决**：
  1. 新建任务二专属 155 食材实体级词表 `artifacts/vocab_task2.json`（`T1`，最长 18 tokens），彻底摆脱任务一旧词表依赖；
  2. 采用保比例 Letterbox（`P1`）并禁用随机裁切；
  3. 在统一评测器中内置按食材数分桶、含 OOV 切片与 34 张边带图切片（`T2-M0-06`），选模与归因不再仅看单一 `val` 汇总分。
- **验证结果**：已锁定写入 [SPEC_TASK2.md](../SPEC_TASK2.md) 与 [decisions_task2.md](decisions_task2.md)，待 T2-M1 与 T2-M3 落盘验证。

---

## T2-ISSUE-06 · 2026-12-08｜首轮 5090 联测与环境复核发现的三项问题（Seq2Seq 返回键、零方差保护、transformers 版本冲突）

- **最初现象**：
  1. 在 `win`（WSL Ubuntu-24.04，RTX 5090 D v2）执行 `~/foodlens-env/bin/python -c "import transformers"` 抛出 `ImportError: huggingface-hub>=1.5.0,<2.0 is required for a normal functioning of this module, but found huggingface-hub==2.4.0`。
  2. 首轮全套 `pytest` 联测中，`tests/test_t2_m2_model.py::test_seq2seq_model_forward_and_predict` 报 `KeyError: 'tokens'`；`tests/test_t2_m4_train.py::test_train_smoke_resume_and_test_seal` 报 `ZeroDivisionError: float division by zero`（位于 `task2/metrics.py:359`）。
- **排查发现过程**：
  1. 追查 `foodlens-env` 的 `transformers` 导入路径，发现其经 `.pth` 挂接 `/home/feifei/sd-scripts/.venv` 的旧版 `transformers`，与 `foodlens-env` 内新版 `huggingface-hub==2.4.0` 冲突；同期实查本机已有环境 `~/casmi-env/bin/python`，确认已内置 `torch 2.14.1+cu130`（`cuda=True`）与 `transformers 5.17.0`，可完整导入 `SamModel`、`SamProcessor`、`AutoModelForDepthEstimation`、`AutoImageProcessor`。
  2. 核对任务一 `decoder.py:341` 的 `make_hypothesis`，确认 `greedy_decode` 返回字典的序列键名为 `"token_ids"` 而非 `"tokens"`。
  3. 核对 `task2/metrics.py:359`，发现在极小合成训练集上某数值列常量时 `train_std_5[k] == 0.0`，单样本误差排序未加 `std > 0` 保护。
- **根本原因**：① 跨虚拟环境共享旧版 `transformers` 依赖；② 调用任务一 `greedy_decode` 时键名笔误；③ 评测器逐样本归一化误差漏加零标准差防御。
- **最终解决**：
  1. 遵循「复用已有环境、不改坏既有虚拟环境」原则：主训练与评测沿用 `~/foodlens-env/bin/python`（`torch 2.15.0+cu132 + timm 1.0.31 + pycocoevalcap + jdk-11`），离线 SAM + DA2 纯 RGB 特征提取调用 `~/casmi-env/bin/python`（`torch 2.14.1+cu130 + transformers 5.17.0`）。
  2. 修正 `task2/model.py:321` 读取 `hyp["token_ids"]`。
  3. 在 `task2/metrics.py:356-361` 过滤 `train_std_5[k] > 0.0` 维度，与汇总指标口径一致。
- **验证结果**：在 `win` 重新执行 `~/foodlens-env/bin/python -m pytest -v tests/test_t2_*.py`，**15/15 全部通过**（耗时 7.47s）；任务一原有 63 项回归全通过（CPU 模式下 `test_infer_and_main_end_to_end` 通过），任务一根目录 8 个核心模块 `git diff` 为空。

---

## T2-ISSUE-07 · 2026-12-08｜首次真机 E2 文本评测触发 `KeyError: 'scores'` 与 `win` 直连 HuggingFace 不可达

- **最初现象**：
  1. 在 `win` 预拉 `depth-anything/Depth-Anything-V2-Small-hf` 时，未设镜像直接请求 `huggingface.co` 抛出 `[Errno 101] Network is unreachable`。
  2. `A0`（纯 RGB B2 基线）30 轮完整训练结束后，在 `val` 上执行含 E2 文本指标的完整 `task2.main infer` 时，PTBTokenizer 与 BLEU 计算成功，随后在 `task2/metrics.py:218` 抛出 `KeyError: 'scores'`。
- **排查发现过程**：
  1. 复查 `win` 网络连通性：`hf-mirror.com` 返回 `HTTP/2 200`，通过 `export HF_ENDPOINT=https://hf-mirror.com` 后 DA2（12.2s）与 SAM（44.7s）权重均顺利下载加载。
  2. 核对任务一根目录 `metrics.py:279-286` 的 `evaluate_captions` 返回字典，实际键名为 `"raw_scores"` 与 `"scaled_scores"`（按任务一 0–100 百分制口径），不存在 `"scores"` 键；原有 `tests/test_t2_m3_metrics.py` 全部关闭了 `compute_text_metrics`，未能覆盖该分支。
- **根本原因**：`task2/metrics.py` 复用任务一 `evaluate_captions` 时返回键名笔误，且单元测试漏测 `compute_text_metrics=True` 分支。
- **最终解决**：
  1. 将 `task2/metrics.py:218` 修正为 `text_scores = report["scaled_scores"]`，与任务一百分制文本指标口径严格一致；
  2. 在 `tests/test_t2_m3_metrics.py` 新增 `test_text_metrics_uses_scaled_scores` 覆盖该路径；
  3. 在 `win` 执行脚本中显式设置 `HF_ENDPOINT=https://hf-mirror.com` 与 `PATH="/home/feifei/.local/jdk-11/bin:$PATH"`。
- **验证结果**：已提交修复并在 `win` 重跑 `pytest`（16/16）及 `A0` 完整 `val` 评测（PTB + BLEU@4 + METEOR + ROUGE-L + CIDEr-D）。
