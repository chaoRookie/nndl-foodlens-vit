# FoodLens · 视觉 Transformer 食物图像描述（主线一）

NNDL 课程设计主线一仓库：全手写 ViT-B/16 编码器（加载官方预训练权重）+ 全手写 4 层 12 头 Transformer 解码器。

## 当前进度

- **M1（第 1–3 站）已完成并验收通过 ✓**：`config.py`、`data.py`、`tests/test_m1_data.py` 全部 20 项测试通过；全量 24,815 张 Food-500 Cap 真图下载完毕且完成零泄露净化（0 错行、0 坏图、剔除 126 条官方测试集泄露、14 组训练重复图钉死）。
- **M2（第 4 站 · 手写 ViT-B/16 编码器）已完成并验收通过 ✓**：`encoder.py`、`tests/test_m2_encoder.py` 9/9 通过（`86,090,496` 参数，0 缺键 / 0 多余键，对 `timm` 非融合路径误差 `0.000e+00`，FP64 对默认路径误差 `6.519e-13`）。
- **M3（第 5、7 站 · 手写解码器与束搜索）已完成并验收通过 ✓**：`decoder.py`、`tests/test_m3_decoder.py` 15/15 通过（`39,152,640` 参数，未来词扰动误差 `0.000e+00`，补位扰动 FP64 `0.000e+00`，`beam=3` 与 `greedy` 全过）。
- **M4（第 6 站 · 训练循环、断点续训与单图探针）已完成并验收通过 ✓**：`train.py`、`infer.py`、`main.py`、`tests/test_m4_smoke.py` 12/12 通过，全仓 **56/56 测试全绿**（洁净标签平滑误差 `0.000`、断点续训逐位一致 `0.000`、`16×2` 梯度累积等价、单图全链路探针 `probe_trace.json` 验收通过）。
- 顺着「数据 → 模型 → 训练 → 评测」8 站拆好的设计说明书见 [SPEC.md](SPEC.md)；
- 每一次设计拍板与问题排错记录见 [工程日志/decisions.md](工程日志/decisions.md) 与 [工程日志/issues.md](工程日志/issues.md)。

```text
+------------------------ [ MILESTONES (五阶段进度) ] -------------------------+
|                                                                              |
| [x]  M0  spec & logs (设计定稿与日志)   M1/M2/M3 design locked (设计锁定)    |
| [x]  M1  data & vocab (数据与词表)      20/20 pytest + 24,815 scan (全过)    |
| [x]  M2  vit encoder (手写 ViT 编码器)  9/9 pytest + 0.000 非融合对齐 (全过) |
| [x]  M3  decoder (手写解码器与生成)     15/15 pytest + beam=3 (全过)         |
| [x]  M4  training (训练与断点续训)      12/12 pytest, 56/56 全绿 (全过)      |
| [ ]  M5  eval (评测指标与改进实验)      St.8 pending (待定)                  |
|                                                                              |
+------------------------------------------------------------------------------+
```

## 仓库目录与规划模块

下方目录树列出当前已落盘的文档与代码文件（M1–M3 共 7 份代码与测试已验收通过，M4–M5 尚未编写；图中 `logs/` 对应仓库里的中文目录 `工程日志/`）：

```text
+----------------------- [ REPO (仓库目录结构) ] ------------------------+
|                                                                        |
| nndl-foodlens-vit/         M1-M4 done (56/56 pytest 全绿)              |
| ├─ SPEC.md                 8-station spec (八站设计说明书)             |
| ├─ AGENTS.md               collab & md rules (协作与文档规矩)          |
| ├─ CLAUDE.md               agent entrypoint (AI 入口)                  |
| ├─ README.md               project overview (项目总览)                 |
| ├─ config.py / data.py     M1 code (配置总表与数据流水线, 已写)        |
| ├─ encoder.py / decoder.py M2-M3 code (手写 ViT 与解码器/束搜索, 已写) |
| ├─ train/infer/main.py     M4 code (训练循环/续训/探针/推理, 已写)     |
| ├─ artifacts/              split.json + tokenizer.json (零泄露固化)    |
| ├─ logs/ (工程日志/)       decisions.md + issues.md + assets/          |
| ├─ tests/test_m1..m4_*.py  56 pytest checks (M1-M4 验收全绿)           |
| └─ metrics.py              M5 code (尚未编写)                          |
|                                                                        |
+------------------------------------------------------------------------+
```

- `config.py`：参数与开关总表
- `data.py`：数据切分、切词词表、照片处理与装批
- `encoder.py`：手写 ViT-B/16 编码器与权重映射
- `decoder.py`：手写 Transformer 解码器与生成句子
- `train.py`：训练循环、验证保存与断点续训
- `metrics.py`：评测指标计算
- `infer.py`：给新图写句子的推理脚本
- `main.py`：命令行总入口
- `tests/`：每一块的独立验收脚本

> [!WARNING]
> 打包提交纯代码课程作业前，记得删掉 `AGENTS.md`、`CLAUDE.md`、`SPEC.md`、`工程日志/` 和 `.claude/`。
