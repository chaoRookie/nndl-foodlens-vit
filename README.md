# FoodLens · 视觉 Transformer 食物图像描述（主线一）

NNDL 课程设计主线一代码仓库：全手写 Pre-Norm `ViT-B/16` 编码器（加载 `timm` 官方 `vit_base_patch16_384` 预训练权重）+ 全手写 4 层 12 头 Transformer 解码器。

## 模块结构（任务一）
- `config.py`：参数与开关总表
- `data.py`：Food-500 Cap 514 类分层 10% 切分、词表与数据加载
- `encoder.py`：全手写 ViT-B/16 编码器与预训练权重映射
- `decoder.py`：全手写 Transformer 解码器与束搜索 / 贪心生成
- `train.py`：端到端训练循环与验证保存
- `metrics.py`：BLEU@4 / ROUGE-L / CIDEr-D 评测
- `infer.py`：单图 / 批量推理脚本
- `main.py`：总入口
- `tests/`：各阶段单元测试

> 交付打包提醒：开发期辅助文件 `AGENTS.md`、`CLAUDE.md`、`SPEC.md` 及 `.claude/` 在正式提交课程作业前需删除。
