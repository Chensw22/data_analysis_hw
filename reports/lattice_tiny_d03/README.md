# Lattice 原生分类器与模型规模对照

用 15 列官方特征在较晚 1,033 人和早期第 0 折 1,844 人上测试；两个模型使用同样的合格训练订单（分别为 7,659 人、5,769 人）、CPU、两个集成成员、随机种子 441。参照是 59260190。以下是正确数相对于参照的实际变化。

| 模型或固定融合 | 较晚修正 / 误改 | 早期第 0 折修正 / 误改 | 合计净变化 |
| --- | ---: | ---: | ---: |
| 原生标准版，约 38M 参数 | 26 / 44 | 38 / 79 | −59 |
| 原生 Tiny，约 10M 参数 | 24 / 51 | 43 / 84 | −68 |
| 在对数赔率上赋予标准版 25%、参照 75% | 3 / 3 | 2 / 12 | −10 |
| 在对数赔率上赋予 Tiny 25%、参照 75% | 4 / 3 | 2 / 9 | −6 |
| 参照对数赔率加上标准与 Tiny 的半份对数赔率差 | 1 / 2 | 3 / 7 | −5 |

标准版在较晚折比 Tiny 多答对 9 人，早期折正确数相同。两折没有显示将其规模增量用于现有冠军能改善准确率。两个分类器均已完成实际 CPU 推理，本次止于两折。所有概率以及训练和查询行号已保留。原生代码来自发布者 GitHub 的 v1.0.0，权重来自 Hugging Face 的 v1.0.1。作者报告使用合成任务预训练，代码为 Apache-2.0，权重为 CC BY-NC 4.0。[作者论文](https://arxiv.org/abs/2612.02229) · [官方源码](https://github.com/hachure-ai/Lattice/tree/v1.0.0)

## 复现

从项目根目录运行 `.venv-tabpfn/bin/python experiments/lattice_tiny_d03/evaluate.py` 和 `.venv-tabpfn/bin/python experiments/lattice_tiny_d03/scale.py` 可依既有缓存重算。要复现实际训练，需准备 `artifacts/lattice_tiny_d03/cls.ckpt`（Tiny，40,850,668 字节）与 `standard_cls.ckpt`（标准，149,604,608 字节）。脚本会在拟合前以 SHA256 校验。Tiny 的固定提交为 `c0ea3161d222fca03ef5474e365083995aeeceaa`，标准为 `38d704ff3495ed36d97a473f9f321a791f7d9eea`。两份权重的原始文件名均为 `cls.ckpt`。[Tiny 发布者仓库](https://huggingface.co/hachure-ai/Lattice-tiny/tree/c0ea3161d222fca03ef5474e365083995aeeceaa) · [标准版发布者仓库](https://huggingface.co/hachure-ai/Lattice/tree/38d704ff3495ed36d97a473f9f321a791f7d9eea)
