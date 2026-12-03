# ModernNCA 整单留出实验

在 2,877 名预留乘客上，学习距离的 ModernNCA 比相同预处理的无监督近邻多判对 177 人。预先固定的融合在两个公开榜 83.376% 版本上分别净少判对 8 人和 6 人。终止这条候选，不进行剩余三折及线上评测。

| 整单留出 | 人数 | 无监督近邻正确 | ModernNCA 正确 | #59260190 融合修复 / 误伤 | #59298023 融合修复 / 误伤 |
|---|---:|---:|---:|---:|---:|
| 较晚第 4 折 | 1,033 | 749 | 811 | 1 / 2 | 0 / 2 |
| 早期第 0 折 | 1,844 | 1,364 | 1,479 | 1 / 8 | 2 / 6 |
| 合计 | 2,877 | 2,113 | 2,290 | 2 / 10 | 2 / 8 |

预设融合计算为现有基准的对数赔率加上 0.25 倍的 ModernNCA 与原生四成员 Causilo 对数赔率之差。这样沿用现有检索修正与原始历史票的 2:1 比例。在 #59260190 上，替换成无监督近邻的对照共 3 修 11 伤，净变化也为 −8。数字是本地验证结果，两折此前已有其他模型研究使用。

## 复现

沿用仓库冻结的 15 列官方乘客特征，姓名与乘客标识不入模。两折独立拟合，训练乘客分别为 7,659 和 5,769 人，与验证乘客的订票组零重合。每折只在训练行拟合数值中位数、正态分位变换与类别独热编码；类别缺失单列处理。无监督对照用同一数据表示、同一完整支持集按负欧氏距离 softmax 投票。训练模型的分块预测与作者原生前向的概率进行了数值比对。

使用 TALENT 固定版本的原始 ModernNCA 模型、PLR 数值嵌入、默认模型设置及 AdamW 参数。仓库适配使用固定 24 轮、批次 512、float32、seed 441 与 CPU 两线程。各轮不读外部留出标签，未选择最佳验证轮次。模型从头拟合，未生成 checkpoint。验证行标识、训练行标识、两套逐人概率与训练日志存于 artifacts/modernnca_d03，源文件及输出摘要见同目录报告中的 hashes.json。

```bash
.venv-mitra/bin/python experiments/modernnca_d03/run.py 4
.venv-mitra/bin/python experiments/modernnca_d03/run.py 0
```

Han-Jia Ye、Huai-Hong Yin、De-Chuan Zhan、Wei-Lun Chao，*Revisiting Nearest Neighbor for Tabular Data: A Deep Tabular Baseline Two Decades Later*，ICLR 2025。[会议论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/ecd294194d5155432aab533f7ce0f6fe-Paper-Conference.pdf) · [作者实现的固定版本](https://github.com/LAMDA-Tabular/TALENT/tree/14869a7cce0e749f5240725e31ce2a3ef209e0a0)
