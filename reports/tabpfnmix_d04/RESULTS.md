# TabPFNMix 在两个整单外折上的验证

AutoGluon TabPFNMix 的半份对数赔率增量使公榜版本 59326492 在 2,877 名可比乘客中少答对 13 人。两个折均下降。按预定条件结束该方案，保留逐人预测，释放 155,824,784 字节的分类权重。

| 新版相对的对照 | 第 4 折纠正 / 误改 | 第 0 折纠正 / 误改 | 两折净正确数 | 两折原准确率 → 新准确率 |
|---|---:|---:|---:|---:|
| 普通 TabICL 单成员 | 33 / 79 | 54 / 176 | −168 | 79.910% → 74.070% |
| 普通 TabICL 四成员 | 35 / 81 | 52 / 173 | −167 | 79.875% → 74.070% |
| 59326492 加半份新旧模型对数赔率差 | 5 / 7 | 9 / 20 | −13 | 83.351% → 82.899% |

独立模型由 AutoGluon 团队发布。模型卡说明其预训练数据全部由随机分类器生成，架构为 12 层行级编码解码 Transformer。分类检查点固定为 80a938af912a56967e8a62b8d36efba98adc116c，Apache-2.0，逐张量核验已加载参数和原始 safetensors 完全相符。相关论文探讨了微调带来的收益，本次只检验官方纯上下文模式。[模型卡](https://huggingface.co/autogluon/tabpfn-mix-1.0-classifier/tree/80a938af912a56967e8a62b8d36efba98adc116c) · [作者实现](https://github.com/autogluon/autogluon/tree/d41bd33c3119f6bc8cf94c66f9502a8d0bf281f7/tabular/src/autogluon/tabular/models/tabpfnmix) · [相关论文](https://arxiv.org/abs/2405.13396)

两折各使用同一份已归档的 2,048 人真实支持，训练与验证订单相互独立，沿用 15 项登记、同行人数与消费字段。六个类别字段的词表只从对应支持集取得，再进入作者的类别编码、均值填补、分位数变换及缩放。固定随机种子 441、单 CPU、批量 256。作者的纯上下文模式使用一个成员，重复完整支持只会改变行顺序。第 4 折和第 0 折分别预测 1,033 和 1,844 人，峰值进程内存分别为 977 与 903 MiB。AutoGluon 的训练内存估值为权重的固定 55 倍，包含对优化与备份的预算；零轮微调先做了 80 人小样本实测，再使用相同官方入口运行两折。

对 59326492 的固定更新使用新模型和普通四成员 TabICL 的对数赔率差，权重为 0.5，对数赔率边界为 1e−7。两折合计对数损失从 0.370402 升到 0.374843。结论限于相同支持样本的零轮微调配方。

核对过的其他来源中，HyperFast 作者发布的权重为 4.74 GB，其加载器先构造模型再读入完整状态字典，且当前本地作者下载端点返回 403。TabPTM 的作者工具包仅发布了回归权重。这两项没有进入本轮评分。[HyperFast 作者权重](https://figshare.com/articles/software/hyperfast_ckpt/24749838) · [TabPTM 的 TALENT 仓库](https://github.com/LAMDA-Tabular/TALENT)

逐人缓存位于 `artifacts/tabpfnmix_d04/fold{4,0}.npz`，含支持人员、标签、查询人员、类别词表、预测概率和检查点摘要。用 `.venv-autogluon/bin/python experiments/tabpfnmix_d04/run.py summarize` 可凭缓存重算全部对照；`fetch` 可按固定版本恢复权重。[版本与代码摘要](release.json) · [两折指标及逐人缓存摘要](pilot.json)
