# LightPFN 与 Causilo 的整单验证

使用官方训练数据中的 8,693 位乘客，复用 `dec02_three_action_repair_policy` 中的五折订单划分与参考预测。每次拟合排除整个验证订单以及预先保留的较晚订单。数据行按 `PassengerId` 对齐，预测文件也包含 4,277 位测试乘客。同一预订的人数用无标签登记信息计算。已评分方案的逐行本地预测可覆盖 8,532 人，修复和误伤只统计这部分。较晚子集为 1,033 位可比乘客。

| 版本 | 公开来源 | 本次配置 |
|---|---|---|
| LightPFN 1.5.1 | [作者发布的分类器](https://huggingface.co/ueuegio/LightPFN/tree/00a2536cfd76dbac121e63b1da99b580c2be67c3/classifier)，Apache-2.0 | CPU FP32，两个成员，上下文最多 4,096 人 |
| Causilo 1.5，Python 包 1.5.1 | [作者发布的分类器](https://huggingface.co/nums-ai/causilo-1.5/tree/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/classifier)，[Nums AI 非商业研究许可](https://huggingface.co/nums-ai/causilo-1.5/blob/4ca2275bae85014a19422e8c18fcf8f24c5c14e1/LICENSE) | CPU，Light 版单成员、上限 2,048 人；默认版四成员、完整的本折训练上下文 |

LightPFN 作者说明 1.5.1 的权重从合成任务训练，并公开了合成图模型和规则生成器。[LightPFN 发布说明](https://pypi.org/project/LightPFN/1.5.1/)

Causilo 早期技术报告记载约 3,600 万组合成任务。11 月 25 日的 1.5 版本另有新权重，作者公布了基准评估结果，未在该发布说明中逐项披露新版的预训练表或本比赛排除清单。TabArena 检查了 1.5 推理代码及评分过程。该检查的范围不包括权重的训练数据审计。[原技术报告](https://arxiv.org/abs/2609.22866) · [1.5 版本发布说明](https://nums.world/blog/causilo-1-5/) · [TabArena 审查](https://github.com/autogluon/tabarena/pull/754)

命令在仓库根目录运行。沿用 `.venv-mitra` 的 Python 3.12、PyTorch 2.13 及 scikit-learn。将上表固定版本中的 `config.json`、`model.safetensors` 分别放在 `artifacts/lightpfn_d02/weights/` 与 `artifacts/causilo_d02/`。入口会核对模型 SHA-256。已有逐折预测可直接复用。

```sh
uv pip install --python .venv-mitra/bin/python --target artifacts/lightpfn_d02/packages --no-deps lightpfn==1.5.1
uv pip install --python .venv-mitra/bin/python --target artifacts/causilo_d02/packages --no-deps causilo==1.5.1 psutil==7.2.2
.venv-mitra/bin/python experiments/lightpfn_d02/run.py lightpfn
.venv-mitra/bin/python experiments/lightpfn_d02/run.py causilo
.venv-mitra/bin/python experiments/lightpfn_d02/run.py causilo_full
.venv-mitra/bin/python experiments/lightpfn_d02/compare.py causilo
.venv-mitra/bin/python experiments/lightpfn_d02/compare.py causilo_full
.venv-mitra/bin/python experiments/lightpfn_d02/export_fullfit.py
```

`export_fullfit.py` 另用全部 8,693 行标签拟合同一 Causilo 默认四成员方案，对官方 4,277 行测试集作答。它在 `artifacts/causilo_fullfit_d02` 单独保存交叉验证上下文和完整训练上下文产生的两份测试概率，并将输入与输出哈希记入 `reports/causilo_fullfit_d02/manifest.json`。
