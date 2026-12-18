# Spaceship Titanic 项目探索复盘

**2026 年 11 月 12 日至 12 月 16 日 · 课程项目事实记录**

我们用乘客登记资料和船上消费记录，预测每名乘客是否被传送到另一个维度。第一次提交准确率为 **80.687%**，排名 **517 / 2,032**。最后保留的文件为 **84.428%**，在 12 月 16 日 10:18 的公榜上排 **4 / 2,365**，约前 0.17%。当时第三名为 86.088%，差 1.660 个百分点。冲进前三的目标没有实现。[官方快照](reports/rank_first/official.json) · [当时的榜单原图](rank_20261216.png) · [最佳提交 59945444](reports/proposal_d16_partial/online_attempts/20261216T021747022856Z.json)

**首版与最终版在 4,277 人里有 378 处判断不同，折算净多判对 160 人。** 按全测试集计分和二分类关系推算，约 269 处改对、109 处把原本正确的判断改错。整个过程最费力的地方，就是找出哪些情况下新模型有理由推翻已经很强的旧判断。

这份复盘以本地实验报告、预测文件、Kaggle 回执和 4090 上的离线日志为依据。下文按北京时间记录，排名取当时的快照。正文保留影响路线选择的成功和失败实验，文末逐笔列出 252 份正式提交。离线研究按问题归纳，没有把每次参数调整单独列成一次成果。

## 一、先看整个过程

| 时间 | 当时在解决什么问题 | 这段结束时保留的公榜分 | 较上一行净多对约 | 当时的排名 |
|---|---|---:|---:|---:|
| 11/12 首次 | 建立逻辑回归和 CatBoost 基线，做特征消融 | 0.80687 | — | 517 / 2,032 |
| 11/12–17 | 比较预训练表格模型，微调 Mitra，加入同行和同舱人数 | 0.81529 | 36 人 | 109 / 2,169 |
| 11/18–25 | 补舱位、看同行账单，用多模型分歧筛选改判 | 0.81739 | 9 人 | 112 / 2,176 |
| 11/26–27 | 从精细金额推断舱层，和六模型复核一起接回旧最佳 | 0.82277 | 23 人 | 101 / 2,221 |
| 11/27–12/01 | 分方向定门槛，区分消费状态，给缺项账单找参照 | 0.82651 | 16 人 | 47 / 2,239 |
| 12/02 | 引入 Causilo，保留旧判断的影响，按人群选择参考样本 | 0.83376 | 31 人 | 11 / 2,260 |
| 12/03–06 | 改进检索、校准及跨订单搭档特征，12/04 首进前十 | 0.83633 | 11 人 | 11 / 2,313 |
| 12/10–13 | 试损失、阈值、特征表示，再用相似乘客的预测误差校正 | 0.83797 | 7 人 | 11 / 2,354 |
| 12/14 | 更换部分训练订单，筛掉容易随划分而变的改判 | 0.83843 | 2 人 | 10 / 2,386 |
| 12/15 凌晨 | 四个价格相关模型同时支持才追加上调 | 0.83937 | 4 人 | 9 / 2,379 |
| 12/16 | 4090 的票价对照加上 Mac 的三组账单修正 | **0.84428** | **21 人** | **4 / 2,365** |

252 份已评分文件均有不同的提交编号和文件哈希。以首份为基准，其后 **34 次刷新历史最高分，25 次追平，192 次低于提交前的最佳**。追平不代表预测相同。排名也会随参赛队伍变化，例如 11 月 17 日到 25 日准确率提高了，名次却从第 109 变成第 112。

全程有三次值得单独看的变化。11 月 27 日，我们把账单中很细的金额差异转换成舱层信息。12 月 2 日，我们让新表格模型参考更相似的人，并让旧判断影响改判门槛。12 月 16 日，两台机器分别提供证据，最终只接纳了四组变化。以下按这三条线索展开。

## 二、11 月 12 日至 17 日，从原始数据到第一批模型

### 1. 数据是怎样组织的

数据最初取自公开镜像，之后用 Kaggle 官方下载的三份 CSV 逐一核对。训练表、测试表和提交模板的 SHA-256 都与本机原件一致。[数据核对记录](reports/official_data_verification.json)

| 项目 | 实际情况 | 对方案的影响 |
|---|---|---|
| 预测对象 | 训练 8,693 人，测试 4,277 人。训练中 4,378 人的 `Transported=True`，占 50.36% | 评价指标是准确率。全猜多数类在训练集也只约 50% |
| 同行关系 | `PassengerId` 下划线前是订单号，后面是组内序号。训练 6,217 单，测试 3,063 单，订单号无交集 | 随机拆人和遇到整笔新订单的难度可能不同，需另做整单隔离验证 |
| 多人订单 | 训练中 1,412 笔多人订单有 797 笔同时出现两种结果 | 同行信息有价值，不能假定同行者全部一起传送 |
| 缺失 | 2,087 人至少缺一列，908 人至少缺一项消费 | 将“没有已知正消费”和“五项全部已知且为零”分开 |
| 休眠 | 明确休眠的 3,037 人中没有已登记的正消费。休眠组传送率 81.76%，清醒组 32.89% | 休眠和账单携带重叠信息，简单套用同一规则可能漏掉少数例外 |

五项消费分别是客房服务、餐饮、购物、Spa 和 VR。即使限定五项齐全且总和为零，地球乘客的传送率也只有 63.12%（1,540 人），火星为 87.66%（721 人），木卫二为 96.81%（909 人）。这些是本次复盘从官方训练表重新汇总的描述统计，可以解释后来为何按母星和消费状态分组。它们不证明消费或休眠会导致传送。

### 2. 第一次实验是控制变量

先固定 6,954 人作为开发集，1,739 人作为一次性留出集。开发集使用相同的随机分层三折，分类阈值为 0.5。第一轮即另做按订单隔离的三折压力测试。下表是开发集折外准确率，每人由没有用他本人标签训练的那一折模型预测。

| 版本 | 做了什么 | 开发三折 |
|---|---|---:|
| v0 | 逻辑回归 | 78.6166% |
| v1 | CatBoost 处理原始字段 | 79.8102% |
| v2 | 拆舱层、舱号和舷侧，增加消费统计、缺失标记和编号结构等 | 81.1619% |
| v3 / v4 | 在同一套特征上调整正则化或增加树深 | 81.1619% / 81.1475% |
| v5 | 等权平均三个树模型的概率 | 81.2194% |
| v6 | 从 v2 去掉订单编号及组内序号特征 | **81.5789%** |
| v7 | 从 v2 去掉衍生消费特征，保留五个原始金额 | 81.0756% |
| v8 | 从 v2 增加休眠与消费逻辑填补 | 80.8024% |

选中 v6 后，整单压力测试为 **81.6077%**，初始留出为 **81.1961%**，公榜首份为 **80.687%**。留出集里错把 170 人判为传送，漏掉 157 人，合计 327 人。该留出集自此已查看。后续实验继续使用过这批数据，不能反复把它当作尚未见过的独立测试。[完整九组对照与混淆矩阵](reports/run_002/REPORT.md) · [首次提交 58263745](reports/run_002/online_attempts/20261112T062940497588Z.json)

随后我们把餐饮加购物与客房加 Spa 加 VR 做金额差、对数差，并结合舱位空间模型。v34 公榜到 0.80967。三种子树模型 v44 为 0.80944，TabPFN 的 32 组预测为 0.80664。[消费差额实验](reports/run_012/SUMMARY.md) · [早期跨模型结果](reports/online_batch_20261112/RESULTS.md)

### 3. 增大模型、增加参考乘客，并没有一直提高公榜

Mitra 等预训练表格模型可以利用已知标签的训练样本作为预测新样本的参考。我们试过直接推理、部分或全部参数适配、不同训练种子、不同参考集大小，也比较了 TabDPT、Kumo、EXAONE、iLTM 等模型。

| 方案 | 同一 6,954 人上的开发三折 | 公榜 | 当时发生了什么 |
|---|---:|---:|---|
| v71 直接使用 Mitra-v2 | 81.65085% | 0.81155 | 11 月 12 日升到第 142 / 2,037，首次进入前 10% |
| v81 全参数微调 | 81.79465% | 0.81412 | 11 月 16 日超过直接预测 |
| v88 两个训练种子取均值 | 81.89531% | 0.81365 | 本地略好，公榜回退 |
| v93 每步参考人数从 1,024 扩至 3,072 | 82.11102% | 0.81295 | 比 v81 本地多对 22 人，公榜折算少对 5 人 |
| v96 固定训练 15 步，增加同行人数和同舱人数 | 未新增完整三折 | **0.81529** | 11 月 17 日用 8,693 人全量训练，保存重载后核对 4,277 条预测 |

早期希望本地达到 83%，并用重复划分和配对结果筛选稳定方案。v93 仍未过线。部分模型后来直接做了公榜探索，v96 就属于这种情况。不能给它填上 v93 的本地成绩。v93 全量导出还遇到 Mac 的 MPS 内存上限，清理验证前缓存、核对模型状态后才完成。工程上能跑完和预测上能提高是两件事。[11 月 17 日记录](reports/online_iteration_20261117/RESULTS.md) · [v96 训练清单](reports/proposal_online_first_counts15/manifest.json)

### 4. 为什么从换模型转向找信息

把树模型集成、适配后的 Mitra、TabDPT、Kumo、EXAONE 在同一批 6,954 人上的折外判断逐行比较，发现 5,263 人全对、777 人有分歧、**914 人全错**。914 人中 704 人来自地球。地球休眠组尤其突出，v81 在该组的准确率为 65.46%，全部猜传送就有 65.28%。

若五个概率都小于 0.5，取非负加权平均后仍小于 0.5，反向也一样。固定门槛下，单靠调这五个权重无法纠正共同错误。扩展到 16 个代表模型后，914 人里有 298 人曾被其他模型判对。这说明还有改进空间，难点在于事先识别该听谁的判断。[共同错例、人群与可修复性](reports/error_rescue_20261117/ANALYSIS.md)

## 三、11 月 18 日至 12 月 1 日，同行订单和账单成了主要线索

### 5. 编号本身可以删，用编号构造关系却有价值

v6 删除了直接输入的编号结构。v96 再次用编号，是为了把乘客放回同行订单，计算有实际含义的人数。后续继续利用同舱和同行者的可见信息，没有把同行者的真实传送结果直接当成特征。

| 时间 | 做法 | 与实际前序相比的判断变化 | 公榜 |
|---|---|---:|---:|
| 11/18 | v106 用同行信息补充舱位 | 2 人 | 0.81575 |
| 11/18 | v108 加入同行账单 | 39 人 | 0.81646 |
| 11/21 | v128 用乘客清单特征再次确认 | 15 人 | 0.81669 |
| 11/21 | v131 对同行订单做一致性复核 | 5 人 | 0.81692 |
| 11/25 | 九个模型都同意 v131 时，允许精选特征树给出不同判断 | 10 人 | **0.81739** |

v96 到 v131 合计改了 61 人，公榜净多对约 7 人。11 月 19 日试过按模型是否一致分流，21 日比较过错误识别、软投票、串并联校正、邻舱和账单似然。23、24 日提交的 20 个版本都没有超过 v131，包括按置信度筛选、三类模型混合、消费项目配对以及登记顺序模型。[同行实验与多轮复验](reports/nov23_matched_learning_curve/RESULTS.md) · [九票规则](reports/proposal_n24_selected_dissent/selection.json)

**没有留下的路线。** 在同一开发集上，同行联合推断修对 3 人、误改 3 人。姓名字符模型能修复当时另一组 546 个共同错例中的 32 人，但全体修对 219、误改 263，净少对 44 人。加强约束后仍净少对 10 人，姓名残差这条路线被放弃。这里的 546 与上一节的 914 采用不同模型集合。[11 月 18 日错误专项](reports/error_targeted_20261118/RESULTS.md)

### 6. 我们发现，验证集里独行者太多

11 月 23 日开始，给全部 8,693 人做整单八折预测。先按订单分折，每次训练时排除被评估乘客所在的整张订单。有些历史模型只能在 8,532 名乘客上找到相同口径的预测，因此跨版本比较常用这个交集。它和最初 6,954 人开发集、8,693 人全量训练集的分母不同。[整单划分实现](full_roster_booking_validation_n23.py)

一个关键偏差出现在旧实验没有覆盖过的 1,033 人子集。里面有 978 人独行，占 94.7%，测试集独行者为 2,340 / 4,277，占 54.7%。同一条近邻规则在小子集上修对 20、误改 14，扩大到 6,055 名可比乘客后变成修对 68、误改 81。按测试订单规模重新加权后仍为负。这也是后来会同时看不同订单规模、改判方向和每折结果的原因。[验证人群构成复验](reports/nov23_matched_learning_curve/booking_mix_confidence_transfer.json)

### 7. 第一处明显突破，金额很接近，舱层却不同

我们对消费的理解经历了三步。最初只看总额、项目数和消费差额。后来会看同行者如何分配开支。11 月 26 日开始，进一步看金额在某些整数附近特别集中的现象。

本次复盘从官方训练表取出地球乘客、五项完整、有正消费且舱层已知的记录，能看到一个直观例子。

| 五项消费之和 | E 层 | F 层 | G 层 | 合计 |
|---:|---:|---:|---:|---:|
| 788 | 37 | 0 | 0 | 37 |
| 804 | 0 | 36 | 0 | 36 |
| 809 | 0 | 2 | 44 | 46 |

总额 804 和 809 只差 5。用宽度 64 分箱时这三个金额都落在 768–831，但舱层分布差异很大。这三行是为了说明现象事后挑出的例子。真正的实验把所有符合条件的乘客放在一起做对照。

**辅助任务是猜舱层。** 在训练和无传送标签的测试名单中，选出 6,600 名已知舱层、完整正账单乘客。设总额为 S、正消费项目数为 k，使用 2S + k 作为金额坐标，相当于给每项正消费补半个单位再放大两倍。按订单分五折，用其他订单估计各母星、各舱层的金额分布，给出八种舱层的概率。

| 对照方案 | 舱层预测准确率 |
|---|---:|
| 只用宽范围的金额分布 | 62.79% |
| 同时保留局部金额峰值 | **78.53%** |
| 保留宽范围规律，把窄峰在区间内错开 | 55.12% |

这组对照说明精细金额确实带有舱层信息。**78.53% 是辅助任务的准确率**，不代表传送预测的成绩。直接用精确金额对应的传送率调整旧判断，另一项 6,055 人实验只有 33 修、46 伤。最终有效的做法是把舱层概率交给 TabICL，在基础 TabICL 同意旧判、加新特征后翻转时才考虑修改，再接六模型复核。六模型复核要求账单完整且有正消费，六个挑战模型和此前 18 个模型族中至少 10 个都反对原判。[复核条件](reports/proposal_n26_six_way_dispute/selection.json) · [计算代码](price_implied_deck_n26.py) · [三组舱层对照](reports/nov23_matched_learning_curve/price_implied_deck.json)

**实际提交有过一次失败。** 11 月 26 日，账单舱层版连带之前的其他改动，只得 0.81412。六模型版为 0.81552。当天十次均未超过 0.81739。回头比较各自的直接前序，发现这两步各自有贡献，于是把它们单独接回 0.81739 的九票版。

- 8,532 名可比训练乘客中修对 146 人、误改 79 人，八折中七折提高。
- 11 月 27 日的正式文件改变 111 个判断，公榜 **0.81739 → 0.82277**，净多对约 23 人。
- 跟着把改动扩大到 161 人，多改的 50 人对分数没有净贡献，仍为 0.82277。

这次成绩属于“账单舱层特征加六模型复核”这两步的合并效果。由于我们先看过前序公榜表现，再选择接回哪些步骤，它也带有事后筛选的影响。[两步复验](reports/nov23_matched_learning_curve/rebase_fare_six.json) · [提交选择记录](reports/proposal_n26_champion_fare_six/selection.json)

### 8. 分消费状态和改判方向，继续处理缺失账单

11 月 27 日区分由否改是和由是改否的门槛，用八折多数支持筛选，达到 0.82370。28 日尝试按完整账单、同行分摊、模型分歧等条件继续扩展，未提高。29 日把没有已知正消费的人单独建模，达到 0.82440。再依次考虑不同服务共同出现的模式、舱位与账单的一致性，到 0.82464 和 0.82534。

12 月 1 日，针对缺少部分金额的乘客，在其他订单里找 16 名相似且账单完整的人。最近一人的填补和 16 人平均估计都支持改变旧判，同时原始输入和随机填补对照仍支持旧判，且五套复验至少三套通过，才修改。相对同分的直接前序 59194640 改 7 人，达到 **0.82651，第 47 / 2,239**。若和 11 月 29 日同为 0.82534 的 59109605 比，两份文件相差 45 人。两个数字选用的参照文件不同。[缺项账单选择条件](reports/proposal_d01_replicated_missing_receipts/selection.json)

**一次明确的负结果。** 我们专门核对了 11 月 30 日的十版和 12 月 1 日的两版。与各自直接前序相比，12 版本地都提高，公榜却是 0 次提高、2 次持平、10 次下降。这是指定的 12 版，并非这两天全部提交。开发结果被反复查看、历史预测覆盖不完整、验证人群构成不同，都是可能的解释。[逐版对照数据](reports/nov23_matched_learning_curve/audit_local_public_agreement_d01.json)

## 四、12 月 2 日至 13 日，更换表格模型，再收缩改动范围

### 9. 第二处明显突破，让 Causilo 与旧判断合作

12 月 2 日引入 Causilo。它可以根据一批带标签的参考乘客，为新乘客输出传送概率。我们在看到这两次公榜分数前，先固定了两个版本的权重。

| 方案 | 相对 59199611 的测试改判 | 公榜分 | 折算净增 |
|---|---:|---:|---:|
| 12 月 1 日原版 | — | 0.82651 | — |
| 单用 Causilo | 265 人 | 0.83048 | 17 人 |
| Causilo 加入原版判断 | 41 人 | **0.83235** | **25 人** |

融合用的是旧版的二元判断。把新模型的传送概率 p 换成赔率 p / (1 − p)。旧版判为传送，赔率乘 2。旧版判为未传送，赔率除 2。最后换回概率并按 0.5 分类。等价于旧版判否时，新概率至少要到 2/3 才能改成是。旧版判是时，新概率低于 1/3 才改成否。

例如旧版判否，新模型给 60%，融合后约为 42.86%，维持否。如果给 75%，融合后是 60%，改为是。这样保留了过去从同行和票价中得到的一部分信息，也允许新模型在把握较大时推翻旧判。

单用 Causilo 在 8,532 名有历史预测的乘客中修对 257、误改 275，本地净减 18，公榜反而上涨。加入旧版判断的同口径结果为 60 修、51 伤。本地与公榜有时连改进方向都会相反。[单模型验证](reports/proposal_rank_first_causilo_default/selection.json) · [融合验证](reports/proposal_rank_first_causilo_incumbent/selection.json) · [实际公式](prepare_causilo_first_release.py)

### 10. 继续提高的关键是给模型看哪些参考乘客

把母星、目的地、舱层、舷侧、休眠、VIP、年龄、分项消费、缺失状态等编码。对训练乘客做 K-Means 聚类，得到六个中心。每个中心从全部训练乘客中取距离最近的 2,048 人作为参考名单，各名单允许重叠。待预测乘客按最近中心选择参考名单。整单验证时，被评估订单不能进入该折的参考名单。[分区方式](experiments/causilo_cluster_context_d02/geometry.py) · [参考样本选择](experiments/causilo_cluster_context_d02/run.py)

- **12 月 2 日**，把按有无正消费分组和六簇检索的预测变化加入原组合，达到 0.83282。继续调整分区预测到 0.83329，四成员版到 **0.83376，第 11 / 2,260**。当天相对前一天最佳只改 61 人，折算净增 31 人。
- **12 月 3 日**，完整试过旧模型强度、连续概率堆叠、TabICL 的多视图和表征、八成员 Causilo 等十版，无一超过 0.83376。
- **12 月 4 日**，八成员分区搭配四成员普通预测，0.83422，首次进入前十。引入 TabICL 学到的乘客表征辅助选择相似乘客，达到 0.83493。再用模型对训练标签变化的敏感程度辅助检索，达到 0.83539。
- **12 月 5 日**，用其他折的近邻信息校准预测，达到 0.83586。后来有四份不同的预测文件同分。
- **12 月 6 日**，先对四个 0.83586 版本取概率均值。根据同母星、同舷、编号接近等条件推定另一个订单中的潜在搭档，加入十个可见属性。分别训练有无搭档字段的 CatBoost，将两者对数赔率差的四分之一加到均值对应的对数赔率上。相对直接前序 59425633 改了 4 人，达到 **0.83633**。[四版平均](reports/proposal_rank_first_tied_probability_mean/selection.json) · [搭档特征比较](reports/proposal_rank_first_cross_booking_partner_features/selection.json) · [重放代码](scored_partner_incumbent.py)

12 月 2–6 日共 47 次提交，公榜从 0.82651 提到 0.83633，折算净多对 42 人，其中 31 人来自 12 月 2 日两个端点间的变化。

**另一项未进入正式方案的研究。** 12 月 4 日我们尝试根据舱号、船舷、登记顺序和同行者重建缺失舱位。对已知舱位做遮挡验证，加入母星约束后，1,250 人中有 933 人能得到唯一结果，且这部分均与原值一致。放到传送预测上，普通 TabICL 与 CatBoost 组合在 198 名相关乘客中由 157 人正确增至 162 人，但将该改动接到当时最佳方案的本地复验后，全体少对 1 人。能重建输入字段，不保证能改善最终分类。[舱位重建记录](reports/cabin_slot_matching_d04/joint_reconstruction.json) · [后续比较](reports/cabin_slot_matching_d04/)

### 11. 12 月 10 日至 13 日，阈值、输入表示与邻居残差

12 月 7–9 日没有新的正式评分回执。12 月 10 日开始时仍是 0.83633，排名从此前的第 11 变为第 13。

**12 月 10 日的十次尝试全部未超过原版。** 我们放大、缩小已有校正，改变损失函数，按乘客状态重新融合，并试了 4,096 人参考集。最好的全局阈值 0.525 得 0.83610。单用 4,096 人参考集的版本改判 221 人，降至 0.82440。[当天回执](reports/final_ten_d10/after.json)

**12 月 11–12 日只得到很小的进步。** 旧版的 1,326 个历史错例里，1,016 人原始字段齐全。继续补缺的收益有限。我们尝试 Lq、Brier、Focal 损失、随机特征子集、LightGBM、XGBoost，并改变原模型看到的输入表示。11 日将特征符号反向的结果与原始方向等权平均对数赔率，改 2 人到 0.83680。12 日用另一套母星、目的地类别顺序下的反向视图替换分区组件，较前一日最佳改 1 人到 0.83703。这是先后替换组件的过程。[11 日记录](reports/online_iteration_d11/summary.json) · [12 日实际配方](reports/proposal_d12_second_category_order_reversed/selection.json)

**12 月 13 日改用相似乘客的预测误差。** 先用其他订单训练，得到参考乘客的折外概率。用真实结果减去预测概率，观察模型在哪些相似人群上系统性偏高或偏低。无已知正消费的乘客按舱位和人口属性找邻居。地球乘客另按 TabICL 表征、原始属性和预测风险找邻居。两种校正加到原模型的对数赔率上，有重叠时都保留。

这个版本在 1,033 名匹配留出乘客上从 848 人正确降为 847 人。在正式文件中只改了 8 人，公榜却从 0.83703 升至 **0.83797，第 11 / 2,354**。同一天最后三版分别改 92、111、318 人，分数为 0.82908、0.83119、0.82347。其中最后一版去掉了旧模型的固定投票并等权混合新旧全量模型，损失最大。[邻域校正与三套本地结果](reports/proposal_d13_neighborhood/selection.json) · [当天十次明细](reports/online_iteration_d13/summary.json)

## 五、12 月 14 日至 16 日，Mac 和 4090 是怎样配合的

### 12. 先固定原版，再检验哪些局部改动经得起重训

12 月 14 日的大范围新模型在测试集上改了 195 人，公榜只有 0.82698。我们随后只取其中可以单独核对的一段校正，保留早期组合。

1. **校正前后一致性。** 校正前的本地模型必须同意当时最佳 59789584。校正后要翻转判断，且置信度在同批乘客中的排名上升。
2. **六次重训。** 分别按随机订单和连续编号分组，各分三份。每次去掉其中一份，重训校正部分。原方案支持且六次里至少四次支持，才保留。
3. **结果。** 24 处通过，11 人从否改是、13 人从是改否。公榜到 0.83843，折算约修对 13 人、误改 11 人，净增 2 人。说明同一规则多次重训相对一致，仍然可能有不少误改。[重训筛选](reports/proposal_d14_late_stable/selection.json) · [本地比较](reports/local_d14/late_stable.json)

下一步保护这 24 处，检查原来五个判断均为否的人。只有两套价格分区模型、两档舱层模型、共用消费模型都给出至少 0.60 的概率时才上调。新增 10 人，公榜 **0.83937**，折算净多对 4 人。提交编号 59879182，实际时间是 12 月 15 日 01:06，归入 12 月 14 日开始的十次实验批次。[四模型规则](reports/proposal_d14_four_vote/selection.json) · [跨日批次](reports/online_iteration_d14/after.json)

### 13. 没有提交时，Mac 在做哪些研究

12 月 15 日，我们在训练集反复比较分区、年龄缺失、详细账单、邻舱及概率校正。下表记录部分开发过程。各行使用的折外预测组合有所不同，所有行均为本地结果。

| 实验 | 本地判对人数 / 8,693 | 观察到的限制 |
|---|---:|---|
| [分区上下限和账单校正](reports/local_d15/regional_floor.json) | 7,529 | 统一四折。分区选择参考过开发结果，换成六折、十二折重新选区出现回退 |
| [只对付费乘客混合九套折外预测](reports/local_d15/payer_pool.json) | 7,538 | 修对 55、误改 46。无正消费乘客保留统一四折 |
| [相近原概率内再比较账单差异](reports/local_d15/joined_bill.json) | 7,547 | 比 7,545 人版净多 2 人，订单重采样区间为 −3 至 +8 人 |
| [合并两种邻舱校正](reports/local_d15/cabin_union.json) | 7,552 | 修对 7、误改 2，区间为 −1 至 +11 人 |
| [计入账单参数的不确定性](reports/local_d15/posterior_curve.json) | **7,553，86.89%** | 只让 1 人的概率从 0.499875 变到约 0.500342。逐套移除预测后均没有净提升 |

当时九套预测有 858 个共同错误，最后多对的那个人并不在这 858 人里。我们还保存了地球无正消费组下调 75 人的方案、叠加同行改动后的 145 人方案，以及撤回一处下调的 74 人方案。同行部分多出的 70 人，在若干划分上有退步风险。旧版缺少可完全对齐的历史预测，只能用近似重建的票来模拟部分条件。次日公榜证实，前两类改动单独提交都没能提分。[74 人版本](reports/local_d15/location_veto.json) · [同行增量检验](reports/local_d15/party_panels.json)

### 14. 4090 的离线工作和外部票价来源

12 月 15–16 日，4090 在 Linux 项目副本上做离线重训、候选比较和独立复核，Mac 保存既有正式预测并负责提交。两边按乘客编号、数据哈希和实际分类对齐。服务器的全量模型与 Mac 历史最佳有数百个不同判断，不能把两个版本的全部差异都归给刚加入的一项特征。

**要区分两种“票价”。** 11 月的金额峰值来自比赛给出的五项消费。12 月中旬我们另行读取了 [Titanic3 历史表](https://hbiostat.org/data/repo/titanic3.csv) 的舱等、票价、船票、年龄、亲属人数、登船港等字段，没有读取历史生还标签。[读取字段与哈希](experiments/bills_d14/fare_source.py)

一个探索性检验是假设火星乘客与历史二等舱存在金额对应，把历史票价放大 100 倍，给每项正消费补 0.5。1,314 个火星完整正账单中有 273 笔与最近票价的距离不超过 1.25。将金额分别加 16、减 16 后，匹配数降至 68、83。这个现象支持进一步试验，只能说明分布有重合，无法据此确认比赛数据的生成方式。

服务器上几条值得记录的结果如下。

- **恢复 Causilo 和原有校正。** 在相同的两套整单划分和一套连续编号划分上，V16 分别判对 7,471、7,495、7,485 人。后面把独行登记密度和公开票价先验分别与这套同机基线比较。
- **V17 复现 Mac 开发组合。** 从 7,553 人出发，按 G 层付费独行者附近的登记密度校正，到 7,555 / 8,693，约 86.91%。各划分有升有降，这项变化在对应的全量测试预测上没有改变任何人的分类。它没有产生一份更高的公榜提交。
- **V18–V19 的 47 档历史二等舱票价。** 加入公开票价先验，前三套验证净增 8、5、6 人。额外一套整单五折从 7,469 到 7,470，净增 1 人，按订单重采样的 95% 区间为 −2 至 +4 人。同一次复验中独行密度版少对 6 人。最终优先试票价差异。[服务器核对包](reports/online_iteration_d16/server_manifest.json)
- **其他路线。** V24 的纯概率校正三套分别净增 13、5、−6 人，迁移后当日第 5 次公榜持平。V29 的双票替换在主划分增 9 人，V30 复验为 −3、+2。另一项区域价格校正三次为 +5、−4、−6。后两项没有进入最终文件。

服务器记录位于 4090 的 `~/projects/kaggle/EXPERIMENT_LOG.md`、`reports/server_v16/record/report.md` 和 `reports/server_v30/{tracks,paired}/README.md`。这些文件只在服务器副本中，本仓库保留了实际提交使用的对照包。日志里的 20261219、20261220、20261223 等数字是划分种子。


### 15. 最后十次提交，哪些留了下来

12 月 16 日开场，已有 242 份记录，账号最高 0.83937，排名第 9 / 2,370。下表中累计变动人数统一与开场版本 59879182 比较。加粗的四行进入最终文件。[开场记录](reports/online_iteration_d16/before.json) · [最后十次正式评分](reports/online_iteration_d16/after.json)

| 次序 | 实际起点 | 改动内容 | 累计变动人数 | 公榜分 | 提交编号 |
|---|---|---|---:|---:|---|
| 1 | 昨日最佳 | 地球无正消费下调 | 74 | 0.83516 | 59944704 |
| 2 | 昨日最佳 | 两套综合概率均不低于 0.60 | 44 | 0.83843 | 59944759 |
| 3 | 昨日最佳 | 同行订单单独修正 | 70 | 0.83656 | 59944779 |
| **4** | 昨日最佳 | 迁移服务器票价先验的增量 | 5 | **0.84007** | 59944820 |
| 5 | 第 4 版 | 增加概率校正 | 17 | 0.84007 | 59944854 |
| 6 | 第 4 版 | 追加航线与舱位修正 | 11 | 0.83960 | 59944943 |
| **7** | 第 4 版 | 两套综合与两套账单模型均达到 0.60 | 19 | **0.84288** | 59944973 |
| **8** | 第 7 版 | 四个早期价格模型均判正 | 24 | **0.84404** | 59945123 |
| 9 | 第 8 版 | 完整账单八项一致上调 | 28 | 0.84404 | 59945427 |
| **10** | 第 8 版 | 缺一项账单且四项均判正 | 29 | **0.84428** | 59945444 |

前三次改动各自都低于原版。第 2 次尤其值得复盘，两套综合模型同时达到六成时共上调 44 人，公榜反而净少对约 4 人。第 7 次在此基础上增加两套单独账单模型也达到六成的条件，只剩 14 人。这是最后一天提升最大的一步。

| 进入最终版本的步骤 | 当时实际使用的条件 | 新增改判 | 较直接起点净多对约 |
|---|---|---:|---:|
| [第 4 次](reports/proposal_d16_fare_delta/selection.json) | 4090 票价版与 Mac 最佳差 318 人，同一服务器有无票价先验只差 6 人。保留原有受保护的判断，只接收与 Mac 旧判方向匹配的增量 | 下调 5 人 | +3 |
| [第 7 次](reports/proposal_d16_bill_fare/selection.json) | 两个历史模拟判断都为否，两套综合和两套账单概率都至少为 0.60 | 上调 14 人 | +12 |
| [第 8 次](reports/proposal_d16_price_vote/selection.json) | 原五个判断都为否，两个价格分区模型、两档舱层模型和共用消费模型都至少为 0.50 | 上调 5 人 | +5 |
| [第 10 次](reports/proposal_d16_partial/selection.json) | 账单恰好缺一项，两套历史判断都为否，两套综合和两套账单概率都至少为 0.50 | 上调 5 人 | +1 |

第 4 次升到第 7 名，第 7 次升到第 4 名。第 5、9 次追平起点，保留改动较少的一版。第 6 次掉分。最终版本沿着 **59879182 → 59944820 → 59944973 → 59945123 → 59945444** 产生，没有把十份结果平均。第 10 次的历史模拟只涉及 4 人，修对 3 人、误改 1 人，因此不能仅凭这次提分就说这条规则稳定有效。

## 六、最后交付的是什么，我们能确认什么

**最终方案是一套逐步更新的分类组合。** 先用同行、舱位、消费和多模型复核形成旧判断，再由 Causilo 结合全局和分区参考样本更新概率，保留旧判断对改判门槛的影响。后续加入表征检索、跨订单搭档、邻域误差和价格相关模型。最后对满足条件的少数人更新分类，其他人保留前一版判断。部分组件后来被替换，早期尝试过的所有模型并没有同时进入最终投票。

**实际协作方式。** 这个项目使用了 AI Agent 辅助编写代码、并行探索候选、检查历史预测和整理回执。Mac 与 4090 的离线实验分开记录，最后一轮通过 Mac 单一入口逐次提交。实验中保存过划分、输入字段、训练结果、实际预测、文件哈希和提交编号。遇到同分版本时需要核对文件本身，因为同分的乘客名单可能不同。代码和摘要在 Git 中，原始数据、模型权重和大部分预测缓存只保留在实验设备上。

**成绩的边界。** 公开榜按全体测试乘客计分。部分特征用到了无标签测试名单的整体分布，后期还用了公开历史票价。我们没有测试乘客的逐人真实传送标签。多次根据整体公榜成绩保留版本，存在选型偏差。86.89% 和 86.91% 是反复试验后的本地开发组合，84.428% 是正式提交的公榜分。三者的计算数据和配方不同，不能相减当作泛化误差。此前探索中设过的 95% 和 98% 目标都没有达到。

**对这个过程的三个判断**

1. 最有启发的是账单峰值实验。把金额故意错开后效果显著下降，比单看特征重要性更能说明模型利用了何种信息。辅助任务有效后，还得在最终分类上再试一次。
2. 最容易误判的是小样本验证。独行者占比从 94.7% 变成 54.7%，近邻规则就可能从有益变成有害。做过很多次划分也不等于拿到了很多批独立数据。
3. 最需要改的是评估流程。如果重做，应提前留出一整批从未参与筛选的订单，冻结包括特征构造、模型选择和改判阈值在内的完整流程，再统一测试一次。另设一组只用训练名单估计分布的对照，评估移到全新乘客名单时的效果。这两项是复盘后的建议，尚未完成。

### 怎样复核数字

公榜正确数按最接近的整数折算，即 `round(公榜分 × 4277)`。若两个二分类文件改动 D 行，正确数净增 G，则改对数约为 (D + G) / 2，误改数约为 (D − G) / 2。这里只做总量核算，不能据此给具体乘客贴标签。

| 比较范围 | 改判 | 折算改对 | 折算误改 | 净增正确 | 公榜增幅 |
|---|---:|---:|---:|---:|---:|
| 首版 → 最终版 | 378 | 269 | 109 | 160 | 3.741 个百分点 |
| 12 月 16 日开场 → 最终版 | 29 | 25 | 4 | 21 | 0.491 个百分点 |

末日的 24 人上调、5 人下调描述预测方向。25 人改对、4 人误改描述正确与否。两组数字回答不同问题。第三名当时领先约 71 个净正确判断。

[最终重放代码](online_iteration_d16.py) 中的 `scored()` 只读取已保存的预测和回执。在保留本机缓存的项目目录内执行以下命令可复核最后四步，预期返回 4277，不发起提交。

```bash
.venv/bin/python -B -c "from online_iteration_d16 import scored; print(len(scored()[0]))"
```

## 附录 · 252 次正式提交原始记录

按提交开始时间排序。点击编号可查看原始回执。结果列与当时历史最高分比较，和实验直接前序可能不同。保留原始版本名，便于按名称查找配置。

<details>
<summary>展开完整流水，含所有未提分版本</summary>

| 序号 | 北京时间 | 版本 | 公榜 | 结果 | 回执 |
|---:|---|---|---:|---|---:|
| 1 | 11/12 14:29:40 | `v6_no_id_features` | 0.80687 | 首版 | [58263745](reports/run_002/online_attempts/20261112T062940497588Z.json) |
| 2 | 11/12 15:34:24 | `v34_contrasts_spatial` | 0.80967 | 新高 | [58265401](reports/proposal_run012/online_attempts/20261112T073424626122Z.json) |
| 3 | 11/12 22:28:55 | `v44_seed_ensemble` | 0.80944 | 低于最佳 | [58275856](reports/proposal_batch_v44/online_attempts/20261112T142855233696Z.json) |
| 4 | 11/12 22:40:42 | `v65_TabPFN_default32` | 0.80664 | 低于最佳 | [58276170](reports/proposal_batch_pfn32/online_attempts/20261112T144042233492Z.json) |
| 5 | 11/12 22:44:02 | `v71_Mitra2_zeroshot` | 0.81155 | 新高 | [58276251](reports/proposal_batch_mitra2/online_attempts/20261112T144402339906Z.json) |
| 6 | 11/12 22:57:13 | `v56_nested_linear_leaf` | 0.80289 | 低于最佳 | [58276576](reports/proposal_a_linear_leaf/online_attempts/20261112T145713969771Z.json) |
| 7 | 11/12 22:59:30 | `TabPFN_v2_compact8` | 0.80687 | 低于最佳 | [58276627](reports/proposal_a_pfn8/online_attempts/20261112T145930573722Z.json) |
| 8 | 11/12 23:03:48 | `v37_TabICL_engineered4` | 0.80734 | 低于最佳 | [58276759](reports/proposal_a_tabicl/online_attempts/20261112T150348918043Z.json) |
| 9 | 11/13 10:36:55 | `v80_MitraCat_mean` | 0.80804 | 低于最佳 | [58292572](reports/proposal_crossfamily_v80/online_attempts/20261113T023655669610Z.json) |
| 10 | 11/16 10:38:20 | `v74_Mitra_mirror4` | 0.80921 | 低于最佳 | [58411743](reports/proposal_nov16_mirror/online_attempts/20261116T023820598348Z.json) |
| 11 | 11/16 16:27:11 | `v82_TabDPT13_full8` | 0.80687 | 低于最佳 | [58423221](reports/proposal_nov16_tabdpt/online_attempts/20261116T082711151879Z.json) |
| 12 | 11/16 17:19:09 | `v81_Mitra_full_episode50` | 0.81412 | 新高 | [58424738](reports/proposal_nov16_full_episode/online_attempts/20261116T091909572464Z.json) |
| 13 | 11/16 18:22:57 | `v83_Kumo_medium8` | 0.80851 | 低于最佳 | [58426834](reports/proposal_nov16_kumo/online_attempts/20261116T102257033351Z.json) |
| 14 | 11/16 21:34:02 | `v76_Mitra_lastblock100` | 0.81155 | 低于最佳 | [58431795](reports/proposal_nov16_lastblock/online_attempts/20261116T133402167471Z.json) |
| 15 | 11/16 21:38:38 | `v86_Mitra_prior_adapt_equal2` | 0.81271 | 低于最佳 | [58431944](reports/proposal_nov16_prior_adapt/online_attempts/20261116T133838181698Z.json) |
| 16 | 11/16 23:47:43 | `v85_Mitra_group_episode50` | 0.81248 | 低于最佳 | [58436119](reports/proposal_nov16_group_episode/online_attempts/20261116T154743071608Z.json) |
| 17 | 11/17 02:12:24 | `v88_Mitra_full_episode50_two_seed_mean` | 0.81365 | 低于最佳 | [58439927](reports/proposal_nov16_seed_mean/online_attempts/20261116T181224066012Z.json) |
| 18 | 11/17 11:43:37 | `v93_Mitra_support3072_lifecycle` | 0.81295 | 低于最佳 | [58454737](reports/proposal_nov17_support3072_lifecycle/online_attempts/20261117T034337004379Z.json) |
| 19 | 11/17 16:51:15 | `v84_Mitra_TabDPT_Kumo_equal3` | 0.80967 | 低于最佳 | [58463124](reports/proposal_online_first_v84/online_attempts/20261117T085115823439Z.json) |
| 20 | 11/17 16:59:24 | `EXAONE_v91_CAST_online_first` | 0.80664 | 低于最佳 | [58463246](reports/proposal_online_first_exaone_fixed/online_attempts/20261117T085924358092Z.json) |
| 21 | 11/17 17:02:54 | `v81_v93_equal2_online_first` | 0.81318 | 低于最佳 | [58463400](reports/proposal_online_first_context_half/online_attempts/20261117T090254311883Z.json) |
| 22 | 11/17 17:03:31 | `v81_EXAONE_equal2_online_first` | 0.81178 | 低于最佳 | [58463424](reports/proposal_online_first_exaone_adapt_half/online_attempts/20261117T090331824840Z.json) |
| 23 | 11/17 17:59:19 | `iLTM_r128bn_native8_online_first` | 0.78138 | 低于最佳 | [58464775](reports/proposal_online_first_iltm/online_attempts/20261117T095919204178Z.json) |
| 24 | 11/17 19:27:16 | `v95_Mitra_contrasts_fixed15_online_first` | 0.80944 | 低于最佳 | [58467018](reports/proposal_online_first_contrasts15/online_attempts/20261117T112716854948Z.json) |
| 25 | 11/17 19:33:17 | `v97_v81_v44_equal2_online_first` | 0.81155 | 低于最佳 | [58467155](reports/proposal_online_first_adapt_tree_half/online_attempts/20261117T113317874554Z.json) |
| 26 | 11/17 19:42:14 | `v96_Mitra_counts_fixed15_online_first` | 0.81529 | 新高 | [58467382](reports/proposal_online_first_counts15/online_attempts/20261117T114214816867Z.json) |
| 27 | 11/17 19:43:13 | `v98_v81_v96_equal2_online_first` | 0.81365 | 低于最佳 | [58467413](reports/proposal_online_first_counts_half/online_attempts/20261117T114313509401Z.json) |
| 28 | 11/18 10:06:11 | `v101_rawMitra_nonlinear_residual_ready` | 0.80874 | 低于最佳 | [58490539](reports/proposal_ready_nonlinear_residual_v2/online_attempts/20261118T020611052500Z.json) |
| 29 | 11/18 10:48:43 | `v99_Mitra_peercryo_fixed15_ready` | 0.81342 | 低于最佳 | [58491819](reports/proposal_ready_peercryo17/online_attempts/20261118T024843727494Z.json) |
| 30 | 11/18 11:11:29 | `v104_TabDPT_numpy_retrieval256_oneview` | 0.80032 | 低于最佳 | [58492453](reports/proposal_nov18_retrieval256/online_attempts/20261118T031129923230Z.json) |
| 31 | 11/18 15:47:05 | `v106_v96_peer_cabin` | 0.81575 | 新高 | [58500453](reports/proposal_nov18_peer_cabin/online_attempts/20261118T074705276559Z.json) |
| 32 | 11/18 16:21:26 | `v107_spending_cabin_mitra_stack` | 0.80874 | 低于最佳 | [58501492](reports/proposal_top3_split_views/online_attempts/20261118T082126467882Z.json) |
| 33 | 11/18 17:24:32 | `v108_peer_bills_v106` | 0.81646 | 新高 | [58503435](reports/proposal_v108_party_bills/online_attempts/20261118T092432670422Z.json) |
| 34 | 11/18 20:53:08 | `v109_v106_hard_student_half` | 0.81201 | 低于最佳 | [58510111](reports/proposal_v109_champion_tree/online_attempts/20261118T125308310924Z.json) |
| 35 | 11/18 21:00:10 | `v110_v106_party_count_residual` | 0.81505 | 低于最佳 | [58510352](reports/proposal_v110_party_counts/online_attempts/20261118T130010623683Z.json) |
| 36 | 11/18 21:24:35 | `v111_Mitra_counts_reconstructed_manifest` | 0.81435 | 低于最佳 | [58511260](reports/proposal_v111_reconstructed_mitra/online_attempts/20261118T132435519426Z.json) |
| 37 | 11/18 21:34:58 | `v113_v108_population_weight_effect` | 0.80991 | 低于最佳 | [58511639](reports/proposal_v113_population_transfer/online_attempts/20261118T133458001221Z.json) |
| 38 | 11/19 08:52:15 | `v115_v108_consensus_and_divided_routes` | 0.81342 | 低于最佳 | [58533115](reports/proposal_v115_consensus_error_routes/online_attempts/20261119T005215540980Z.json) |
| 39 | 11/19 11:42:10 | `v116_majority_consensus_specialist` | 0.80944 | 低于最佳 | [58539379](reports/proposal_v116_majority_specialist/online_attempts/20261119T034210862164Z.json) |
| 40 | 11/19 11:44:29 | `v117_v108_consensus_only` | 0.81529 | 低于最佳 | [58539481](reports/proposal_v117_consensus_only/online_attempts/20261119T034429195067Z.json) |
| 41 | 11/21 00:19:04 | `v114_v108_three_expert_unanimous_flip` | 0.81248 | 低于最佳 | [58621742](reports/proposal_v114_error_joint/online_attempts/20261120T161904073997Z.json) |
| 42 | 11/21 00:23:14 | `v118_error_union` | 0.81318 | 低于最佳 | [58621903](reports/proposal_v118_error_union/online_attempts/20261120T162314617500Z.json) |
| 43 | 11/21 00:23:43 | `v119_error_committee` | 0.81482 | 低于最佳 | [58621921](reports/proposal_v119_error_committee/online_attempts/20261120T162343444962Z.json) |
| 44 | 11/21 00:24:11 | `v120_error_tree` | 0.81295 | 低于最佳 | [58621938](reports/proposal_v120_error_tree/online_attempts/20261120T162411049048Z.json) |
| 45 | 11/21 00:24:36 | `v121_soft_vote` | 0.80851 | 低于最佳 | [58621960](reports/proposal_v121_soft_vote/online_attempts/20261120T162436325707Z.json) |
| 46 | 11/21 00:25:00 | `v122_second_confirms` | 0.80944 | 低于最佳 | [58621977](reports/proposal_v122_second_confirms/online_attempts/20261120T162500886616Z.json) |
| 47 | 11/21 00:25:30 | `v123_matched_donor` | 0.81505 | 低于最佳 | [58621994](reports/proposal_v123_matched_donor/online_attempts/20261120T162530596277Z.json) |
| 48 | 11/21 00:25:55 | `v124_first_head` | 0.81412 | 低于最佳 | [58622013](reports/proposal_v124_first_head/online_attempts/20261120T162555845101Z.json) |
| 49 | 11/21 00:26:20 | `v125_sequential_heads` | 0.81271 | 低于最佳 | [58622030](reports/proposal_v125_sequential_heads/online_attempts/20261120T162620729238Z.json) |
| 50 | 11/21 00:26:47 | `v126_parallel_heads` | 0.81388 | 低于最佳 | [58622050](reports/proposal_v126_parallel_heads/online_attempts/20261120T162647767806Z.json) |
| 51 | 11/21 13:55:19 | `v127_sleeper_scope` | 0.81458 | 低于最佳 | [58652932](reports/proposal_v127_sleeper_scope/online_attempts/20261121T055519886837Z.json) |
| 52 | 11/21 13:58:05 | `v128_manifest_confirmation` | 0.81669 | 新高 | [58653032](reports/proposal_v128_manifest_confirmation/online_attempts/20261121T055805844173Z.json) |
| 53 | 11/21 14:10:43 | `v129_basic_manifest` | 0.81622 | 低于最佳 | [58653440](reports/proposal_v129_basic_manifest/online_attempts/20261121T061043917755Z.json) |
| 54 | 11/21 14:11:09 | `v130_relative_berth` | 0.81505 | 低于最佳 | [58653452](reports/proposal_v130_relative_berth/online_attempts/20261121T061109193342Z.json) |
| 55 | 11/21 14:12:24 | `v133_matched_margin` | 0.81318 | 低于最佳 | [58653495](reports/proposal_v133_matched_margin/online_attempts/20261121T061224557627Z.json) |
| 56 | 11/21 14:13:06 | `v134_corroborated_votes` | 0.81458 | 低于最佳 | [58653514](reports/proposal_v134_corroborated_votes/online_attempts/20261121T061306289051Z.json) |
| 57 | 11/21 14:15:48 | `v131_party_consensus` | 0.81692 | 新高 | [58653601](reports/proposal_v131_party_consensus/online_attempts/20261121T061548706760Z.json) |
| 58 | 11/21 14:16:14 | `v132_party_contrast` | 0.81552 | 低于最佳 | [58653611](reports/proposal_v132_party_contrast/online_attempts/20261121T061614054559Z.json) |
| 59 | 11/21 14:16:55 | `v135_berth_neighbors` | 0.81599 | 低于最佳 | [58653636](reports/proposal_v135_berth_neighbors/online_attempts/20261121T061655388225Z.json) |
| 60 | 11/21 14:18:57 | `v136_party_bill_likelihood` | 0.81669 | 低于最佳 | [58653698](reports/proposal_v136_party_bill_likelihood/online_attempts/20261121T061857072169Z.json) |
| 61 | 11/23 11:07:40 | `confidence_rank_trim_six_v131_locked` | 0.81295 | 低于最佳 | [58755363](reports/nov23_robust_release_center/online_attempts/20261123T030740317929Z.json) |
| 62 | 11/23 11:11:06 | `n23_budget_quarter_three_family` | 0.81131 | 低于最佳 | [58755480](reports/proposal_n23_budget_quarter_three_family/online_attempts/20261123T031106352767Z.json) |
| 63 | 11/23 11:17:22 | `n23_all_ten_expert_posterior_vote` | 0.80734 | 低于最佳 | [58755782](reports/nov23_specialist_full_manifest/online_attempts/20261123T031722017192Z.json) |
| 64 | 11/23 11:25:42 | `n23_incumbent_quarter_tabicl_budget` | 0.81084 | 低于最佳 | [58756017](reports/proposal_n23_incumbent_quarter_tabicl_budget/online_attempts/20261123T032542445601Z.json) |
| 65 | 11/23 12:03:22 | `five_release_majority` | 0.81365 | 低于最佳 | [58757514](reports/proposal_n23_five_release_majority/online_attempts/20261123T040322034612Z.json) |
| 66 | 11/23 12:21:43 | `n23_joint_basket_quarter` | 0.81318 | 低于最佳 | [58758335](reports/proposal_n23_joint_basket_quarter/online_attempts/20261123T042143058458Z.json) |
| 67 | 11/23 12:31:00 | `n23_direct_basket_quarter` | 0.81342 | 低于最佳 | [58758693](reports/proposal_n23_direct_basket_quarter/online_attempts/20261123T043100517757Z.json) |
| 68 | 11/23 12:31:29 | `n23_sleep_basket_joint_quarter` | 0.81084 | 低于最佳 | [58758705](reports/proposal_n23_sleep_basket_joint_quarter/online_attempts/20261123T043129591520Z.json) |
| 69 | 11/23 12:36:39 | `n23_posterior_spending_risk` | 0.81412 | 低于最佳 | [58758940](reports/proposal_n23_posterior_spending_risk/online_attempts/20261123T043639487702Z.json) |
| 70 | 11/23 12:38:43 | `n23_partition_residual` | 0.81178 | 低于最佳 | [58759013](reports/proposal_n23_partition_residual/online_attempts/20261123T043843821439Z.json) |
| 71 | 11/24 10:21:00 | `n23_service_pair_zero_donor` | 0.81084 | 低于最佳 | [58806259](reports/proposal_n23_service_pair_zero_donor/online_attempts/20261124T022100706478Z.json) |
| 72 | 11/24 10:26:01 | `n23_service_bag_quarter` | 0.81529 | 低于最佳 | [58806456](reports/proposal_n23_service_bag_quarter/online_attempts/20261124T022601288325Z.json) |
| 73 | 11/24 10:33:05 | `n23_half_roster_disagreement` | 0.81248 | 低于最佳 | [58806722](reports/proposal_n23_half_roster_disagreement/online_attempts/20261124T023305490494Z.json) |
| 74 | 11/24 10:35:00 | `n23_adaptive_bill_prior` | 0.81225 | 低于最佳 | [58806798](reports/proposal_n23_adaptive_bill_prior/online_attempts/20261124T023500913669Z.json) |
| 75 | 11/24 11:11:10 | `n23_service_pair_quarter` | 0.81038 | 低于最佳 | [58808201](reports/proposal_n23_service_pair_quarter/online_attempts/20261124T031110606419Z.json) |
| 76 | 11/24 11:31:25 | `n23_registration_tree_quarter` | 0.81155 | 低于最佳 | [58808940](reports/proposal_n23_registration_tree_quarter/online_attempts/20261124T033125166561Z.json) |
| 77 | 11/24 12:08:24 | `n23_three_corrections_mean` | 0.81412 | 低于最佳 | [58810277](reports/proposal_n23_three_corrections_mean/online_attempts/20261124T040824439312Z.json) |
| 78 | 11/24 12:27:21 | `n24_random_subspace` | 0.81435 | 低于最佳 | [58810954](reports/proposal_n24_random_subspace/online_attempts/20261124T042721242061Z.json) |
| 79 | 11/24 12:28:52 | `n23_personal_bill_quarter` | 0.81318 | 低于最佳 | [58811011](reports/proposal_n23_personal_bill_quarter/online_attempts/20261124T042852177019Z.json) |
| 80 | 11/24 12:29:55 | `n24_two_family_support` | 0.80921 | 低于最佳 | [58811050](reports/proposal_n24_two_family_support/online_attempts/20261124T042955172487Z.json) |
| 81 | 11/25 15:01:37 | `n24_selected_dissent` | 0.81739 | 新高 | [58873426](reports/proposal_n24_selected_dissent/online_attempts/20261125T070137804381Z.json) |
| 82 | 11/25 15:03:00 | `n24_solo_random_nine` | 0.81552 | 低于最佳 | [58873486](reports/proposal_n24_solo_random_nine/online_attempts/20261125T070300670114Z.json) |
| 83 | 11/25 15:03:31 | `n24_bagged_net_edits` | 0.81529 | 低于最佳 | [58873513](reports/proposal_n24_bagged_net_edits/online_attempts/20261125T070331240320Z.json) |
| 84 | 11/25 15:16:26 | `n25_selected_tree_pair` | 0.81061 | 低于最佳 | [58874042](reports/proposal_n25_selected_tree_pair/online_attempts/20261125T071626732102Z.json) |
| 85 | 11/25 20:21:04 | `n25_certified_tree` | 0.81529 | 低于最佳 | [58886596](reports/proposal_n25_certified_tree/online_attempts/20261125T122104052151Z.json) |
| 86 | 11/25 20:32:44 | `n25_certified_bill_margins` | 0.81622 | 低于最佳 | [58887195](reports/proposal_n25_certified_bill_margins/online_attempts/20261125T123244024827Z.json) |
| 87 | 11/25 20:42:48 | `n25_replica_supported_dissent` | 0.81575 | 低于最佳 | [58887684](reports/proposal_n25_replica_supported_dissent/online_attempts/20261125T124248782053Z.json) |
| 88 | 11/25 21:07:45 | `n25_frozen_binary` | 0.81458 | 低于最佳 | [58888895](reports/proposal_n25_frozen_binary/online_attempts/20261125T130745304991Z.json) |
| 89 | 11/25 21:09:13 | `n25_frozen_binary_confirmed` | 0.81529 | 低于最佳 | [58888964](reports/proposal_n25_frozen_binary_confirmed/online_attempts/20261125T130913094746Z.json) |
| 90 | 11/25 21:14:51 | `n25_frozen_binary_matched_support` | 0.81458 | 低于最佳 | [58889212](reports/proposal_n25_frozen_binary_matched_support/online_attempts/20261125T131451158073Z.json) |
| 91 | 11/26 08:07:56 | `n25_confirmed_random_fields` | 0.81692 | 低于最佳 | [58916339](reports/proposal_n25_confirmed_random_fields/online_attempts/20261126T000756035963Z.json) |
| 92 | 11/26 08:09:13 | `n25_awake_personal_tabicl` | 0.81155 | 低于最佳 | [58916421](reports/proposal_n25_awake_personal_tabicl/online_attempts/20261126T000913840217Z.json) |
| 93 | 11/26 08:13:17 | `n25_awake_error_confirmation` | 0.81669 | 低于最佳 | [58916666](reports/proposal_n25_awake_error_confirmation/online_attempts/20261126T001317063828Z.json) |
| 94 | 11/26 08:15:23 | `n26_dispute_band` | 0.81201 | 低于最佳 | [58916785](reports/proposal_n26_dispute_band/online_attempts/20261126T001523211037Z.json) |
| 95 | 11/26 08:19:19 | `n26_joint_dispute_awake` | 0.80851 | 低于最佳 | [58916987](reports/proposal_n26_joint_dispute_awake/online_attempts/20261126T001919421953Z.json) |
| 96 | 11/26 08:22:23 | `n26_consensus_review` | 0.80991 | 低于最佳 | [58917149](reports/proposal_n26_consensus_review/online_attempts/20261126T002223997807Z.json) |
| 97 | 11/26 08:25:41 | `n26_fare_deck` | 0.81412 | 低于最佳 | [58917290](reports/proposal_n26_fare_deck/online_attempts/20261126T002541273086Z.json) |
| 98 | 11/26 08:30:05 | `n26_six_way_dispute` | 0.81552 | 低于最佳 | [58917457](reports/proposal_n26_six_way_dispute/online_attempts/20261126T003005834939Z.json) |
| 99 | 11/26 08:31:36 | `n26_tabnet_attention` | 0.81505 | 低于最佳 | [58917525](reports/proposal_n26_tabnet_attention/online_attempts/20261126T003136937582Z.json) |
| 100 | 11/26 08:35:13 | `n26_historical_veto` | 0.81599 | 低于最佳 | [58917653](reports/proposal_n26_historical_veto/online_attempts/20261126T003513733446Z.json) |
| 101 | 11/27 08:24:51 | `n26_champion_fare_six` | 0.82277 | 新高 | [58972881](reports/proposal_n26_champion_fare_six/online_attempts/20261127T002451617384Z.json) |
| 102 | 11/27 08:29:54 | `n26_joint_fare_foundations` | 0.82277 | 追平 | [58973096](reports/proposal_n26_joint_fare_foundations/online_attempts/20261127T002954087608Z.json) |
| 103 | 11/27 08:33:18 | `n27_unpaid_group_transfer` | 0.82183 | 低于最佳 | [58973236](reports/proposal_n27_unpaid_group_transfer/online_attempts/20261127T003318948850Z.json) |
| 104 | 11/27 08:37:38 | `n27_directional_foundation` | 0.82370 | 新高 | [58973378](reports/proposal_n27_directional_foundation/online_attempts/20261127T003738914510Z.json) |
| 105 | 11/27 08:52:23 | `n27_independent_tabnet` | 0.82066 | 低于最佳 | [58973900](reports/proposal_n27_independent_tabnet/online_attempts/20261127T005223756398Z.json) |
| 106 | 11/27 08:56:20 | `n27_joint_masked_fare` | 0.82277 | 低于最佳 | [58974048](reports/proposal_n27_joint_masked_fare/online_attempts/20261127T005620588100Z.json) |
| 107 | 11/27 09:13:02 | `n27_three_payment_states` | 0.82370 | 追平 | [58974639](reports/proposal_n27_three_payment_states/online_attempts/20261127T011302622743Z.json) |
| 108 | 11/27 09:16:06 | `n27_independent_payment_arbitration` | 0.82347 | 低于最佳 | [58974765](reports/proposal_n27_independent_payment_arbitration/online_attempts/20261127T011606187336Z.json) |
| 109 | 11/27 09:23:09 | `n27_receipt_mitra_party_union` | 0.82370 | 追平 | [58975011](reports/proposal_n27_receipt_mitra_party_union/online_attempts/20261127T012309411024Z.json) |
| 110 | 11/27 09:27:21 | `n27_joint_error_experts` | 0.82160 | 低于最佳 | [58975157](reports/proposal_n27_joint_error_experts/online_attempts/20261127T012721334853Z.json) |
| 111 | 11/28 22:26:41 | `n27_conditional_party_allocation` | 0.82183 | 低于最佳 | [59056549](reports/proposal_n27_conditional_party_allocation/online_attempts/20261128T142641366756Z.json) |
| 112 | 11/28 22:31:41 | `n27_complete_receipt_average` | 0.82370 | 追平 | [59056724](reports/proposal_n27_complete_receipt_average/online_attempts/20261128T143141378203Z.json) |
| 113 | 11/28 22:33:29 | `n28_divided_manifest_axes` | 0.82277 | 低于最佳 | [59056781](reports/proposal_n28_divided_manifest_axes/online_attempts/20261128T143329199932Z.json) |
| 114 | 11/28 22:34:48 | `n28_unanimous_architecture_opposition` | 0.82230 | 低于最佳 | [59056829](reports/proposal_n28_unanimous_architecture_opposition/online_attempts/20261128T143448906751Z.json) |
| 115 | 11/28 22:44:07 | `n28_deletion_confirmed_routes` | 0.82324 | 低于最佳 | [59057191](reports/proposal_n28_deletion_confirmed_routes/online_attempts/20261128T144407975478Z.json) |
| 116 | 11/28 22:45:56 | `n28_unanimous_payment_dispatch` | 0.82347 | 低于最佳 | [59057253](reports/proposal_n28_unanimous_payment_dispatch/online_attempts/20261128T144556506379Z.json) |
| 117 | 11/28 23:03:21 | `n28_repeated_block_response` | 0.82137 | 低于最佳 | [59057949](reports/proposal_n28_repeated_block_response/online_attempts/20261128T150321519990Z.json) |
| 118 | 11/28 23:16:16 | `n28_joint_foundation_raw` | 0.82300 | 低于最佳 | [59058448](reports/proposal_n28_joint_foundation_raw/online_attempts/20261128T151616071609Z.json) |
| 119 | 11/28 23:19:17 | `n28_tied_raw_crosscheck` | 0.82370 | 追平 | [59058577](reports/proposal_n28_tied_raw_crosscheck/online_attempts/20261128T151917119198Z.json) |
| 120 | 11/28 23:23:59 | `n28_profile_and_bill_review` | 0.82370 | 追平 | [59058727](reports/proposal_n28_profile_and_bill_review/online_attempts/20261128T152359309822Z.json) |
| 121 | 11/29 13:43:26 | `n29_zero_receipt_density` | 0.82440 | 新高 | [59086862](reports/proposal_n29_zero_receipt_density/online_attempts/20261129T054326522164Z.json) |
| 122 | 11/29 14:01:40 | `n29_basket_end_evidence` | 0.82394 | 低于最佳 | [59087521](reports/proposal_n29_basket_end_evidence/online_attempts/20261129T060140960551Z.json) |
| 123 | 11/29 21:36:52 | `n29_coupled_service_families` | 0.82464 | 新高 | [59105828](reports/proposal_n29_coupled_service_families/online_attempts/20261129T133652555783Z.json) |
| 124 | 11/29 21:43:53 | `n29_paying_service_partitions` | 0.82277 | 低于最佳 | [59106105](reports/proposal_n29_paying_service_partitions/online_attempts/20261129T134353092556Z.json) |
| 125 | 11/29 21:48:54 | `n29_origin_companion_spending` | 0.82394 | 低于最佳 | [59106313](reports/proposal_n29_origin_companion_spending/online_attempts/20261129T134854721867Z.json) |
| 126 | 11/29 23:11:12 | `n29_cabin_basket_concordance` | 0.82534 | 新高 | [59109605](reports/proposal_n29_cabin_basket_concordance/online_attempts/20261129T151112155133Z.json) |
| 127 | 11/29 23:27:45 | `n29_missing_age_distribution` | 0.82534 | 追平 | [59110280](reports/proposal_n29_missing_age_distribution/online_attempts/20261129T152745953899Z.json) |
| 128 | 11/30 00:01:25 | `n29_age_companion_retail` | 0.82511 | 低于最佳 | [59111582](reports/proposal_n29_age_companion_retail/online_attempts/20261129T160125467945Z.json) |
| 129 | 11/30 00:03:24 | `n29_age_joint_absence` | 0.82511 | 低于最佳 | [59111664](reports/proposal_n29_age_joint_absence/online_attempts/20261129T160324118805Z.json) |
| 130 | 11/30 00:15:29 | `n30_routed_consensus_age_receipt` | 0.82534 | 追平 | [59112114](reports/proposal_n30_routed_consensus_age_receipt/online_attempts/20261129T161529436593Z.json) |
| 131 | 11/30 11:02:35 | `n30_repeated_unbilled_age` | 0.82440 | 低于最佳 | [59135741](reports/proposal_n30_repeated_unbilled_age/online_attempts/20261130T030235609798Z.json) |
| 132 | 11/30 11:08:26 | `n30_retained_tabnet` | 0.82300 | 低于最佳 | [59135974](reports/proposal_n30_retained_tabnet/online_attempts/20261130T030826872612Z.json) |
| 133 | 11/30 11:31:51 | `n30_solo_and_group_cabin_evidence` | 0.82487 | 低于最佳 | [59136979](reports/proposal_n30_solo_and_group_cabin_evidence/online_attempts/20261130T033151316582Z.json) |
| 134 | 11/30 11:48:49 | `n30_paid_age_stage_corrections` | 0.82440 | 低于最佳 | [59137635](reports/proposal_n30_paid_age_stage_corrections/online_attempts/20261130T034849626485Z.json) |
| 135 | 11/30 12:28:18 | `n30_destination_and_zero_errors` | 0.82534 | 追平 | [59138979](reports/proposal_n30_destination_and_zero_errors/online_attempts/20261130T042818809274Z.json) |
| 136 | 11/30 12:50:07 | `n30_mixed_service_identity_evidence` | 0.82464 | 低于最佳 | [59139697](reports/proposal_n30_mixed_service_identity_evidence/online_attempts/20261130T045007351129Z.json) |
| 137 | 11/30 13:17:44 | `n30_persistent_cabin_and_pair_evidence` | 0.82440 | 低于最佳 | [59140581](reports/proposal_n30_persistent_cabin_and_pair_evidence/online_attempts/20261130T051744017764Z.json) |
| 138 | 11/30 14:07:37 | `n30_broad_cabin_placebo_check` | 0.82277 | 低于最佳 | [59142273](reports/proposal_n30_broad_cabin_placebo_check/online_attempts/20261130T060737631733Z.json) |
| 139 | 11/30 14:18:17 | `n30_consensus_profile_twins` | 0.82370 | 低于最佳 | [59142738](reports/proposal_n30_consensus_profile_twins/online_attempts/20261130T061817697813Z.json) |
| 140 | 11/30 14:24:22 | `n30_receipt_and_consensus_review` | 0.82534 | 追平 | [59142971](reports/proposal_n30_receipt_and_consensus_review/online_attempts/20261130T062422456117Z.json) |
| 141 | 12/01 13:58:17 | `d01_paid_balanced_matches` | 0.82511 | 低于最佳 | [59191991](reports/proposal_d01_paid_balanced_matches/online_attempts/20261201T055817949181Z.json) |
| 142 | 12/01 14:04:04 | `d01_route_archived_challenges_by_passenger` | 0.81716 | 低于最佳 | [59192193](reports/proposal_d01_route_archived_challenges_by_passenger/online_attempts/20261201T060404655713Z.json) |
| 143 | 12/01 14:45:11 | `d01_rebased_booking_and_cabin_votes` | 0.82417 | 低于最佳 | [59193669](reports/proposal_d01_rebased_booking_and_cabin_votes/online_attempts/20261201T064511286416Z.json) |
| 144 | 12/01 15:13:16 | `d01_supported_context_and_consensus` | 0.82534 | 追平 | [59194640](reports/proposal_d01_supported_context_and_consensus/online_attempts/20261201T071316199525Z.json) |
| 145 | 12/01 17:36:27 | `d01_replicated_missing_receipts` | 0.82651 | 新高 | [59199611](reports/proposal_d01_replicated_missing_receipts/online_attempts/20261201T093627844884Z.json) |
| 146 | 12/02 20:48:06 | `rank_first_causilo_default` | 0.83048 | 新高 | [59254533](reports/proposal_rank_first_causilo_default/online_attempts/20261202T124806725260Z.json) |
| 147 | 12/02 20:50:24 | `rank_first_causilo_incumbent` | 0.83235 | 新高 | [59254610](reports/proposal_rank_first_causilo_incumbent/online_attempts/20261202T125024387024Z.json) |
| 148 | 12/02 21:22:20 | `rank_first_archive_support` | 0.83165 | 低于最佳 | [59255819](reports/proposal_rank_first_archive_support/online_attempts/20261202T132220576007Z.json) |
| 149 | 12/02 22:06:51 | `rank_first_combined_context` | 0.83282 | 新高 | [59257434](reports/proposal_rank_first_combined_context/online_attempts/20261202T140651915991Z.json) |
| 150 | 12/02 22:27:50 | `rank_first_cluster_context` | 0.83329 | 新高 | [59258194](reports/proposal_rank_first_cluster_context/online_attempts/20261202T142750259652Z.json) |
| 151 | 12/02 22:51:04 | `rank_first_query_imputation` | 0.83306 | 低于最佳 | [59258974](reports/proposal_rank_first_query_imputation/online_attempts/20261202T145104244999Z.json) |
| 152 | 12/02 23:07:11 | `rank_first_soft_cluster_assignment` | 0.83329 | 追平 | [59259559](reports/proposal_rank_first_soft_cluster_assignment/online_attempts/20261202T150711061702Z.json) |
| 153 | 12/02 23:11:40 | `rank_first_cluster_consensus` | 0.83235 | 低于最佳 | [59259682](reports/proposal_rank_first_cluster_consensus/online_attempts/20261202T151140239875Z.json) |
| 154 | 12/02 23:25:49 | `rank_first_protected_committee` | 0.83189 | 低于最佳 | [59260132](reports/proposal_rank_first_protected_committee/online_attempts/20261202T152549251770Z.json) |
| 155 | 12/02 23:27:36 | `rank_first_four_member_cluster_exploratory` | 0.83376 | 新高 | [59260190](reports/proposal_rank_first_four_member_cluster_exploratory/online_attempts/20261202T152736524484Z.json) |
| 156 | 12/03 16:14:53 | `rank_first_recovered_nine_amplitude` | 0.83376 | 追平 | [59293243](reports/proposal_rank_first_recovered_nine_amplitude/online_attempts/20261203T081453632040Z.json) |
| 157 | 12/03 16:46:56 | `rank_first_continuous_expert_stack` | 0.83306 | 低于最佳 | [59294538](reports/proposal_rank_first_continuous_expert_stack/online_attempts/20261203T084656748129Z.json) |
| 158 | 12/03 17:01:59 | `rank_first_rebased_tabicl_increment` | 0.83235 | 低于最佳 | [59295067](reports/proposal_rank_first_rebased_tabicl_increment/online_attempts/20261203T090159443869Z.json) |
| 159 | 12/03 17:10:54 | `rank_first_four_view_tabicl` | 0.83376 | 追平 | [59295372](reports/proposal_rank_first_four_view_tabicl/online_attempts/20261203T091054953986Z.json) |
| 160 | 12/03 17:15:17 | `rank_first_historical_tabicl_average` | 0.83306 | 低于最佳 | [59295523](reports/proposal_rank_first_historical_tabicl_average/online_attempts/20261203T091517439538Z.json) |
| 161 | 12/03 17:25:25 | `rank_first_relative_prior_sources` | 0.83352 | 低于最佳 | [59295930](reports/proposal_rank_first_relative_prior_sources/online_attempts/20261203T092525316537Z.json) |
| 162 | 12/03 18:03:07 | `rank_first_native_eight_causilo` | 0.83352 | 低于最佳 | [59297034](reports/proposal_rank_first_native_eight_causilo/online_attempts/20261203T100307170929Z.json) |
| 163 | 12/03 18:33:38 | `rank_first_tabicl_row_representation` | 0.83376 | 追平 | [59298023](reports/proposal_rank_first_tabicl_row_representation/online_attempts/20261203T103338872316Z.json) |
| 164 | 12/03 18:47:06 | `rank_first_tabicl_conditional_calibration` | 0.83376 | 追平 | [59298458](reports/proposal_rank_first_tabicl_conditional_calibration/online_attempts/20261203T104706637494Z.json) |
| 165 | 12/03 18:58:03 | `rank_first_tabicl_mixed_geometries` | 0.83352 | 低于最佳 | [59298804](reports/proposal_rank_first_tabicl_mixed_geometries/online_attempts/20261203T105803900537Z.json) |
| 166 | 12/04 09:00:05 | `rank_first_tababax_eight_delta` | 0.83306 | 低于最佳 | [59325588](reports/proposal_rank_first_tababax_eight_delta/online_attempts/20261204T010005805562Z.json) |
| 167 | 12/04 09:09:24 | `rank_first_eight_region_four_ordinary` | 0.83422 | 新高 | [59325896](reports/proposal_rank_first_eight_region_four_ordinary/online_attempts/20261204T010924631443Z.json) |
| 168 | 12/04 09:22:19 | `rank_first_causilo_paired_target_views` | 0.83399 | 低于最佳 | [59326367](reports/proposal_rank_first_causilo_paired_target_views/online_attempts/20261204T012219682561Z.json) |
| 169 | 12/04 09:25:59 | `rank_first_eight_region_plus_tabicl_representation` | 0.83493 | 新高 | [59326492](reports/proposal_rank_first_eight_region_plus_tabicl_representation/online_attempts/20261204T012559573400Z.json) |
| 170 | 12/04 09:44:15 | `rank_first_eight_learned_tabicl_regions` | 0.83493 | 追平 | [59327057](reports/proposal_rank_first_eight_learned_tabicl_regions/online_attempts/20261204T014415293750Z.json) |
| 171 | 12/04 09:56:00 | `rank_first_tabicl_support_prevalence` | 0.83469 | 低于最佳 | [59327398](reports/proposal_rank_first_tabicl_support_prevalence/online_attempts/20261204T015600613567Z.json) |
| 172 | 12/04 10:11:09 | `rank_first_tabicl_bernoulli_regression_mean` | 0.83446 | 低于最佳 | [59327876](reports/proposal_rank_first_tabicl_bernoulli_regression_mean/online_attempts/20261204T021109697918Z.json) |
| 173 | 12/04 11:44:43 | `rank_first_sixteen_learned_tabicl_regions` | 0.83493 | 追平 | [59330873](reports/proposal_rank_first_sixteen_learned_tabicl_regions/online_attempts/20261204T034443694130Z.json) |
| 174 | 12/04 14:06:23 | `rank_first_label_sensitive_retrieval` | 0.83539 | 新高 | [59334900](reports/proposal_rank_first_label_sensitive_retrieval/online_attempts/20261204T060623542458Z.json) |
| 175 | 12/04 14:18:17 | `rank_first_class_name_invariant_geometry` | 0.83516 | 低于最佳 | [59335257](reports/proposal_rank_first_class_name_invariant_geometry/online_attempts/20261204T061817569656Z.json) |
| 176 | 12/05 13:24:26 | `rank_first_crossfit_conformity_ranks` | 0.83586 | 新高 | [59376537](reports/proposal_rank_first_crossfit_conformity_ranks/online_attempts/20261205T052426069476Z.json) |
| 177 | 12/05 14:52:51 | `rank_first_conditional_exception_encoding` | 0.83586 | 追平 | [59379002](reports/proposal_rank_first_conditional_exception_encoding/online_attempts/20261205T065251625227Z.json) |
| 178 | 12/05 15:53:16 | `rank_first_recurrent_tabular` | 0.83352 | 低于最佳 | [59381250](reports/proposal_rank_first_recurrent_tabular/online_attempts/20261205T075316392986Z.json) |
| 179 | 12/05 16:22:13 | `rank_first_conditional_difficulty_odds` | 0.83563 | 低于最佳 | [59382350](reports/proposal_rank_first_conditional_difficulty_odds/online_attempts/20261205T082213513633Z.json) |
| 180 | 12/05 16:27:44 | `rank_first_pooled_difficulty_odds` | 0.83586 | 追平 | [59382556](reports/proposal_rank_first_pooled_difficulty_odds/online_attempts/20261205T082744774328Z.json) |
| 181 | 12/05 16:36:05 | `rank_first_receipt_interaction` | 0.83586 | 追平 | [59382812](reports/proposal_rank_first_receipt_interaction/online_attempts/20261205T083605019751Z.json) |
| 182 | 12/05 16:48:20 | `rank_first_shared_service_association` | 0.83563 | 低于最佳 | [59383205](reports/proposal_rank_first_shared_service_association/online_attempts/20261205T084820373107Z.json) |
| 183 | 12/05 17:38:20 | `rank_first_flanking_cabin_counts` | 0.83539 | 低于最佳 | [59385014](reports/proposal_rank_first_flanking_cabin_counts/online_attempts/20261205T093820926166Z.json) |
| 184 | 12/05 18:04:48 | `rank_first_solo_target_influence` | 0.83563 | 低于最佳 | [59385850](reports/proposal_rank_first_solo_target_influence/online_attempts/20261205T100448750044Z.json) |
| 185 | 12/05 19:51:12 | `rank_first_angular_booking_depth` | 0.83539 | 低于最佳 | [59389465](reports/proposal_rank_first_angular_booking_depth/online_attempts/20261205T115112779721Z.json) |
| 186 | 12/06 09:07:21 | `rank_first_booking_graph_variation` | 0.83563 | 低于最佳 | [59421538](reports/proposal_rank_first_booking_graph_variation/online_attempts/20261206T010721695844Z.json) |
| 187 | 12/06 14:06:25 | `rank_first_tied_probability_mean` | 0.83586 | 追平 | [59425633](reports/proposal_rank_first_tied_probability_mean/online_attempts/20261206T060625329304Z.json) |
| 188 | 12/06 14:28:37 | `rank_first_capacity_interval` | 0.83563 | 低于最佳 | [59426455](reports/proposal_rank_first_capacity_interval/online_attempts/20261206T062837013492Z.json) |
| 189 | 12/06 23:05:16 | `rank_first_cross_booking_partner_features` | 0.83633 | 新高 | [59446939](reports/proposal_rank_first_cross_booking_partner_features/online_attempts/20261206T150516931797Z.json) |
| 190 | 12/06 23:25:08 | `rank_first_partner_role_transport` | 0.83610 | 低于最佳 | [59447615](reports/proposal_rank_first_partner_role_transport/online_attempts/20261206T152508182261Z.json) |
| 191 | 12/06 23:43:41 | `rank_first_basket_dominance_query` | 0.83563 | 低于最佳 | [59448321](reports/proposal_rank_first_basket_dominance_query/online_attempts/20261206T154341632797Z.json) |
| 192 | 12/06 23:57:07 | `rank_first_booking_relative_distill` | 0.83610 | 低于最佳 | [59448847](reports/proposal_rank_first_booking_relative_distill/online_attempts/20261206T155707641227Z.json) |
| 193 | 12/10 10:28:22 | `final10_d10_ancestry150` | 0.83399 | 低于最佳 | [59630936](reports/proposal_final10_d10_ancestry150/online_attempts/20261210T022822729634Z.json) |
| 194 | 12/10 10:29:15 | `final10_d10_long_half` | 0.83306 | 低于最佳 | [59630966](reports/proposal_final10_d10_long_half/online_attempts/20261210T022915760847Z.json) |
| 195 | 12/10 10:29:40 | `final10_d10_accuracy` | 0.83516 | 低于最佳 | [59630984](reports/proposal_final10_d10_accuracy/online_attempts/20261210T022940825129Z.json) |
| 196 | 12/10 10:30:55 | `final10_d10_global` | 0.83095 | 低于最佳 | [59631046](reports/proposal_final10_d10_global/online_attempts/20261210T023055532284Z.json) |
| 197 | 12/10 10:32:26 | `final10_d10_ancestry050` | 0.83306 | 低于最佳 | [59631099](reports/proposal_final10_d10_ancestry050/online_attempts/20261210T023226263947Z.json) |
| 198 | 12/10 10:32:45 | `final10_d10_threshold525` | 0.83610 | 低于最佳 | [59631108](reports/proposal_final10_d10_threshold525/online_attempts/20261210T023245644600Z.json) |
| 199 | 12/10 10:33:08 | `final10_d10_threshold575` | 0.83282 | 低于最佳 | [59631124](reports/proposal_final10_d10_threshold575/online_attempts/20261210T023308002044Z.json) |
| 200 | 12/10 10:36:21 | `final10_d10_states` | 0.83072 | 低于最佳 | [59631246](reports/proposal_final10_d10_states/online_attempts/20261210T023621548059Z.json) |
| 201 | 12/10 10:36:48 | `final10_d10_long_replace` | 0.83539 | 低于最佳 | [59631255](reports/proposal_final10_d10_long_replace/online_attempts/20261210T023648906722Z.json) |
| 202 | 12/10 10:37:10 | `final10_d10_long_native` | 0.82440 | 低于最佳 | [59631264](reports/proposal_final10_d10_long_native/online_attempts/20261210T023710522570Z.json) |
| 203 | 12/11 10:50:03 | `d11_lq_partner_loss` | 0.83539 | 低于最佳 | [59681568](reports/proposal_d11_lq_partner_loss/online_attempts/20261211T025003689562Z.json) |
| 204 | 12/11 10:51:44 | `d11_random_feature_subspaces` | 0.83516 | 低于最佳 | [59681618](reports/proposal_d11_random_feature_subspaces/online_attempts/20261211T025144241425Z.json) |
| 205 | 12/11 10:52:56 | `d11_rank_gaussian_context` | 0.83610 | 低于最佳 | [59681646](reports/proposal_d11_rank_gaussian_context/online_attempts/20261211T025256069583Z.json) |
| 206 | 12/11 10:57:07 | `d11_brier_newton` | 0.83469 | 低于最佳 | [59681774](reports/proposal_d11_brier_newton/online_attempts/20261211T025707678722Z.json) |
| 207 | 12/11 11:00:10 | `d11_smooth_regional_trees` | 0.83539 | 低于最佳 | [59681877](reports/proposal_d11_smooth_regional_trees/online_attempts/20261211T030010581050Z.json) |
| 208 | 12/11 11:11:24 | `d11_lightgbm_partner` | 0.83399 | 低于最佳 | [59682303](reports/proposal_d11_lightgbm_partner/online_attempts/20261211T031124396923Z.json) |
| 209 | 12/11 11:14:13 | `d11_xgb_partner` | 0.83165 | 低于最佳 | [59682442](reports/proposal_d11_xgb_partner/online_attempts/20261211T031413554493Z.json) |
| 210 | 12/11 11:18:36 | `d11_antithetic_feature_signs` | 0.83680 | 新高 | [59682644](reports/proposal_d11_antithetic_feature_signs/online_attempts/20261211T031836317025Z.json) |
| 211 | 12/11 11:27:38 | `d11_reversed_native_views` | 0.83680 | 追平 | [59683004](reports/proposal_d11_reversed_native_views/online_attempts/20261211T032738886888Z.json) |
| 212 | 12/11 11:40:08 | `d11_sign_pair_plus_focal` | 0.83656 | 低于最佳 | [59683414](reports/proposal_d11_sign_pair_plus_focal/online_attempts/20261211T034008017515Z.json) |
| 213 | 12/12 20:02:19 | `d12_ordered_partner_training` | 0.83516 | 低于最佳 | [59751545](reports/proposal_d12_ordered_partner_training/online_attempts/20261212T120219701313Z.json) |
| 214 | 12/12 20:04:11 | `d12_depthwise_partner_training` | 0.83352 | 低于最佳 | [59751633](reports/proposal_d12_depthwise_partner_training/online_attempts/20261212T120411666764Z.json) |
| 215 | 12/12 20:05:23 | `d12_posterior_partner_training` | 0.83539 | 低于最佳 | [59751683](reports/proposal_d12_posterior_partner_training/online_attempts/20261212T120523526838Z.json) |
| 216 | 12/12 20:08:55 | `d12_depthwise_partner_effect` | 0.83446 | 低于最佳 | [59751811](reports/proposal_d12_depthwise_partner_effect/online_attempts/20261212T120855429935Z.json) |
| 217 | 12/12 20:11:15 | `d12_posterior_partner_effect` | 0.83610 | 低于最佳 | [59751895](reports/proposal_d12_posterior_partner_effect/online_attempts/20261212T121115108246Z.json) |
| 218 | 12/12 20:26:34 | `d12_bills_sign_orbit` | 0.83656 | 低于最佳 | [59752651](reports/proposal_d12_bills_sign_orbit/online_attempts/20261212T122634309703Z.json) |
| 219 | 12/12 20:30:26 | `d12_ordinary_sign_pair` | 0.83610 | 低于最佳 | [59752876](reports/proposal_d12_ordinary_sign_pair/online_attempts/20261212T123026024800Z.json) |
| 220 | 12/12 21:05:30 | `d12_causilo_partner_replacement` | 0.83633 | 低于最佳 | [59754652](reports/proposal_d12_causilo_partner_replacement/online_attempts/20261212T130530918076Z.json) |
| 221 | 12/12 21:07:46 | `d12_causilo_partner_regional` | 0.83610 | 低于最佳 | [59754790](reports/proposal_d12_causilo_partner_regional/online_attempts/20261212T130746897637Z.json) |
| 222 | 12/12 21:30:24 | `d12_second_category_order_reversed` | 0.83703 | 新高 | [59755884](reports/proposal_d12_second_category_order_reversed/online_attempts/20261212T133024582976Z.json) |
| 223 | 12/13 13:12:40 | `d13_deck_g` | 0.83656 | 低于最佳 | [59789498](reports/proposal_d13_deck_g/online_attempts/20261213T051240332081Z.json) |
| 224 | 12/13 13:13:42 | `d13_fare` | 0.83633 | 低于最佳 | [59789555](reports/proposal_d13_fare/online_attempts/20261213T051342352367Z.json) |
| 225 | 12/13 13:14:04 | `d13_global_pair` | 0.83446 | 低于最佳 | [59789573](reports/proposal_d13_global_pair/online_attempts/20261213T051404762294Z.json) |
| 226 | 12/13 13:14:19 | `d13_neighborhood` | 0.83797 | 新高 | [59789584](reports/proposal_d13_neighborhood/online_attempts/20261213T051419938244Z.json) |
| 227 | 12/13 13:17:44 | `d13_kernel_leaf_zero_2` | 0.83703 | 低于最佳 | [59789732](reports/proposal_d13_kernel_leaf_zero_2/online_attempts/20261213T051744602802Z.json) |
| 228 | 12/13 13:19:20 | `d13_kernel_geo_away_2` | 0.83773 | 低于最佳 | [59789794](reports/proposal_d13_kernel_geo_away_2/online_attempts/20261213T051920125332Z.json) |
| 229 | 12/13 13:20:54 | `d13_paired_zero` | 0.83703 | 低于最佳 | [59789866](reports/proposal_d13_paired_zero/online_attempts/20261213T052054563281Z.json) |
| 230 | 12/13 13:23:26 | `d13_context_discount` | 0.82908 | 低于最佳 | [59789986](reports/proposal_d13_context_discount/online_attempts/20261213T052326066678Z.json) |
| 231 | 12/13 13:24:56 | `d13_context_unanimous` | 0.83119 | 低于最佳 | [59790065](reports/proposal_d13_context_unanimous/online_attempts/20261213T052456268578Z.json) |
| 232 | 12/13 13:25:39 | `d13_context_no_anchor` | 0.82347 | 低于最佳 | [59790093](reports/proposal_d13_context_no_anchor/online_attempts/20261213T052539320674Z.json) |
| 233 | 12/14 09:57:40 | `d14_mars_ratio` | 0.83773 | 低于最佳 | [59840008](reports/proposal_d14_mars_ratio/online_attempts/20261214T015740478876Z.json) |
| 234 | 12/14 09:58:01 | `d14_trappist` | 0.82698 | 低于最佳 | [59840019](reports/proposal_d14_trappist/online_attempts/20261214T015801897752Z.json) |
| 235 | 12/14 10:03:28 | `d14_missing_position` | 0.83750 | 低于最佳 | [59840185](reports/proposal_d14_missing_position/online_attempts/20261214T020328403581Z.json) |
| 236 | 12/14 10:53:58 | `d14_adjacent_margin` | 0.83633 | 低于最佳 | [59841906](reports/proposal_d14_adjacent_margin/online_attempts/20261214T025358595157Z.json) |
| 237 | 12/14 14:20:14 | `d14_late_stable` | 0.83843 | 新高 | [59849904](reports/proposal_d14_late_stable/online_attempts/20261214T062014743348Z.json) |
| 238 | 12/14 14:36:14 | `d14_extra_relaxed` | 0.83750 | 低于最佳 | [59850628](reports/proposal_d14_extra_relaxed/online_attempts/20261214T063614472373Z.json) |
| 239 | 12/14 16:12:25 | `d14_fare_posterior` | 0.83750 | 低于最佳 | [59855690](reports/proposal_d14_fare_posterior/online_attempts/20261214T081225116314Z.json) |
| 240 | 12/14 16:32:00 | `d14_binary_vote` | 0.83633 | 低于最佳 | [59856604](reports/proposal_d14_binary_vote/online_attempts/20261214T083200138542Z.json) |
| 241 | 12/14 17:31:02 | `d14_bill_response` | 0.83680 | 低于最佳 | [59859130](reports/proposal_d14_bill_response/online_attempts/20261214T093102930300Z.json) |
| 242 | 12/15 01:06:05 | `d14_four_vote` | 0.83937 | 新高 | [59879182](reports/proposal_d14_four_vote/online_attempts/20261214T170605886871Z.json) |
| 243 | 12/16 09:57:33 | `d16_location` | 0.83516 | 低于最佳 | [59944704](reports/proposal_d16_location/online_attempts/20261216T015733673715Z.json) |
| 244 | 12/16 09:59:08 | `d16_dual_rise` | 0.83843 | 低于最佳 | [59944759](reports/proposal_d16_dual_rise/online_attempts/20261216T015908666849Z.json) |
| 245 | 12/16 09:59:37 | `d16_party` | 0.83656 | 低于最佳 | [59944779](reports/proposal_d16_party/online_attempts/20261216T015937969278Z.json) |
| 246 | 12/16 10:00:35 | `d16_fare_delta` | 0.84007 | 新高 | [59944820](reports/proposal_d16_fare_delta/online_attempts/20261216T020035625476Z.json) |
| 247 | 12/16 10:01:25 | `d16_calibrated_fare` | 0.84007 | 追平 | [59944854](reports/proposal_d16_calibrated_fare/online_attempts/20261216T020125363536Z.json) |
| 248 | 12/16 10:04:11 | `d16_route_fare` | 0.83960 | 低于最佳 | [59944943](reports/proposal_d16_route_fare/online_attempts/20261216T020411111989Z.json) |
| 249 | 12/16 10:04:48 | `d16_bill_fare` | 0.84288 | 新高 | [59944973](reports/proposal_d16_bill_fare/online_attempts/20261216T020448871068Z.json) |
| 250 | 12/16 10:08:11 | `d16_price_vote` | 0.84404 | 新高 | [59945123](reports/proposal_d16_price_vote/online_attempts/20261216T020811156359Z.json) |
| 251 | 12/16 10:17:14 | `d16_eight` | 0.84404 | 追平 | [59945427](reports/proposal_d16_eight/online_attempts/20261216T021714928757Z.json) |
| 252 | 12/16 10:17:47 | `d16_partial` | 0.84428 | 新高 | [59945444](reports/proposal_d16_partial/online_attempts/20261216T021747022856Z.json) |

</details>
