# 项目约定

- 2026-12-14 11:46（北京时间），同一预测函数遮蔽留出标签后复算，原统一四折及正式测试共 12,970 人分类一致。旧四套三折和分段划分与缓存编号逐人一致。新三折按 2ee4a90 重训，验证集大小分别为 2,895、2,884、2,914。

- 2026-12-14 11:42（北京时间），本地分数只辅助提交。用户要求排除提交时不可见的特权信息。将反复选型的开发分数与同流程复验分开，历史校准、错例掩码及验证标签不得用于预测。地球餐饮金额密度按 fe2635c 复核，开发最高 7502/8693，六套配对区间均含零，未上传。固定下一轮整单三折复验，见 README。

- 2026-12-14 11:37（北京时间），在地球餐饮组检验对称的金额偏移。预筛选后六列净增 5、5、4、3、1、1，补充复核前在 README 固定金额权重、模型、六折种子及选型对照。尚未生成候选或上传。

- 2026-12-14 11:35（北京时间），c11c866 预设的地球检验已完成。独立模型在 1,599 人上不及 payer_gap，整档留出且剔除相同档金额时中心和偏移的平均密度顺序反转，净减 50 人。共同支持的两处上调在 128 号段下两套历史回放均为负，淘汰。见 reports/local_d14/earth_rounding.json。火星原有结果不变。另查无正消费地球乘客，同单付款人最大消费项乘年龄差的折内重选未提分，跨订单移植邻居结果也没有复现账单密度的收益。

- 2026-12-14 11:31（北京时间），d9d01ef 固定的火星整单金额组留出完成，新增金额密度在 608 人中修对 14 人、误改 5 人，仅查训练订单时修对 4 人、误改 0 人。六套常规验证仍低于本地版，一致改判仅 3 行且均在 mars_ratio 中，不另提交。见 reports/local_d14/mars_rounding.json。固定同方法地球组检验，见 README。

- 2026-12-14 11:29（北京时间），运行独立火星账单模型前在 README 固定取整权重、整单金额分组和双模型一致改判的检验。现有 payer_gap 较 child_gap 在 608 人中六列净增 18、18、19、16、18、18，单项直接改用本地版会影响公榜最佳的 20 行。该人群开发表现已查看，后续检验不自动提交。

- 2026-12-14 11:19（北京时间），本地起点更新为 experiments.local_d14.payer_gap.load() 再叠加 artifacts/complete_d14/payer_gap.npz 的 chosen、aligned、third、block、repeat、macro。六套判对 7,487、7,497、7,465、7,459、7,416、7,421 人，最高 86.24%，共同错例 933，持续全错 658。不同实现复算六列和测试概率一致。按 3538de4 复核，六折标准树和账单树均净增 0，不单独提交。见 reports/local_d14/payer_gap.json。

- 2026-12-14 11:17（北京时间），同单付费者的年龄差修正在开发筛查中有小幅增益，追加复核前固定 95 条规则、六折种子、两套树模型和重采样方法，见 README。现有验证都用过同一批标签。复核不自动提交。

- 2026-12-14 11:13（北京时间），本地起点更新为 experiments.local_d14.mars_destination.load() 再叠加 artifacts/complete_d14/mars_destination.npz 的 chosen、aligned、third、block、repeat、macro。按目的地比较火星账单，六套判对 7,482、7,488、7,457、7,452、7,415、7,419 人。最高 86.14%，共同错例 937，持续全错 658。单项在公榜最佳的历史回放中两列净增均为 0，不单独上传。见 reports/local_d14/mars_destination.json。地球消费占比和同单分摊在训练折重选时分类收益不一致，家庭订单登记批次在连续 128 号段退步，均未合入。

- 2026-12-14 10:59（北京时间），补充核查付费乘客的邻舱规则，事后挑选净增 6 至 10 人，实际折内选择在五套完整验证中均退步，历史五折也净减 4 人。淘汰这个扩展，不生成预测包。原 G 层无消费组完整结果复算一致。见 reports/local_d14/adjacent_selection.json 的 payers。

- 2026-12-14 10:57（北京时间），84a83d9 的折内选择复核完成，结果见 reports/local_d14/adjacent_selection.json。五套 payer_age 参照中固定两规则净增 37 至 40 人，训练折各自重选后只多判对 20 至 26 人，其中多人订单为 0 至 6 人且两套连续分段的对数损失均变差。历史五折重选净增 6 人，按订单重采样区间 −4 至 +16。该实验只评估选型偏差，不生成候选。

- 2026-12-14 10:55（北京时间），在运行前固定邻舱规则的折内选择实验，见 README。目的是分离按训练订单重选规则与全体标签先筛选再重训的差别。两个人群各 648 个组合，比较五套完整 payer_age 参照和历史五折，不包含混合分折。实验本身不上传。

- 2026-12-14 10:54（北京时间），第 4 次已按 e6ffd2d 提交 adjacent_margin，59841906 已评分 0.83633。累计 236，本轮剩 6 次，账号最高 59789584 仍为 0.83797，第 11 / 2,379。四份历史与官方评分已核对。独行版全部 15 处改判包含在该组合内，不再单独尝试。公榜与反复选型的本地结果有分歧，后续优先核验完整选型流程的泛化。

- 2026-12-14 10:53（北京时间），7cb4965 补充复核完成。邻舱组合版对 59789584 改判 19 人，两套历史参照净增 18、23 人，替换校准净增 15 人，新六折两套树模型净增 25、24 人。选择 adjacent_margin 作第 4 次单独试验，独行版不连投。条件和摘要见 reports/online_iteration_d14/authorization.json 的 fourth 及 reports/local_d14/adjacent_margin.json。

- 2026-12-14 10:50（北京时间），本地开发更新为 experiments.local_d14.adjacent_party.load() 再叠加 artifacts/complete_d14/adjacent_party.npz 的 chosen、aligned、third、block、repeat、macro，六套判对 7,478、7,483、7,455、7,449、7,413、7,416 人。共同错例 940，持续全错 660。见 reports/local_d14/adjacent_party.json。补充复核前固定两组迁移方案，左舷成年独行者仅下调，多人订单仅上调。对各组非零修正将既有对数赔率乘 0.5 后叠加相应完整修正，变化方向不符则保留原判。独行版测试改 15 人，两组合并改 19 人。下一步检查替换校准、20270116 整单随机六折 cat 和 budget、按订单重采样与历史改判方向，不自动上传。

- 2026-12-14 10:37（北京时间），本地起点更新为 experiments.local_d14.adjacent_solo.load() 再叠加 artifacts/complete_d14/adjacent_solo.npz 的 chosen、aligned、third、block、repeat、macro。G 层左舷成年独行者的相邻舱号修正六套判对 7,473、7,475、7,445、7,441、7,404、7,409 人，最高 85.99%，连续 128 号段 85.23%。共同错例 946，持续全错 665。依赖完整无标签舱位表，只从训练折取邻居时五套退步。仅本地开发，未加入线上队列。见 reports/local_d14/adjacent_solo.json。

- 2026-12-14 10:03（北京时间），第 3 次按 d251b0d 单独提交 missing_position，59840185 已评分 0.83750。三份回执、CSV、预测包和官方成绩历史已核对。累计 235 次，第 11 / 2,379，59789584 的 0.83797 仍最高。本批余 7 次，跨日不补。原调度条件已结束，后续从 59789584 另行择优。详见 reports/online_iteration_d14/after.json。

- 2026-12-14 10:02（北京时间），首批两份已评分，59840008（mars_ratio）0.83773、59840019（trappist）0.82698，均低于 59789584。官方累计 234，首批不会重跑。用户要求提交试验，另选已冻结的 missing_position 原包作为第 3 次，单独核验，不连投。具体条件及额外六折结果见 reports/online_iteration_d14/authorization.json 的 manual_after_queue。仍受整批累计 242 次的上限约束。

- 2026-12-14 00:18（北京时间），`3de2fc3` 的 20 人组合版 receipt_union 和事后按人群分开的 16 人版 receipt_split 均已本地导出。两份都保留 mars_ratio 的全部 5 处改判。16 人版只给地球组应用 receipt_mix，避免完整火星账单叠加两项调整，相对 mars_ratio 在六套 payer_age 参照下净增 32、23、27、18、18、26 人，在两套历史回放净增 14、23 人。两份对修正幅度较敏感，未加入首批。若 mars_ratio 刷新，优先复核 receipt_split。保持 09:05 原调度不变，未消耗机会。详见 `reports/local_d14/receipt_{union,split}.json` 与 README。

- 2026-12-14 00:13（北京时间），在新增六折前固定 `experiments.local_d14.receipt_union`。把 mars_ratio、missing_position、receipt_mix 相对 59789584 的三项对数赔率变化相加，与原首选比较，覆盖 20 处改判。已有六套 payer_age 参照相对 mars_ratio 多判对 14 至 29 人，历史两套多 17、29 人。补充比较固定 20270115 整单随机六折，重训 cat、budget 和训练折内三折残差，分别核对整套、相对原首选、按四组实际改判数量重加权。此步只导出新包，不修改调度。

- 2026-12-14 00:07（北京时间），`b60d5d4` 预先指定的 Causilo 账单输入对照已跑完。底模单独多判对 37 人，但替代原有修正相对 outer_peak 少判对 36 人，叠加少判对 31 人。淘汰，见 `reports/local_d14/ratio_context.json`。无新增权重。仍以 sleep_receipts 为本地起点，线上调度不变。

- 2026-12-14 00:05（北京时间），开发基线更新为 `experiments.local_d14.sleep_receipts.load()` 再叠加 `artifacts/complete_d14/sleep_receipts.npz` 的 chosen、aligned、third、block、repeat、macro，持续全错为 680，六列共同错为 959。六套各判对 7,456、7,460、7,427、7,422、7,386、7,388 人。最高 85.82%，离 98% 差 1,060 人。地球休眠者的同单消费组成及缺失记录修正六套净增 5 至 13 人，历史回放仅多判对 1 人。保持 09:05 队列不变。

- 2026-12-14 00:03（北京时间），在重训前固定分区 Causilo 对照 `experiments.local_d14.ratio_context`。对地球个人服务主导、地球零售主导、火星三组完整正账单，在已有统一四折上重训相同设置的两组单成员模型，第二组加账单金额比特征。主比较取两个模型对数赔率之差的一半，加到 child_gap，对比 outer_peak。另记录底模直接收益与两种对照，先不导出提交。

- 2026-12-13 23:50（北京时间），`experiments.local_d14.ratio_extension` 一并生成本地补充结果 outer_peak。接续时在 ratio_extension 六列及持续错例掩码（685）上再叠加 `artifacts/complete_d14/outer_peak.npz`，持续错例为 683，六列共同错例 964。各判对 7,451、7,453、7,421、7,409、7,381、7,381 人。最高 85.74%，离 98% 差 1,067 人。部分增益依赖全体无标签账单的金额分布。只作开发，不改 `3445910` 的早上队列。

- 2026-12-13 23:44（北京时间），开发基线更新为 `experiments.local_d14.ratio_extension.load()` 再叠加 `artifacts/complete_d14/ratio_extension.npz` 的 chosen、aligned、third、block、repeat、macro，更新 hard 后为 685，六列共同错 965。各判对 7,449、7,447、7,419、7,405、7,377、7,378 人。最高 85.69%，距离 98% 差 1,071 人。火星本地峰 0.09360 经过选型，地球餐饮项仅用各折训练邻居时在两列退步。暂不转入公榜。明早仍按 `3445910` 先试 mars_ratio（0.09390），条件备选 trappist，队列已通过本地校验。

- 2026-12-13 23:41（北京时间），首批更新为 12 月 14 日 09:05 先试 `proposal_d14_mars_ratio`，仅确认持平或退步后再试 `proposal_d14_trappist`。compact 暂退队列。原调度任务不变，累计 232 至 242 上限不变，后续以 `reports/online_iteration_d14/authorization.json` 及实际回执为准。火星分段按 0.09390 做计数，正负项惩罚均为 8。相对 59789584 改判 5 人，历史回放修对 11 人、误改 2 人。`b404b96` 预先指定的新增六折对照净增 11、4 人。见 `reports/local_d14/mars_ratio.json`。

- 2026-12-13 23:39（北京时间），在新六折对照前固定 `experiments.local_d14.mars_ratio`。仅取 bill_ratios 火星项，将 log1p 计数差正、负两段分别拟合，惩罚 8，直接叠加到 59789584。探索阶段六列净增 7、11、13、8、10、9 人，两套历史回放 +9、+11。附加比较固定种子 20270114，按整单分六折，重训 cat 与 budget 两种参照及折内三折残差。只导出本地文件，调度待复核后再定。

- 2026-12-13 23:33（北京时间），本地基线更新为 `experiments.local_d14.bill_ratios.load()` 再叠加 `artifacts/complete_d14/bill_ratios.npz` 六列，更新 hard 后为 701，六列共同错 973。混合、四折、第一三折、连续 64 号段、第二三折、连续 128 号段判对 7,442、7,443、7,406、7,396、7,369、7,363 人。统一四折 85.62%，距离 98% 差 1,077 人。跨订单账单金额比例在只用训练折查邻居时六列净增 8 至 16 人。开发筛选后直接加到历史公榜参照净减 5 人，仅作本地。复现和限制见 README 与 `reports/local_d14/bill_ratios.json`。12 月 14 日计划及十次总上限不变。

- 2026-12-13 23:06（北京时间），`dcafbdf` 固定的连续 128 个订单号分段三折已完成。全员 trappist 判对 7,348 / 8,693（84.53%）。主要付费年龄参照下，候选 trappist 对 earth_support 净增 5（地球 +4，火星 +1），对 compact 净增 14。补充比较 compact_vote 对 compact 净减 4，分折 −6、−2、+4。保留 12 月 14 日 09:05 首试 trappist，确认持平或退步才试 compact。首批至多两次，累计 232 至 242 上限不变。结果见 `reports/local_d14/block128.json`。新划分已有评分，后续仅作开发验证。
- 本地 `child_gap` 在混合、统一四折、第一三折、连续 64 号段、第二三折、连续 128 号段分别判对 7,426、7,428、7,391、7,383、7,353、7,348 人。最高 85.45%，达 98% 还差 1,092 人。新分块修对 8、误改 8。原五列全错 1,026，六列全错 988，多轮持续全错子集 718。仅保留本地。后续从 `experiments.local_d14.child_gap.load()` 再叠加 `artifacts/complete_d14/child_gap.npz` 的 chosen、aligned、third、block、repeat、macro，更新持续全错掩码。第六列的训练折、各阶段预测和内部残差来源在 `artifacts/complete_d14/block128/comparison.npz`。复现见 README 与 `reports/local_d14/child_gap.json`。

- 2026-12-13 23:02（北京时间），连续 128 号段出分前另行固定 `experiments.local_d14.child_gap`，仅作补充本地比较，不改变 `dcafbdf` 的主比较及 `a4fa6b3` 的备选比较。旧五列相对 trappist 各净增 4、8、3、1、5 人。以 `--previous-only` 复算过旧五列。等 `block128` 全量结果生成后，不带参数运行即可核验并保存六列结果。历史参照对数似然退步，不入提交队列。

- 2026-12-13 22:53（北京时间），在新分块尚未出分时加入独立补充比较 `proposal_d14_compact_vote`。基准、compact、本地 trappist 全员模型三者投票，保留 compact 的 25 处改判，其中 24 处与首选重合。原九组同折相对 compact 净增 6 至 38 人，十二组历史重放有 3 组下降。重点看新分块付费年龄版相对 compact 的净增、对数似然与分折方向。保留 `dcafbdf` 固定的主要比较和原始调度。见 `reports/local_d14/compact_vote.json`。复算第二套三折的最后五个阶段与原记录差异至多 1.12e−16，各判定、两次候选升级的修误及逐折净增一致。

- 2026-12-13 22:39（北京时间），出分前固定 `cfb4682` 的全员本地模型和提交候选做新三折检验。按连续 128 个订单号分段，种子 20270113 打乱 73 段后对三取余，留出 2,979、2,934、2,780 人。重训所有有监督环节。主要比较付费年龄参照下 trappist 对 earth_support、compact 的判对人数和对数似然差，单列地球和火星改判。另看全局双模型、等权混合两组参照及全员本地的绝对准确率。先在已记录的第二套三折复算上轮最终几步，再看新划分。之前已用相同标签筛选，不作为未见样本。调度未改。

- 2026-12-13 22:35（北京时间），12 月 14 日 09:05 首选改为 `proposal_d14_trappist`。相对 59789584 改判 195 人，相对 earth_support 新增 29 人，无回撤。沿用原时间、第二位 compact 和累计 232 到 242 的上限。第一份只有确认持平或退步后才试第二份。九组同折参照净增 4 至 16 人，十二组历史重放净增 3 至 11 人。29 人中 27 人来自地球左舷 G 层 18 至 26 岁独行组，该组在统一四折净减 1 人，不能认定稳定领先。见 `reports/local_d14/trappist.json` 和 `reports/online_iteration_d14/authorization.json`。本条取代 21:35 的首选顺序。
- 地球独行年龄对比和火星 E 层休眠修正后，混合、统一四折、第一套三折、连续分块、第二套三折分别判对 7,422、7,420、7,388、7,382、7,348 人。五列全错 1,031 人，多轮持续全错子集 725 人。后续从 `experiments.local_d14.trappist.load()` 叠加 `artifacts/complete_d14/trappist.npz` 的 chosen、aligned、third、block、repeat，更新持续全错掩码。全量开发模型改判 345 人，仅用于本地。

- 2026-12-13 21:39（北京时间），对 `0095206` 的 33 个新增或回撤判定做 64 次订单抽样。沿用先前预测，只重估三项地球修正。要求至少 48 次支持会撤回 6 人，九组同折比较均净减 2 至 6 人。保留原首选、备选和提交安排。见 `reports/local_d14/earth_transfer.json` 的 support 字段。

- 2026-12-13 21:35（北京时间），12 月 14 日 09:05 首选改为 `proposal_d14_earth_support`，确认持平或下降后才用 `proposal_d14_compact`，取代 20:43 的首选。首批至多两次，累计 232 至 242 次上限不变。相对 59789584 改判 166 人，相对 wide_services 改判 33 人。九组同折参照净增 5 至 25 人，第二套三折付费年龄参照净增 9 人，按订单重采样区间跨零。见 `reports/local_d14/earth_transfer.json` 和 `reports/online_iteration_d14/authorization.json`。
- 地球分区三项修正后，混合、统一四折、第一套三折、连续分块、第二套三折判对 7,412、7,411、7,373、7,371、7,330 人。五列全错 1,038 人，其中历史各轮持续全错的子集从 757 人降至 743 人。后续从 `experiments.local_d14.earth_residuals.load()` 叠加 `artifacts/complete_d14/earth_residuals.npz` 的 chosen、aligned、third、block、repeat，同时更新持续全错掩码。全量本地模型改判 331 人，未加入提交计划。见 `reports/local_d14/earth_residuals.json`。

- 2026-12-13 21:20（北京时间），`experiments.local_d14.missing_share` 用不同训练订单的完整账单估算缺失项占比。混合、统一四折、第一套三折、连续分块、第二套三折分别判对 7,401、7,393、7,358、7,362、7,318 人。共同错例 758 降至 757。后续基准为该模块的 load() 叠加 `artifacts/complete_d14/missing_share.npz` 的 chosen、aligned、third、block、repeat。与木卫二回归合用的 `proposal_d14_missing_position` 相对 59789584 改判 6 人，历史净增 8、另一五折净增 11。仅保留独立备选，首批与十次总限不变。见 `reports/local_d14/missing_share.json`。

- 2026-12-13 21:11（北京时间），木卫二分区完整账单的 Probit 回归仅用于客房、Spa 和 VR 占多数者。混合、统一四折、第一套三折、连续分块、第二套三折分别判对 7,397、7,389、7,356、7,359、7,313 人，历史重放净增 5，另一五折净增 3。原 760 名共同错例仍错 758 人。相对公榜最佳单独改判 1 人，与首批两候选均不重合，供后续组合。调度不变。见 `reports/local_d14/europa_position.json`。后续用 `experiments.local_d14.europa_position.load()` 和 `artifacts/complete_d14/europa_position.npz` 的 chosen、aligned、third、block、repeat。五套划分均已用于选型。

- 2026-12-13 20:59（北京时间），`0cbb0f1` 固定的新三折复验完成，`911dd10` 的全员版 7,309 / 8,693（84.08%），补充火星账单版 7,312（84.11%）。原四套最高 85.07%。此前 771 个共同错误有 760 个在新三折火星账单版仍错。付费年龄主比较中 wide_services 对 compact 净增 19（逐折 +2、+8、+9），对 compact_wide 净增 20。首批顺序及累计上限不变。复现步骤见 README，证据见 `reports/local_d14/repeat_booking.json`。缓存 `artifacts/complete_d14/booking3_20270101/comparison.npz` 的 mars_tariff、fold 和 inner0 至 inner2 供后续作为第五套开发划分。该划分已有评分，后续仅作开发验证。

- 2026-12-13 20:52（北京时间），`experiments.local_d14.mars_tariff` 只用训练订单估计火星三档价格与舱层的关系，排除同单。本地混合 7,395（85.07%）、统一四折 7,386（84.96%）、三折 7,352（84.57%）、连续订单四折 7,354（84.60%）。共同错例仍有 771 人。历史持平，保留本地 `artifacts/complete_d14/mars_tariff.npz`，不加到首批。见 `reports/local_d14/mars_tariff.json`。新三折复验在出分前加入此项补充比较，主模型保持 `911dd10`。旧分块的四阶段预测重放误差小于 4e−16，三组参照下的候选净增、修误、对数增益及分折结果均一致。

- 2026-12-13 20:45（北京时间），新增整单三折复验 `experiments.local_d14.booking3 --repeat`。在计分前固定种子 20270101、`911dd10` 的全员模型和三个候选规则、三组同折参照，主要看付费年龄版。结果放在 `artifacts/complete_d14/booking3_20270101`。旧三折和连续四折的训练及留出索引已逐项核对。未变更线上计划。

- 2026-12-13 20:43（北京时间），12 月 14 日 09:05 改为 `proposal_d14_wide_services` 首试，仅在确认持平或退步时用 `proposal_d14_compact`。取代 20:24 顺序，首批至多两次，累计 232 到 242 上限不变。新版在 compact_wide 上加多人订单邻舱消费，保留此前已改判的付费组，未加入独行人数修正。相对 59789584 改判 147 人，相对 compact_wide 改判 35 人。18 项相关开发比较净增 8 到 19 人。限定外折训练订单查邻居时，分块三项均退步。证据见 `reports/local_d14/service_transfer.json` 和 `reports/online_iteration_d14/authorization.json`。

- 2026-12-13 20:39（北京时间），`experiments.local_d14.nearby_services` 为 F、G 层地球多人订单加入同侧邻舱消费。本地混合 7,392（85.03%）、统一四折 7,383（84.93%）、三折 7,350（84.55%）、连续订单四折 7,349（84.54%），共同错例 787 降至 772。仅用外折训练订单查邻居时净增 11、7、−8、−5，换用另一套树模型估计系数时净增 3、4、−1、13。本地后续用 `artifacts/complete_d14/nearby_services.npz`，列名 chosen、aligned、third、block。见 `reports/local_d14/nearby_services.json`。

- 2026-12-13 20:32（北京时间），`experiments.local_d14.f_density` 按 F 层独行地球付费者的邻舱人数修正，本地混合 7,386（84.96%）、统一四折 7,379（84.88%）、三折 7,342（84.46%）、连续订单四折 7,334（84.37%）。共同错例 792 降至 787。训练折限定查询净增 −5、−2、+4、+1，历史重放净减 4。只用作本地基线 `artifacts/complete_d14/f_density.npz`，列名 chosen、aligned、third、block。早间候选及调度不变。见 `reports/local_d14/f_density.json`。

- 2026-12-13 20:24（北京时间），12 月 14 日 09:05 首试改为 `proposal_d14_compact_wide`，只有确认持平或退步才试 `proposal_d14_compact`，balanced 移出首批。首批最多两次，累计 232 至 242 次上限不变。本条取代 20:03 的顺序。首选相对 59789584 改判 126 人，其中 77 人在两个原候选以外。18 项相关开发比较相对 compact 净增 4 至 72，连续订单四折付费年龄版净增 5，新增范围净减 3，不能断言稳定领先。运行 `experiments.local_d14.selective_full` 可核验。见 `reports/local_d14/selective_full.json` 和 `reports/online_iteration_d14/authorization.json`。

- 2026-12-13 20:17（北京时间），`experiments.local_d14.fare_peers` 在同行休眠版后加入相近账单中的同龄乘客占比。混合 7,377（84.86%）、统一四折 7,375（84.84%）、三折 7,336（84.39%）、连续订单四折 7,316（84.16%）。原 793 人中仍错 792 人。只在训练折查询时净增 0、2、0、3，历史重放与另一五折净增 −1、+1。仅本地保留，后续用 `artifacts/complete_d14/fare_peers.npz`，列名 chosen、aligned、third、block。见 `reports/local_d14/fare_peers.json`。

- 2026-12-13 20:10（北京时间），`experiments.local_d14.companion_sleep` 在火星账单版后加入同单乘客的姓氏与休眠对比，混合 7,372（84.80%）、统一四折 7,370（84.78%）、三折 7,334（84.37%）、连续订单四折 7,311（84.10%）。795 个共同错误中仍错 793 个。后续本地开发用 `artifacts/complete_d14/companion_sleep.npz`，四列为 chosen、aligned、third、block。历史和另一五折净增 0、−2，不进入自动队列。见 `reports/local_d14/companion_sleep.json`。

- 2026-12-13 20:03（北京时间），`d1f0de8` 在计分前固定了每 64 个订单号为一段的四折验证。145 段、6,217 个训练订单、8,693 人。原方案判对 7,303 人（84.01%），距 98% 还差 1,217 人，原 808 个共同错例中仍错 795 人。分折、训练峰值、复现命令见 `reports/local_d14/block_validation.json` 和 README。该分折已看过结果，后续只作开发验证。

- 2026-12-13 20:03（北京时间），12 月 14 日 09:05 首试改用 `proposal_d14_compact`，只有确认持平或退步才用 `proposal_d14_balanced`。两份文件不变，首批至多两次，累计 232 至 242 的上限不变。本条取代 19:39 的顺序。新增分块付费年龄版分别净增 35、22 人，compact 在原七套和新增三套参照共 43 个分折记录中均净增，包含相同乘客，不能按独立重复计算。见 `reports/local_d14/block_priority.json` 和 `reports/online_iteration_d14/authorization.json`。

- 2026-12-13 19:47（北京时间），十次累计上限的共用检查已移到 `kaggle_workflow.py`，`submit_committed_export.py` 与 12 月 14 日调度也调用同一逻辑。旧脚本走实际上传入口时同样检查 `numTotal` 和 `numAllowedNow`，累计达到 242 后即使跨天也不再上传。离线边界测试见 `test_kaggle_workflow.py`。

- 2026-12-13 19:46（北京时间），复核 `inner_trees.npz` 中留出订单和三个报告的实际行数。历史重放及其校准对照各 8,532 人，另一五折 alt 和四折均覆盖全部 8,693 人。已更正说明，所有预测、计数和候选文件保持不变。

- 2026-12-13 19:43（北京时间），`experiments.local_d14.mars_neighborhood` 将火星付费乘客的跨层账单对比加入本地方案。新基准 `artifacts/complete_d14/mars_neighborhood.npz`，混合分折 7,369（84.77%），四折 7,367（84.75%），三折 7,331（84.33%）。此前 809 个共同错例中还剩 808 人。首批两份候选的输入仍冻结在 neighborhoods 版，不另占用提交次数。见 `reports/local_d14/mars_neighborhood.json`。

- 2026-12-13 19:39（北京时间），本轮从官方累计 232 至 242 次，跨天不增加。共用上传入口 `submit_committed_export.py` 读取 `reports/online_iteration_d14/authorization.json` 核对累计次数。12 月 14 日 09:05 先试 `proposal_d14_balanced`，仅在确认持平或退步时用 `proposal_d14_compact`。首批至多两次，后续重评。两者相对 59789584 改判 88、38 人，历史重放净增 36、40 人，另六套参照 balanced 均更优。七套均为开发数据。见 `reports/local_d14/priority.json`。之前的早间分支计划已被本条取代。

- 2026-12-13 19:33（北京时间），新指示限定本轮可提交十次。以 19:29 官方记录累计 232 次为起点，本轮不因跨天追加次数。账号第 11 / 2,374，最佳 59789584 仍为 0.83797。优先选择跨模型收益一致、改判互补的方案。

- 2026-12-13 19:33（北京时间），`experiments.local_d14.neighborhoods` 加入 G 层独行者邻舱人数与 F、G 层相近账单对比，新基准 `artifacts/complete_d14/neighborhoods.npz`。混合分折 7,361（84.68%），四折 7,360（84.67%），三折 7,328（84.30%）。前序 850 个共同错例中仍有 809 人三列全错。独行修正旧模型迁移不一致。见 `reports/local_d14/neighborhoods.json`。

- 2026-12-13 19:26（北京时间），`experiments.local_d14.second_fares` 在 payer_pair 上加入历史二等舱票价距离，全员混合分折 7,334（84.37%），四折 7,322（84.23%），三折 7,300（83.98%）。新基线 `artifacts/complete_d14/second_fares.npz`。12 月 14 日前五次都未刷新时，第六次用三项账单修正 `proposal_d14_receipt_mix`，替换仅用稀有账单的版本。历史重放净增 11 人，两种树模型新六折净增 20、2 人。相对 59789584 改判 9 人。详见 `reports/local_d14/second_fares.json` 与 `reports/online_iteration_d14/authorization.json`。

- 2026-12-13 19:19（北京时间），`experiments.local_d14.payer_pair` 在 roster_contrasts 上加入同单两名地球付费者的账单高低对比，混合分折 7,321（84.22%），四折 7,312（84.11%），三折 7,289（83.85%）。用 `artifacts/complete_d14/payer_pair.npz` 继续全员比较。测试集改判 11 人，仅本地保留。见 `reports/local_d14/payer_pair.json`。

- 2026-12-13 19:14（北京时间），12 月 14 日 09:05 的自动计划最多六次。前五次都未刷新纪录时才尝试 `proposal_d14_roster_rare`。它在五套本地参照都净增，改判的 5 人里有 4 人未被前 23 份覆盖。仅在完整无标签名单上使用。组合版仍为本地对照。调度以 `reports/online_iteration_d14/authorization.json` 为准。

- 2026-12-13 19:08（北京时间），`experiments.local_d14.roster_contrasts` 将账单稀有程度与同单同姓登记末位修正加到 payer_age，混合分折 7,313（84.13%），四折 7,308（84.07%），三折 7,282（83.77%）。`artifacts/complete_d14/roster_contrasts.npz` 保存三列，均为 12,970 行，三套测试部分共用同一次全量预测。用全名单的无标签消费判定稀有，限训练折查询时账单项四折净减 4 人。备用 `proposal_d14_roster_rare` 和 `proposal_d14_roster_joint` 在 59789584 基础上分别改 5、11 人，未改早间计划。见 `reports/local_d14/roster_contrasts.json`。

- 2026-12-13 19:04（北京时间），`experiments.local_d14.cabin_recovery` 重现 234 个可唯一补全的舱位，新遮挡 1,000 个恢复 769 个且全对。把补全前后树模型的对数赔率差加到 payer_age，在混合分折、四折、三折分别净减 3、6、4 人，未采用。详见 `reports/local_d14/cabin_recovery.json`。

- 2026-12-13 18:59（北京时间），`experiments.local_d14.booking3`、`booking3_eval` 用种子 20261217 按订单三折重训，payer_age 判对 7,275 / 8,693（83.69%）。保留方案的混合分折、统一四折分别是 7,296、7,289。两项成人修正在新三折少判对 7、14 人，均已淘汰，不能把混合分折的 84.01% 当成稳定成绩。前 45 组共同错误仍有 881 人同时在三折和四折判错。见 `reports/local_d14/booking3.json`、`adult_age.json`。三折已用于本轮复核，后续不得称为未见数据。

- 2026-12-13 18:52（北京时间），已清理淘汰的 run_039 AutoGluon 72 份子模型和 LightPFN 权重，释放 1,129,969,522 字节。旧折外预测、对照、训练审计与当前候选均保留。重新推理时 v73 需在新目录训练，LightPFN 需按原说明恢复权重。核验见 `reports/rank_first/retired_local_d14.json`。

- 2026-12-13 18:44（北京时间），`experiments.local_d14.payer_age` 在 age_band 后加入两组付费乘客年龄与账单修正，惩罚 16 下混合分折 7,296 / 8,693（83.93%），统一四折 7,289（83.85%），距 98% 分别差 1,224、1,231 人。惩罚 8 是混合单项最高 7,300（83.98%），统一四折 7,286。保留 `artifacts/complete_d14/payer_age.npz`（惩罚 16）。`reports/local_d14/payer_age.json` 记录历史净减 9 人，不转入早间队列。

- 2026-12-13 18:37（北京时间），`experiments.local_d14.age_band` 在每个外折内部选择地球无正消费组的连续年龄区间。混合分折 7,291 / 8,693（83.87%），统一四折 7,272（83.65%），距 98% 分别还差 1,229、1,248 人。后续全员比较用 `artifacts/complete_d14/age_band.npz`，重放用 `reports/local_d14/age_band.json`。单独对 59789584 修正是 `proposal_d14_age_band`，改判 15 人，历史重放净增 3、6 人。均为开发筛选，备用文件未加入早间计划。

- 2026-12-13 18:33（北京时间），`experiments.local_d14.selective` 在 59789584 上局部使用 itinerary，两个备用包 `proposal_d14_itinerary_paid_up`、`proposal_d14_itinerary_joint` 分别改判 25、73 人，未加入早间队列。历史可比 8,532 人对统一四折预测净增 9、16，扣掉前 20 份候选覆盖的改判后两者均净减 3。详见 `reports/local_d14/selective.json`，不应据此扩大早间额度。

- 2026-12-13 18:31（北京时间），淘汰两种面向地球无正消费独行者的 CatBoost 直接替换方案。原八折相对混合分折净增 13、12 人，另一次八折只剩 +1、−2。统一四折也未能同时改善准确率和对数似然。见 `experiments.local_d14.solo_trees`、`reports/local_d14/solo_trees.json`，没有生成训练检查点或提交文件。

- 2026-12-13 17:45（北京时间），混合分折开发记录 7,285 / 8,693（83.80%），统一四折 7,264（83.56%），分别差 1,235、1,256 人达到 98%。`experiments.local_d14.itinerary` 在 `peer_sleep` 基础上按同单前往其他已知目的地的地球无正消费人数修正，见 `reports/local_d14/itinerary.json`、`artifacts/complete_d14/itinerary.csv`。对六名无正消费乘客的订单敏感，历史两套参照净 +2、−4，未改自动提交计划。新方案仍属开发筛选，后续应优先检验能同时提高两套全员分数和历史参照的改动。

- 2026-12-13 17:41（北京时间），在火星 E 层方案上加入非地球付费乘客的休眠同行修正，混合分折 7,281 / 8,693（83.76%），统一四折 7,258（83.49%）。`artifacts/complete_d14/peer_sleep.csv` 是本地探索候选，统一四折条件置换可追平净增的比例 41.2%，历史重放净增 1 人、对数似然下降，保留明早原安排。另验证地球 G 层训练时去掉右舷高传送区，未采用。见 `reports/local_d14/{peer_sleep,censor}.json`。

- 2026-12-13 17:31（北京时间），本地保留小额消费半幅修正和火星 E 层休眠分组。混合分折 7,276 / 8,693（83.70%），统一四折 7,254（83.45%），达 98% 各差 1,244、1,266 人。两套验证共用 `artifacts/complete_d14/charges_sleep.csv` 全量测试输出，分数只用于开发。火星修正单独加到线上最佳为 `artifacts/complete_d14/mars_on_official.csv`，测试改判 18 人中新增 17 人，历史两套参照净 +1、0，暂不排入 12 月 14 日 09:05 的任务。依次运行 `experiments.local_d14.aligned_global`、`experiments.local_d14.aligned_eval`、`experiments.local_d14.cryosleep`。见 `reports/local_d14/{aligned,cryosleep}.json`。旧全局分折曾依赖历史预测能否恢复，新四折只按订单号产生，未见直接同单回流。全局训练第一遍单进程最大 9,148 MiB，第二遍把 Causilo 计算分块的内存比例改为 0.25 后最大 5,639 MiB。继续训练时优先采用小分块，逐折释放。

- 2026-12-13 17:24（北京时间），全员开发验证保留小额消费半幅调整 `artifacts/complete_d14/charges_small_half.csv`，7,268 / 8,693（83.61%），较 7,263 人修对 9、误改 4。此调整加到公榜最佳不改测试判定，未安排提交。年龄周期筛选中单次最高 7,277（83.71%），对数似然下降，499 次随机重筛有 42 次不低于它，未采用。运行 `experiments.local_d14.small_charges`、`experiments.local_d14.age_check`，结果见 `reports/local_d14/` 下同名 JSON。

- 2026-12-13 17:19（北京时间），地球无正消费组的五种预测在四折、五折均未增加正确数。四折与五折的预测平均后，对 439 个共同错例，五种方法至少一种能修对 44 人，同时五种都能修对的为 0 人。保留原判。运行 `experiments.earth_zero_d14.worker`、`experiments.earth_zero_d14.evaluate`，结果见 `reports/local_d14/earth_zero.json`。

- 2026-12-13 17:08（北京时间），用户增加本地准确率 98% 目标，公榜第一目标保留。全员按订单留出，每个基础预测都排除当前订单。8,693 人须至少判对 8,520 人。当前可复算最高为 `reports/local_d14/complete.json` 的 `control_paid_pool`，7,263 人正确（83.55%），缺 1,257 人。45 组预测共同错 935 人，其中地球无正消费 439 人。新组合与线上最佳有 231 个测试判定不同，未安排上传。沿用 12 月 14 日 09:05 有条件最多五次的方案。

- 2026-12-13 16:53（北京时间），12 月 14 日 09:05 本机任务前四次规则不变。仅当前四次均未刷新纪录时，第五次单独尝试 20，早晨最多五次。当前安排以 `reports/online_iteration_d14/authorization.json` 为准。112 次训练订单剔除复核后保留原版 20。若前面已有新纪录，可按 `reports/local_d14/roster_stability.json` 的 `unscheduled_overlays` 保留已有改变并仅加入 20 的新增改判。11 种组合均已核对哈希，没有自动提交。短距邻舱修正只改变 1 个测试判定，未入选。通知仍限刷新纪录或当日官方次数用尽。

- 2026-12-13 16:43（北京时间），旧 8,532 人主验证仅供历史比对。旧八折与当前五折不嵌套，校准行的历史输入可能包含目标订单的信息。后续优先使用不含历史输入的 8,693 人四折，尤其是含分区模型的两套参照。十一份计划内候选重建与原 CSV 判定一致。独立备选 20 在替换校准输入、另一划分、加强四折分别净增 8、41、24 人，测试改判 30 人，其中新增 28 人。二十份合计覆盖 150 人。20 未加入早晨任务。见 `reports/local_d14/roster_cells.json` 和 `reports/proposal_d14_roster_earth/`。

- 2026-12-13 16:23（北京时间），12 月 14 日 09:05 的本机任务前三步不变。如果第二次没创新高，按前三次结束后的最高分来源 59789584、01、11、12 分别试 16、17、18、19 中的一份，最多四次。若第二次创新高，止于第三次。16 与 05 不叠加，16 独有的改判主验证净增 3 人，另一划分净增 9 人。56 次留组重训后保留原版 16。十九份合计覆盖 122 个不同测试改判，详见 `reports/online_iteration_d14/authorization.json`、`reports/local_d14/resample.json`。只在刷新最高成绩或当日次数用完时通知。

- 2026-12-13 16:06（北京时间），16 仅为独立备选，保留明早队列。按乘客预测地球 G 层无已知正消费的多人订单，主验证和另一划分净增 10、15 人，重训四折及同折加强参照净增 31、13 人。测试改判 47 人，新增 28 人。十六份合计覆盖 122 个不同改判。详见 `reports/local_d14/cabin_party.json`。单成员模型在支持集不变时换种子未改变结果，改用四次留出训练订单检查敏感性。权重和提交文件的 SHA-256 已改为按 1 MiB 分块读取。

- 2026-12-13 15:49（北京时间），15 为独立本地备选，未改变 12 月 14 日 09:05 的三步队列。地球付费乘客专用模型在 E、G 层只上调，主验证净增 5 人，另一划分净增 25 人。将它接在 11 或 12 后，主验证均净减 5 人，避免叠加。十五份合计覆盖 94 个不同测试改判。见 `reports/local_d14/earth.json`。此前 01–14 的共同错例和全覆盖参照比较见 `reports/local_d14/overlap.json`。

- 2026-12-13 15:36（北京时间），12 月 14 日 09:05 本机任务更新为最多三次。先 01，若创新高则 06，否则 05。第三次按原基准、01、05、06 中的最高分分别选 11、12、13、14，同分保留较早模型。只加一项 E、G 层付费乘客上调，主验证和另一划分中各 16 次重拟合都支持正向收益。减少训练订单会改变具体改判对象。F 层的额外修正未排队。见 `reports/online_iteration_d14/authorization.json` 和 `reports/local_d14/{sequence,transfer}.json`。十四份候选均完成导出、重载、互查和对 232 份历史提交的去重。仅在刷新最高分或当日额度用完时通知用户。

- 2026-12-13 15:22（北京时间），十份本地候选已与 232 份历史提交及彼此去重，共改动 89 个不同判定。09 对付费乘客按舱层和消费构成采用单向分区预测，10 合并 09 与 07。主验证净增分别为 13、23 人，另一划分为 35、46 人。重训四折参照偏弱，09 的净增会随参照已含的分区预测权重从 +88 变为 −3，详见 `reports/local_d14/paid.json`。保留原定 12 月 14 日 09:05 的两步安排。后续优先单独评估 09，10 留作组合备选。

- 2026-12-13 15:06（北京时间），本地备选扩展至 08，原定 12 月 14 日 09:05 的两步提交安排不变。07 将 05 的舱位模型与分区 Causilo 按 3 比 1 混合对数赔率，08 另含 01。全员重训四折净增分别为 22、27 人，末折均退步。两份都只保留作备选，见 reports/local_d14/regional.json。八份 CSV 合计涉及 68 个不同改判，已与 232 份历史提交去重。八折投票补回上游 v131 的 49 个判定，见 reports/local_d14/coverage.json。不要把它们当作当前基准的预测，主验证仍覆盖 8,532 人。新增训练只缓存小型预测，无新增模型检查点。

- 2026-12-13 14:21（北京时间），用户已恢复绝对第一名目标，允许自主规划每天的提交时间及次数、下载和删除淘汰方案的检查点。仅在刷新主账号最高分或当天官方次数耗尽时通知，覆盖旧的每笔提醒要求。主账号第 11 / 2,359，最佳 59789584 = 0.83797，榜首 0.96539，今日余 0。明早 09:05 由本机任务 `com.chensw22.spaceship-titanic.20261214-0905` 运行 `online_iteration_d14.py --scheduled`。先试 bills，严格刷新最高分则试 bills_zone，未刷新则试 zone，最多两次。系统任务已加载，首轮日期保护退出码 0。达到第一、额度耗尽或回执不明确就停止队列，不重复提交。其余候选单独选。补充模型的核验见 reports/local_d14/zone.json、replication.json，候选 05 和 06 已另行编号。以 reports/online_iteration_d14/authorization.json、attempts/、正式回执及 reports/rank_first/official.json 为准。本地使用不带参数的脚本只校验。Mitra v1 淘汰权重已删除，固定来源和六份留出预测见 reports/rank_first/retired_mitra_v1_d14.json。

- 前一轮记录（2026-12-13，后续已恢复第一名目标），按用户要求仅在本机准备 12 月 14 日备选。最佳仍为 `59789584`，今天十次已用完，未新增上传、预留或排队。四份文件位于 `artifacts/local_d14/shortlist/`，首选 `01_bills.csv`。见 README 首节及 `reports/local_d14/shortlist.json`。不改原始回执和 `scored_neighborhood_incumbent.load()` 的 1,033 人覆盖范围。新增 `experiments.local_d14.evaluate.reference` 补算另四折，得到 8,532 人历史预测，留在 `artifacts/local_d14/reference.npz`。两套划分均反复参与选型。候选尚未评分，`reports/online_iteration_d14/authorization.json` 记录本次仅本地准备的范围，不代表官方额度。

- 2026-12-13 13:25（北京时间），冲击绝对前三的 10 次新授权已全部用完，十笔均 COMPLETE，累计 232 次，今日余 0。第 4 次 `59789584` 提至 **0.83797，第 11 / 2,354 名**，第三名 0.85854，前三未达。当前最佳重放 `scored_neighborhood_incumbent.load()`。正式 4,277 行及匹配 fold4 的 1,033 人（847 人正确），其余 7,660 个位置保持 NaN。保留 `experiments/support_d13/{zero,earth}.npz` 和 `artifacts/proposal_d13_neighborhood/`。旧 `scored_category_incumbent` 为本批起点，后文均为历史记录。无运行任务或追加提交。记录见 reports/online_iteration_d13/summary.json、after.json。

- 12 月 12 日十次结束后的本地补查已完成：旧 fold4 的 185 个错例均为四个当前组合成员共同判错。补齐第三种循环类别编码的六区域反向视图后，原生模型改变 9 个测试判定，三种反向编码等权平均改变 6 个；加入最终组合后两版均为 0 改判，CSV 与当前最佳 59755884 逐字节相同。已按协议跳过 fold4 和上传，未预留新名额。固定反向视图下的三种同步循环编码已检查完；所有任务结束。见 reports/native_symmetry_d12/post_batch_category_cycle.json。

- 2026-12-12 21:31（北京时间）本批十次全部 COMPLETE，官方今日 10/10、余 0、累计 222 次。第十次 `59755884` 将最高分从 0.83680 提高至 **0.83703**，当前第 **12 / 2,375**，第五名 0.84054，绝对前五未达。方案为固定第二种 HomePlanet/Destination 编码的反向原生视图，保留区域系数 0.5、四成员概率平均和树搭档效应。两种编码平均、第二编码符号配对及原符号分支均重复，已跳过。全部训练／导出结束，没有运行或排队任务；本批不追加第十一次。见 reports/online_iteration_d12/summary.json、after.json。

- 当前最佳重放入口 **scored_category_incumbent.load()**，回执 `59755884` / 0.83703；4,277 个测试判定完整匹配，匹配的留出只有旧 fold4 的 1,033 人，其余 7,660 个训练位置为 NaN。旧 scored_sign_incumbent.load() 保留 59682644 / 0.83680，旧 scored_partner_incumbent.load() 保留 59446939 / 0.83633；均不再是当前最佳。最新截图 rank_20261212.png 已更新为 chen532 第 12 名、0.83703，旧 rank_current.png 未改动。

- 12 月 11 日最佳版本的读取入口为 `scored_sign_incumbent.load()`：正式测试 4,277 人与回执 `59682644` 完全一致；匹配历史仅 fold4 的 1,033 人，另外 7,660 个训练位置为 NaN。旧 `scored_partner_incumbent.load()` 刻意保留 `59446939` / 0.83633，不得当作当前最佳。12 月 11 日 11:48 官方仍第 13 / 2,382、当日余 0；今日十次授权已完成，前五目标仍未完成。六个旧 d06/d07 目录的复核见 `reports/online_iteration_d11/summary.json` 的 post_batch_audit，不改动它们原有未跟踪文件。

- 2026-12-11 11:42（北京时间）本批十次全部 COMPLETE，官方累计 212 次、今日余 0。最高 **0.83680**（`59682644`、`59683004`），较原 0.83633 提升 0.047 个百分点；第 **13 / 2,382**，第五名 0.84054，绝对前五未达。完整符号×类别四组合与第八次 CSV 完全相同，未重复上传；第十次是新最佳加固定 Focal 树改动，`59683414` 得 0.83656。保留符号正反配对为当前最佳，索引、README、十笔官方核验已更新。代码和预测、回执均保存；无运行/排队任务。今天这批额度耗尽，不自动追加第十一次。见 `reports/online_iteration_d11/summary.json`、`after.json`；未评分线性叶及原 Focal 包保留。

- 2026-12-11 第 8 次提交 `59682644` 将最高分从 0.83633 提高至 **0.83680**，官方第 13 / 2,381，今日余 2。固定每个 Causilo 成员的参考乘客、类别编码与混合预处理，只把全部特征符号取反，并和原视图平均对数赔率；再逐一替换四个成熟成员后平均概率、保留搭档增量。测试改 2 人；fold4 生产净 −1，线上探索取得提升。`reports/current_best_submission.json` 已指向新正式包。只完成 full 与 fold4，旧其余折不是新最佳的 OOF。剩余两次转向这条有效路线：反向视图单独替换、完整符号×类别对称；已完成但未评分的线性叶与 Focal 暂存，不自动追加第 11 次。

- 2026-12-11 用户明确“继续做冲榜提交，今天有了新的十次机会”，新批次最多 10 次，独立于已结束的 12 月 10 日批次，可直接训练、导出与择优提交，无需逐次确认。10:32 北京时间官方为 13 / 2,379，最佳 0.83633，第五名 0.84054，累计 202 次，今日余 10。授权 `reports/online_iteration_d11/authorization.json`；本批优先新的关系信息与底层拟合改造，不直接重放昨日失败的权重／阈值试验。后文“不追加第十一次”只描述旧批次。

- 2026-12-10 10:38（北京时间）完成用户本轮“最后十次提交、目标绝对前五名”授权：十份均 COMPLETE，官方总提交从 192 到 202，今日 10 / 10，剩 0。本轮最好 0.83610（59631108），没有超过原最佳 0.83633（59446939）；账号第 13 / 2,375，第五名 0.84054，目标未达。本轮总授权已耗尽，不自动追加第十一次。实现 `final_ten_d10.py`；官方逐笔核验 `reports/final_ten_d10/after.json`；全部方案和结果见 README 顶部。当前最佳索引已从过时的 0.82651 修正为 0.83633。历史前 5% 已达与本轮绝对前五名未达须区分。

- 本轮只复用已有合法模型／数据与自己的预测；学习融合在原始外层留出折内部按完整订单再分三折，完整测试取五个折内学习器的平均。旧 alternate 划分的基础模型与生产四强均值不同，不称独立复现。新增浅层残差树净正确数 −46／−37，未提交，临时模型已清理；其余提交均已检查保存重放、4,277 行和去重。所有正式提交缓存保留，无运行中任务。

- 12 月 6 日 23:57（北京时间），Kaggle 回执 `59448847` 得分 0.83610。该模型在两批互不重叠的查询订单之间学习成员相对赔率，逐单保留原预期传送人数；历史修正 2 人、误改 0 人，另一划分修正 7 人、误改 5 人，测试改判 1 人。正式公式逐值复原，独立二分法给出相同判定。官方复核 11 / 2,315，最高 0.83633，本轮每日余 3 次。见 `reports/proposal_rank_first_booking_relative_distill/`。

- 在允许不配对的跨订单图上，45,582 条候选边中保留 3,032 对，2,991 对跨越原来的登记窗口；用新搭档替代旧输入，两套整单划分为 −4、0，作为额外字段重训为 −1、+2。另一实验从三个随机种子的真、假两种搭档预测估计可复现增量，的确更接近第四个独立种子的输出，但在最高分模型上两套划分为 0、−6。用各甲板的年龄、休眠、消费特征做动态时间规整后，十折对独立登记号的预测均差于线性舱位，测试修正文件与最高分提交相同。见 `reports/optional_booking_links_d06/`、`reports/partner_replicate_shrinkage_d06/` 和 `reports/deck_profile_warp_d06/`。

- 按精确配对概率独立抽取四张完整名单，每张重训再平均，相对同样四个种子的确定搭档，加入最高分后两套整单划分净少判对 1、11 人；同窗均匀抽取也为 −1、−11。另一模型比较两种运输假设下找到原指定搭档的概率，两套划分为 0、+3，完整测试保持全部原判。见 `reports/partner_imputation_d06/` 和 `reports/partner_choice_conditional_d06/`。

- 对同母星、目的地和单人／多人状态的旅客，将其五项账单逐次替换为同一组真实参考账单，以估计背景赔率，再投影消费偏序。比直接在该放宽后的比较图上投影，两套划分各恢复 3、11 个正确判定，但相对 0.83633 仍为 −12、−11。对异单旅客连续估计成对胜率再解图拉普拉斯方程，两套划分为 0、−2，测试文件与置乱对照相同。见 `reports/basket_standardization_d06/` 和 `reports/basket_pair_laplacian_d06/`。

- 12 月 6 日 23:43（北京时间），Kaggle 回执 `59448321` 得分 0.83563。该方案对条件相近旅客的五项消费建立偏序，将预测同时投影到全部不等式，测试改判 3 人。两种求解器在两套留出和完整测试上给出相同判定。历史净增 1 人、另一划分持平。23:44 官方最高仍为 0.83633，排名 11 / 2,314，今日还可提交 4 次。见 `reports/basket_dominance_projection_d06/`。

- 在有真搭档和干扰订单的合成名单上，3,492 条留出配对的检索置信度 AUC 为 0.984。用该置信度调节当前最高分模型的搭档增量，两套整单划分净少判对 2、11 人。另一项实验在订单互斥配对的概率中加入外层训练乘客的已知结局，通过精确边际与不使用这些结局作比较，历史和另一划分为 +1、0，置乱亦为 +1、0，测试判定全部相同。固定每张订单预期传送人数、只协调成员间的二阶矩，两套划分各净增 1 人，完整测试文件与最高分回执相同。见 `reports/partner_link_reliability_d06/`、`reports/latent_assignment_outcomes_d06/` 和 `reports/booking_pair_moment_d06/`。

- 原生 Causilo 根据查询特征调整训练乘客的重复次数，在 29 个留出区域均缩小了协变量差异，但加入 0.83633 后修正 15 人、误改 25 人。用搭档字段替换支持集中的 384 个名额，在 1,033 人晚折原生少判对 3 人，加入最高分模型后保持全部判定。已核验不再使用的 Inpriora、PredictLM v2 固定版本下载地址、权重哈希和 20 份留出预测，移除两份权重共 589,277,112 字节。见 `reports/causilo_query_balance_d06/`、`reports/causilo_partner_support_d06/` 和 `reports/new_foundation_models_d05/retired_weights_d06.json`。

- 12 月 6 日 23:25（北京时间），在两边均为多人订单时，以年龄和票内位置估计乘客间的对应关系。两套整单留出都净多判对 1 人，测试判定改动 1 人。Kaggle 回执 `59447615` 得分 0.83610。23:26 官方最高仍为 0.83633，排名 11 / 2,314，当日已提交 5 次，剩 5 次。见 `reports/proposal_rank_first_partner_role_transport/`。

- 在同一批登记窗口解除配对的奇偶侧限制后，5,728 名乘客更换搭档，但在最高分模型上两套整单留出的净正确数均为 0。保持树不变、将指定搭档与所有候选的平均预测比较，净正确数为 −5、+14；平均不同随机种子的配对增量为 0、−8。TabICL 原生同为 25 字段时，真匹配比假匹配多判对 7、35 人，加入最高分模型后的增量却分别为 −2、+3，假匹配为 −1、+4。均未提交。见 `reports/partner_general_matching_d06/`、`reports/partner_counterfactual_d06/` 和 `reports/tabicl_partner_fields_d06/`。

- 在公榜 0.83633 的确定搭档方案上，对 862 个登记窗口内的所有互斥配对求精确概率，再将搭档字段按概率汇总，历史和另一整单划分分别少判对 9、6 人。同一搭档的订单在训练集中有已观测运输结果时，按其相对留窗模型的残差作修正，两套划分分别净增 1、净减 3 人，置乱结果为 +1、+5。见 `reports/booking_soft_partner_d06/` 和 `reports/matched_partner_outcome_d06/`。

- 官方 Retro 分类器的四组不重叠训练订单和每组四次预处理，在 0.83633 的提交上固定混入两成，8,532 人修正 10 人、误改 33 人。TabCausal v3 推出的字段关联用于调整 CatBoost 的分裂权重，在同一参照及另一划分上净少判对 3、2 人；每次首个训练面板重排字段并还原顺序后，14 个字段的权重排名全部一致。已复核预测缓存及固定恢复地址，分别释放 Retro 权重 123,168,058 字节和 TabCausal 权重 23,744,193 字节。见 `reports/retro_d06/` 和 `reports/tabcausal_blanket_d06/`。

- 12 月 6 日 23:05（北京时间），Kaggle 回执 `59446939` 将公榜最高分从 0.83586 提升到 0.83633，名次 11 / 2,313。将跨订单搭档的十个无标签特征加入 15 字段 CatBoost，再把两棵树的对数赔率差以四分之一强度加入四模型均值，测试 4,277 人中有 4 个判定改变。该公式来自观察后的次级比较，历史和另一次整单验证净多判对 1、6 人。两套划分重用乘客。用 `scored_partner_incumbent.load()` 重建历史及已提交的全量概率，`load(alternate=True)` 重建另一套整单验证。见 `reports/proposal_rank_first_cross_booking_partner_features/`。

- 用只在训练订单上拟合的七节点隐状态模型分别学习两种运输结果下的登记和账单联合分布。保持两侧各自的完整边际分布，恢复两侧关联后，两套划分都更能解释留出乘客的字段；将关联增量加入两套强参照后分别净少判对 15 人、多判对 15 人。再用独立校准订单专门学习改善 CatBoost 的关联，两套强参照分别为 −1、−7。旧消费分支扣除九个主干及末端修订能解释的部分后，历史净正确数 −6。见 `reports/manifest_circuit_d06/`、`reports/manifest_circuit_coupling_d06/` 和 `reports/spending_sibling_residual_d06/`。

- CatBoost 的原生乘客图用实际相邻舱连接全船，历史与另一次整单划分相对强参照为 −1、+7，逐人保持邻居数的置乱为 +3、+16。监督多变量切分森林单独比普通森林净多判对 39、31 人，固定混入强参照后为 −34、−21。按跨单同风险小组的精确阳性人数训练提升树为 −6、−2；用其他订单的账单估计本订单的运输比例偏移为 0、−8。见 `reports/catboost_cabin_graph_d06/`、`reports/ydf_hellinger_forest_d06/`、`reports/cross_booking_count_boost_d06/` 和 `reports/basket_prevalence_shift_d06/`。

- 固定每个模型的训练人数为 2,048，分别检验按区域选人、按消费状态选人和二者同时选人。两者同时使用，相对于单独效应相加，原生分类在历史和另一套整单划分中分别净多判对 105、69 人。把交互效应加入两套强参照后变为 −6、+9，打乱消费状态为 −12、+18。另用 Cubist、Causilo 和订单模型的一致意见修正四模型均值，在 8,532 人中仅多判对 1 人，后段独立校准给出的修正权重为零。见 `reports/regional_spend_interaction_d06/results.json` 和 `reports/native_contrast_concordance_d06/replay_check.json`。

- 将历史六次主干修订和三个末端分支在真实四成员概率均值内联合拟合，8,532 人的对数损失由 0.35209 降至 0.34953，分类却修正 7 人、改错 16 人。另检验主干六个系数各自上下变化最多一半时能改变哪些投票，精确可达 287 人。8,193 组系数组合在这批标签上即使事后挑选也最多净增 5 人；只用训练订单的正确数为这些组合赋权，保留了全部 4,277 个测试判定。见 `reports/scored_ancestry_refit_d06/` 和 `reports/ancestry_boundary_vote_d06/`。

- 在 Causilo 最后一层分别将已传送支持乘客的注意力赔率乘三或除三，和原模型中直接修改注意力的计算核对，五折概率最大误差 1.20×10⁻⁶。用留出校准订单学习对这种改动的敏感性，原生净多判对 1 人，加入四强均值修正 2 人、改错 6 人。Causilo 梯度压缩样本在四强均值上 15 修 15 伤，按母星分开消费模型则 16 修 17 伤。见 `reports/causilo_class_attention_d06/`、`reports/gradient_context_d06/native_results.json` 和 `reports/planet_spending_experts_d06/causilo_results.json`。

- 对单人／多人订单与运输结果的联合表，精确固定两种边际、再分别从正向和反向分类器估算关联，历史和另一套整单划分在各自强参照上分别少判对 3 人和 6 人。Cubist 单独重学两组互不重叠订单中的树残差，在相同两套强参照上分别少判对 6 人和 9 人；4,277 个预测已全部重训复核。见 `reports/booking_fixed_margins_d06/` 和 `reports/cubist_case_residual_d06/`。

- 12 月 6 日晚，以单人／多人订单与运输结果构成四类，分别学习六种成对概率，再经另一订单类型的两种运输结果重建本类旅客的运输赔率。两套整单划分的原生分类净多判对 21、10 人，加入各自强参照后为 +1、−5；置乱对照为 +3、−4。Trompt 逐人选择字段相对每层重置原生多判对 14 人，加入四个公榜最高分模型后修正 13 人、改错 16 人。见 `reports/booking_class_bridges_d06/`、`reports/trompt_boundary_d06/`。

- 让 Causilo 仅在预测块内按有无正消费分开形成支持行表示，查询仍在全部 24 层读取完整的 2,048 人。两折 2,877 人上原生少判对 29 人，置乱分组多判对 1 人；四模型均值分别少判对 3 人、多判对 2 人。上游列编码仍在所有支持行上聚合标签；分组也会改变支持行的长度增益。已结束的六条 TabSil 实验保留预测并复核作者下载，释放其独占权重 886,253,168 字节。见 `reports/causilo_banked_attention_d06/`、`reports/tabsil_class_order_d06/retired_weight_d06.json`。

- 三项有正消费的服务在两套整单划分加入强参照后分别持平、少判对 2 人。对休眠者五项消费是否缺失作联合预测，告知运输结果后两次留出损失均增加。另在发现和验证订单互斥的各折中寻找较大乘客分群，3,811 名验证者中覆盖 1,162 人，历史四强均值修正 2 人、改错 5 人；不同折选出的修正方向不稳定。见 `reports/three_service_joint_amounts_d06/`、`reports/sleeper_recording_process_d06/` 和 `reports/held_subgroup_impact_d06/`。

- 用每名乘客独立于其订单训练的 CatBoost 概率来校正消费差额阈值，历史和另一套订单划分上的原生正确数相对校正前分别为 +12、−7；混入各自强参照后为 −1、−3。另固定 TabSil 权重、支持乘客和预处理，仅交换两种类别的编码，2,877 人中有 62 人的判定改变；两种编码取平均后修正 14 人、改错 14 人，加入四模型均值与置乱对照均为 1 修、1 伤。见 `reports/receipt_threshold_offset_d06/` 和 `reports/tabsil_class_order_d06/`。

- 12 月 6 日晚，TabSil 按运输结果预测混合账单分布。整单五折的 3,888 名混合消费者中，相对账单直方图修正 27 人、改错 15 人；将修正加入四个公榜最高分模型的均值则修正 0 人、改错 2 人。消费差额的单调阈值森林在两套订单划分中原生各多判对 9 人，加入各自强参照后均少判对 1 人。见 `reports/tabsil_receipt_quantiles_d06/` 和 `reports/receipt_threshold_forest_d06/`。

- 重放 216 份本地导出和 188 份提交回执后，四个最高分模型凑齐以来只剩 2 份逐乘客不同的未提交结果。相对已提交的四模型均值，两份在历史验证中都修正 1 人、改错 3 人。另将舱位相邻关系用于树模型，在两套订单划分的强参照上分别少判对 4 人、多判对 8 人；两次划分结果分歧，尚未上线。见 `reports/frozen_export_inventory_d06/` 和 `reports/cabin_potts_readout_d06/`。

- 汇总新原生模型后，此前一致判错的 138 人中有 49 人收到正确异议，此前一致判对的 2,681 人中有 792 人收到错误异议，均来自 ICED。对 31 名地球休眠且完整零账单的旧错例，ICED 给其中 10 人正确票，同时对该组原判正确的 179 人给出 35 张错票。FlexTab 的五折读出结果可从已校验的特征块重建，已释放其专用权重 700,141,054 字节。见 `reports/native_family_coverage_d06/` 和 `reports/flextab_d06/retired_weights_d06.json`。

- 对四个公榜最高分模型的均值、原始 CatBoost 和六区域 Causilo 的预测拟合单调分类规则，并逐笔删除校准订单检查判定是否稳定。历史划分多判对 1 人，置乱也多判对 1 人；另一划分多判对 11 人，置乱持平。只采纳另一划分改动的判定，应用到公榜四强均值，两种校准划分分别少判对 1 人和 5 人。见 `reports/booking_stable_frontier_d06/`。

- Inpriora 的八成员模型用足各折训练数据后原生判对 7,057 / 8,532 人，混入最早的最高分模型少判对 18 人。Inpriora 和 PredictLM 都因扩大训练量而支持的修正，使原生组合多判对 66 人，加入最高分模型则少判对 3 人。按母星、休眠和正消费状态固定四模型均值的预测传送人数，仅用两种模型扩大训练量后带来的排序变化重新分配名额，两次校准都维持原判。见 `reports/author_ensemble_forecasts_d05/inpriora.json`、`reports/foundation_scale_agreement_d05/` 和 `reports/foundation_booking_ranking_d06/`。

- FlexTab 以全部外层训练乘客训练读出树后，加入其 32 个语义主成分使原始树正确数从 6,958 降到 6,932，加入四模型均值后从 7,205 降到 7,192。ICED 分别估计登记和账单的两种结局赔率，再扣除重复共有的登记字段，加入四模型均值后少判对 17 人。已校验概率缓存并释放 ICED 独占权重 109,289,488 字节。见 `reports/flextab_full_readout_d06/`、`reports/iced_density_d06/blocks/` 和 `reports/iced_density_d06/retired_weights_d06.json`。

- 按实际无标签查询的 Fisher 信息从每区 4,096 人选出 2,048 人，两次划分的估计预测方差均降低约 18%，在各自强参照上分别少判对 4 人和持平。另用高斯 copula 表示订单内共同风险阈值，严格保留单人概率，整单联合训练相对独立训练在四模型均值上维持原判，另一划分真实和置乱均多判对 1 人。见 `reports/query_fisher_context_d06/` 和 `reports/booking_gaussian_copula_d06/`。

- 用姓名字符预测登记字段，同时隔离订单、姓氏连通分量和相同的名字。在 8,144 名已知母星者中，名字和姓氏合用判对 94.72%，对同一母星内的未成年或舱层预测未优于先验。测试集中旧关系图无法补全的 5 名乘客里有 4 人有姓名，将母星预测用于其运输判定后，四模型均值的 4,277 个结果均维持原判。见 `reports/name_registry_proxy_d06/`。

- ICED 改用 15 个原始登记和消费字段后，在此前 138 名所有模型均判错的乘客中首次判对 17 人，同时对 2,681 名一致判对的乘客新增 213 个错误。以四字段 ICED、CatBoost 和四个公榜最高分模型为参照，独立校准后将十五字段增量加入四模型平均时，在 8,532 人中修正 3 人、改错 6 人，置乱对照的计数相同。见 `reports/iced_density_d06/manifest15/crossfit_results.json` 和 `reports/iced_wide_calibration_d06/results.json`。

- 用同一组三个概率分量表示整单停留、整单传送或各自传送，再比较按整单和按个人拟合的结果。历史划分的 1,330 笔完整多人订单上，真实整单模型的平均对数损失为 0.8944，以相同单人概率独立预测为 0.8984。将两种训练方式之差加入参照后，历史划分少判对 2 人，另一次整单划分少判对 1 人。见 `reports/booking_shared_shock_d06/results.json`。

- 在 8,532 名整单留出的乘客上，考虑九个模型投票间的相关性后，实际投票组合的平均对数损失从 1.563 降到 1.316，但把这一证据加入四个最高分模型的平均预测后少判对 15 人。只保留两种运输结果之间的相关性差异、逐人保持每个模型的边际投票概率，仍然修正 11 人、改错 17 人。同单乘客的同一字段是否共同缺失也未带来增益，另行留出的 834 对同行者中只观察到 2 次，打乱对照均值 3.31 次。见 `reports/conditional_expert_votes_d06/`、`reports/expert_vote_dependence_d06/` 和 `reports/booking_missing_fields_d06/`。

- 原生订单图在原留出集合加入首个最高分模型净增 1 人，在新的订单划分加入原双模型参照净增 7 人、加入四模型参照净少 4 人。对 4,277 名测试乘客从两份原生分类器概率独立重建，全部判定与已评分的 `59376537` 相同，已去重。见 `reports/native_graph_context_d05/release_review.json`。

- ICED 的四变量密度模型每折读入 2,048 名训练乘客，用来自其他订单的已知乘客把密度差换算为概率。8,532 人中判对 6,715 人，相同条件下打乱训练结局判对 4,931 人；占 20% 加入四模型均值后修正 13 人、误改 33 人。另在与 ICED 训练订单分开的乘客上训练树模型，先加入两种结局的平均密度，再加入密度差，原生净少判对 4 人，转移到均值净少 2 人，置乱对照净增 4 人。见 `reports/iced_density_d06/crossfit_results.json` 和 `reports/iced_tree_readout_d06/`。

- ICED 的小样本验证对同一乘客分别计算两种运输结局与登记、消费特征的联合密度得分。在 96 名类别平衡的训练乘客和 128 名未见乘客上，真实上下文判对 95 人，AUC 0.8684；打乱训练结局后判对 66 人，AUC 0.3575。两种结局使用同一上下文，密度得分经过另行校准才能作为运输概率。模型推断所需的 541 个参数张量已逐项核实。见 `reports/iced_density_d06/`。

- 在四种 XTab 均反对四个公榜同分模型均值的 396 名非探索乘客中，原均值判对 276 人，XTab 判对 120 人。按独立校准订单的预测把其中 32 人改判，修正 8 人、误改 24 人。此前预训练 XTab 在 145 名一致错例中给出的 3 票均未得到两份全训练 XTab 的支持。见 `reports/xtab_consensus_gate_d06/`。

- XTab 用足每折训练乘客后，在 8,276 名未参加探索的留出乘客中，原生预训练比只用 2,048 人多判对 11 人，零步初始化多判对 94 人。把预训练模型随数据增加的变化加入四模型均值，净少判对 7 人。固定三轮训练，优化步数也从 192 增到 537–720。两份权重共 6,268,214 字节已移除，保留作者下载地址、哈希和留出概率。另一项复核中，19 份新预测对先前 145 名一致错例中的 7 人首次给出正确票，并对 2,698 名一致正确乘客中的 17 人投了错票。7 种主方法中只有 XTab 预训练版本在这些错例中投过正确票（3 人）。见 `reports/xtab_full_training_d06/`、`reports/gradient_context_d06/coverage.json`。

- XTab 使用作者的零步和 2,000 步权重，分别用同一微调方法训练于每折相同的 2,048 名训练乘客。在剔除 256 名探索乘客后，预训练原生判对 6,639 / 8,276，零步判对 6,557 人。各占 20% 加入四模型平均时，两者均判对 6,975 人，原平均判对 6,991 人。见 `reports/xtab_d06/evaluation.json`。

- 六个区域分别将 4,096 名训练乘客压缩为 2,048 名。按训练损失梯度保留乘客后，原五折预测与完整逻辑回归的平均绝对概率差从 0.02666 降至 0.01058，重新分折后从 0.02548 降至 0.01036。加入各自参照均净少判对 1 人。用树模型在每种消费状态内再按母星分别训练，原生净增 18 人，整单打乱母星净少 76 人；加入四模型均值后净少 9 人。另核对 11 月 18 日淘汰的消费构成模型在 2,318 名留出乘客上的结果，移除 303,197,610 字节的拟合文件。见 `reports/gradient_context_d06/`、`reports/planet_spending_experts_d06/` 和 `reports/error_followup_20261118/retired_composition_fold_d06.json`。

- FlexTab 在与 TabICL 完全相同的训练乘客上，五折多判对 19 人（224 修、205 损），但将它混入四个公榜同分模型的平均预测后净少判对 19 人。以语义表示做二次判别比线性判别多判对 25 人，加入四模型均值后净少 2 人。用最近 64 笔订单重建乘客表示则保留了全部 8,532 个原判定。按同行名单挑选 TabSil 训练上下文，五折主模型净少判对 2 人，打乱对照持平。这四项均未提交。见 `reports/flextab_d06/`、`reports/flextab_semantic_density_d06/`、`reports/flextab_semantic_reconstruction_d06/` 和 `reports/tabsil_roster_context_d05/`。

- 在 1,975 名来自地球或火星、完整账单同时含餐饮零售与个人服务消费的单人乘客上，用一个母星的训练结局判断另一个母星的乘客。把金额转换为本母星的联合消费分位后，原生净增 8 个正确判定，打乱对照净增 9 个；加入四模型均值后 2 修、5 伤。该人群内的 52 个旧一致错例均未首次得到正确票。见 `reports/cross_planet_receipt_ranks_d06/`。

- 12 月 6 日北京时间 14:28，六区域 Causilo 的长上下文超出两种短上下文区间时，正式版本改变四模型均值的 3 个测试判定，提交 `59426455` 得 0.83563。14:29 官方已用 3 次、余 7 次，主账号最佳 0.83586，第 11 / 2,313。按查询到聚类中心的距离选择上下文大小，五折主模型持平；让另两组订单分别学习两种模型意见冲突时该信哪一个，净少判对 2 人。实验见 `reports/causilo_context_radius_d06/` 和 `reports/causilo_disputed_capacity_d06/`。

- 本轮 17 项原生预测与对照在此前的 145 名一致错例中均未首次给出正确预测。54 名为完整混合消费单人订单，全部漏判为未传送；其中 52 人在个人服务上的支出高于餐饮和零售。该子群在一致判定区共有 636 人。另核对旧版 Mitra 3,072 行方案两列概率和全部 4,277 个正式判定后，移除其 303,464,041 字节本地模型。见 `reports/causilo_capacity_interval_d06/coverage.json` 与 `reports/proposal_nov17_support3072_lifecycle/retired_model_d06.json`。

- 12 月 6 日北京时间 14:06，四个同分方案的等权概率平均正式提交 `59425633`，公榜 0.83586，追平个人最高。第一份订单图模型 `59421538` 得 0.83563。14:07 官方记录当日已用 2 次，余 8 次，主账号第 11 / 2,312。四模型均值的 4,277 条概率可从四份已评分预测逐行重放，见 `experiments/booking_graph_variation_d05/export_tied_mean.py` 和 `reports/proposal_rank_first_tied_probability_mean/`。

- 以两种 2,048 行短上下文预测划出概率区间，仅采纳 4,096 行 Causilo 超出区间的部分，原生五折净增 14 人，加入四模型均值后 2 修、1 伤，较晚折净增 1 人，打乱对照净少 4 人。直接让长上下文占五分之一则净少 5 人。进一步减去全训练集上的上下文效应净少 3 人。见 `reports/causilo_capacity_interval_d06/` 和 `reports/causilo_capacity_interaction_d06/`。

- Comb 将近邻训练行权重加倍后，五折原生和最高分回放各净少 5 人。两种 Comb 实验的十份预测已归档，核对原版下载与哈希后移除 110,256,816 字节权重。另在固定账单总额与消费项目的二维网格上约束个人服务和零售服务之间的金额转移，950 名乘客的原生概率发生修正，最高分回放的判定持平。见 `reports/comb_local_weight_d05/` 和 `reports/receipt_monotone_paths_d06/`。

- 六区域 Causilo 的完整五折已跑完。每成员同时读入 4,096 人，原生判对由 7,137 提高到 7,162，对数损失从 0.33372 降到 0.32972；加入当前最高分模型则净少判对 1 人。改为从相同的 4,096 人中每成员抽 2,048 人，加入最高分后净少 6 人。PredictLM v2 八成员读入全部可用训练订单，单独判对 6,979 / 8,532 人，按 20% 混合后净少 15 人。另用 Comb 的精确分片按有无正消费分开训练样本，合并后的单元计数、表示总和和抽查概率均复原；分开预测的原生模型净少 32 人，加入最高分后净增 1 人，打乱分片净少 14 人。见 `reports/causilo_joint_4096_d05/results.json`、`reports/author_ensemble_forecasts_d05/predictlm.json`、`reports/editable_booking_context_d05/results.json`。

- TabSil 1.5 单成员使用与 TabICL 完全相同的 2,048 名训练乘客，原五折在 8,532 人中多判对 110 人（328 修、218 损），对数损失从 0.40116 降到 0.37077。把这项相对改进加入主账号最高分模型，五折净增 2 人，较晚折净少 4 人。直接混入 20% 的 TabSil 对数赔率净少 11 人。按原生六个注意力头所依赖的独立订单数调整权重，主模型持平，打乱对照净增 1 人。全训练集八成员版本已在 150 名训练、32 名查询乘客上核实逐成员计算与作者标准集成一致，另排队运行完整验证。见 `reports/tabsil_matched_d05/`、`reports/tabsil_attention_reliability_d05/`、`reports/tabsil_full_ensemble_d05/` 与 `reports/author_ensemble_forecasts_d05/`。

- 按五种服务的全部 120 种顺序估计每类乘客的联合账单分布，留出账单平均对数似然从 −4.733 升至 −4.600。运输概率的对数损失也从 0.4769 降至 0.4746，但单独预测净少判对 38 人，加入主账号最高分后正确人数持平。本轮 71 份原生预测及对照使此前 160 名一致错例中的 15 人首次获得正确票，亦使原来一致判对的 102 人收到错误票；只看各方案主模型则为 2 人与 1 人。余下 145 名一致错例中，106 人为单人订单，66 人兼有完整正消费账单。已核对 iLTM r128bn 的固定官方版本、4,277 个已评分判定和 7 份资源探针概率，释放原始权重 306,936,952 字节。见 `reports/service_chain_likelihood_d05/`、`reports/author_ensemble_forecasts_d05/coverage.json` 与 `reports/proposal_online_first_iltm/weight_retirement_d05.json`。

- 北京时间 12 月 5 日 21:08，官方显示主账号最高 0.83586，第 10 / 2,304，今日余 0 次。10 份当日回执均已评分，13:24 首次刷新个人最高，另有 3 次追平。见 `reports/rank_first/official.json`。

- 在相同的 2,048 名训练乘客和 8,532 名留出乘客上比较单成员模型，Inpriora 对比原 TabICL 净增 3 人，较晚折净增 9 人，但将差异加入最高分模型后净少 5 人。PredictLM v2 原生净少 3 人，转移后净少 2 人。另把不含训练上下文订单的图预测作为 TabICL 和 Causilo 的输入，转移后改对 1 人、误改 0 人，对照持平，已安排在另一组整单五折上复算。区域 Causilo 让每个成员同时读入 4,096 名乘客，对比从同批上下文抽样 2,048 人，前两个指定折的原生模型合计净增 14 人，转移后净少 2 人，正继续原定五折。见 `reports/new_foundation_models_d05/`、`reports/native_graph_context_d05/` 和 `reports/causilo_joint_4096_d05/pilot.json`。

- 在新的整单五折上完成六区域 Causilo 和含同行特征的 CatBoost。区域 Causilo 单独判对 7,196 / 8,693 人；四模型等权对数赔率组合判对 7,143，先前的双模型参照判对 7,066。相同的图平滑修正加到三个参照上分别为 0、−1、+13 人。它加到当日四个同分正式模型的原五折上依次为 +1、+1、−2、−3；没有一名验证或测试乘客在四个参照上全部改判。不同参照对该修正的支持不一致。四个同分模型直接平均概率比首个最高分模型五折净增 3 人，加入图修正后净增 1 人。12 月 6 日 09:05 的已定候选及指纹已由 macOS 日历触发器实机加载，通过到期前的文件校验。见 `reports/independent_booking_partition_d05/context_reference.json` 和 `reports/booking_graph_variation_d05/`。

- 另把发现图边界和估计预测修正的订单分开，原五折最高分模型持平；在相似订单的生成树上对二元隐状态做精确推断，原生模型净增 17 人，加到最高分后与对照都净增 1 人。在不同订单上先学五项消费的交互方向、再拟合幅度，两个训练组对方向的一致率为 53.1%，原生净增 10 人，转移后净少 4 人。扣除教师概率和局部距离能解释的方向投票成分后，主模型净增 1 人、打乱对照净增 3 人。本批纳入覆盖复核的五项图与账单实验中，原生预测均未覆盖上一轮的 160 名一致错例。已核对 Orion 的作者固定版本、权重哈希和 3 组留出划分的 15 份预测文件，释放 314,653,437 字节。见 `reports/booking_latent_forest_d05/`、`reports/crossfit_graph_conductance_d05/`、`reports/receipt_cross_partials_d05/`、`reports/orthogonal_donor_votes_d05/` 和 `reports/nov23_orion_readout/weight_retirement_d05.json`。

- 12 月 5 日晚，用另一组整单五折重新训练 TabICL、区域 TabICL 和 CatBoost。新划分的 8,693 人与原验证来自同一批训练乘客，分折的调整兰德指数为 0.0004。对邻近订单的方向加权，原划分的原生模型净增 38 人，加入最高分模型持平；新划分的原生模型净增 61 人，加入区域 TabICL 与 CatBoost 的组合后净增 31 人，对照净增 5 人。按距离层扣除随机权重的预期投票后，两套参照分别净少 3 人和净增 19 人。见 `reports/independent_booking_partition_d05/`、`reports/directional_donor_balance_d05/` 和 `reports/directional_vote_permutation_d05/`。

- 每人连接最近的 12 笔不同订单，给邻居之间过大的预测差异降低平滑权重。相对普通平方惩罚，加入主账号最佳后五折改对 1 人、误改 0 人，较晚折持平，对数损失由 0.35219 升至 0.35288。独立分折参照模型改对 16 人、误改 3 人，打乱边权后净少 2 人。全量改判 3 人，稀疏牛顿法独立重算的 4,277 行与导出逐字节相同，与 185 份历史回执均不同。已冻结次日上午的这个候选。见 `reports/booking_graph_variation_d05/`。

- 区域 TabICL 的训练名额按查询乘客分配，加入最高分模型后净少 1 人。用账单预测误差学习斜向投影再给树模型和 TabICL 训练，净增 1 人，打乱误差的对照增 4 人。将四类登记与消费资料和其他真实乘客两两混合，穷举 16 种组合拆出高阶交互，加入最高分后净少 1 人。对上一批的 162 名一致错例核对邻近几何、同名、账单投影等原生模型及其对照，2 人首次获得正确票，也给此前一致判对的 4 人投了错误票。各方案的主模型未覆盖这 162 人。余下 160 人中 120 人单人订票，71 人兼有完整正消费账单。见 `reports/regional_query_assignment_d05/`、`reports/native_receipt_index_d05/`、`reports/manifest_coalition_interactions_d05/` 和 `reports/independent_booking_partition_d05/coverage.json`。

- 北京时间 12 月 5 日 19:51，第十次正式提交 `59389465` 获得 0.83539。主账号今日 10 次均已评分，官方余 0 次，最高 0.83586，公榜第 10 / 2,303。见 `reports/proposal_rank_first_angular_booking_depth/online_attempts/` 与 `reports/rank_first/official.json`。

- 12 月 5 日用同类的 24 笔邻近订单估计乘客是否处在被这些订单包围的位置。保留邻居距离、翻转部分方向的对照净增 1 人；用真实方向，最高分模型五折改对 7 人、误改 4 人，较晚折净增 1 人。原生模型净增 11 人，加入最高分后的对数损失从 0.35219 升至 0.35253。全量改判 4 人，独立的二次规划求解器复算全部 4,277 个判定一致，导出与之前 184 份回执均不同。见 `reports/angular_booking_depth_d05/`。

- 从不同订单抽取 6 名相似乘客，枚举相同传送人数下的所有结果组合。由另一个训练组提供已知结局的 5 名参照，再将其结局全部边缘化比较，两种读法一致的增量加入最高分后持平。把所有同名乘客的证据合并，分别按二点和连续分布估计跨订单的关联，合并两次训练划分后也未提升。比较插入乘客引起的同类最小生成树总长、近邻半径和独立参照乘客预测损失的变化，最高分模型五折分别为 −6、+1、−2 人，近邻半径方案与打乱半径的对照持平。见 `reports/matched_set_likelihood_d05/`、`reports/crossfit_name_effect_d05/`、`reports/booking_spanning_tree_d05/`、`reports/booking_density_insertion_d05/` 和 `reports/booking_witness_insertion_d05/`。

- 将母星补全结果直接用于 CatBoost 的全部训练乘客和 TabICL 的固定训练乘客，分别验证只补查询、只补训练以及两者同时补全。两种模型一致的修正使最高分版本的五折正确数由 7,202 增到 7,204，纠正 2 人，误改 0 人；打乱补全的对照纠正 1 人。两处纠正都来自原本登记母星的乘客，单补查询的五折正确数持平。完整训练的 4,277 个测试判定和 CSV 哈希都与已评分的 `59376537` 相同，已去重，仍余 1 次提交。见 `reports/booking_surname_origin_d05/export_review.json`。

- 本批 141 份原生运输预测（含对照）在以前 186 名一致错例中让 24 人首次收到正确票，也给原来一致判对的 114 人投了错误票。只看七个方案的主模型，对应数字是 1 人和 3 人。仍有 162 人没有得到过正确票，其中 122 人是单人订单，72 人有完整正消费账单。见 `reports/view_disagreement_codes_d05/coverage.json`。

- 12 月 5 日核对主账号 9 份当日回执，全部已评分。13:24 的提交首次将个人最高从 0.83539 提至 0.83586，另有 3 次持平。北京时间 19:25 官方排名第 10 / 2,302，余 1 次。见 `reports/rank_first/official.json`。

- 用订单与姓氏构建乘客关系图，2,139 个已记录母星的连通分量内均只有一个母星。可补全训练 193 / 201 个缺失母星、测试 82 / 87 个。整批隐藏订单时，仍能推断母星的 11,950 人全部正确；整批隐藏姓氏时，仍能推断的 4,410 人全部正确。用树模型和 TabICL 分别比较已知与未知母星的传送概率，191 名可补全的留出乘客上原生对数损失从 0.4454 降到 0.4410，加入最高分模型后正确人数持平。按名字、姓氏及其订单关系估计不同订单间的结果关联，两个独立训练组都支持的修正在原生模型上净增 10 人，加入最高分模型后持平。见 `reports/booking_surname_origin_d05/` 与 `reports/name_residual_copula_d05/`。

- 用登记资料、消费资料和完整资料分别预测，按三个模型是否一致对留出乘客分类。依照真实分歧类型修正传送概率，加入最高分模型后净少判对 2 人；用运输、教师投票与教师错误率重建联合分布，净少 1 人。直接估计运输与两种投票的三方交互也净少 1 人。另为每人选择不同订单的两名已知结局乘客作参照，分别估计三人结局的相对关系和绝对组合，同时利用两名参照乘客后加入最高分模型持平。见 `reports/view_disagreement_codes_d05/`、`reports/teacher_vote_interaction_d05/` 与 `reports/labeled_anchor_triples_d05/`。

- 12 月 5 日按整笔多人订单枚举可能被传送的成员组合，另行估计同一组账单分别属于哪名乘客。保留原模型对每一种传送人数的概率，仅更新同单乘客的相对概率时，8,532 名留出乘客中改对 3 人、误改 0 人；交换账单归属的对照同样净增 3 人。真实运输结局能改善账单归属预测，738 笔结局不同的同行订单上，真实训练和打乱同行结局的整单账单对数损失分别为 1.064 和 1.226。将同行者的预测证据加入最高分模型后净少 1 人。在已知自己账单归属后，再加入其他每张账单的归属，最佳回放持平。用登记次序预测每名乘客在同行名单中的位置，回放也持平。见 `reports/booking_subset_energy_d05/`、`reports/booking_bill_permanent_d05/` 和 `reports/booking_insertion_d05/`。

- 在 2,854 名完整正消费、单人订票的验证乘客上，用同母星、总消费相近的训练乘客作参照，比较整组账单一一对应与各自独立匹配。首版回放增 1 人，完整的 4,277 行导出有 1 个判定与最高分版本不同。换用不同训练组合和 12 名完全不同的参照乘客后净少 1 人，两次合并持平。再对每名乘客的两组参照各穷举 220 种组合，净少 1 人。此导出保存在本地，本轮未向 Kaggle 提交。另用两批真实同行订单分别学账单归属，作为单人乘客分类器的附加输入，原生模型净增 10 人，加入最高分模型净少 1 人。见 `reports/solo_bill_matching_d05/release_review.json` 和 `reports/family_bill_transfer_d05/`。

- 本批 117 份原生预测中，此前 196 名历史模型一致判错者有 10 人首次获得正确票，同时给此前一致判对的 83 人投了错误票。各项主模型均未覆盖这 196 个错例。剩余 186 人中，134 人单人订票，其中 76 人有完整正消费账单。见 `reports/booking_subset_energy_d05/coverage.json`。核对 Nori-6M 官方固定版本及三套各 8,693 行的历史预测、16 份后续推断文件和一份已评分提交后，删除旧权重 47,314,219 字节。见 `reports/nov23_matched_learning_curve/nori_weight_retirement_d05.json`。

- 12 月 5 日北京时间 18:31 核对官方回执，主账号今天提交 9 次，全部已评分，余 1 次。当前最高 0.83586，第 10 / 2,301。分别在 4,525 名有完整正消费账单、3,888 名两类服务均有消费的留出乘客上建模。根据消费结构估计总额、根据总额估计分配比例，两项都更准确地预测了真实账单，但加入最高分模型后分别净少判对 1 人和 6 人。用两种条件模型合成消费联合分布后持平，按同类订单的经验排名做校准也没有提升。见 `reports/budget_edge_density_d05/`、`reports/receipt_rank_context_d05/`、`reports/receipt_conditional_joint_d05/`。

- 账单按各服务的最大公约数还原为互质整数后，比直接拟合金额更准确地估计了真实账单的概率。两个独立模型共同支持的修正加入最高分模型后五折净增 1 人，但较晚一折净少 1 人。加入相应的类别先验后五折同样净增 1 人，单独使用的模型净少判对 8 人。用两组不同的五种可逆账单拆分共同训练，五折改对 3 人、误改 4 人。本批实验均未对外提交。此前 215 名历史预测一致判错者中，本批所有原生预测合计有 19 人首次获得正确票，同时给先前一致判对的 193 人投了错误票。只计各方案主模型时分别为 3 人和 9 人。剩余 196 名一致错例中，143 人属单人订单。见 `reports/discrete_basket_likelihood_d05/`、`reports/primitive_receipt_coordinates_d05/` 和 `reports/budget_edge_density_d05/coverage.json`。

- 核对 CARTE 官方 0.0.26 发行包和本地权重哈希，复算五份各含 6,954 人的留出预测及其分折文件后，清理旧权重 40,212,939 字节。还原所需的发行包与成员路径见 `reports/nov23_carte/weight_retirement_d05.json`。

- 12 月 5 日专门验证从多人订单借用训练样本是否能改善单人订单的预测。按运输结局估计单人和多人旅客的相对出现概率，两种估计同向时，CatBoost 在 4,735 名单人验证乘客中多判对 20 人，加入主账号最佳净少 2 人。用相同权重抽取 TabICL 上下文，再要求两种模型同向，最佳回放持平。采用两套独立核函数直接匹配两类乘客的特征均值，或根据登记资料和消费情况调整概率上下限，回放也持平。本轮全部原生预测在之前的 221 名一致错例中覆盖 6 人，同时反对原本判对的 5 人，剩余 215 人，其中 161 人来自单人订单。见 `reports/solo_domain_transport_d05/`、`reports/solo_kernel_balance_d05/`、`reports/solo_calibration_limits_d05/`。

- 用两批独立单人订单的损失梯度估计每名多人订单乘客对单人预测的影响。调整训练权重时，原生净增 9 人，最佳回放持平。在母星和休眠状态相同的组内转移部分训练目标、保持各组运输结局总量时，原生净增 6 人，最佳回放改对 1 人、误改 0 人；重新独立分组后也净增 1 人。只保留两次划分均支持的变化时持平。将另外 16 批估计的训练目标先取平均再训练，原生净增 13 人，最佳回放净增 1 人，但两组独立估计分别为 −1 和 +1。首个方案在 4,277 人的全量测试中改判 1 人。北京时间 18:04 提交 `59385850` 得 0.83563；18:05 主账号最高 0.83586，第 10 / 2,299，当日余 1 次。见 `reports/solo_donor_influence_d05/` 和 `reports/proposal_rank_first_solo_target_influence/online_attempts/`。

- 已重新核对 TabSwift 作者固定版本的权重 SHA-256、大小及四份各含 6,954 行的历史留出预测，清理单独保存的旧权重 32,947,079 字节。恢复命令与保留文件的哈希见 `reports/nov23_tabswift/weight_retirement_d05.json`。

- 12 月 5 日用相同甲板和船舷上、位于待预测乘客两侧的训练客舱构造邻舱结局数。直接把计数作为特征，并单独训练结局与计数的联合模型。两种方法同向才调整最佳回放时，五折纠正 2 人、误改 0 人，均来自多人订单。较晚折持平，打乱邻舱结局的对照净少 2 人。全量模型改判 2 名测试乘客，重新按相同批次推理后全部 4,277 行决定一致。北京时间 17:38 正式提交 `59385014` 获得 0.83539，当日已用 8 次，余 2 次，个人最高仍为 0.83586。见 `reports/flanking_cabin_classes_d05/` 和 `reports/proposal_rank_first_flanking_cabin_counts/online_attempts/`。

- 12 月 5 日在 8,532 名整单留出的乘客上，分别以乘客登记资料和同行人的资料预测结局，并训练一个模型识别同行人资料是否来自真实订单。两种估计均认可的调整在同行乘客上原生净增 8 人，加到最高分方案净少 1 人，置换同行资料的对照净增 1 人。将同行人实际与预期被传送人数的差值作为辅助标签，五折净增 1 人，但较晚折净少 1 人。把该预测传递给同订单的其他乘客后，整体净少 2 人。见 `reports/companion_authenticity_d05/` 和 `reports/companion_residual_classes_d05/`。

- 对已评分的账单交互模型 `59382812`，按每位乘客的登记资料，用同类同休眠状态的 64 张训练账单校正真实账单与交换账单的概率比，在最高分回放上净少 7 人。加入第二个独立的 64 人登记资料库，对两端同时做归一化，净少 6 人。见 `reports/receipt_ratio_normalization_d05/`。

- 分别在两个互不重叠的训练订单集合上估计相邻客舱结局的关联，保留两次估计一致的部分，加入最佳回放后与打乱借用乘客的对照均净少 1 人。本轮所有新模型与对照的原生预测合计在原 268 名一致错例中覆盖 47 人，同时反对原本判对的 680 人。只计各方法预设主模型时为 1 修、4 伤。剩余 221 人，包括单人订单 167 人、双人 20 人及更大订单 34 人。见 `reports/neighbor_outcome_association_d05/results.json` 和 `reports/flanking_cabin_classes_d05/coverage.json`。

- 12 月 5 日 16:48，在不同订单上分别选择登记信息切分、估计五项服务使用组合的概率。仅采纳与已有整单账单模型同向的变化，五折改对 2 人、误改 0 人，分别来自完整零账单和有正消费的乘客。提交 `59383205` 改变 1 个测试判定，公榜 **0.83563**。16:49 主账号最高仍为 **0.83586**，第 10 / 2,297，当日余 3 次。见 `reports/receipt_heterogeneity_d05/`。

- TabICL 使用 1,024 张真实账单及其配对交换账单，同时预测结局和账单真伪。与原树模型同向的调整在五折净增 1 人，来自完整零账单。全量导出只改 1 行，保留在本地。重新训练相同上下文的二分类对照后，四分类模型直接估计真实乘客结局，原生多判对 80 人，转移到主账号最佳却少判对 9 人；同时要求优于两个二分类基线的方向一致，净增 1 人、较晚折净少 1 人。见 `reports/tabicl_receipt_auth_d05/`。

- 从零训练连续去噪网络估计正消费金额的条件证据，再训练离散去噪网络，穷举 32 个服务使用状态，计算部分缺失账单的观测概率。两者在较晚折独立重训后预测逐值相同。统一以休眠状态为基准，将使用状态与金额两段证据相加，原生净增 38 人，直接转移净少 4 人；与整单树模型一致的部分净增 2 人，全量 CSV 与 `59383205` 逐字节一致。见 `reports/discrete_receipt_diffusion_d05/retraining.json`、`reports/joint_receipt_diffusion_d05/exports.json`。

- 在两组独立校准订单上估计难度分数的条件相关性，合并后的原生模型净增 22 人，转移到最佳却净少 12 人。改用最佳模型自身的留出概率校准，净增 3 人但较晚折净少 1 人；仅采纳两组校准者都支持的边界调整，净增 1 人，整体对数损失变差。联合去噪模型与最佳在 901 名留出乘客上意见相反，学习何时完全接受改判后改对 51 人、误改 80 人。均未导出。见 `reports/conditional_score_copula_d05/`、`reports/incumbent_evidence_calibration_d05/`、`reports/booking_margin_replication_d05/`、`reports/receipt_disagreement_router_d05/`。

- 将本轮各项原生预测和对照加入训练留出面板后，先前 313 名一致错例中有 45 人首次得到正确票，另有 399 名原本一致判对者收到错误票，仍有 268 人无人判对。以上是原生投票的覆盖范围。已核验旧去噪自编码器的三折预测、全部留出预测以及六个权重文件的哈希，删除已淘汰的训练权重共 674,766 字节。见 `reports/joint_receipt_diffusion_d05/coverage.json`、`reports/mixed_denoising_autoencoder/checkpoint_retirement_d05.json`。

- 12 月 5 日 16:36，提交 `59382812` 改变 2 个测试判定，公榜 **0.83586**，主账号第 10 / 2,296，官方当日余 4 次。在相同运输结局与休眠状态的训练乘客间，将整张账单换给另一订单。用真实与交换账单估计登记与消费的关联，再用分开和合并拟合登记、账单的树模型独立估计该关联。两种估计同向时采纳较小者，五折改对 6 人、误改 1 人。第二次独立交换后净增 2 人，只保留两次支持的变化同样净增 2 人，对照净增 1 人，全量 CSV 与 `59382812` 相同。将此增量与另外两款持平个人最高分的模型一起使用则净少 1 人。见 `reports/receipt_pair_density_d05/`。

- 在 4,525 名账单完整、总消费为正的留出乘客中，固定每人的总额，仅在相同结局及消费金额四分位的不同订单间交换五项消费的占比。原生预测净增 28 人，加入最佳模型后净少 2 人，未导出。加入该模型及第二次账单交换的原生预测后，原先 315 名一致错例中有 2 人首次收到正确票，同时 24 名原先一致判对者收到错误票，仍有 313 人无人判对。见 `reports/receipt_composition_density_d05/`。

- 12 月 5 日 16:27，换用独立的第二批 1,024 个校准订单，难度概率比在五折仍净增 2 人；两批合并净增 3 人，打乱子类和打乱特征的对照分别为 −2 和 −5。合并后全量改变 8 个测试判定，提交 `59382556` 公榜 **0.83586**，主账号当时第 10 / 2,295，当日余 5 次。两项已评分的难度模型均可从校准数据逐行复现，包括官方测试的 4,277 行。见 `experiments/subclass_evidence_d05/scored.py`。

- 按候选结局选用与教师判断相容的难度小类，在两批合并校准后五折净增 3 人，全量导出与 `59376537` 的 CSV 相同。两个持平个人最高分的模型增量（条件账单和难度校准）一起应用后仍净增 3 人。以上不重复提交。计入本轮所有新原生预测，原先 317 个一致错例有 2 人收到正确票，另有 33 个原先一致判对者收到错误票；只看主模型分别为 1 和 13。见 `reports/subclass_evidence_d05/`。

- 12 月 5 日 16:22 在每折独立留出的 1,024 个订单上，校准真实运输类别内“困难对容易”的概率比。五折相对主账号最佳改对 13 人、误改 8 人，打乱训练子类净少 1 人，在教师置信度层内打乱特征净增 3 人。全量改变 9 个测试判定，提交 `59382350` 公榜 **0.83563**。当时最高 **0.83586**，第 10 / 2,295，官方当日余 6 次。见 `reports/subclass_evidence_d05/results.json` 与 `reports/proposal_rank_first_conditional_difficulty_odds/online_attempts/`。

- 同一难度划分换到最佳模型的六个区域后，原生预测净少判对 8 人，直接加到最佳净少 3 人。保留各区域的类别和难度人数，按真实难度表示各替换约四分之一训练成员，五折净少 10 人，打乱距离净少 2 人。按两个假设结局各自对应的难度小类解码，区域版在五折净增 4 人，但较晚折净少 2 人。将三个独立教师对同一乘客的意见平均后净少 2 人。在此前 317 名一致错例中，即使逐人选取三个教师支持的最有利解码，按原定强度转移后普通版最多纠正 0 人、区域版最多纠正 1 人。见 `reports/regional_difficulty_d05/`、`reports/difficulty_neighbors_d05/` 和 `reports/hypothetical_difficulty_d05/`。

- 12 月 5 日 15:53，作者公开的 Tab-Loop 四块共享权重分类器按默认六轮推理，与已有 TabICL 在相同的 2,048 人上下文中比较。探索提交 `59381250` 改判 18 人，公榜 **0.83352**。截至 15:54，账号最高 **0.83586**，第 10 / 2,295，当天余 7 次。另用相同六个区域比较，Tab-Loop 原生五折多对 27 人，但把区域相对普通上下文的增量引入最佳模型后少对 7 人，直接替换区域预测少对 17 人。见 `reports/tabloop_d05/regional.json`。

- 在有同行乘客的订单中，把乘客按年龄正反两种顺序排列，学习前面乘客结局与后面乘客结局的关系，再穷举未知结局。向目标乘客只传入同行者的模型证据，五折净增 1 人，打乱训练同行结局的对照同样净增 1 人。全量导出与 `59376537` 的 4,277 行预测逐字节相同。另一项配对模型在 1,622 名双人订票乘客和 1,886 名相邻舱位单人乘客上均未改变最佳版本的判定。见 `reports/booking_chain_d05/`。

- 将两个运输标签各分为“容易”和“困难”两个子类，再对预测的子类概率求和。按独立订单预测的置信度划分时，普通 TabICL 五折净增 36 人；在每个真实运输类别里另按难度平分时净增 45 人。两种增量单独加入已有最佳各净增 1 人，取平均则净少 1 人。两项同行实验、两种子类划分及 Tab-Loop 的新预测合计仍未覆盖此前 317 名一致判错者，对原先一致判对者有 6 人出现错误票。见 `reports/risk_subclasses_d05/balanced.json` 和 `reports/booking_chain_d05/coverage.json`。Tab-Loop 正式提交的预测和 38 份推断文件已保留，41,661,752 字节原始权重已释放，恢复命令见 `reports/tabloop_d05/retirement.json`。

- 12 月 5 日北京时间 14:52，提交 `59379002` 公榜 **0.83586**，与主账号最佳 `59376537` 持平。8,532 名按整单留出的乘客中，条件加权模型比最佳回放改对 2 人、误改 1 人；同层打乱预测差值的对照也净增 1 人。全量训练改变 2 个测试判定；逐行重放见 `experiments/receipt_exception_d05/scored.py`。提交后官方余 8 次，账号第 10 / 2,298。

- 此前 317 名历史模型一致判错的留出乘客中，191 人明确清醒且至少一项消费为正，126 人没有任何已观测正消费。按无正消费直接训练例外标签，CatBoost 五折转移净少判对 7 人，四成员 TabICL 在先行两折净变化为零。`spend_exception_outcomes_n23.py` 已研究相同消费规则；本轮把它和休眠规则放进相同的上下文，并在独立订票内折学习组合权重。见 `reports/receipt_exception_d05/`。

- 对每人分别以五项服务为焦点重新训练后，五折改对 12 人、误改 13 人。计入本轮 16 种原生预测，仍有 317 名历史一致判错者没有得到正确票。按原判、消费项数、出发星球、休眠状态和验证折匹配了 315 对不同订单的乘客，最佳模型在 247 对中给判错者更低的原判置信度。在完整历史一致面板中，按原判分组后，风险最高的一成分别错 55/245 人（原判否）和 85/225 人（原判是）。这些是使用历史训练标签的诊断。见 `reports/receipt_exception_d05/matched.json`、`coverage.json`。

- 两款已评分的 TabDPT v1.3 方案保留了原模型上下文、4,277 行预测和提交回执。已核对上游固定版本的哈希和大小，清理两款共用的 252,233,296 字节原始权重。恢复命令和两份回执见 `reports/tabdpt_resources/checkpoint_retirement_d05.json`。

- 12 月 5 日验证两种订票邻距尾部模型。用同类距离的下尾排名补充上尾排名，在 8,532 名整单留出乘客中改对 3 人、误改 0 人。再与按全部校准乘客估计的对手距离排名取平均，改对 4 人、误改 0 人。两个模型的完整训练均已完成，正式 4,277 行 CSV 的字节和 SHA-256 均与已评分的 `59376537` 相同，未重复提交。其连续概率仍可单独回放。证据见 `reports/contrastive_booking_metric_d05/equivalent_exports.json`。

- 将 TabICL 表示的真实标签变化与两组打乱标签之间的变化比较，按噪声协方差重新选择 32 个方向。重选六个训练区域后，原生模型多判对 21 人，加到主账号最佳则少 4 人。用同一距离重算主账号的订票校准项，五折少 1 人。账单两种尾部联合概率模型在 4,754 名至少两项服务有正消费的验证乘客上，比对称尾部少判对 2 人。登记与账单的核函数交互让原生 CatBoost 校正模型比加法校正多判对 5 人，加到主账号最佳少 2 人。

- 此前一致判错的 361 人中，本轮四族主模型各自提出的异议合计可纠正 7 人，同时会误改 29 人，没有两族同时提出异议。计入各小样本模型和对照后，66 份原生预测合计能纠正 44 人、误改 343 人，仍有 317 人在覆盖其记录的预测中无人判对。见 `reports/contrastive_booking_metric_d05/coverage.json`。

- 12 月 5 日用相同的 2,048 名训练乘客，在五个整单留出折比较 NVIDIA Kumo 的普通上下文与六个局部区域。真实标签划区比普通上下文多判对 48 人，比置换标签划区少 11 人。将局部变化加到主账号最佳 `59376537` 后净少 6 人，只采纳与 TabICL 同向的变化也净少 5 人。两种方法均已淘汰，65 份预测均可回放；已核对历史提交模型、官方固定版本和哈希，删除 246,117,940 字节的重复权重。见 `reports/kumo_booking_regions_d05/`。

- 12 月 5 日比较了完整账单中将金额分配给不同服务的三种概率模型。在 4,235 名符合条件的验证乘客中，对所有可能分配做整体归一化，比按金额降序逐项选择少判对 24 人。相对主账号最佳，改对 8 人、误改 12 人；见 `reports/global_bill_assignment_d05/results.json`。

- 同轮订票邻域实验中，按两类乘客之间的分界面预测净增 1 人，两步邻居投票持平，两个邻距的联合排名净增 1 人，但都弱于对应对照。单独加入与相反类别的距离排名，在最佳回放上改对 4 人且无误改，原生读出却净少 5 人；改用独立订单训练的 CatBoost 作为起点，回放净增 2 人，与置换校准持平。两种起点先各自减去置换对照再取一致方向，仍与打乱对应关系的对照持平。见 `reports/opposite_spacing_ranks_d05/` 和 `reports/tree_opposite_spacing_d05/`。

- 将上述原生模型和对照加入此前 392 名一致错例的复核，有任一新预测提出异议时可以纠正 31 人，同时会误改 347 人；只计各方法主模型是 15 修、67 伤。Kumo、账单分配、订票邻域中至少两族提出异议时为 1 修、2 伤。仍有 361 名乘客被所有覆盖其记录的预测判错。逐项计数见 `reports/global_bill_assignment_d05/coverage.json`。

- 12 月 5 日以 `59376537` 为基准，在每轮提升中从 40 个候选二元条件里联合选择根节点和两个子节点的切分。普通模型在五折上比贪心选根多判对 25 人，对数损失从 0.4134 降到 0.3971；将差值加到主账号最佳，纠正和误改各 9 人。改从整单留出的 CatBoost 概率开始拟合，普通模型改善 46 人，移到主账号最佳后仍持平。将建树订单和重新估计叶值的订单分开也未增加主账号回放的正确数。比较模型在内的全家族在上轮 396 名一致错例中覆盖 4 人，若采纳全体异议会误改 14 人，仍有 392 人无人判对。见 `reports/lookahead_boost_d05/`。

- 在原始特征和学习到的两个区域划分中复核 TabICL 从四视图加到八视图的变化。每个划分都减去普通上下文中的同项变化，只保留两个划分方向一致的部分，五折在主账号最佳回放上净少 2 人。见 `reports/replicated_view_change_d05/results.json`。

- 12 月 5 日以 `59376537` 为基准，在相同的 8,532 人上完成四个邻域实验。用局部切平面衡量距离净增 2 人，但比打乱切平面少 1 人；按订单为全部校准乘客加权净增 1 人，单独两个校准方向分别 +2 和 −1；用每个邻近订单的最近成员净减 1 人；按消费类别校准持平。四种方案均未通过各自预设的导出条件。将这些预测、消费斜率 BART 及补舱模型加入原 404 名一致错例的复核，包括对照在内的全部异议可纠正 8 人、同时误改 37 人，仍有 396 人一致判错。见 `reports/error_coverage_d04/dec5_families.json`。

- 12 月 5 日北京时间 13:24，主账号提交 `59376537` 取得公榜 **83.586%**，高于上次的 83.539%，第 10 / 2,294，当日剩余 9 次。原定 09:05 的本地定时器到 13:23 仍在等待；核对官方记录和文件指纹后补交，已取得完成回执并结束同一任务的旧定时器。用 `.venv/bin/python scored_context_incumbent.py --booking-conformity` 可逐行回放全部 4,277 个测试决定，整单五折为 7,202 / 8,532。

- 12 月 5 日完成个人服务和零售均有付款的 BART 实验。在 3,888 名账单完整的五折验证乘客中，用局部消费比例斜率代替固定叶值多判对 8 人。将差值加入立项时的主账号最佳 `59334900`，纠正 14 人、误改 18 人，较晚折净少 3 人，两条采样链各自也净少 4 人。未导出，见 `reports/bart_receipt_slope_d04/results.json`。

- 仅补全训练乘客舱位、保持待预测乘客资料固定的对照，在预设两折 2,877 人中使普通模型少判对 10 人。加到主账号最佳回放后纠正和误改各 2 人，比打乱舱位的对照少判对 1 人。覆盖到的 139 名此前一致错例均未纠正。该方向已停止，见 `reports/cabin_slot_matching_d04/support_forecasts.json`。

- 12 月 4 日联合重建全名单的 299 个缺失舱位。假设各甲板、船舷内从零到已知最大号之间的客舱均有乘客，结合登记顺序、同单船舷与房间归属，可唯一确定 191 人的完整舱位。再使用已观测的母星与甲板组合，可确定 234 人。五批共遮住 1,250 个已知舱位，两个版本分别确定 712 个、933 个，均与原记录相符。剩余 317 个遮挡样本中，按登记资料给联合分配加权猜中 254 个，加入五项消费后猜中 255 个。见 `reports/cabin_slot_matching_d04/joint_reconstruction.json` 和 `receipt_posterior.json`。

- 同轮五折中，198 名有舱位字段补全的乘客用普通 TabICL 与 CatBoost 合并预测，从 157 人判对升至 162 人。将该变化加到主账号最佳回放后，全体少判对 1 人。按消费对可能舱位加权也没有改变最佳回放的任何二值决定。联合重建覆盖了此前 404 名一致错例中的 14 人，其中没有只靠补舱位才改对的乘客。另对 679 个有至少两名付费乘客的订单做 999 次条件置换，同行人共享同一舍入前预算的检验为 p=0.160。这些实验均未生成新提交。详见 `reports/cabin_slot_matching_d04/`。

- 12 月 4 日下午，向既有预测均判错的 448 名乘客补入新预测。新 TabICL、GRANDE 和按订单校准的邻域模型合起来覆盖了其中 44 人，若采纳所有异议会同时误改 185 人；至少两个新模型族共同反对时为 3 修、16 伤。仍有 404 人无人判对。见 `reports/error_coverage_d04/afternoon_native_families.json`。

- 订单邻域校准的两个版本在正式测试中给出完全相同的 4,277 项决定，相对 `59334900` 改判 2 人。已定于北京时间 12 月 5 日 09:05 单次提交交叉拟合版，记录见 `reports/booking_conformity_ranks_d04/morning_release.json`。检查该记录的进程或实际回执后再安排同一份 CSV。

- 北京时间 12 月 4 日 14:18，当日 Kaggle 10 次提交已用完。最后一份 `59335257` 使用交换两类标签名称后取平均的样本距离，公榜 83.516%。主账号最佳为 `59334900` 的 **83.539%**，第 10 / 2,280。后续按这一最高分版本做本地回放和比较。

- 北京时间 12 月 4 日 14:06，主账号提交 `59334900` 将公榜从 83.493% 提高到 **83.539%**，排名第 10 / 2,280，当日余 1 次。新版用真实和按订票组置换的训练标签分别编码同一批乘客，按表示的差异选择区域训练样本。相对 `59326492`，正式测试改判 14 人，整单五折纠正 9 人、误改 7 人，较晚折纠正 2 人。逐行重放用 `.venv/bin/python scored_context_incumbent.py --label-sensitive`。

- 12 月 4 日释放了 11 月 26 日已完成八折验证的 RT-J、原版 TabSTAR 及其各自文本编码器，四份权重共 627,188,404 字节。已复核保留的预测覆盖全部 8,693 名训练乘客。恢复脚本、固定下载地址及 33 份预测文件的 SHA-256 见 `reports/nov23_matched_learning_curve/rtj_tabstar_checkpoint_retirement_d04.json`。

- 12 月 4 日 11:40 的覆盖复核中，原有 59 份预测一致的 5,903 人里，新增四份完整五折预测出现异议时，能纠正 10 人，也会误改 25 人。再计入仅对部分乘客验证的方案，合计可纠正 24 人、误改 138 人，仍有 448 人被所有对其作出预测的模型判错。按模型族计，两个以上新族同时有异议时纠正 2 人、误改 7 人。见 `reports/error_coverage_d04/independent_families.json`。

- 12 月 4 日上午，在相同的六个区域和 2,048 人对照上下文上，旧版 TabICL v1.1 和原版 TabPFN v2 用局部样本比各自的普通样本多判对 42 和 96 人。把各自的区域增量与主账号最高分版本 `59326492` 的 TabICL 增量取平均后，五折均少判对 12 人。Causilo 1.5 的 16 视图与 8 视图区域对照在前两折持平，未导出。四份淘汰的独立权重共清理 511,921,056 字节，逐项校验见 `reports/causilo_v1_regions_d04/`、`reports/tabicl_v11_context_d04/`、`reports/tabforest_d04/` 和 `reports/tabpfn_v1_local_d04/` 下的 `retirement.json`。

- 12 月 4 日重新核对 8,532 名可比乘客。公榜 83.493% 版本的本地回放错 1,333 人；46 份历史预测一致判错的 480 人中，当天补入的 13 份预测合起来覆盖 8 人。仍有 472 人全部判错，包括 232 名同时有两类消费的乘客和 136 名休眠的地球乘客。即使事后逐人选对现有模型，距相同样本量的榜首准确率还需另纠正 177 人。历史规则使用过这些验证标签，此数只衡量指定预测集合的覆盖。复算见 `experiments/error_coverage_d04/run.py`。

- 北京时间 12 月 4 日 09:26，`59326492` 将公榜最高分从 83.422% 提高至 83.493%，09:27 官方复核第 10 / 2,277，当日余 6 次。该版本在八成员 Causilo 区域模型上加入已评分的四视图 TabICL 表示检索校正，测试改判 45 人，五折比两个单项版本各多判对 5 人和 1 人。用 `.venv/bin/python scored_context_incumbent.py --crossed-region` 重放。

- 北京时间 12 月 4 日 09:09，八成员区域、四成员普通对照版本 `59325896` 创下主账号公榜新高 83.422%，从第 11 名升至第 10 / 2,277，当日还剩 8 次。它在正式测试中相对同源父版 `59260190` 改判 6 人，五折纠正 7 人、误改 3 人。逐行概率、版本和正式回执见 `reports/proposal_rank_first_eight_region_four_ordinary/` 及对应 artifacts 目录。

- 12 月 4 日用户取消了 Codex 周额度预留，按冲榜进度安排训练和协作。

- 用户授权按实验需要直接下载模型与依赖。并行拟合时留意系统内存压力，淘汰方案后及时清理不用的 checkpoint，保留预测、版本及校验值。按既有约定，仅在公榜刷新最高分或当天官方提交次数用完时汇报。

- 现有 1,033 名“较晚”留出乘客中仅 55 人与他人同行（5.3%）。正式测试集为 1,937 / 4,277（45.3%），全五折可比乘客为 3,797 / 8,532（44.5%）。评估同行特征时，同时查看五折的同行子集。按现有八个订票人数与消费分层对齐测试分布后，较晚折的行权重等效样本量约为 233，全五折约为 8,507。复算见 `experiments/causilo_full_control_d03/validation_mix.py`，结果见 `reports/rank_first/validation_mix.json`。

- 北京时间 12 月 3 日 18:58，Kaggle 当日 10 次提交已用完。主账号公榜最高 83.376%，18:58:50 榜单第 11 / 2,277。今天的 59293243、59295372、59298023、59298458 均追平最高分，最后一份 59298804 为 83.352%。运行 `.venv/bin/python scored_context_incumbent.py --representation` 可重放 59298023 的全部 4,277 条正式预测及 8,532 条对应的整单折外预测。官方状态见 `reports/rank_first/official.json`，各次评分见同名实验的 `online_attempts/`。

- 12 月 3 日释放两份淘汰的预训练权重，共 3,814,380,229 字节。iLTM `xgbrconcat.pth` 的固定下载地址和 SHA-256 见 `reports/iltm_setup.json`，LimiX-2 的固定版与校验值见 `reports/limix2_setup/download.json`。两者的整单折外预测均已核验保留，可直接用于既有的对照分析。

- 同日清理 `artifacts/probes/` 中七份使用合成标签生成的 Mitra 资源测试 checkpoint，共 2,131,037,595 字节。包括四份 `mitra_lastblock_*`、两份 `mitra_context20_*` 以及 `mitra_full_episode1024` 的临时模型，各目录的测试记录与源代码仍可用于复查。

- 北京时间 12 月 2 日 23:27，四成员检索版本 `59260190` 将主账号公榜从 83.329% 提高到 **83.376%**，排名从第 13 升到第 11 / 2,260。今日 10 次已用完，榜首 96.539%。四成员和原单成员使用相同的六簇及每簇 2,048 人的支持集。新版在正式测试集改判 12 人，整单折外验证纠正 26 人、误改 14 人；五折中两折净提升，按探索性版本提交。对应文件见 `reports/proposal_rank_first_four_member_cluster_exploratory/` 与 `reports/rank_first/official.json`。

- 北京时间 12 月 2 日 22:28，已在联合版评分前冻结的六簇版本 `59258194` 将公开榜从 83.282% 提高到 83.329%，排名第 13 / 2,259，第三名 84.662%，第一名 96.539%，当日余 5 次。用 `.venv/bin/python scored_context_incumbent.py --cluster` 核验逐行预测。从此基准比较候选时使用 `scored_context_incumbent.load_cluster()`。Google TabFM 1.1 经整单评测和适配对照后已淘汰，保留了全部预测和实验报告，移除 820,550,772 字节权重。如重新研究，从 `google/tabfm-1.1.0-pytorch@d7cfd3b8d184d7c8fed4210aeba9e1c967d45f2a` 恢复 `classification/model.safetensors`，校验值见 `experiments/google_tabfm_d02/evaluate.py`。

- 北京时间 12 月 2 日 22:07，主账号正式提交 `59257434` 把公开榜从 83.235% 提高到 83.282%，第 13 / 2,259 名，第三名 84.662%，第一名 96.539%，当日余 6 次。新版同时采用有无正额消费分组的四成员 Causilo 与六簇检索的单成员 Causilo，两项各加半份对数赔率增量，改变了 30 名测试乘客的判断。运行 `.venv/bin/python scored_context_incumbent.py` 可重放正式的 4,277 条预测及 8,532 名可比训练乘客的整单折外结果，其中 7,186 人判断正确。

- 用户要求仅在主账号公开榜准确率严格刷新最高纪录或当天的官方提交次数用完时汇报。日常训练与线上回执保存在仓库。当前统一提交入口 `submit_committed_export.py` 在正式评分后比较主账号最高分与剩余额度，仅在上述两种情况下通知。

- 北京时间 12 月 2 日 20:52，Kaggle 主账号最佳 83.235%，第 13 / 2,266，第三名 84.662%，第一名 96.539%，当日余 8 次。以已评分的提交 59254610 为本地纠错对照，运行 `.venv/bin/python scored_causilo_incumbent.py` 可重放 8,532 名可比乘客及正式测试预测。纯 Causilo 默认版 59254533 为 83.048%；两项决定在首份评分返回前均已固定。当前融合版使用全部 8,693 名训练乘客拟合的 Causilo 概率，对原版 59199611 作 41 处改判。训练集回放仅使用整单折外的 Causilo 概率。

- 12 月 2 日接手后的目标为主账号 Kaggle 公开榜第一。用户授权 Agent 自行分配正式提交次数，并可清理本地淘汰方案的 checkpoint。北京时间 17:11 官方返回主账号第 52 / 2,260，已评分最佳 82.651%，第一名 96.539%，剩余 10 次。核验运行 `.venv/bin/python rank_first_status.py`，官方快照见 `reports/rank_first/official.json`。重复提交前检查已有回执。
- 接手时已移除 iLTM 原生八成员线上导出、Mitra v86 与 v88 集成的三份淘汰快照，合计 5,569,810,256 字节。原提交 CSV、哈希、评分及最佳版本依赖仍在。历史归档中描述这些快照存在的文字对应当时状态。

- 12 月 2 日北京时间 16:23，主账号最佳 82.651%，第 52 / 2,260，第三名 84.662%，今日余 10 次。每个乘客从两组互斥的早期订单各找九个近邻，比较独立取样与近邻彼此相似时的标签冲突。首轮检查发现相似度重权会同时改变每个供体的边际权重，补跑后用矩阵缩放与精确修正固定行列权重，并保留原重权和同客群打乱作对照。固定边际版相对局部均值全量 −5、−6、+9，较晚 −2、−1、+2。排除所有对照后无独有重复改判，历史未覆盖 482 错例及测试均无重复修复。四条方案无明显增益，已启动独立模型和复核，无新增 Kaggle 提交。见 learn_from_local_outcome_collisions_d02.py。

- 12 月 2 日北京时间 16:15，主账号最佳 82.651%，第 52 / 2,259，第三名 84.662%，今日余 10 次。全名单的共舱从未跨订单，304 个订单同时有共舱及分舱者，涉及 1,270 人，保持人数的打乱实际改变其中 212 个订单。让模型分别学习潜在订单状态与同舱状态，训练和推断均精确边缘化。真实舱位联合模型在三套全量比打乱 −2、+5、+3，在同时共舱和分舱组 −4、−2、+7。与干净树融合全量 −7、−81、−47。排除其余对照后无任何重复改判，先前未覆盖持续错例和测试集亦无复现。无新增 Kaggle 提交。见 fit_nested_booking_cabin_outcomes_d02.py。

- 12 月 2 日北京时间 15:59，主账号最佳 82.651%，第 51 / 2,258，第三名 84.662%，今日余 10 次。用 CatBoost 和 LightGBM 在四个互斥订单集合上训练，再合并成两个独立的双倍支持集合，比较同向变化、平均变化、同规模波动和打乱同向信号。630 个底层拟合及融合均隔离较晚订单。全量同向模型比仅用最大上下文预测变化 +11、+1、−11，比打乱对照 −6、−6、+2。较晚比仅用最大上下文 +2、+1、+8，比打乱 −1、−5、+2。独有重复改判全体 0 修 2 伤、此前未覆盖持续错例及较晚订单和测试都无改判。本轮无新增 Kaggle 提交。见 learn_replicated_support_growth_d02.py。

- 12 月 2 日北京时间 15:54，主账号最佳 82.651%，第 51 / 2,258，第三名 84.662%，今日余 10 次。用同一 Nori 权重按约 3,072 人整单上下文重做 15 个批次，比较原始特征和其他训练订单中账单金额推断的甲板特征，全程隔离较晚订单。账单版相对原始 Nori 全体 −13、+31、+46 人，加入干净树相对树 −1、−16、0。加入账单后相对原始 Nori 融合与树的独有重复改判全体 3 修 4 伤、较晚 0 修 2 伤、此前未覆盖区域 1 修 0 伤、测试 9 人。另以全体 7,659 名早期乘客做同一较晚留出的训练规模检查，原始 Nori 805、账单 Nori 830、干净树 821、当前公榜模型本地回放 840。全量账单融合的独有改判在较晚 3 修 6 伤，历史未覆盖范围 0 修 0 伤。无新增 Kaggle 提交。见 retrain_nori_fare_contexts_on_reserved_orders_d02.py。

- 同轮独立复核逐人重放最近四条路线的排除对照改判，规则两两无重叠，并集全量 14 修 20 伤、较晚 4 修 3 伤。此前未覆盖的持续错例共新增修复 2 人，均来自精确费用分配，对应范围的测试无改判。数学例验证原始梯度投影可消除冲突分量，优化器按坐标重新缩放后不保证主目标每步下降。F 甲板双类消费高置信判否范围内，比较同服务、相近金额中邻近与远距订单的精确价格复用，较晚 147 人含 15 个错例，平均精确率由 0.123 降至 0.109。风险阈值 0.20 新增的 10 候选原本均正确，无新增 Kaggle 提交。见 audit_reconstruction_and_local_price_evidence_d02.py。

- 同轮独立模型借鉴上下文树加权，用当前训练订单的标签决定在登记、消费与舱位树继续细分或回退。三套可比正确数为 6,824、6,758、6,761，同结构深层叶对照为 6,876、6,856、6,848，均低于现版回放 7,148。贝叶斯重复改判全体 353 修 732 伤，历史未覆盖区 25 修 127 伤，其中 G 甲板休眠 9 修 33 伤，F 甲板混合 0 修 8 伤。较晚 43 修 84 伤，三套共享同一较晚拟合，只算一次独立留出。加入干净树没有稳定提升。无新增 Kaggle 提交。见 average_manifest_context_trees_d02.py。

- 12 月 2 日北京时间 14:29，主账号最佳 82.651%，第 48 / 2,255，第三名 84.662%，今日余 10 次。联合学习传送及整组隐藏字段重建，使用来自其他订单、可见客群条件匹配的字段作为打乱对照；还原任务与主任务梯度点积为负时，将前者投影，触发占 34.5% 至 41.6%。同架构投影与普通重建正确数变化 −1、0、−1，逐人二值结果每套仅差 3、2、2 人；加入干净树后相对树全量 +4、−63、−66，较晚 −4、−5、−14。排除各重建对照的独有改判无重复，未覆盖的 482 个持续错误和测试均无新增重复改判。连续四条路线无明显提升，已启动独立模型和复核。见 protect_outcome_training_during_manifest_reconstruction_d02.py。

- 12 月 2 日北京时间 14:23，主账号最佳 82.651%，第 48 / 2,254，第三名 84.662%，今日余 10 次。每折在楼层、船舷、登记类别、独行状态、年龄是否缺失、正消费和缺失账单完全一致的范围内，全局匹配 835 至 1,225 对传送标签相反且来自不同订单的乘客。保持两侧样本不变的重配对照相比，真实配对距离的中位比例为 61.73%。在匹配样本间插值训练相对普通神经模型，全量 −15、−11、−27 人，较晚 +13、+15、+8；比重配对照全量 +5、+26、+6，较晚 −3、−2、+2。与干净树融合三套全量下降，改判相对真实公榜最佳、排除三个对照后无重复修复，在历史未覆盖区域及测试集无独有改判。本轮无新增 Kaggle 提交。见 train_on_matched_opposite_passenger_paths_d02.py。

- 12 月 2 日北京时间 14:16，主账号最佳 82.651%，第 48 / 2,254，第三名 84.662%，今日余 10 次。对全名单的正消费金额枚举 115,563 种原位重分配，保持总额、金额集合、正消费项和缺失状态，用精确求均拆分零售与个人服务之间和同类服务内部的影响。只加入两大类间分配，相对不区分服务归属的基线三套多答对 401、413、440 人；完整拆分比直接使用原账单变化 −16、+21、+5 人，加入干净树后比单独树少答对 10、79、51 人。独有重复改判全体 4 修 1 伤、历史未覆盖的持续错例 2 修 0 伤、较晚 1 修 1 伤、测试改判 1 人，F 甲板混合消费未覆盖区无独有重复修复。本轮无新增 Kaggle 提交。见 isolate_receipt_assignment_by_exact_permutations_d02.py。

- 12 月 2 日北京时间 14:10，主账号最佳 82.651%，第 48 / 2,254，第三名 84.662%，今日余 10 次。在其他订单上拟合按物理舱位排列的平滑误差，再用互斥订单校准。用按账单、休眠、独行状态、甲板与船舷、物理位置四分段和订单顺序分段匹配的随机舱位作对照。三套验证真实舱位分别净多答对 1、3、7 人，较晚净多答对 1、1、4 人。连续舱位留出排除任何在目标四分段有乘客的训练订单，每折额外排除 10 至 19 人，7,302 名区段对齐乘客中，真实共享模型较打乱多答对 3 人。相对公榜最佳，排除所有对照后的独有改判本地及测试均无重复，G 甲板休眠和 F 甲板混合消费的历史未覆盖错例无重复修复。无新增 Kaggle 提交。见 transfer_berth_fields_across_passenger_groups_d02.py。

- 同轮复核逐人重算四条近期路线的 31 个变体及重复规则。四条预设主臂的并集在此前未覆盖的持续错例区域 7 修 30 伤、较晚 1 修 1 伤；两臂同意为 1 修 3 伤、较晚和测试均 0。四个排除对照的新增规则合计 0 修 1 伤。482 个错例中的 478 个仍获三套干净堆叠同方向预测，269 个的三套预测均至少为 75%，67 个均至少为 90%。G 甲板休眠无正消费、现版判为传送的较晚 18 个错例中，15 个位于至少一套干净堆叠低于 75% 的范围，另有 27 个正确样本和 163 个测试样本。该范围可用于验证额外信息，直接反转仍为净负。无新增 Kaggle 提交。见 audit_clean_action_complementarity_d02.py。

- 同轮独立模型采用受 Fishr 启发的梯度方差惩罚，在三类消费和休眠客群内对齐不同登船批次的训练信号。三套比同结构普通训练多答对 13、4、21 人，比匹配打乱批次多答对 1、5、30 人。绝对正确数为 6,738、6,449、6,483，均低于公榜最佳本地回放和同折干净树，等权融合也低于干净树。排除两个对照后的独有重复改判全体 2 修 2 伤、较晚 1 修 0 伤、此前未覆盖的持续错例 1 修 0 伤、测试改判 3 人。无新增 Kaggle 提交。见 align_passenger_gradient_variances_d02.py。

- 12 月 2 日北京时间 11:21，主账号最佳 82.651%，第 47 / 2,249，第三名 84.662%，今日余 10 次。把每项账单建模为缺失、零和精确正整数三类记录，并用截断混合分布计算每个金额的概率。比较消费项独立、只揭示前项状态和同时揭示前项真实金额三种似然；全部 45 个底层训练和融合排除较晚订单。揭示实际金额相对只看状态的整体正确数变化 −4、−1、0，较晚 +2、−4、−1。排除独立、状态及原生对照的重复改判本地为 0、测试 1 人，未覆盖的 482 个持续错例无修复。无新增 Kaggle 提交。四条新路线无明显提升，已再次启动独立模型和只读复核。见 learn_discrete_receipt_likelihood_d02.py。

- 12 月 2 日北京时间 11:15，主账号最佳 82.651%，第 47 / 2,249，第三名 84.662%，今日余 10 次。用两套完全排除较晚订单的树模型生成嵌套参考，学习保留、改为否、改为是三个动作。直接优化期望纠正减误改，并加重八类客群中低收益者的惩罚，相对不改判三套整体少答对 80、94、72 人，较晚少答对 9、3、5 人。相对按客群打乱的对照三套变化 +24、−7、+1 人。按当前历史公榜最佳计算，真实客群模型的独有重复改判全体 2 修 2 伤、较晚 1 修 0 伤、此前未覆盖的持续错例区域 0 修 1 伤、测试无改判。无新增 Kaggle 提交。见 learn_three_action_repair_policy_d02.py。

- 12 月 2 日北京时间 11:04，主账号最佳 82.651%，第 47 / 2,249，第三名 84.662%，今日余 10 次。在完全排除较晚订单的 15 个整单批次，以同一 TabICL 检查全量训练上下文、约 1,536 人随机上下文和按可见特征重采样的同规模上下文。匹配使 60 个分层均更接近目标客群，三套比同规模随机多答对 21、22、33 人，比全量上下文少答对 67、79、86 人。以 35% 全量 TabICL 加 65% 原验证堆叠，三套整体正确数变化 +27、−12、+22，较晚订单分别 −6、−1、−9。融入匹配上下文后排除三个对照的独有重复改判 2 修 0 伤，两次均来自较早样本，未覆盖的 482 个持续错例中无修正、测试改判 2 人。无新增 Kaggle 提交。见 match_foundation_context_to_held_manifest_d02.py。

- 12 月 2 日北京时间 10:54，主账号最佳 82.651%，第 47 / 2,249，第三名 84.662%，今日余 10 次。从原始登记、账单和舱位重训三类模型，通过 15 个外层和 45 个内层整单划分产生概率，底层与融合均排除全部较晚订单，不继承历史预测或置信度。8,532 个可比样本上，三套的最佳正确数为 6,978、6,926、6,928，历史公榜最佳本地回放 7,148。比较订单号和舱位相对位置的二维平滑作用，真实版三套比同条件打乱少答对 3、1、2 人。排除三个对照的独有改判无任何重复，历史未覆盖 482 错例、较晚留出及测试均无重复独有改判。无新增 Kaggle 提交。见 rebuild_reserved_order_models_d02.py。

- 同轮独立复核确认 28 条候选本轮监督拟合均剔除了保留订单。用于历史置信度的 Mitra 和 Nori 归档每折曾使用 887 至 928 个保留订单内的标签行，该置信度逐条等于归档三个模型中位概率的绝对 logit。较晚结果按本轮拟合留出解释。此前 482 个持续错例中，混合消费 246 人，无正消费 187 人，其中冷冻 162 人。按原始登记、五项账单、甲板和船舷匹配，要求早期其他订单的真值一致反对当前预测，早期 4 修 17 伤，较晚 3 修 1 伤，测试改判 14 人。较晚四个改判全依赖单一供体。两个固定订单哈希各切成两份，要求两份均反对时，较晚均无改判，测试分别 3 和 4 人。无新增提交。见 audit_exact_profile_donors_d02.py。

- 同轮独立模型按公榜父版预测方向和置信度，对错人群的协方差差异估计监督投影。三个整单划分正确数为 7,063、7,089、7,046，父版均为 7,148。排除线性、主成分和置换对照的重复改判全体 3 修 6 伤、共同 1 修 6 伤、历史未覆盖的持续错例 0 修 1 伤、较晚 1 修 0 伤、测试改判 27 人，未新增提交。见 learn_conditional_covariance_projections_d02.py。

- 12 月 2 日北京时间 10:40，主账号最佳 82.651%，第 47 / 2,249，第三名 84.662%，今日余 10 次。用登记、账单、舱位同行及合并视图构建 8 种客群划分，学习不同规模客群的实际传送比例，每个训练订单在同客群权重相等。逐人和真实客群联合训练，相对匹配打乱的三个分割正确数变化 −17、+19、−36；只用比例学习时相对其单独打乱对照变化 −73、−26、−2。相对公榜最佳，联合训练排除两个对照后全体重复改判 7 修 19 伤，历史 28 条路线均未覆盖的 482 个持续错例区域 1 修 2 伤、较晚 0 修 0 伤。只用客群比例的独有重复改判全体 7 修 32 伤，两种真实客群训练都支持且排除对照的重复改判 0 修 4 伤、测试 0。连续四条无明显提升，已并行启动独立模型和只读复核，无新增 Kaggle 提交。见 train_on_overlapping_passenger_subtotals_d02.py。

- 12 月 2 日北京时间 10:35，主账号最佳 82.651%，第 47 / 2,249，第三名 84.498%，今日余 10 次。按实际线上最佳对齐 28 条近期路线的重复改判，至少一条覆盖 1,281 个共同错例中的 668 个、623 个持续错例中的 141 个。全采纳时对应的正确改判和误改分别为共同区 668 修 1,362 伤、持续区 141 修 366 伤。只看各路线比其对照新增的改判，分别覆盖共同 113 人、持续 25 人；两条以上共同确认全体仅 6 修 10 伤。较晚 1,033 名乘客上的投票路由以早期订单拟合，完整早期样本版 5 修 1 伤，完整及两个互斥早期半样本一致版 2 修 0 伤、测试改判 17 人；含全部原始字段及各模型投票的一致版 7 修 4 伤、测试改判 50 人。较晚留出在历史实验中用过，两者尚无足够幅度支持提交。见 route_archived_corrections_on_later_bookings_d02.py。

- 12 月 2 日北京时间 10:28，主账号最佳 82.651%，第 47 / 2,249，第三名 84.451%，今日余 10 次。按登记、账单和舱位同行三类关系在全名单中各连五个其他订单，再学习两层邻居聚合。比同结构的逐人模型三套少答对 160、89、178 人，比匹配打乱二层来源的对照分别变化 −13、+35、−9 人。相对公榜最佳的两套以上重复改判为 302 修 567 伤，排除三个对照的独有重复改判为全体 17 修 47 伤、共同 16 修 45 伤、持续 3 修 26 伤、较晚 2 修 9 伤，测试改判 38 人。本地提交门槛以稳定的净提升判断，83% 不作硬门槛。本轮无新增 Kaggle 提交。见 learn_cross_view_passenger_graph_d02.py。

- 12 月 2 日北京时间 10:22，主账号最佳 82.651%，第 47 / 2,249，第三名 84.451%，今日余 10 次。用出发星球、舱位和登记信息动态调整两层消费编码，并以独立相加及同消费状态的其他订单替代调制信息作对照。比独立相加模型三套分别少答对 22、30、75 人；独行清醒混合消费子集少答对 11、20、52 人，独行休眠无正消费子集多答对 8、10、0 人。相对现有公榜最佳，排除三个对照后的重复改判全体 3 修 9 伤、持续 0 修 4 伤、较晚 1 修 2 伤、测试改 7 人。本轮无新增 Kaggle 提交。见 condition_receipt_encoder_on_manifest_d02.py。

- 12 月 2 日北京时间 10:18，主账号最佳 82.651%，第 47 / 2,249，第三名 84.451%，今日余 10 次。用全体无标签名单按订单号及舱位物理位置构建两个序列，以卷积学习顺序，并以相同邻居的无序池化及逐位打乱作对照。有序卷积三套整单正确数比无序池化少 39、84、156 人。按真实公榜最佳对齐，排除逐人、无序和打乱对照的重复改判为全体 15 修 25 伤、持续 5 修 14 伤、较晚 1 修 3 伤、测试 29 人。与训练贡献版的新增改判合并，全体 43 修 68 伤、持续 8 修 14 伤，两者同意 0 修 1 伤、测试 0。本轮无新增 Kaggle 提交。见 learn_ordered_manifest_convolutions_d02.py。

- 12 月 2 日北京时间 10:02，主账号最佳 82.651%，第 47 / 2,249，第三名 84.451%，今日余 10 次。实际增减十六类训练样本的权重，同时保持原预测方向和正确性四类的权重总量固定，十五组正交扰动中十二组有效。重新加权在三套整单验证比等权分别少答对 54、42、14 人；两批订单对训练贡献估计的相关系数中位数为 −0.165。独有重复改判全体 28 修 44 伤、持续区 3 修 0 伤、较晚 0 修 4 伤。持续区仅两个测试改判获得两套支持，三套一致的改判为 0。本日上午前三种生成方案的四类独有改判，经独立复核为 8 修 7 伤、较晚 1 修 0 伤，持续 1 修 1 伤；同一个人获两种方法支持只有测试的 1 人。本轮尚无可提交候选。见 value_training_cohorts_by_finite_perturbations_d02.py。

- 12 月 2 日北京时间 09:58，主账号最佳 82.651%，第 47 / 2,249，第三名 84.451%，仍有 10 次。账单模型在记录缺失时精确汇总相容的正消费模式，再用条件多变量 Student 分布评分原始正金额的对数。相对共享原始字段校准，全量连续依赖版三套正确数变化 +1、0、+1；相对实际最佳的连续依赖版重复改判为 34 修 55 伤。两种连续金额模型都支持且排除消费发生与原始树对照后仅 1 修 0 伤，测试无改判。额外依赖在排除对角及反转相关对照后无重复本地改判，测试 1 人，持续共同错例无修复。密度和缺失支持已与独立数学实现核对；本轮无新增 Kaggle 提交。见 fit_joint_hurdle_with_partial_amounts_d02.py。

- 12 月 2 日北京时间 09:49，主账号最佳 82.651%，第 47 / 2,249，第三名 84.451%，今日额度已恢复至 10 次。分别在传送与未传送假设下重建登记、账单、舱位三个完整块。常见组合加余量桶版，相对各自对照的独有重复改判为 3 修 4 伤；其中原方案把测试集 2,074 个混合消费组合的 1,846 个合入同一个余量桶。用五成分条件混合模型给全部离散组合单独评分后，独有重复改判为 4 修 3 伤，其中混合消费为 1 修 2 伤、持续错例为 1 修 0 伤、较晚为 0。两版独有重复改判并集为 7 修 7 伤，交集为 0。本轮无新增 Kaggle 提交。见 score_joint_manifest_blocks_d02.py 和 score_full_tuple_mixtures_d02.py。

- 12 月 1 日北京时间 21:06，主账号最佳 82.651%，第 47 / 2,246，第三名 84.451%，当日余 5 次。用不含标签的整份名单沿订单顺序与真实舱位顺序估计邻域客群方向变化。相对原始树，三套分别少答对 33、30、51 人。排除原始树、对称邻域、局部乱序后三套多数纠正 8 人、误改 4 人，测试 22 人源于同一训练集。两套新的六折整单复验均未复现 8 个原有正确改判；原 22 个测试改判在每套的 6 次实际拟合中最多仅获 2 票，无新增提交。另经独立复核，真实客群神经模型与相对热启树的共同重复改判全体 2 修 13 伤，持续区无改判。见 estimate_directional_booking_context_d01.py 和 replicate_directional_booking_context_d01.py。

- 12 月 1 日北京时间 20:33，主账号最佳 82.651%，第 47 / 2,246，第三名 84.451%，当日余 5 次。训练时对八类客群中原本正确的判断约束平滑误伤。神经网络真实客群版比不加约束多答对 26、15、21 人，比打乱分组多 13、16、22 人。相对当前最佳的独有重复更改为 1 修 1 伤，持续错例无修复。树模型沿用固定约束时未触发，把各组容许误伤设为初始树的 80% 后 15 次拟合均触发，独有重复修改仍为 0。按 8 类选择最好的已有候选，即使事后知道验证真值，最多净多答对 6 人。用早期订单选择后，较晚留出仅 1 修 3 伤。见 train_accuracy_with_cohort_constraints_d01.py 和 boost_accuracy_with_cohort_constraints_d01.py。

- 12 月 1 日北京时间 20:19，主账号最佳 82.651%，第 47 / 2,245，第三名 84.451%，当日余 5 次。匹配同一预测方向、来自不同订单的乘客，学习相对错判概率，并用第二组乘客估计绝对风险、第三组校准。含双方背景的成对模型在三套划分的对数损失均略差于逐人风险模型，较晚订单的平均精确率一降两升。三套验证的独有改判分别纠正 0、0、1 人且均未误改，成对模型在本地和测试均无重复改判。本轮无新增 Kaggle 提交。见 compare_matched_error_pairs_with_context_d01.py。

- 12 月 1 日北京时间 20:13，主账号最佳 82.651%，第 47 / 2,245，第三名 84.451%，当日余 5 次。将登记、账单和全字段模型在其他订单上的预测不确定性纳入树模型的概率混合损失。相对未经融合的同折树，三套多答对 53、50、65 人，但相对直接在训练后融合的对照少答对 43、22、35 人。相对真实线上最佳，混合损失版的全量重复改判为 184 修 344 伤；排除原生树、训练后融合和固定权重训练的独有重复改判为 0 修 2 伤，测试改判 14 人。持续错例无新增纠正，本轮没有新增 Kaggle 提交。见 train_manifest_mixture_likelihood_d01.py。

- 12 月 1 日北京时间 20:00，主账号最佳 82.651%，第 47 / 2,244，第三名 84.451%，当日余 5 次。按登记、消费及舱位同行三类特征，检索不同订单并分别学习距离，独有的重复改判在本地为 0，测试 1。新增该检索路线后的九类等权投票、等权概率平均都在三套整单对照中净下降。复核中以早期订单训练组合选择器，较晚保留订单为 5 修 7 伤。全量多核分类器的组范数收缩版比固定缩放多答对 46、32、36 人，同时比同折树模型少答对 63、98、87 人，独有重复改判为 0 修 1 伤。独立训练订单产生的三类模型分数离散度，较只用均值的概率误差三套均更高，排除均值和打乱对照后为 2 修 3 伤，持续错例无纠正。无新增 Kaggle 提交。检索、多核及分数不确定性分别见 learn_cross_view_retrieval_residuals_d01.py、train_sparse_manifest_kernels_d01.py 和 calibrate_disjoint_model_uncertainty_d01.py。

- 12 月 1 日北京时间 19:52，主账号最佳 82.651%，第 47 / 2,244，第三名 84.451%，当日余 5 次。把每项服务编码为记录后，比较按列、集合池化和跨服务注意力。在相同公榜父版下，注意力独有的重复改判为 3 修 9 伤，优先两类独行人群 1 修 4 伤。逐人合并最近八个学习家族的全量重复改判，在 623 个持续错例及对应正确判断中为 36 修 101 伤，至少两家同意为 3 修 11 伤。仅取相对各自对照新增的重复改判，并集为 8 修 21 伤，覆盖全部可比样本的也只纠正 44 人，即使提前知道每项改判对错，也不足以达到本地严格超过 85% 所需的净增 105 人。八个家族共享训练样本，结果不代表独立证据。无新增 Kaggle 提交。见 learn_receipt_token_relations_d01.py 和 compare_new_families_on_persistent_errors_d01.py。

- 12 月 1 日北京时间 19:43，主账号最佳 82.651%，第 47 / 2,243，第三名 84.451%，当日余 5 次。全量模型交叉拟合 17 个休眠及消费指标的期望，以登记和舱位为共同条件。排除原始指标模型和原生树，两种残差校正均同意的重复改判为 1 修 4 伤，独行共同判断区域 1 修 2 伤，休眠无正消费方向无改判。另联合拟合八种休眠和消费状态，在字段缺失时精确边缘化，覆盖训练 738 人、测试 348 人。较直接神经分类在三套划分多答对 43、26、20 人；相对现有最佳的重复改判为 67 修 110 伤。排除直接分类、独立状态及确定缺失状态三个对照后的独有改判为 0 修 2 伤且测试 0，部分观测乘客无重复独有改判。两条实验均无新增 Kaggle 提交。见 orthogonalize_sleep_and_spending_d01.py 和 marginalize_joint_behavior_states_d01.py。

- 12 月 1 日北京时间 19:35，主账号最佳 82.651%，第 47 / 2,243，第三名 84.451%，当日余 5 次。按 59199611 对齐的 782 个独行共同错例中，295 个是清醒混合消费且被判未传送，233 个是休眠且无正消费却被判传送，122 个是清醒混合消费且被判传送。真实同行字段和标签的辅助学习重复为 74 修 142 伤，打乱同行字段对照为 74 修 144 伤。两者的晚期及测试三套使用同一训练集与种子，只代表一次拟合。保护独行梯度的迁移和经验贝叶斯局部模型分别为 75 修 186 伤及 3 修 9 伤。此前独行蒸馏多数的 4 修 0 伤、测试 7 人，经两套六折独立划分复验分别 10 修 17 伤和 15 修 28 伤；原候选与至少一套新划分同意为 3 修 0 伤、测试 4 人，与两套新划分同时同意的改判为 0。五套多数为 3 修 1 伤，未覆盖 406 个持续独行错例。无新增提交。见 transfer_companion_targets_to_solo_d01.py、transfer_aligned_booking_gradients_d01.py、fit_solo_variance_components_d01.py 和 replicate_solo_distillation_d01.py。

- 12 月 1 日北京时间 19:26，主账号最佳 82.651%，第 47 / 2,243，第三名 84.451%，当日余 5 次。对整单所有可行结果精确归一化、再直接优化逐人准确率，三套划分分别比同结构的似然训练少答对 24、5、23 人。相对线上最佳的重复改判为 72 修 108 伤，持续错例区域 0 修 2 伤，且共同需要目标调整和同行交互的改判无复现。订单层面逐人分解后，1,281 个共同错例有 782 个独行、455 个完整可比多人订单中的错误；后者有 411 个位于预测总人数错误的订单。知道真值时，仅重新分配人数最多能纠正其中 75 个。623 个持续错例中有 406 个独行，完整多人订单的 201 个错误中有 184 个位于总人数错误的订单。本轮无新增提交。见 train_booking_fields_for_accuracy_d01.py 和 decompose_shared_booking_failures_d01.py。

- 12 月 1 日北京时间 19:18，主账号最佳 82.651%，第 47 / 2,243，第三名 84.451%，当日余 5 次。全量残差斜向切分的独有重复改判为 37 修 70 伤，全量跨视图分歧蒸馏的增量改判为 9 修 22 伤。两种方法合起来在 1,281 个共同错例及对应正确对照中为 41 修 89 伤，在 623 个持续错例及对照中为 8 修 19 伤。两种方法都支持的改判为 1 修 0 伤，测试只涉及 1 人。分歧蒸馏排除普通平均和一致伪标签对照后的较窄规则为 4 修 2 伤、晚期 3 修 0 伤，三套划分各自的净结果为 −6、0、−6。该轮无达到明显净提升的提交候选，83% 不作硬门槛。详见 boost_residual_projections_d01.py、distill_disagreement_between_manifest_views_d01.py 和 audit_full_roster_correction_overlap_d01.py。

- 12 月 1 日北京时间 19:08，主账号最佳 82.651%，第 47 / 2,243，第三名 84.451%，当日余 5 次。条件金额分布多重填补在 904 名可比较的账单缺失乘客上，相对原生缺失处理三次多答对 16、16、27 人；以线上最佳为对照，排除原生及无条件填补支持的重复改判为 6 修 7 伤。把填补账单用于训练且保留原始缺失标记后，要求训练填补与预测端填补同时支持，五套整单多数为 9 修 5 伤、测试 4 人。两套训练支持更大的复验分别净减 1 人、净增 4 人，原候选只剩 2 个测试改判同时复现。独立的登记字段缺失机制，五套多数的独有结果为 0 修 2 伤。以上均未新增线上提交。见 integrate_conditional_bill_distributions_d01.py、train_on_reconstructed_receipts_d01.py、replicate_reconstructed_receipt_training_d01.py 和 infer_registration_absence_odds_d01.py。

- 12 月 1 日北京时间 18:59，主账号最佳 82.651%，第 47 / 2,243，第三名 84.451%，当日余 5 次。精确归一化的神经模型共同预测订单传送人数和具体成员，重复改判全体 90 修 128 伤、623 个持续错例所在人群 7 修 16 伤。另以 24 个相似订单同时预测候选乘客判错和人数方向，五套多数为 6 修 1 伤、测试 6 人，持续区及晚期无改判。新增两套六折高训练支持的独立复验分别净损 4、7 人，七套多数为 5 修 2 伤、测试 3 人。原五套候选中两套新复验均同意的测试改判数为 0。本轮无新增 Kaggle 提交。见 learn_neural_count_and_allocation_d01.py、match_disputed_booking_totals_d01.py 和 replicate_booking_count_at_full_support_d01.py。

- 12 月 1 日北京时间 18:53，主账号 82.651%，第 47 / 2,243，第三名 84.451%，仍余 5 次。保留每笔订单预测的传送人数，使用同行账单比较重新分配时，重复结果为 47 修 78 伤、623 个持续错例所在人群为 4 修 10 伤。即便知道所有验证真值，固定该总数在 8,532 名可比乘客中最多净增 102 人、达到 84.974%，严格超过 85% 需要净增 105 人。允许调整人数分布的账单模型为 14 修 34 伤，且三套划分的人数概率损失都增加。排除目标乘客的同行账单协方差，较只用各项同行消费统计分别少答对 10、5、3 人。本轮无新增线上提交。详见 compare_companion_bill_rankings_d01.py、calibrate_booking_count_dispersion_d01.py 和 measure_peer_charge_covariance_d01.py。

- 12 月 1 日北京时间 18:46 核验，主账号最佳 82.651%，第 47 / 2,242，第三名 84.451%，当日余 5 次。固定总消费及两类内部比例时，加入零售占比单调约束的模型，在混合消费乘客的三套整单验证中相对原始金额模型多答对 44、29、32 人，相对无约束账单分解多答对 11、12、21 人。线上最佳对照下，独有重复改判为 2 修 5 伤，迁移评分信号后为 1 修 0 伤，加入正反方向两种对照后无本地支持的重复改判。独立的条件金额分位残差实验，相对普通混合消费模型为 −12、+2、−20 人，独有重复改判 1 修 1 伤、测试 0。本轮无新增线上提交。见 constrain_receipt_allocation_at_fixed_budget_d01.py、transfer_fixed_budget_order_evidence_d01.py 和 detect_contextual_charge_interactions_d01.py。

- 12 月 1 日北京时间 18:38，主账号最佳 82.651%，第 47 / 2,242，第三名 84.451%，仍余 5 次。用登记消费特征相似度连接客群、共享残差斜率，三套整单验证相对独立客群为 +1、−1、0 人。改按两组互不重叠的订单中误差方向相似度建立关系，提升为 +10、+9、+16 人，但相对打乱关系的对照为 +4、−4、+4 人，加入当前版本后没有稳定独有改判。把同结果相似乘客的真实舱位用于跨区训练增强，相对原模型三套整单为 −3、+16、+9 人。新增且排除两种对照的重复结果为 2 修 1 伤，持续错例区域及测试集均无改判。见 share_residual_slopes_between_passenger_cohorts_d01.py、align_cohort_residual_directions_d01.py 和 transport_training_cabin_contexts_d01.py。本轮无新增线上提交。

- 12 月 1 日北京时间 18:29 核验，主账号最佳 82.651%，第 47 / 2,240，第三名 84.451%，当日余 5 次。整单分布配重把真实训练集与测试集的标准化特征均值距离从 0.157 降为 0.035，有效样本量为原来的 99.0%。连续订单留出与客群整块留出的未加权距离中位数分别为 1.331 和 7.189，用作分布偏移压力测试。完整配重相对普通模型的四套整单净改变量为 −15、+7、−30、−21 人，至少三套支持的新增改判为 2 修 1 伤，且对照配重后为 0 修 1 伤。按真实订单区段限制梯度方向一致，相对普通校准在三套划分中净少答对 2、6、9 人，独有改判没有复现。本轮无新增线上提交。见 balance_whole_booking_covariates_d01.py 和 constrain_calibration_to_shared_gradients_d01.py。

- 12 月 1 日北京时间 18:24 核验，主账号 82.651%，第 47 / 2,240，第三名 84.451%，当日余 5 次。分开学习树的叶节点和叶权重，以同一个当前最佳对照，新增的重复改判为 59 修 89 伤。针对最佳错误重新估计叶节点得 110 修 152 伤，人群可靠性校准得 15 修 24 伤。三种方法至少一种重复支持改判，在 1,281 个共同错例及对应正确判断中为 142 修 207 伤，623 个持续错例所在人群为 17 修 32 伤；人群校准和任一树版本同时支持时，全体 7 修 10 伤、持续错例区 0 修 1 伤。这轮无新增 Kaggle 提交。见 audit_cohort_and_leaf_repairs_d01.py 及同名报告。

- 12 月 1 日北京时间 18:14，主账号最佳 82.651%，第 47 / 2,240，第三名 84.451%，仍余 5 次。分开建立消费与登记及舱位的近邻关系，在两个特征图之间切换传递残差，区别于单步、同图两步及打乱对照的重复改判，在全体 2 修 0 伤，七版共同判断区 0 修 0 伤，测试仅 1 人。按完整消费记录精确分组，有 5,434 行所在组超过 80 人，最大组 4,858 人，涉及 261 个持续错例。对这些组按不同订单等权后，重复改判为 1 修 3 伤，623 个持续错例中没有新修复。直接近邻见证删除单一订单仍支持改判时全体 70 修 112 伤，要求删除任一订单四分位后仍支持时全体 36 修 56 伤、持续错例区 1 修 4 伤。本轮无新增提交。见 compare_view_switching_booking_walks_d01.py 和 certify_order_witness_residuals_d01.py。

- 12 月 1 日北京时间 18:07，用主账号现有 OAuth 授权刷新访问令牌后，Kaggle 只读查询恢复，最佳 82.651%，第 47 / 2,240，第三名 84.451%，当日剩 5 次。最近评分仍为 59199611。

- 12 月 1 日第 5 次评分后，按准确率训练神经网络在两次随机整单验证和一次连续整单验证中分别比继续用交叉熵多答对 24、24、128 人；相对同一个训练初始版则为 −17、−20、+94。向当前最佳迁移时，近似准确率相对普通神经模型的重复改判为 22 修 35 伤。用其他早期整单校准训练目标带来的分数差异，没有任何改判在至少两套划分复现。浅层阈值树直接采用联合模型时为 260 修 483 伤，独立订单确认后的阈值树无改判。本轮无新提交。Kaggle 两次只读查询均返回 401，最近一次核验仍为 17:51。相关记录为 train_neural_accuracy_boundary_d01.py、transfer_accuracy_gradients_to_leader_d01.py 和 optimize_honest_boundary_tree_d01.py。

- 12 月 1 日北京时间 17:51，主账号最佳 82.651%，第 47 / 2,240，第三名 84.451%，当日仍余 5 次。新最佳后仍有 623 个持续错例，其中 467 人的建模字段齐全。本轮完整记录的局部斜率法重复 5 修 3 伤，但在 623 人中没有修复。神经网络用相近记录的相同与相反结果训练表征，再由独立订单近邻投票。相对同架构的无对比训练及随机配对控制，原三份重复规则 7 修 3 伤，新两份整单划分单独净少答对 1 人和 28 人，五份多数 2 修 2 伤。再用其他留出订单校准，完整记录为 17 修 26 伤。见 replicate_neural_neighbour_corrections_d01.py、calibrate_neural_neighbours_on_complete_records_d01.py 和 estimate_local_receipt_slopes_d01.py。本轮无新增线上提交。

- 12 月 1 日北京时间 17:38，主账号新最佳 82.651%，第 47 / 2,239（前 2.10%），第三名 84.451%。当日第 5 次评分 59199611，剩余 5 次。缺失账单联合填补版从 16 条不同订单的相似乘客记录中估计缺失值，要求最近一条和全部 16 条的概率平均都支持改判，普通缺失处理和随机捐赠对照都支持原判断，最终五套划分中至少三套同意。整单验证 8,532 人中 8 修 0 伤（较晚 2 修 0 伤），本地从 83.685% 升至 83.779%，测试改判 7 人。此前 624 个持续错例中纠正 1 人，剩 623 人；157 个有缺失，467 个字段齐全的统计基于本轮更新前。后续以 scored_missing_receipts_d01.py 重放实际最佳，官方记录见 reports/proposal_d01_replicated_missing_receipts。

- 12 月 1 日北京时间 17:12，主账号最佳 82.534%，第 99 / 2,239，第三名 84.451%，最近提交 59194640，当日余 6 次。本轮对比同舱道其他订单、跨舱道对齐、无标签舱位分配顺序及舱位与消费交互。四种方案在至少两种整单划分中重复改判的逐人并集为 55 修 90 伤，其中六份最佳共同判断区域 46 修 81 伤；至少两种方案同意为 2 修 5 伤。630 个持续错例所在人群的并集为 6 修 7 伤，余 624 个错例与 5,750 个正确对照，对应 3,141 名测试乘客。无标签分配顺序单独提供过局部正收益，但三套划分各自均为负，加入校准后在 630 人中无新增修复。本轮无新增 Kaggle 提交。逐人覆盖见 audit_geographic_repairs_by_passenger_d01.py。

- 12 月 1 日北京时间 16:54，主账号已用 4 次，当日剩 6 次，最近提交 59194640 得 82.534%，榜单第 99 / 2,238，第三名 84.451%。学习消费距离、神经网络金额扰动、固定 TabICLv2 金额积分和无正消费的条件似然均未超越当前版本。把近期七类完整预测与五种既有方法逐人对齐；在此前 691 个共同错例所在的人群内，七类方法的并集再纠正 61 人、误改 215 人。两组方法都未纠正的范围包含 630 个错例和 5,757 个正确对照，对应 3,152 名测试乘客；其中 251 个无正消费误报、260 个混合消费漏报。185 个错例可在这一范围内的其他订单找到登记字段和五项消费完全相同、实际标签相反的乘客。恢复范围和复核见 map_new_models_across_all_shared_misses_d01.py 和 characterize_unopposed_passengers_d01.py。此轮没有新增线上提交。

- 12 月 1 日第 4 次评分后，六份最佳共错 1,289 人，其中独行 785 人、双人单 186 人、三人及以上 318 人。保留的较晚订单仅有 978 位独行、55 位双人单乘客，三人及以上的 1,029 位测试乘客需要其他整单验证。按测试集中订单大小和消费类型构成加权，8,532 名可比乘客的本地准确率为 83.746%，未加权为 83.685%。独行风险的前四分之一阈值能在较晚共同判断中圈出 106 个错例和 176 个正确对照。对高风险独行乘客更换 TabICLv2 示例、对多人订单预测同行结果或三人组人数，均未得到稳定净提升。三人组人数已知时的 239–243 个纠正仅作为诊断，实际两层整单校准为 11 修 12 伤。完整历史预测已按 4,277 行去重，173 份中 144 份已有评分，其余 29 份和另核验的 19 个完整模型均未发现稳定超越 59194640 的版本。详见 reports/nov23_matched_learning_curve 下 compare_validation_booking_mix_d01、select_demonstrations_by_outcome_uncertainty_d01、calibrate_disputed_triple_counts_d01 和 inventory_all_frozen_forecasts_d01 报告。本轮未增加线上提交。

- 12 月 1 日北京时间 15:13，主账号第 4 次提交 59194640 得 82.534%，追平最佳，排名 99 / 2,243，第三名 84.451%，当日余 6 次。该版相对前一份并列最佳改动 18 名测试乘客，本地 8,532 人中纠正 18 人、误改 9 人。六份最佳在本地共同判错 1,289 人，详见 compare_all_six_leader_misses_d01.py。五种近期模型中至少一种持续提出异议，覆盖其中 598 人，同时涉及 1,066 个正确判断；其余 691 个共同错误五种模型均未纠正。对全部分歧用乘客字段和投票预测是否应该改判，在三个依订单号推进的验证段分别净损失 20、3、8 人，另留订单中纠正 6 人、误改 8 人。后续以全体共同错例和对应正确乘客为验证范围，83% 不作提交门槛。

- 12 月 1 日北京时间 14:45，主账号第 3 次提交 59193669 取得 82.417%，当日可用 7 次。最佳保持 82.534%，第 99 / 2,241（第三名 84.451%）。将全部 16 个未评分导出移植至第五份最佳并重放。四个有正向证据的旧模块组合改变 13 人，随机和连续整单分别净增 15、16 人。官方回执见 reports/proposal_d01_rebased_booking_and_cabin_votes。近邻排序、先选邻居再看标签、服务联合消费和条件反向信号在上一轮 587 个持续错例及正确对照中的并集为 48 修 206 伤，两源同意为 3 修 8 伤。剩余 539 个错例、4,918 个正确对照，对应 2,746 名测试乘客。使用 locate_unresolved_after_pair_training_d01.py 的 aligned.npz 重放（new 标志）。

- 12 月 1 日北京时间 14:27，主账号公榜最佳 82.534%，第 99 / 2,239，第三名 84.264%，已用 2 次、可用 8 次。本地有明显净提升可以提交，83% 是参考。五份同分最佳的第五份为 59142971。593 个持续错例中 460 人建模字段完整，240 人在其他订单有登记和逐项消费均相同但实际标签相反的记录。代付、整单联合预测、缺失信息与消费占比扰动逐人合并为 6 修 16 伤，其中再无任何挑战的 587 个错例对应 5,124 个正确对照、2,871 名测试乘客。用 overlap_manifest_error_repairs_d01.py 及其 aligned.npz 恢复逐人范围。此轮没有新增线上提交。

- 12 月 1 日北京时间 14:16，主账号两次官方评分为 59191991 / 82.511%、59192193 / 81.716%，余 8 次。最佳 82.534%，99 / 2,237，第三名 84.264%。five_scored_releases_d01.py 逐人重放第五份并列最佳，8,532 名可比乘客中对 7,131 人。五份最佳同判且九类挑战没有提出重复异议的 5,845 名乘客中仍错 632 人，对应 2,931 名测试乘客。五种新预测任一重复提出异议为 39 修、73 伤，仍未覆盖的 593 个错例见 compare_new_error_coverage_d01.py。近期 12 个已筛选版本相对各自实际父版均线下净增，公榜 2 次持平、10 次下降。冻结后从原始字段嵌套训练的基准、16 种字段组合及高风险阶层复核见 reports/nov23_matched_learning_curve/RESULTS.md 的 12 月 1 日记录。

- 北京时间 12 月 1 日 13:49，主账号可提交 10 次，最佳 82.534%，第 99 / 2,237，第三名 84.264%。11 月 30 日最后一次正式提交 59142971 与此前四份最佳同分，完整回执见 reports/proposal_n30_receipt_and_consensus_review。昨日十次评测见 reports/nov23_matched_learning_curve/official_submissions_2026-11-30.json。四份最佳与九种新方法共同漏判的 632 人包括 323 个无正消费误报和 251 个混合消费漏报。第五份同分最佳须按 export_receipt_and_consensus_review_n30.py 的两条不重叠规则逐人回放。

- 11 月 30 日北京时间 13:19，主账号第 7 次提交 59140581 得 82.440%，历史最佳 82.534%，第 96 / 2,220，第三名 84.264%，当日剩 3 次。舱位分段联合版相对第四份最佳改判 8 名测试乘客，均由舱位分段提出。483 个既有错例和同区域对照中，七类新方法逐人并集为 48 修 231 伤，至少两类同意为 6 修 8 伤。仍未覆盖的 435 个训练错误中，226 人无正消费被误判传送，167 人混合消费被漏报，另 42 人属于其他情况。新区域含 4,554 个正确对照，对应 2,519 名未知标签测试乘客。用 artifacts/nov30_remaining_error_sources/aligned.npz 的 still_unrecovered 重放。地球休眠零消费的 197 个原始持续误报中，153 人在其他订单有完全相同个人字段但结果相反的乘客；舱位及同行排序的实测见 rank_earth_travellers_with_identical_fields_n30.py。

- 11 月 30 日中午，新流程已将含 512 个持续错例的 5,411 名训练乘客对应到 2,711 名测试乘客。对照第四份 82.534% 线上最佳，本地 8,532 人中预测正确 7,127 人，准确率 83.533%，严格超过 85% 还需净增 126 人。三类全体模型仍共同漏掉 483 人，其中 255 人没有正消费却被误判为传送，183 人有混合消费却被漏报。重用规则见 refit_complete_dissent_panel_n30.py，统计见 broad_repair_frontier_n30.py。表格 Transformer 和树模型的校准证据在较晚的订单上净纠正 8 人，在全部可比订单中净损失 56 人。分开看独行、多人及有无正消费也未找到稳定正收益。第 6 次官方评分和剩余额度见下条。

- 11 月 30 日北京时间 12:51，主账号当日第 6 次提交 59139697 得 82.464%。历史最佳 82.534%，排名 96 / 2,220，第三名 84.264%，当日还可提交 4 次。混合消费联合版相对第四份同分最佳改判 5 名测试乘客。8,532 名本地可比较乘客中纠正 8 人、误改 5 人；按订单重采样的描述性 95% 区间为 −0.047 至 +0.118 个百分点。四份同分最佳继续作为研究基准。混合消费原 199 个稳定漏报所在的人群对应 1,115 名测试乘客，更严格的 178 个漏报所在的人群对应 1,058 名测试乘客。匹配规则和逐人复核见 refit_mixed_receipt_dissent_panel_n30.py。

- 北京时间 11 月 30 日 12:28，主账号本周期第 5 次提交 59138979 得 82.534%，与三份既有最佳同分。排名 96 / 2,220，第三名 84.264%，官方提示剩 5 次。目的地与消费联合版相对首份最佳改动 12 人，四份公开最佳在 4,251 / 4,277 名测试乘客上同判。使用 four_tied_releases_n30.data() 重放四份共同判断。原 522 个持续错误有 512 人四份仍同判。混合消费的 199 个漏报中，五种后续模型按同一方法在两划分均提出异议计算，覆盖 21 人、同时误改 110 人，另有 178 个错例均未被覆盖。见 reports/nov23_matched_learning_curve/audit_remaining_mixed_receipt_votes_n30.json 与本次正式回执。

- 11 月 30 日北京时间 12:02 核对，主账号最佳 82.534%，排名 96 / 2,220，第三名 84.264%，当日已用 4 次、可用 6 次。四种新的判别方法逐人合并后，六种旧方法两种划分均漏掉的 554 名乘客中，稳定修回 32 人，同时误改同区域 312 人。剩余 522 个错例中，完整零账单误报传送 242 人，零售与个人服务均消费却漏报传送 199 人。针对两组的匹配例外模型重复验证为 59 修 86 伤，未提交。分布和试验见 reports/nov23_matched_learning_curve/locate_unrecovered_passengers_n30.json 和 distinguish_two_receipt_exceptions_n30.json。

- 北京时间 11 月 30 日 11:49，主账号本周期第 4 次提交 59137635（有正消费乘客的年龄与消费联合版）得 82.440%，余 6 次。最佳仍为 82.534%，第 96 / 2,220，第三名 84.264%。659 个持续错例中，554 人在两种整单划分里均未被原六种方案中的任何一种纠正，100 人只有一种划分出现异议，5 人在两种划分中分别被不同方案纠正。逐人计数见 reports/nov23_matched_learning_curve/cross_family_rescue_inventory_n30.json；新 TabICL 组合的完整重训结果见 rare_demonstrations_joint_target_n30.json 的 fully_retrained_controlled_crossing 字段。

- 11 月 30 日北京时间 11:32，主账号第 3 次评测 59136979（无正消费独行与多人订单舱位组合）得 82.487%，本周期剩 7 次。账号最佳 82.534%，第 96 / 2,219，第三名 84.264%。6 名测试改判中 4 人独行、2 人同行。逐人重算的两套整体验证为 11 修 5 伤、14 修 6 伤；在六类模型持续漏掉的 659 人所属区域，两种验证都是 0 修 1 伤，测试中该区域改动 0 人。见 reports/proposal_n30_solo_and_group_cabin_evidence/followup_result.json 与 reports/nov23_matched_learning_curve/replay_combined_cabin_evidence_n30.json。

- 11 月 30 日北京时间 11:08，主账号本周期已用 2 次，剩 8 次。三次整单划分都支持的零正消费年龄版（59135741）为 82.440%，TabNet 复核版（59135974）为 82.300%。账号最佳仍为 82.534%，第 96 / 2,218，第三名 84.264%。本地允许按相对父版的增益提交，83% 只作参考。三份最佳一致且历史模型共同判错的 818 人中，六类新方法有至少一种在两种划分都能救回的共 159 人，同时误伤 511 人。见 reports/nov23_matched_learning_curve/broad_rescue_overlap_n30.json 及两份正式回执。

- 北京时间 11 月 30 日 00:16 已核对 Kaggle 主账号，本周期 10 次均已评分、余 0 次。第 10 次 59112114 得 82.534%，与 59109605、59110280 并列账号最佳，第 95 / 2,217，第三名 84.264%。年龄和账单联合版相对舱位父版改动 6 人，三份并列最佳在 4,263 / 4,277 名测试乘客上同判。使用 three_tied_releases_n30.data() 复现共同判断范围。按完整测试人数解释公榜分数，这 6 人合计 3 修 3 伤；汇总见 reports/nov23_matched_learning_curve/official_submissions_2026-11-29.json。

- 11 月 30 日北京时间 00:03，Kaggle 同一提交周期已用 9 次、剩 1 次。主账号两次实测分别是同行消费版 59111582 和无正消费联合概率版 59111664，均为 82.511%。两版分别相对年龄版 59110280 改动 3 人，测试乘客完全不重叠。最佳仍为 82.534%，第 95 / 2,217，第三名 84.264%。回执见 reports/proposal_n29_age_companion_retail 和 reports/proposal_n29_age_joint_absence。

- 11 月 29 日 23:27 北京时间，主账号第 7 次评测 59110280（年龄缺失 8 人版）得 82.534%，与 59109605 同分。第 95 / 2,215，第三名 84.264%，本周期剩余 3 次。两份版本在 4,277 名测试乘客中同判 4,269 人。以 tied_cabin_age_releases_n29.data() 重放两者共同判断范围；首份最佳保留为分数基准。

- 11 月 29 日 23:11 北京时间，第 6 次主账号正式提交 59109605 得 82.534%，第 95 / 2,213（前 4.29%），第三名 84.264%，本周期可用 4 次。以 cabin_basket_champion_n29.data() 重放当前最佳。相比 82.464%，13 人从传送改为未传送，全部有正消费，11 人独行；9 人有舱位记录，4 人整条舱位记录缺失。详情见 reports/proposal_n29_cabin_basket_concordance/followup_result.json。

- 11 月 29 日 21:52 北京时间，主账号本周期已用 5 次、可用 5 次。第 4 次支付分组 14 人版为 82.277%（59106105）；第 5 次母星与同行消费 17 人版为 82.394%（59106313）。两者均与同一 82.464% 父版比较。账户最佳第 98 / 2,210 名，第三名 84.264%。见 reports/nov23_matched_learning_curve/scored_edit_support.json。

- 11 月 29 日 21:37 北京时间，主账号第 3 次提交（59105828）得 82.464%，高于原最佳 82.440%，第 98 / 2,212 名，第三名 84.264%，剩 7 次。复现这一版本及其共同判断人群使用 coupled_service_champion_n29.data()。改判 15 人，其中 9 人为此前六份同分版本及原最佳一致判断。见 reports/proposal_n29_coupled_service_families/followup_result.json。

- 11 月 29 日 17:18 北京时间复查主账号，公榜最佳 82.440%，第 99 / 2,208，第三名 84.264%；官方本周期已用 2 次、可用 8 次。相似乘客与独立账单模型验证见 reports/nov23_matched_learning_curve/retained_error_profiles.json。

- 11 月 29 日 14:02 北京时间，主账号第 2 次提交的零消费及单项消费 12 人版得 82.394%（59087521）。本周期可用 8 次，最佳为 82.440%，第 99 / 2,214，第三名 84.264%。见 reports/proposal_n29_basket_end_evidence/followup_result.json。

- 11 月 29 日 13:44 北京时间，零正消费联合账单版正式公榜 82.440%（59086862），主账号第 99 / 2,214，第三名 84.264%。本周期已提交 1 次，还可提交 9 次。新最佳相对 82.370% 父版改判 25 人，均来自此前六份最佳一致的乘客。见 reports/proposal_n29_zero_receipt_density/followup_result.json。

- 11 月 28 日 23:25 北京时间，主账号当天 10 份提交均已评分，剩余 0 次。第七至十次依次为 82.137%、82.300%、82.370%、82.370%。历史最佳 82.370%，六份同分提交在 4,277 名乘客中一致判定 4,172 人。当前第 99 / 2,222，第三名 84.264%。本地有明显提升即可提交，83% 仅作参考。核查 10 份正式回执及本地配对结果见 reports/nov23_matched_learning_curve/official_submissions_2026-11-28.json 与 nov28_same_parent_local_public.json。

- 11 月 28 日 22:46 北京时间，第五次账单复核分流为 82.324%（59057191），第六次七路一致分流为 82.347%（59057253）。官方剩余 4 次。最高 82.370%，第 99 / 2,221，第三名 84.264%。四份最佳在 4,277 行中共同同判 4,198 行，分歧 79 行。

- 11 月 28 日 22:35 北京时间，主账号前四份正式成绩依次为多人条件分配 82.183%、完整账单逐项遮盖 82.370%、登记消费分歧版 82.277%、独立八人架构版 82.230%。当日已用 4 次，剩余 6 次。当前最佳 82.370%，第 98 / 2,221，第三名 84.264%。正式回执见下述四项在 reports/nov23_matched_learning_curve/RESULTS.md 中的链接。

- 11 月 28 日 22:26 北京时间，56 人条件分配版已完成（59056549），公开得分 82.183%。本次提交后官方剩余 9 次。最佳仍为 82.370%，第 98 / 2,221 名，第三名 84.264%。下方 27 日等待任务已结束。见 reports/proposal_n27_conditional_party_allocation/followup_result.json。

- 11 月 27 日 09:54 北京时间，主账号官方剩余 0 次。已冻结多人订单条件分配版，相对 82.370% 方向版改判 48 笔订单中的 56 人。随机、连续整单留出分别 44 修 30 伤、40 修 29 伤，历史档案外没有改判。Mac 单次任务 com.chensw22.spaceship.conditionalparty56.once 已启动，冻结提交 d343e55f08d5a118b20b8a1a3a5c5b8eba4b02e8。执行进度以 artifacts/proposal_n27_conditional_party_allocation/queue_status.json、launchctl 和官方回执为准，上传前弹窗。

- 11 月 27 日 09:28 北京时间，主账号本轮 10 次全部正式评分，可用额度 0。原先 81.739%，本轮最高 82.370%，方向校准版、按账单分流版和 18 订单联合版同分。第 98 / 2,221 名，第三名 84.054%。最后的 59 人版得 82.160%（58975157）。严格超过 85% 按兼容的 4,277 人分母还差净判对 113 人。本地明显提升即可提交，83% 无硬性门槛。全日核查见 reports/nov23_matched_learning_curve/official_submissions_2026-11-27.json。

- 11 月 27 日 08:56 北京时间，第五次 TabNet 23 人版 82.066%（58973900），第六次两种账单证据的 10 人联合版 82.277%（58974048）。主账号剩余 4 次。最佳 82.370%、第 98 / 2,221，第三名 84.054%。分别见 reports/proposal_n27_independent_tabnet/followup_result.json 和 reports/proposal_n27_joint_masked_fare/followup_result.json。

- 11 月 27 日 08:38 北京时间，主账号本轮四份已有正式分数。最佳为分方向校准版 82.370%（58973378），第 98 / 2,221 名，当时第三名 84.054%。多人无消费版为 82.183%。剩余 6 次以此时为准。本地明显提升即可评测，参考与实测最佳的配对改判及跨订单表现。下方 08:30 为此前快照。见 reports/current_best_submission.json。

- 11 月 27 日 08:30 北京时间，111 人版（58972881）和 161 人版（58973096）均由主账号取得正式公榜 82.277%。当时账户第 101 / 2,221 名，第三名 84.054%。111 人版是首先达到该分数的当前最佳记录；161 人版相对它另外改判 50 人、公榜净增 0。两个等待任务均已完成。逐项核算见 reports/nov23_matched_learning_curve/scored_fare_n27.json。

- 11 月 26 日 09:13 北京时间，主账号剩余 0 次，最佳 81.739%，第 113 / 2,209。下一轮已有两份不同测试文件。111 人版等待额度；其后 161 人版（cc098a191ef947b198c6fb7ce459864af9707647）保留前版改判，另加入票价 Nori 和 TabICL 共同支持的 50 人。两版顺序任务 com.chensw22.spaceship.championfare111.once 和 com.chensw22.spaceship.jointfare161.once 已核验为在运行，均在提交前提醒。第二版在本地相对第一版 46 修、33 伤，历史未见订单 5 修、6 伤。状态请查对应 queue_status 和正式回执。

- 11 月 26 日 08:49 主账号剩余 0 次。把原账单甲板与六模型规则直接接到公榜最佳九票版后，在 8,532 人中 146 修、79 伤，历史订单外 32 修、12 伤。该候选本地 82.84%，测试改判 111 人，已冻结于 c662321f97c8e402454f03236972ae95fb10fb04。Mac 一次性任务 com.chensw22.spaceship.championfare111.once 等待后续主账号额度，上传前弹窗。核对 reports/proposal_n26_champion_fare_six/manifest.json、实际任务和正式回执。

- 11 月 26 日北京时间 08:36，主账号官方返回本周期已提交 10 次，剩余 0 次，累计 100 次；最佳 81.739%，第 113 / 2,209，第三名 83.937%。原十个候选中直接组合因前两版公榜均低于最佳而跳过，历史否决备用版已消耗第十次。十次均有正式回执，今日最高 81.692% 来自本地 82.185% 的随机字段版。本地明显提升即可提交，无固定 83% 门槛。完整结果见 reports/nov23_matched_learning_curve/nov26_official_queue_results.json。

- 11 月 26 日核对同一批冻结文件，历史记录之外的 1,033 名验证乘客中有 978 名独行、55 名来自双人订单、无人来自三人及以上订单。正式测试集相应为 2,340、908、1,029 人。选模涉及多人订单时可参考完整八折的 1,652 名双人订单乘客和 2,145 名更大订单乘客。逐候选的改判方向、订单数和覆盖空缺见 reports/nov23_matched_learning_curve/frozen_release_order_mix.json。

- 11 月 26 日北京时间 06:54，主账号剩余 0 次，最佳 81.739%，第 113 / 2,206，第三名 83.937%。下一轮十个候选尚无回执。Mac 条件备用任务 com.chensw22.spaceship.historicalveto26.once 已启动（导出提交 2d83321），初始状态 awaiting_predecessor。只有原组合因两个前序成绩不足而跳过、最后一份 TabNet 已在同一 UTC 日期取得正式成绩、且主账号尚有额度时才弹窗提交。见 reports/proposal_n26_historical_veto/manifest.json 和 artifacts/proposal_n26_historical_veto/queue_status.json。

- 11 月 26 日 05:26，第十个一次性 Mac 任务 com.chensw22.spaceship.tabnetattention.once 已启动，等待六路版回执和主账号额度。TabNet 双重确认版冻结于 1e75db62e4a538cfdbb461adf0ecd9ebf80ae52c，在此前十个版本均同判的测试乘客中改判 18 人，相对公榜最佳共改判 306 人。三种有重叠的本地验证分别为 15 修 6 伤、10 修 8 伤、3 修 1 伤。05:24 官方余量 0/10，第 113/2,205，最佳 81.739%。本地提交标准以相对提升和跨订单复现判断，无固定 83% 门槛。核对 artifacts/proposal_n26_tabnet_attention/queue_status.json 和正式回执。

- 11 月 26 日 04:49，主账号可用 0 次，第 113/2,205，最佳 81.739%，第三名 83.937%。按用户要求，本地相对现有版本有明显提升即可提交。已排队的 18 人版与线上最佳九票版在可验证的 8,532 人上为 299 修、218 伤，纳入余下 161 人后全体本地净增保守区间为 29–135 人。实际提交前查官方余额、现有一次性任务及前序回执。两版共同错例 1,232 人，其中清醒有消费却被判为未传送者 441 人、休眠无正消费却被判为传送者 390 人。参见 reports/nov23_matched_learning_curve/shared_error_population.json 和 missing_branch_pair_bounds.json。

- 11 月 26 日 03:52，主账号已用 10/10 次，最佳 81.739%，第 113 / 2,205。六模型加模型族多数的版本在 4,277 人中相对上版改判 18 人，冻结于 618bcdb7347b3a9ccacf721e23bf1f81230b5374。Mac 任务 com.chensw22.spaceship.sixway18.once 等待 com.chensw22.spaceship.faredeck98.once 的正式回执和主账号额度，提交前会弹窗。复查请核对实时任务、两个候选的 queue_status.json 和正式回执。

- 11 月 26 日 02:51，主账号当日已用 10/10 次，累计 90 次，公榜最佳 81.739%，第 113 / 2,206，第三名 83.937%。本地明显提升即可进入线上评测。双重确认版冻结于 d61021545110dedbd84395aee791cf77aedfc879，测试集相对 214 人版改判 86 人。Mac 一次性任务 com.chensw22.spaceship.consensusreview.once 已启动，等待 214 人版回执与可用额度，提交前通过现有流程弹窗。复核请查实时任务、artifacts/proposal_n26_consensus_review/queue_status.json 及正式回执。

- 11 月 26 日 00:33 主账号可用 0 次、累计 90 次，最佳 81.739%，第 113 / 2,203，第三名 83.937%。214 人组合版合并 87 与 154 人版的改判，其中 27 人重合；冻结于 3fda5252c99e7b5ca2203025ff8468850e9e6763。Mac 一次性任务 com.chensw22.spaceship.joint214.once 已启动，等待 87 人版获得正式回执。手动操作前核对实时任务、queue_status.json 及线上回执。参见 reports/proposal_n26_joint_dispute_awake/manifest.json。

- 11 月 26 日 00:17 主账号官方余量 0 / 10，最佳 81.739%，第 113 / 2,203，第三名 83.937%。全量重训的 68 个配置已预测全部 4,277 人。4–16 张少数票版本改判 87 人，冻结于 6a64d36000c2c821a166d995685482c423fd1d12。Mac 任务 com.chensw22.spaceship.disputeband87.once 已启动，等待 41 人版官方回执后复查额度、提醒并提交。参见 reports/proposal_n26_dispute_band/manifest.json 与 reports/nov23_matched_learning_curve/RESULTS.md；重新提交前核验实时任务及回执。

- 11 月 25 日 23:19 主账号官方余量 0 / 10，最佳 81.739%，第 112 / 2,203，第三名 83.937%。第四个 Mac 任务 com.chensw22.spaceship.awakeerror41.once 已运行，等待前三个任务得出结果或有条件跳过组合，再核验主账号额度并弹窗提交。正式输出固定在 413d8b95789d7b8638db69e696d804e1f4f9521c，相对九票改判 41 人。参见 reports/proposal_n25_awake_error_confirmation/manifest.json 和 reports/nov23_matched_learning_curve/awake_error_demonstrations.json。

- 11 月 25 日晚，全八折九票可复核 8,445 / 8,693 人，其中多人订单 3,710 / 3,888 人。已在 Mac 登录会话启动三个一次性任务 confirmedfields30、awaketabicl135、confirmedunion154（完整标签均为 com.chensw22.spaceship.<名称>.once）。首个任务在 22:47 核实当日 10 次已用，另两个等待前序官方成绩。若前两版均低于九票 81.739%，组合自动跳过。手动提交前检查 launchctl、各候选 artifacts 目录中的 queue_status.json 与线上回执。参见 reports/nov23_matched_learning_curve/RESULTS.md、complete_booking_comparison.json 和 confirmed_awake_union.json。

- 11 月 25 日北京时间 22:05，主账号当日 10 次已用、可用 0 次，最佳 81.739%，第 112 / 2,198 名，第三名 83.937%。补齐八折中前三折的同行账单重训后，这三折的九票判定可核验 3,152 / 3,239 人（其中多人订单 1,364 / 1,431）。其余五折沿用独行乘客核验范围。双分组确认版相对最佳改判 30 人，已导出，未排队。见 reports/proposal_n25_confirmed_random_fields/manifest.json 与 reports/nov23_matched_learning_curve/RESULTS.md。

- 11 月 25 日北京时间 21:43 再次查询，主账号当日可提交 0 次，最佳 81.739%，第 112 / 2,197 名，第三名 83.937%。八折可精确回放九票的 4,111 人全部独行；多人订单请另报可核验的基础模型比较。见 reports/nov23_matched_learning_curve/full_context_generations.json 与 new_order_error_transfer.json。

- 11 月 25 日 21:15 北京时间，主账号当日 10 次全部完成，可用 0 次。最佳九票版 81.739%（58873426），第 112 / 2,199 名，第三名 83.937%。最后三份冻结二分类及其组合依次为 81.458%（58888895）、81.529%（58888964）、81.458%（58889212）。见 reports/nov23_matched_learning_curve/RESULTS.md 和各候选目录中的 followup_result.json。

- 11 月 25 日 20:53 北京时间，主账号最佳九票版 81.739%（58873426），第 112 / 2,195 名，第三名 83.937%。当日已用 7 次、可用 3 次。67 人双树版 81.529%（58886596），31 人账单版 81.622%（58887195），33 人复核版 81.575%（58887684）。详见各候选 reports 目录和 reports/nov23_matched_learning_curve/RESULTS.md。

- 11 月 25 日，北京时间 15:17，157 人双树版获公榜 81.061%（58874042），主账号最佳仍为九票版 81.739%。当日已用 4 次，可用 6 次，第 112 / 2,177 名，第三名 83.937%。原排队的三份候选均已拿到正式回执。见 reports/proposal_n25_selected_tree_pair/followup_result.json。

- 11 月 25 日，北京时间 15:04 确认昨日三份排队文件均获主账号公榜回执。10 人九票版成为新最佳 81.739%（58873426），70 人版 81.552%（58873486），41 人版 81.529%（58873513）。账号第 112 / 2,176 名，第三名 83.937%，当时可用 7 次。以各候选 reports 目录的官方回执和 reports/current_best_submission.json 为准。

- 11 月 24 日 15:43 北京时间，第三顺位的 Mac 任务 `com.chensw22.spaceship.netedits41.once` 已在当前会话启动。候选 `proposal_n24_bagged_net_edits` 冻结于 `af958adc9025fc874eeb726c22d26d4dfee18969`，相对 v131 改判 41 人。它等待第二顺位 70 人版取得官方回执，再根据主账号额度弹窗提交。初始状态 `awaiting_predecessor`、未上传；检查时使用各候选的 `artifacts/<候选>/queue_status.json` 与实际进程。

- 11 月 24 日 14:51 北京时间，已启动第二顺位的 Mac 一次性任务 `com.chensw22.spaceship.solorandom70.once`，导出固定在 `39b6ac5214c82632cc73e0a578814a71824c924a`。先等待 10 人九票版的官方成绩，再按主账号剩余额度弹窗提交 70 人组合版 `proposal_n24_solo_random_nine`。首次检查状态为 `awaiting_predecessor`，未尝试上传。手动提交前检查两份候选各自的 `artifacts/<候选>/queue_status.json` 和官方回执。整单留出的三次重训净增 18、19、13 人，见 `reports/nov23_matched_learning_curve/solo_release_replay.json`。

- 11 月 24 日 13:54 北京时间，主账号 10 次已用、可用 0 次。已在当前 Mac 登录会话启动一次性任务 `com.chensw22.spaceship.selectedtree10.once`，等待额度刷新后弹窗提交 `proposal_n24_selected_dissent`。冻结导出版 `4cb2cb78a864e2ff10cfd69fd1996001b7d3435d`，相对 v131 改判 10 人。手动操作前检查 launchctl 实时状态、`artifacts/proposal_n24_selected_dissent/queue_status.json` 及该候选官方回执，以免重复上传。

- 11 月 23 日新增第 4 份候选 `proposal_n23_adaptive_bill_prior`，导出版本 `85ee5affdc4da3628bae78bc76167a5431334cd1`，相对 v131 改判 124 人。它将在 109 人版取得主账号官方成绩后等待额度并提醒提交。手动操作前检查 `com.chensw22.spaceship.adaptivebill124.once`、该候选 artifacts 目录中的 `queue_status.json` 及线上回执。本文件用于测试增量，历史文件给出的公榜准确率上限为 83.423%。

- 11 月 23 日新增等待前两次线上评测结束再提交的 109 人版。候选为 `proposal_n23_half_roster_disagreement`，导出固定在 `9c266a25fca5c9988d7075a6f95644f4a943accd`。手动提交前先检查 `com.chensw22.spaceship.halfroster109.once`、候选 artifacts 目录中的 `queue_status.json` 及对应线上回执。该版只用于检验局部增益，基于 v131 总分和 109 项改判计算的公开分上限为 84.241%。

- 11 月 23 日为 160 人版设置了一个后续提交任务 `com.chensw22.spaceship.servicepair.followup.once`，状态位于 `artifacts/nov23_forward_release_transfer/followup_status.json`。待首份回执确认后，如果 160 人版追平或超过 v131 则测试 216 人版，否则测试 111 人版。先检查两个 launchd 任务、状态和回执，避免重复上传。具体选模回放见 `reports/nov23_forward_release_transfer/RESULTS.md`。

- 11 月 23 日 16:29 北京时间，改判 160 人的固定文件（`proposal_n23_service_pair_zero_donor`，SHA-256 以 `b93762ae` 开头）已在当前 Mac 登录会话排队。一次性任务为 `com.chensw22.spaceship.servicepair160.once`，首次核验主账号当天 10 次已用、可用 0 次。后续上传这份文件前先查 `launchctl list com.chensw22.spaceship.servicepair160.once`、`artifacts/proposal_n23_service_pair_zero_donor/queue_status.json` 和其 `reports/` 下的线上回执，避免重复提交。

- 11 月 23 日用户明确，本地有明显提升即可自主提交，83% 不作为提交下限。以相对当前强基线的实际改判收益判断，继续记录探索性线上分数和排名。

- 用户要求后续从全开发集看错例，优先研究能解释或纠正大批乘客错误的机制。比较新方法时同时报告全体错例、跨划分反复出错者的覆盖人数，以及组合后在全体乘客上纠正和新增的错误数。小群体可以提供线索，优先验证同一现象能否推广到其他乘客。

- 11月18日22:36已将v115原文件排队到主账号下次额度。Mac当前会话一次性任务 com.chensw22.spaceship.v115.once 首次官方检查0次，状态在 artifacts/proposal_v115_consensus_error_routes/queue_status.json。请先检查该状态及线上回执，避免重复提交。精确v108的6954人OOF及三个可复用折模型已就绪。错例分工与v115见 reports/champion_error_portfolio/RESULTS.md。

- 主账号 11 月 18 日 21:35 排名 108/2169，当天 10 次公开评测已用完。当前最佳 v108 为 81.646%，第三名最近一次核验为 83.867%。v113 人群加权迁移在公开榜得 80.991%（58511639）。

- 主账号最新最佳为 v108 的 81.646%。11 月 18 日 21:24 官方排名 108/2168，当日剩 1 次；20:51 核验第三名为 83.867%。v109 树模型组合 81.201%，v110 同行人数校正 81.505%，v111 全量补全后重训 81.435%。 在 546 条历史共同错例上检查 13 个单模，171 条至少一个答对，其中 101 条仅一个答对；375 条全错，其中 299 条属性完整。

- 11 月 18 日 17:24，v108 同行消费校正的 Kaggle 公开分为 **81.646%**，提交号 58503435，主账号排名 108/2163，当场剩 4 次提交。整份测试集改判 39/4277。开发集上用 v96 作对照，6954 人中纠正 26 人、误伤 18 人，546 条历史共同错例新救回 2 人，连同原有 1 人共判对 3 人。公开榜基座使用带舱位补全的 v106。

- 最新目标为公开榜前三且准确率超过85%。11月18日16:04快照第三名83.867%。新阶段使用原开发集验证多种独立纠错器及组合，546条共同错中五个新单模合计判对121、仍425全错。可部署的v107组合线上58501492得0.80874。最佳v106仍0.81575，16:21快照108/2161，当日官方剩5次。阶段报告 reports/top3_stage/RESULTS.md。

- 2026-11-18 15:47 北京时间最新成绩为 v106 同行舱位补全，58500453 / 0.81575，账号 108/2160 正好前5%，该目标在此快照已达。当天此时剩6次。最佳定位 reports/current_best_submission.json，相关导出与本轮实验见 reports/proposal_nov18_peer_cabin/RESULTS.md。以下较早的排名和待处理状态按历史记录解读。

- 2026-11-18后续迭代（优先于下方早期状态）：不再使用Name。新Mitra完整消费组成19列单fold0准确率81.92407%vsraw81.79465%，38修35误净+3，历史hard178救0；全8693支持导出在attention1发生MPS OOM，无CSV/上传，原失败保留、不重跑。v99现成同行休眠候选经新独立release于58491819提交，Public0.81342，未超过v96=.81529；该release耗尽、原exportpolicy不改。官方该次上传返回剩8次，排名109/2165约前5.0346%，未严格前5%。新NumPy精确L2 TabDPT检索K256/单视图/13列避开原FAISS native故障，资源及root独立复核通过；真实单fold0为81.36324%，相对raw修70误80净−10，hard178救3（Earth、实际False，1休眠2清醒），Earthsleep净+4但完整正消费净−16。单折差距<1pp同实用档，非稳定增益，不按事后分组路由。原配方v104/proposal_nov18_retrieval256全量导出（78777ef）已完成894.87s，4277重载逐值0、邻居一致；独立release d8491d4已消耗，提交58492453得0.80032，低于最佳，停止此固定配方，不做K/view/threshold或事后路由扫参。最新官方剩7次、账号110/2166前5.0785%，未达前5%；v96最佳不变。当前无运行中训练或现成待提交文件，v102仍未导出。完整本轮记录reports/error_followup_20261118/RESULTS.md。周额度限制仍取消；不得运行quota_guard或读取会话额度元数据。

- 2026-11-18恢复执行：原工作目录已由用户从废纸篓恢复，数据/缓存哈希核验通过；远端计划8b7982d已快进同步。今日重点是历史24配方全错546条的修复与整体误伤，不因总分小涨声称解决共同错误。原始13特征冲突仅2组5行、其中hard1；去CabinNumber后180组875行、hard141，此人为降维冲突不构成数据上限证据。严格nested错误识别器已完成：81.650848%，与raw完全同分类，修复0/损坏0、hard546救0；q最高0.46961，LL变差，停止该固定配方，不降阈值或调参。新query-query同行边际模型已完成：3修复3损坏净0，546覆盖107但救0，beta=.005346/0/0；仅random-query子图，非groupCV。固定监督Name字符残差已完成：81.0181%，219修复263损坏净−44，546救32（Earthsleep23、unseenGroup22）；后验唯一L2×10跟进81.5070%，62修复72损坏净−10，546救2。两者归档未导出上传；用户随后质疑姓名判断，后续不扩展Name路线。当前无运行中训练。全部明细reports/error_targeted_20261118/RESULTS.md，未找到有净收益的共同错例修复，不改旧无监督SVD诊断停止事实。

- 2026-11-18线上：官方首次查询0/10已用、10可用；昨日v101完整导出通过恢复后复核，源/原policy未修改。新独立release9c419ec授权一次，提交58490539得0.80874，未超过v96=.81529，剩9次（后续仍现场查询）。账号最佳快照109/2164约前5.037%，未达严格前5%。v101全部8693拟合/4277重载逐值0，保存于proposal_ready_nonlinear_residual_v2；该文件上传授权已耗尽，不重复提交。v102条件支持尚未导出，降低优先级，因为其既有收益来自多数类而非hardnegative修复。v99仍现成未上传。本轮用户再次说明额度恢复，历史人工周预留要求已取消；不要读取quota_guard或会话额度元数据。

- 2026-11-17最新共同错例专项分析已完成：复用24配方/16族缓存，原五族914共同错中298被至少一个族代表判对，仍616全错（非可部署oracle/数据上限）。主要困难是地球休眠者实际未传送：原300错例中296属此方向；v81该全群体1106人只识别21/384未传送者。严格nested关系校正31修复30破坏，净+1，无实质收益。另按用户错误分析需求只做同fold0三次fixed15：13列82.1829%、v96counts15 81.4495%、v99peer17 81.3201%，292共同错分别判对1/1/2；root独立复算，非完整OOF/稳定性，不追加CV/调参。完整reports/error_rescue_20261117/ANALYSIS.md。当前无运行中训练；v96仍线上最佳.81529，v99全量候选仍未提交，新单折结果未改变已有导出来源/hash。本轮未上传，不把新特征当作已解决共同错误。

- 2026-11-17后续待提交：v99_Mitra_peercryo_fixed15_ready 已完整训练和4277保存重载（差0），尚未上传；新增PeerCryoSleepRate/PeerKnownCryoCount，排除本人，原v96前15列保持不变，固定15步/同seed。产物artifacts/proposal_ready_peercryo17，记录reports/next_round_20261117/ready_candidate.json。用户提出新账号增加次数；核实Kaggle Terms第3节禁止同人多活跃账号，未切换CLI或用第二账号绕过次数，原账号仍chen532。新policy只授权本地导出，不新增提交预算；待主账号配额刷新后另建释放授权绑定现成manifest/CSV，不修改冻结source policy/hash、不需要重训。当前无运行中训练，有1个待提交候选；最佳仍v96=.81529。以上状态优先于后文旧“无待上传”快照。

- 最新执行状态（2026-11-17 19:43）：新最佳v96=.81529（58467382），原13列+GroupSize/CabinOccupants、固定15步、seed20261112；全部8693训练，4277保存重载差0，346.22秒，不跑CV。账号109/2169约前5.025%，严格前5%仍差1名。v97适配v81/树模型各半=.81155；v98新旧最佳各半=.81365。今日总10次、剩0次，新batch共用9次已全部耗尽，各独立policy预算不可叠加。当前无运行中训练或待上传文件；后续保持线上优先，不恢复已中断CV。刷新后重新查询官方次数并创建新批次，不复用本批授权计数；不因小幅线上提升宣称S档。完整记录reports/online_iteration_20261117/RESULTS.md，当前最佳定位reports/current_best_submission.json。

- 仓库：`Chensw22/data_analysis_hw`；当前本地目录就是该仓库的工作副本。
- 用户已要求每次更新用 commit 管理；每个完成且验证过的逻辑改动提交清晰 commit，并推送到 origin。不得覆盖、强推或改写已有历史。
- 竞赛：Spaceship Titanic。三人课程项目，优先稳定、可复现、能解释的结果。
- 实验事实以 `reports/` 的结果与协议、`artifacts/` 的本地完整记录为准，不把本地分数称为 Kaggle 分数。
- 2026-11-12用户更新比较原则：本地准确率差距在1个百分点以内按同等实用性能看待，不因零点几的提升宣称胜出；仅有重复划分、配对比较及分组验证支持的一致实质提升才可称稳定更强。方案分档以同一个当前最高本地分数为锚点，A差距<=1pp，B为1–2pp，C为>2pp；这是筛选档位，不是统计显著性或整个模型族的评级，跨档边界也不能自动宣称更强。当前S档（稳定领先）空缺。完整档位见reports/method_tiers.csv与method_tiers.json，线上记录单独报告。
- run_001 与 run_002 使用同一个固定划分。run_002 已打开留出集，不能在后续迭代中把相同留出集重新声称为未见数据。
- 改进在开发集交叉验证中选择；公开榜仅作外部验证，不逐样本反推答案。
- Git 追踪代码、依赖、实验协议及汇总。凭据、原始数据、环境和模型缓存不得提交。Kaggle 认证使用用户本机的官方 CLI 配置。
- 上传 Kaggle 前核对目标竞赛、提交文件格式与版本 commit；保存提交 ID、分数和时间。不得因网络超时自动重复提交消耗配额。
- 不使用其他人的预测或公开测试答案进行训练/调参。
- 当前迭代目标已升级为线上进入前5%；前10%目标已达成。历史83%门槛及失败记录不得改写。新阶段按用户“稳定好的模型就提交”授权执行，先冻结稳定性审核协议并验证，再按新阶段记录判断候选；不因单次零点几的本地或线上增幅宣称稳定领先。
- 每轮本地结果主动告知用户，不因完成一轮而停止；每次完成的代码/结果修改 commit 并推送。
- 用户最新授权：新阶段出现经冻结协议审核为稳定好的候选时，可直接线上测试，无需逐次再次确认；该授权只适用于合格候选，不能盲目扫提交。上传前保存可审查的验证结果、候选文件哈希及commit，检查剩余次数并在Mac桌面弹提醒。既有`remind_submission.applescript`文案用于需要确认的场景；自动授权提交的提示应说明已获授权，不把关闭弹窗作为授权来源。Git commit/push无需逐次确认。
- 连续超过三轮提升不明显时，启动两个独立 subagent：一个调研改进路线，一个审查现有方案。让双方交叉质疑，由主 agent 核查结论再实施。将连续四个候选未带来至少 0.10 个百分点的开发集提升作为本次可操作的触发条件。
- 用户进一步允许子agent重新调研并修改整体方案，不局限传统大数据分析方法；委派代码需明确文件所有权并由主agent验证。
- 新增一次明确披露的group-primary验证修订：事实依据在reports/run_003/REVIEW.md已记录，不称新发现；既已观察部分旧group结果，故新划分仍属适应性开发验证。固定v74/v77两候选、v71/v44两参照，group seeds20261112/15/16；不得因结果换seed或删候选。完整政策与新授权分别为reports/top5_group_validation_review.json、reports/top5_group_authorization.json，旧random协议/授权/失败记录不改。全部固定队列完成且个体满足新A实验性测试资格后才可自动上传，S稳定领先另行判定；不把A资格表述为超过1pp的稳定优势。
- 用户最新设置周额度保留12%。每轮实验及新增子agent任务前，使用quota_guard.py读取当前会话最新weekly rate-limit元数据；remaining<=12%时停止新增工作、停止子agent并保存状态。元数据缺失/陈旧不能假装已知剩余额度。仅输出比例和时间，不提交个人额度状态、余额、凭据或会话日志。
- 2026-11-12用户明确“上传一次吧”，一次性授权proposal_run012低于83%的提交，已完成58265401（0.80967，225/2030快照）。这不是后续自动上传或永久下调门槛的授权。
- 2026-11-12用户另授权“给我三个模型尝试一下提交”：本批限v44三种子集成、TabPFN32、Mitra-v2直接推理，各一次上传；明确作为未达83%及稳定性门槛的批次例外，授权记录见reports/online_batch_20261112/authorization.json。该授权不延伸到第四次或后续批次。保留原CV门槛失败记录，不改写为通过。
- 本批三次授权已全部消耗：v44提交58275856得0.80944，TabPFN32提交58276170得0.80664，Mitra-v2提交58276251得0.81155。2026-11-12T14:44:08Z账号最佳排名142/2037（前6.97%），线上前10%目标达成；滚动榜随时间变化。证据以reports/online_batch_20261112/RESULTS.md及各提交online_attempts为准。不得继续沿用已消耗的批次上传授权。
- 用户随后要求“A的还有几个没跑，都跑一下”：按上一张A档代表方案表，授权尚未线上评测的TabPFN8、LightGBM线性叶+空间模型、TabICL工程特征版各一次提交，保留原配置并全数据拟合；这是新的三次批次例外，记录见reports/a_tier_batch_20261112/authorization.json，不扩展为51个A档微调/对照配置批量上传。
- A档补齐批次也已全部完成并消耗授权：LightGBM线性叶+空间模型58276576得0.80289，TabPFN8提交58276627得0.80687，TabICL提交58276759得0.80734。8个A档代表都有线上结果，Mitra仍最高0.81155；2026-11-12T15:03:57Z账号最佳142/2039。最新汇总reports/a_tier_batch_20261112/RESULTS.md；当时每日剩余2次不代表有继续上传授权。
- 2026-11-12用户质疑过早陷入微调，当前切换为方法级广度筛选：先完成FT-Transformer、TabR检索网络、SCARF自监督及匹配scratch对照，再统一决定值得调参的路线。冻结合理首轮recipe，未收敛或资源中断标记inconclusive；一次配置失败不能否定整个模型族。已有未运行的structure_counts保留代码但暂不启动，以免继续扩张小特征路线。

- 后续固定模型批次沿用group-primary门槛，不改写此前失败：v78/v79两代Mitra队列已全部完成均A/S=false；v80树模型与Mitra各半平均额外要求两次random不低于Mitra，完整六套OOF完成后仍A/S=false。证据分别见reports/top5_generation_phase和reports/top5_crossfamily_phase。这些划分均已使用，不能称独立验证。

- 既有v76/run042的100步适配也已完成单独group复核（reports/top5_adaptation_phase）：9折完整，group12持平、group15+4个正确、group16-11个正确，A/S=false，不自动上传、不延长到200步。mitra_full_episode_probe.py只是合成1024/256训练episode的全参资源探针；不构成真实候选训练/选步/线上资格，后续需要另行冻结实验。

- 用户2026-11-13明确“传一下看看吧”授权v80一次探索性例外，已完成58292572/0.80804，上传commit948a285，低于最佳Mitra0.81155；账号144/2038。授权已耗尽，证据reports/crossfamily_online_20261113/RESULTS.md，不能继续沿用。
- mitra_full_episode.py训练核心已实现并经CPU测试/审查，仍无正式screen wrapper、真实准确率或提交资格；小片段全参资源可行不等于效果改善。

- 2026-11-16用户恢复迭代：本周累计使用额度上限70%（保留30%），替代之前保留12%的设置；每轮及新委派前用quota_guard.py --reserve 30检查。用户允许主agent自主判断值得验证的版本并线上提交，本轮总上限10次，且受Kaggle实际每日可用次数限制。允许有依据的探索性上传，旧A/S失败记录保持不变，不把探索许可写为稳定领先。当前批次授权见reports/online_iteration_20261116/authorization.json；每份CSV最多尝试一次，不盲目重试，上传前桌面提醒、检查额度及完整导出重载。

- 2026-11-16新批第1次探索v74四视图已完成58411743/0.80921，低于最佳0.81155，账号150/2103；本批已用1/10。完整记录reports/proposal_nov16_mirror/online_attempts。v81全参50步run046已完整，三折81.79465%，相对Mitra+0.1438pp但逐折方向混合，A档且无稳定领先；TabDPT v1.3已通过完整MPS资源检查，下一步run047三折。

- 2026-11-16新批第2次探索v82 TabDPT已完成58423221/0.80687，未超过Mitra；本批2/10，账号151/2144。v81固定全参数配置正在全量拟合，决定文件reports/online_iteration_20261116/full_episode_decision.json允许一次探索。Kumo新架构仍在CPU环境/探针准备，尚无真实效果结论。

- 2026-11-16新批第3次v81全参数适配已完成58424738/0.81412，成为账号最佳；112/2146约前5.219%，目标前5%尚未完成。本批3/10。Kumo基础MPS资源检查因小案例分批概率差0.003741而失败，暂无正式screen；旧失败不得抹去。

- 本批第4次Kumo v83已完成58426834/0.80851；当前最佳v81=0.81412，113/2148约前5.26%，本批4/10。Kumo原MPS非连续out故障已局部修复并通过完整资源/重载，真实三折81.83779%；固定三架构均值v84三折81.57895%，暂无线上结果。下一步v76一次既定探索；新的group-disjoint适配仍在方案审核，不作已验证结论。

- v86固定rawMitra/v81各半已完成run050：81.80903%，仅比v81多1个正确且logloss稍差，仍A、无S；已冻结一次探索决定prior_adapt_decision。两个旧模型将先各自完整重载并验证组合，旧rawMitra未做重载的历史记录不改。group-disjoint全参v85代码/13tests/独立审查已完成并冻结review，等待串行GPU；仅group12三折vs同fold缓存rawMitra，禁止与v81随机CV宣称优势。结果独立group_episode_20261116目录。

- 新批第5次v76 lastblock100已完成58431795/0.81155，未超过v81=0.81412；账号114/2153，仍未前5%，本批5/10。全量100step选89、freshrefit89、全4277重载diff0。下一项v86固定各半均值，代码/decision均已commit，无需重训，但必须补两旧组件及新组合的全量重载。

- 新批第6次v86固定raw/adapt各半已完成58431944/0.81271，未超过v81=0.81412；账号114/2146，仍未前5%，本批6/10（剩4）。完整双组件及组合重载diff0，旧raw未验证记录保留。下一项v85固定group-episode50三折，review/code已commit8763c01，不扩大为6fold matched-v81比较，不混入随机CV评级。

- 第7次v85 group-episode已完成58436119/0.81248；matched groupCV81.56457% vsraw81.69399%（−9correct），三foldLL均改善但线上未超过v81=.81412。full6954/1739选31重训31、4277reload0。账号114/2151仍未前5%，本批7/10剩3。v85完整处置结束，后备run051固定seed+100以及两seed各半均值：v87solo只诊断，v88唯一主候选，review+code已commit；必须committed activation及新鲜官方排名才启动。均值acc>=v81、LL<=v81且至少2foldacc不降才继续fullfit；不追加seed/改权/上传solo。

- run051已完成并独立复算：v87solo81.65085%，v88固定两seed均值81.89531%/LL.374002，旧v81为81.79465%/.375093；净+7correct、2fold上升，固定continue通过，仍A/S=false。允许另commit探索decision后一次v88fullfit/export（newseed20261212、原full50、7200s），solo不上传、不加seed/改权。本批仍7/10。新v89原Mitra13+7数值missingflags/run052设计冻结reports/top5_missing_flags_review.json，需新完整resourceprobe，未打分，不改旧source。用户明确没有新代TabPFN授权并选择其他模型，该分支关闭。

- v89/run052已完整：81.63647% vsraw81.65085%，57修复/58损坏，LL.378945改善但2fold下降，固定gate失败；按预设归档，无fullfit/上传/追加适配/换flags/按missing子集事后拼接。资源两完整形状及重载全通过；root OOF复算一致。本批仍7/10，v88代码审查已通过，另commit seed_mean_decision后全量导出7200s。

- 第8次v88双训练种子均值已完成58439927/0.81365，未超过v81=.81412；新fullseed20261212内层选10并freshrefit10，旧v81不重训，两个组件及组合4277reload均0。账号114/2154约前5.2925%，目标仍未达。本批8/10剩2，不加seed/改权/上传诊断solo。

- Orion固定权重CPU核查与独立review发现实际standard RowInteraction、未启用BiAxial；此前按新多尺度结构的研究期待已更正。保存的step40不能推断总训练量，训练链未独立核实。不按此理由继续MPS/CV：v90/run053保留未运行，CPU事实与最小复现见reports/orion_bix_setup。未完成兼容草稿删除。下一路线为EXAONE CAST可行性审查，保留8/10上传状态。

- EXAONE CAST v91/run054已完成：80.98936%，较v44固定锚点低0.99223pp，刚进入A带；较v81少56correct，无稳定优势。完整MPS8693/4277及重载diff0，root复算一致。按事前protocol继续保存的group12三折；只通过后再另审探索上传，本批仍8/10。原model/core/资源配方冻结，不改seed/views/阈值。

- EXAONE saved group12三折完成81.66523%/LL.380938；matched raw81.69399%/.384031（172修复174损坏，净-2），v44为81.44953%。固定group门槛通过，仍无S。root已复算OOF；下一步另审一次探索decision，未批准前不得fullfit/线上。本批8/10不变。

- EXAONE_v92_rawMitra_half固定各半OOF双阶段完成：random81.42077%（相对raw少16correct、三fold全下降），group81.86655%（多12correct、3fold不降），LL均改善但双阶段gate=false。按预设归档，不导出/上传/搜权重/自动solo兜底。root复算缓存一致，未测试solo导出草稿删除，本批仍8/10，剩2。

- 下一项仅资源实验：固定Mitra3072支持/256查询，query和原1024支持前缀与v81逐step一致，只追加2048支持；保持既有双checkpoint/FP32+bf16/optimizer/backend。design见mitra_long_context_resource_design，四次persistent AdamW更新中插入3708/928及6954/1739验证；父进程监督1200s，13CPU/mock及独立审查通过。只有资源和预设成本gate通过后才能另commit是否运行正式三折；当前未授权CV/fullfit，失败不降支持大小或改backend救援。

- 资源实验随后完整通过（reports/mitra_long_context_resources，commit166e560），root已在任何新准确率前冻结正式v93/run056三折方案（reports/mitra_support3072_screen_review.json，e898b97），代码bd3a8af及17项CPU/mock检查通过。固定总时限18000s；仅与同划分缓存v81比较，完整三折acc不低、LL不高、至少2折acc不降且至少一个总指标严格改善才允许另审导出。失败归档，不追加支持大小/步数/seed/融合。当前第一折81.92407% vs v81 81.44953%，净+11correct，选29并重训29（4461152）；其余折仍在运行，不是完整候选结论。条件导出代码4eb9d10及13项检查已通过，但必须完整gate通过、root单独commit决定后才能读取全量标签；固定7200s及完整4277重载检查，尚未执行。线上本批仍8/10，最佳v81=.81412，最近快照114/2158（2026-11-16T20:52:08Z），前5%目标尚未达。

- v93/run056完整并root独立复算：82.11102%/LL.371853 vs v81 81.79465%/.375093，138修复116损坏，fold净+11/-2/+13，选步29/50/17，全部固定continue通过。结果08c084c；另commit41bd25b的support3072_decision批准一次7200s全量导出探索，当前正在执行，尚未上传；同1pp实用带、S=false。当前完整random87配方A64/B16/C7，锚点82.11102%。

- 方法覆盖审查先认为暂无新候选，反方发现原Mitra无序类别ordinal几何是具体遗漏；两方修订为固定v94 raw nominal one-hot一次对照，报告和计划978f451，代码e06cc5e/27CPU检查通过。但真实tiny CPU/MPS比较未满足固定0.02概率容差，资源failed_inconclusive，e13ef7e保留证据；未运行run057/真实准确率，不修改容差/编码/精度救援，不追加适配或线上。该故障与v93无关。

- v93首次全量导出已失败：inner step0验证通过，step1更新后6954/1739验证OOM（MPS allocated7.59GiB，limit7.70GiB），55.046s退出。proposal_nov16_support3072/failure及training_log等证据保留，无CSV/manifest/上传，本批仍8/10；不覆盖或直接重启旧proposal。只读核查实际分配顺序与合成资源探针覆盖，未确认原因前不提高cap/缩context/改backend。最新官方115/2163（2026-11-17T00:53:52Z，前5.317%）仍未达标。

- 唯一GC诊断首轮在入口设备字符串检查失败（mps:0 vs mps），未执行屏障；1c15014保留。0caf350修正为device.type匹配且保留输入indexed equality，新plan/devicefix目录及17项CPU检查。修正后的诊断176.196s完整通过：small3708/928同权重前后概率逐值0，full6954/1739连续V0/U1/guard/V1/U2/guard/V2通过，3份完整state/storage/RNG/input证明相等。current未下降，fullstep1 driver减少134414336字节、step2减少1216544768字节；只支持运行期路径，不宣称活跃泄漏已定位或完整CV等价。准备独立proposal_nov17_support3072_lifecycle，只改inner验证前内存屏障；新fullfit尚未执行，需另committed decision，fixed7200s仅一次。

- 后备TabDPT原生query检索经独立battle确认未被旧context_size=None覆盖，但固定环境CPU依赖初始化即重复libomp中止（root独立复现returncode-6）。报告tabdpt_retrieval_cpu_setup及最小reproducer保留，完整探针草稿移入ignored取证；无权重/GPU/真实数据/准确率，未创建新候选，不改env或OMP绕过救援。它是环境不可行记录，不是模型效果失败。v93生命周期修复fullfit由ecff94a独立批准，正在固定50step内层验证；新fullfit尚未完成、未新增上传。

- v93独立生命周期导出已完整成功：50step内层选47，fresh全8693行refit47，50份state证明全部核验，4277完整保存/释放/重载maxdiff0；reports/proposal_nov17_support3072_lifecycle。总计6324.1009单调时钟秒，原7200监督未改变。root此前用wall文件时间估算风险，混用时钟高估超时，已在root_audit更正；条件fixed-refit设计fb8c0d3未触发，四草稿已删除，未新增fit/决定。下一步原lifecycle候选一次探索上传，本批上传前仍8/10。

- 第9次v93 support3072生命周期修复已提交58454737/0.81295，commit1a8296e9f367；两次官方核验COMPLETE，未超过v81=.81412。最新账号116/2161约前5.368%（2026-11-17T03:43后快照），仍未达前5%，本批9/10剩1（每日次数另查）。全量导出完整，条件fixed-refit未触发、不执行；本地82.11102仍同A档、无S。下一步仅核查未覆盖HyperFast官方交付与资源可行性，无新实验/提交授权记录。

- 用户2026-11-17指出每日次数已刷新并要求更新方案。官方13:03核验numToday1、numAllowedNow9（已用v93）。新未来预算reports/online_iteration_20261117/authorization.json最多9次，承接自主择优探索授权；旧batch9/10历史不改、剩1不叠加，不再使用旧剩余槽。每次仍查实际每日限制、唯一CSV、完整重载与桌面提醒，周保留30%不变。iLTM仍只获原固定资源探针范围，新增额度不构成CV或上传预批准。

- iLTM固定CPU资源探针87bcff4已完成：合成4636/2318、8693/4277单成员各完整训练/全查询/释放重载，概率与排列/分块差均0，合计317.54s。按事前25%余量公式，8成员预测11.14195/10.88604GiB超过10GiB，resource_qualification=false，固定分支归档；不是实测8成员OOM或准确率失败，不降低成员数/精度/PCA或放宽上限救援。root独立NPZ与预算复算见reports/iltm_native_cpu1_resources/root_audit.json。无真实数据、新评分或上传，今日未来9次未使用。

- 用户2026-11-17最新明确“继续尝试，不要管额度限制”，取消此前周使用70%/保留30%的人为停止条件；不再用该条件阻止新分析/委派/实验。平台实际限制与Kaggle每日限额仍适用，历史冻结配方不就地改写。当前优先数据质量、跨架构OOF错误重叠与可验证改进，不能把80%左右成绩推断为数据上限或错标。诊断只读取原6954开发标签，旧1739标签不再打开；属于适应性开发分析。

- 2026-11-17数据诊断五族OOF共同错914/6954，分歧777；不支持错标或80%上限结论。冻结nested18fit完成：HomePlanet混合81.76589%低于常数对照81.88093%，gate失败；继而固定awake Earth/G八格offset81.69399% vsraw81.65085%，23修复20损坏，净+3低于事前0.1pp，gate失败。两条均归档，不调权/分区、不上传常数兜底；reports/planet_mixture_20261117、spatial_offset_20261117。下一固定三规则raw13修复协议consistent_repair_20261117尚未评分。

- 三规则raw13修复已完成81.72275% vsraw81.65085%，59修复54损坏净+5，未过0.1pp门槛，归档不拆规则。固定CatBoost学习曲线512/1536/3090/4636行为77.85/80.30/80.54/81.58%，最后增量三折一致，不能称80%数据上限。用户要求持续且取消周预留后，双方独立review支持公开修订后续研究范围：另立官方iLTM r128bn资源方案（128瓶颈、无树），旧xgbrconcat及“不切换”旧分支停止事实不改；新scope只此一个checkpoint，先单member两规模+原预测门槛，再另审完整8member资源，尚无真实评分/上传。见reports/iltm_r128bn_resource_design.json。

- iLTM r128bn原生完整8成员最大合成8693/4277检查已通过；有效1917.46s/墙钟2785.01s、采样RSS6.082GiB、reload0、顺序最大5.96e−8且分类一致。root独立复算输入/概率/native数量/成本，只有资源资格，未测真实准确率。新CV协议与实现经12项测试/独立审查，固定CPU4、8成员、fitseed20261117、原SKF3 seed20261112、各phase14400s/10GiB。随机>=81.111015%仅允许原group12三折；group匹配raw/v44各不低1pp仅允许root另审，绝非S或自动导出上传。不改阈值/seed/成员/特征、不重试救援。独立目录reports/iltm_r128bn_cv；旧run057保留未运行。见reports/iltm_r128bn_cv_activation.json。

- 上述CV实际首次启动11.158s/0fold、在创建native child前失败：threadpoolctl和sklearn均隐式setdefault KMP_DUPLICATE_LIB_OK=True，parent导入数据helpers后触发旧childenv presence guard。不能重跑覆盖该目录。旧full8真实运行/概率/RSS事实保留，但“全过程无override”未被验证，原入口检查不足；先threadpoolctl后pop仍会被sklearn重设，已否决。另立显式FALSE启动路径兼容性调查，必须before任何numericimport并全程断言，绝不启True；尚未通过任何新native操作或恢复CV。见reports/iltm_r128bn_import_boundary_diagnostic.json。

- 显式FALSE独立bridge已完成并root复核：新8693/4277单member完整训练及原概率全0差；旧8member在FALSE下全预测/save-release-reload0差，逆序最大5.96e−8，98次训练progress检查均FALSE。498.59s/6.193GiB，未重新训练FALSE8。旧0fold失败保留。新iltm_r128bn_cv_false.py经11项AST/mock及独立review，12核心函数/原native调用保持，只改入口env/guards/新目录/bridge+rootaudit资格。root另批准同recipe random3；仍各phase14400s/10GiB和原A/group gate，无自动导出上传。见reports/iltm_r128bn_cv_false_activation.json。所有旧/新资源模型与NPZ仍被资格hash绑定，勿删除。

- 用户最新明确“本地验证花太多时间，每天十次，可以直接线上提交”。据此改为online-first，取消新探索的随机/分组CV前置门槛，不再为直接探索增加验证轮次；必要完整训练、4277格式/保存重载、hash/commit、官方额度/去重、桌面提醒仍保留。FALSE iLTM CV由root主动中断，0完整fold，KeyboardInterrupt为用户转向而非模型失败；旧记录不改。当前今日已用1、剩9，先做iLTM_r128bn_native8_online_first与EXAONE_v91_CAST_online_first，均允许直接fullfit与各一次探索提交、无需再问确认。周额度限制仍取消，旧A/S失败不可改判。新授权reports/online_iteration_20261117/online_first_policy.json优先于旧CVgate及旧批次quota要求。
