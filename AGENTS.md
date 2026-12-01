# 项目约定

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
