# Gate B 补充4：当前FULL配置下的FROB两档比较

2026-11-06最新条件恢复：planning直接核对用户消息01a1ad17-54a3-7e21-9576-cf60d451e3c4要求脚本监控expr_13652_Qwen3VL8B_shortv1_sft_native42_r5_20261106024510，结束后继续本项目；随后消息01a1ad17-fbed-7691-9695-8e1a2e7e4918明确失败/停止也继续。executor定位task01a1ad07895ecd83d112355445a986bd，须确认exact名称/ID绑定。恢复条件为该任务已确认终态（成功、失败或用户停止均可）且不再占用资源；查询错误/unknown/取消未确认不触发。唯一B脚本observer只读观察外部依赖，不停止/修改/重提外部任务。触发后唤醒exact B executor核星云LoopScope非终态GPU准入≤16，fresh接续中断FULL FROB两档→FULL SP两档→B交付验收→独立C FULL CE全train124619/1epoch，不需新许可。不恢复旧b35为成功证据，不改参数/预算，等待期间不提交新GPU任务。此条覆盖先前无条件暂停及成功才恢复的解释。

2026-11-06最新用户暂停（最高优先级）：planning已核对executor用户消息01a1ad01-c6bc-7ff3-a825-445042800b8f“我要暂停一下本项目的用卡，之后再告诉你重提”，及01a1ad02-04a9-7892-8529-ca5fa05fa709“我已经手动停止”。暂停本项目所有新GPU提交、重提和自动GPU接续；FULL SP及C FULL CE虽有历史授权，暂停期间均不得提交，须用户明确恢复。当前b35由executor只读确认用户手停终态、关闭observer并保存partial证据，不重复发送停止命令、不自动恢复。此前模型/数据/参数决定保留，暂停不是Gate失败或PASS。不修改其他项目任务。

2026-11-06，按research-gate-orchestrator执行；同一Gate B executor 01a1a7c4-080e-7c33-be71-085adfff602d，planning 01a1a694-bf18-72c1-b457-800c1c80cf38。

## 授权与范围

planning直接核对executor用户消息01a1acd3-78d4-7202-9e1a-411520b38c20及01a1acd4-9275-7bf2-a815-5436b66ab180：先推进FULL正式训练，全train124619条、1epoch，先做FULL FROB系数比较。当前先在B补此两档比较，完成后交唯一B FINAL_AUDIT；正式C需B验收及独立Gate绑定再执行，不由B擅自提交。该新比较覆盖历史“不补FULL FROB”的限制，仅限本补充；旧b18仍保留中断，不恢复旧任务，不混入新排名。用户随后讨论所有SP/FROB是否需在新batch重做，目前其他五对重做尚未下发，不自行扩展。

## 冻结的最小比较

- FULL全参数，16路DP，每rank mb16、accum1、global256；Nebula星云仅训练，LoopScope星云全部非终态申请合计≤16，重CPU辅助灵境CPU32/128GiB。模型仍指定Phase13只读OSS副本，revision=UNVERIFIED_OSS_COPY；数据仍A接受的a5，tokenizer/split/order及信息边界不变。
- loss=CE+FROB，LR固定新六项比较中FULL所选1e-5。原两档beta精确为0.013247337533401583和0.13247337533401585，s_ref=846.3500939524337；来源b18_full_reg_20261105/package/config.json中的FULL/FROB两workloads。保持原损失与归一公式、K2/window/CPU FP32 master/Adam等，不因卡数/batch线性缩放系数、不重新标定或加入候选。
- 每档fresh初始模型、optimizer、scheduler，同seed1401、同train顺序前8192条；每档3407435监督tokens/4065213有效tokens（独立运行回读应匹配），32次optimizer updates，W1达到peak、余31步cosine到0。两档名义总6814870监督tokens，初末dev和工程开销另计。不得从旧pilot或CE训练checkpoint续跑。
- dev1500/614488监督tokens，主指标仍全部assistant token-weighted CE，原字段分项仅诊断；同FULL/FROB内CE低者选取，平局较小beta。两档共同初始评价可在模型/路径一致时复用，不拿不同预算旧结果混入新排序；不据短程结果宣称长程最优。

## 执行与交付

复用刚完成FULL分布式训练入口、已跑通FROB容量路径及有限LR runner，做必要的配置/成员/归约检查即提交。允许最小FULL-FROB候选runner适配；不重复单卡扫描、CE LR或广泛测试。数值诊断既有限制继续披露；新有效token/正则归约、finite梯度、rank同步、完整checkpoint与dev覆盖必须正确。不读题文/原始token/GPQA/gold，不改A或历史结果。

同一executor提交并复用唯一probe observer（30分钟），真实受理后回job；终态唤醒executor继续，低风险工程fresh修复在既有范围内直接执行，旧失败保留。不得挤占其他项目任务、改optimizer、扩大beta/SP搜索或越界C/D。

两档完成给当前FULL_FROB_RESULT及完整B FINAL_AUDIT（若其他已授权范围仍有待办则如实列出），回planning并保留工具送达回执；资源/覆盖/主CE/选择/局限形成一份聚合即可。planning轻量核对候选身份、同预算、dev排名，阶段末综合审计不重复既有完整检查。
