# Gate B 补充5：FULL SP两档，随后FULL CE正式训练

2026-11-06最新条件恢复：planning直接核对用户消息01a1ad17-54a3-7e21-9576-cf60d451e3c4要求脚本监控expr_13652_Qwen3VL8B_shortv1_sft_native42_r5_20261106024510，结束后继续本项目；随后消息01a1ad17-fbed-7691-9695-8e1a2e7e4918明确失败/停止也继续。executor定位task01a1ad07895ecd83d112355445a986bd，须确认exact名称/ID绑定。恢复条件为该任务已确认终态（成功、失败或用户停止均可）且不再占用资源；查询错误/unknown/取消未确认不触发。唯一B脚本observer只读观察外部依赖，不停止/修改/重提外部任务。触发后唤醒exact B executor核星云LoopScope非终态GPU准入≤16，fresh接续中断FULL FROB两档→FULL SP两档→B交付验收→独立C FULL CE全train124619/1epoch，不需新许可。不恢复旧b35为成功证据，不改参数/预算，等待期间不提交新GPU任务。此条覆盖先前无条件暂停及成功才恢复的解释。

2026-11-06最新用户暂停（最高优先级）：planning已核对executor用户消息01a1ad01-c6bc-7ff3-a825-445042800b8f“我要暂停一下本项目的用卡，之后再告诉你重提”，及01a1ad02-04a9-7892-8529-ca5fa05fa709“我已经手动停止”。暂停本项目所有新GPU提交、重提和自动GPU接续；FULL SP及C FULL CE虽有历史授权，暂停期间均不得提交，须用户明确恢复。当前b35由executor只读确认用户手停终态、关闭observer并保存partial证据，不重复发送停止命令、不自动恢复。此前模型/数据/参数决定保留，暂停不是Gate失败或PASS。不修改其他项目任务。

2026-11-06。planning已直接核对executor用户消息01a1ace0-ae0d-7502-a5b2-9f34e805e6fc：“下一组做新超参下FULL sp两档比较，然后提交full ce全量训练”。结合先前全train124619条/1epoch的明确回答，顺序为当前b35 FULL FROB完成→FULL SP两档→B交付及planning验收→独立Gate C提交FULL CE全量1epoch。不等待LoRA/WINDOW剩余四对，不追加正式SP/FROB组。

## 当前B直接执行

唯一executor仍01a1a7c4-080e-7c33-be71-085adfff602d，planning01a1a694-bf18-72c1-b457-800c1c80cf38，按research-gate-orchestrator及protocol执行。沿补充4同模型/data/seed/损失归一/optimizer/路径/信息/资源边界。当前b35不取消，确认终态释放后串行新FULL SP两档，星云LoopScope非终态GPU合计≤16。

FULL DP16×mb16×accum1/global256，LR1e-5；SP beta=0.029157070459789915和0.2915707045978992，s_ref=846.3500939524337，来源旧b18 FULL SP配置。各候选从同初始Phase13 OSS模型fresh初始化，共同train前8192条/3407435监督tokens/4065213有效tokens，32次更新、W1+cosine31、seed1401。各评完整dev1500/614488监督tokens，按同scope/loss末态token-weighted CE最低选，平局较小beta。保持旧batch32结果独立，不能混入新排名或恢复旧失败任务。

复用已通过FULL分布式训练/SP资源路径及补充4候选runner，做必要配置和候选归约检查即提交；不追加新LR、beta或全套测试。单一probe observer沿用30分钟，真实受理先报job，终态恢复同executor继续。工程失败保留并按既有低风险fresh修复；不读题文/raw/gold/GPQA。两对新FULL正则均完成后给唯一GATE_B_FINAL_AUDIT并可见送达，列清全部证据及剩余非材料性限制，不为了其他四对重跑阻塞交付。正式训练的实现和提交归新C executor。

## 已授权下一步C范围（B尚不能跨Gate执行）

用户已明确仅先FULL+CE、全train124619条1epoch，训练成员不含dev，LR1e-5、16卡×mb16×accum1/global256，正式fresh模型/optimizer/scheduler，不从短pilot续跑。总487次optimizer更新，最后203条保留，不能drop或重复补齐；各rank尾部不等样本需正确全局token归约及collective参与。实际train监督tokens51704065、总tokens61776129以A成品核对。训练日程按正式487步重建，不能沿用32步短日程。具体C合同/入口与尾batch最小检查在B验收后由planning绑定独立C时落实；不再次索取相同全量训练授权。不将这一授权扩大为全部九组或D评测。
