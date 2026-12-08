# GPQA FULL 448：采集验收与评分交接

2026-11-03。规划决定：GPQA_FULL_FINAL PASS（采集交付，不是准确率验收）。
直接读FINAL、summary和终态快照；独立遍历2688条索引，确认identity/arm唯一、六组各448且成员完全相同、所有raw路径存在、gold标志全false；复算来源768+1865+55及2480成功/188无终答/20多终答，从三个来源各抽读1条raw核身份。复用执行方全量input/cache/diagnostic/runtime核验，不重复推理。job4445874 COMPLETED；新增60.02 GPUh为分配时长估计，含失败尝试；模型UNVERIFIED_OSS_COPY限制保持。C本追加采集权限关闭，聊天保留。

绑定原D评分执行线程：01a19d74-98b1-7f32-bc54-2f664cfa234f。
按照 [$research-gate-orchestrator](/Users/singularity/.codex/skills/research-gate-orchestrator/SKILL.md) 的协作约定执行；实际读取skill及终态protocol。
授权仅本地CPU完成全448×6明确最终选择解析、评分和报告。唯一当前结果口径与LogiQA/BBH统一，不在本报告并列S2、harness或最后字母成绩。

1. 读取原控制、明确最终选择v1及本交接。以gpqa_full/expand_20261103T024500Z/final_verification/blind_extractions.jsonl作完整raw入口，核2688身份/原索引映射。
2. 复用gpqa_partial_parse/20261103_snapshot已验收2633条sealed预测，核对应raw一致；只补55条预测。先隐藏gold按既定最终选择规则解析/复核，无法确定保留U，不按截断一刀切，也不把推理中的候选当最终选择。新增预测保存后再gold join；旧结果已见，披露事后性质，不声称全新盲实验。确有旧预测误读时另存更正与证据，不覆盖旧版本。
3. 使用既有exact448 gold/原shuffle20261008映射，逐项核identity/选项。六组固定N448，输出C/W/U、C/N及[C/N,(C+U)/N]；未决保留分母，上下界不是CI。配对描述C2-Loop、A-Loop、A-C2、B-Loop、B-C2、B-BMN，提供gain/loss及3×3状态表。不新增显著性family，不把全448替换首轮128加入原15项。
4. 明确全448是开发扩展、含复用768；旧2633快照及共同426报告原样保留。报告与426变化来自补齐22题，不能冒称新独立验证。提供更新Notion可用的单口径全448表，但由规划验收后更新Notion。
5. 新证据.planning/phase13/gpqa_full_score/<fresh>/，中文报告外层资产/报告/phase13/gpqa_full_score_<fresh>/。最小核验成员、预测继承、映射和计数即可；无GPU、云调度、SSH、重跑、改原parser/raw、push或无关文件修改权限。

完成一次GPQA_FULL_SCORE_FINAL回规划01a19b71-a6dc-7bb1-aaba-c3e385861a4c并确认送达。禁止自行开下一Gate。交付阻塞则给具体缺失事实。敏捷预算：一次定向CPU核验，不重复历史全审。
