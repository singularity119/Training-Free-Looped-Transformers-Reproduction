# A_QWEN_ALIGNMENT 验收入口

Executor=01a1774f-378d-71b2-94bf-2e20e43cd776；planning=01a1774a-a09f-7100-834a-6aa8a756f91d。
起点loopscope@d18fe97694f232ffc0aa8589ca4829bb6c6f2e51；本轮仅准备修订，旧followup PASS及C/D不变。

三项决定性事实：

1. 报告v1已定位：AIME30题×64、平均accuracy；Super5-shot CoT仅§3.3 Base。Auto/Zebra/LCB/Super的n保持NOT_REPORTED，不能默认1。最多8次是CodeForces/Elo语境，官方CodeElo佐证，不能套LCB。证据gate_a_qwen_alignment_report_facts.md及新root/report_evidence/paper_facts.json。
2. Super作者五例确含CoT且与26529题零重叠；新数据逐题物化作者原生5-shot，原identity/题文/选项/顺序完全保留。AIME只展开1920计划身份，无预测。Qwen同五例/精确模板/roles仍UNVERIFIED，作者single packed user/ Base plain两路径明确。证据gate_a_qwen_alignment_supergpqa.md、package/preparation_check.json及机器generation proposal。
3. 新fresh OSS delta10对象、180721106字节，10上传/2下载exit0，10文件完整成员和字节直接相等；回读核26529 Super和1920 AIME身份/64覆盖、unknown n=null。旧inputs仅Super被overlay替换，旧包与所有scorers只读保留。真实oss_commands和oss_readback_verification在新数据root。

新数据root：/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_qwen_alignment_20261027T065936Z/。
新URI：oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_qwen_alignment_20261027T065936Z/。
中文紧凑对齐表：外层资产/报告/phase12/gate_a_qwen_alignment_20261027T065936Z/QWEN_ALIGNMENT_REPORT.md。
机器配置configs/loopscope/phase12_qwen_alignment_proposal.json；runbook docs/phase12_qwen_alignment.md。

最小CPU：3 targeted unittest与prepare CLI help exit0，完整物化prepare及直接回读验证exit0；git staged diff check见terminal/Git证据。只检查实改prompt/展开身份，未重审旧数据或跑全仓测试。

报告§4.6 temperature/top_p/top_k/presence及32768/AIME38912仅作为有scope的reference，effective_sampling_parameters=null，不能自动移植Super Base或改当前C。模型/候选/评分/资源/seed不变，无推理/GPU/调度/HPC/browser/私有gold读取，无未知代码或权重下载，无push/归档/跨Gate。共享旧dirty及本轮期间外部新增D14 launcher/test dirty原样保留，不纳入本commit。唯一终态由exact executor送planning并保留确认。
