# 第13-2阶段-Gate E-LoopScope-四基准十八配置推理评测

2026-12-03 北京时间 00:56 交接。执行记录从[原线程](codex://threads/01a1e770-1fbf-7452-9325-636ddff46680)转至[接手线程](codex://threads/01a237ac-ff78-7750-9e06-ecca9c9b6d4e)。原 Gate E 已由规划线程裁决 PASS。Qwen3.5-4B 两窗各 18 组、每组 2,143 题，共 77,148 个唯一配对，已经封存、评分和回算。[规划终审](../../loopscope_phase13_2_final_audit.md)

## 在跑的扩展评测

以下四张灵境单均已按回执中的后台作业号独立查到 RUNNING。配置写作每卡 worker 数 × 每个 worker 同推题数。每次补题沿用对应包的题单、生成设置、窗口和旧预测来源。

| 模型 | 灵境任务 | 范围 | 目标配对 | 接手时进度 |
|---|---|---|---:|---|
| Qwen3.5-9B | [5167767](https://aispace.alibaba-inc.com/#/train/traintask/detail/5167767) | [15,19)，Native、普通 Loop K2/K3、16 组 SFA | 40,717 | 8×H20，3 个 worker/卡续推 |
| Qwen3.5-9B | [5168971](https://aispace.alibaba-inc.com/#/train/traintask/detail/5168971) | [13,17)，同一套 19 组 | 40,717 | 8×H20，测速选出 4×2，已进入正式续推 |
| Qwen3.5-4B | [5169121](https://aispace.alibaba-inc.com/#/train/traintask/detail/5169121) | [18,22)、[17,21)、[11,15)、[10,14)，每窗普通 Loop K2/K3 | 17,144 | 8×A100，已按 4×8 续推。总控 00:53 的落盘快照为 5,702 条。重复星云任务 01a237458b38870140a9f2214d3f95af 已由用户停止 |
| Qwen3-4B-Instruct-2507 | [5169149](https://aispace.alibaba-inc.com/#/train/traintask/detail/5169149) | [12,16)、[21,25)、[20,24)、[13,17)，每窗普通 Loop K2/K3 | 17,304 | 8×H20，按历史采样口径每题使用种子 20261104。短测 8×2 最快，已发现长题复测记录，全量配置待回读。同实验星云任务 01a23744d10dcbae29da459e4b78a469 已失败 |

## 尚待闭合的结果

- **Qwen3-4B，22 组消融。** 灵境 5166493 为 FAILED，原星云单 01a22e07781f2ceddc695e14486bbed4 为 killed。主进程记录 worker 17 退出；其 failure.json 指向 GPQA、LoopK2 第 417 号记录写 Jindo 临时文件时发生 Errno 5。已有星云来源的 5 组封存评分（10,815 条），全单目标 47,586 条。后续先核对原星云及灵境可复用记录和同范围续单，再确定缺项。5169149 的四窗普通 Loop 仅用于另一组对照，不能抵作这张单的交付。[已封存清单](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/q3_sfa_window_ablation/20261201035535/seal.json)
- **Qwen3-4B，优选窗 [18,22)。** 灵境 5135619 已 COMPLETED。当前项目评分表的 30 组与补充表的 3 组合并去重得到 33/39，余 6 组待核对正式分数。[原表](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/qwen4b_w18_39/5135619/comparison.csv) · [补充表](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/qwen4b_w18_39/5135619_addendum_20261201/wide.csv)
- **Qwen3.5-4B，四窗各 5 组 SFA。** 灵境 5160746 已 COMPLETED。当前本地汇总有 7/20 组，余 13 组待核对正式分数，随后可与 5169121 的同窗普通 Loop 对照。[已有成绩](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/q35_sfa_window_ablation/5160746/summary.csv)
- **Gemma-4-12B-it，[19,23)。** 原线程已验收 7 组共 15,001 条生成记录。项目内找到 5 组正式汇总，精确 SVD K3 和历史 B 两组评分待闭合。同模型 [18,22) 及 Gemma E4B [17,21) 七组报告已落盘。[五组汇总](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gemma4_extension/12b/gate_e_w19_23/five_complete/main.csv)
- **Llama-3.2-3B-Instruct。** 两窗各 19 组的四基准结果及补测归入已有看板。MMLU 5-shot 后续任务 5161158 已有两窗共 38 行、每行 13,614 题的评分汇总。较早的失败单 5160971 和 5160860 保留为历史；若引用完整 14,042 题成绩，先核对另批 428 题的分母并按题数合并。[后续汇总](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/llama32_3b_instruct/mmlu5_5161158/summary.csv)

交接使用现有成绩与平台状态。后续优先核对已封存结果；需要大规模重读原始预测或重新评分时，先说明范围与预计用时。各模型分母分别沿用冻结题单。更新看板时保留卡型、种子、旧结果复用来源与生成预算。[四基准实验看板](/Users/singularity/Desktop/tflt_digai/资产/报告/四基准实验看板/index.html)

## 监控交接

本目录的 [monitor-config.json](monitor-config.json) 指向接手线程及四份灵境回执。[check.py](check.py) 每五分钟只读查询调度状态；云任务异常或连续三次查询失败时向接手线程投递，正常完成后静默，产物另行验收。已验证新监控持锁并成功查询全部四单；真实告警投递待事件发生后验证。旧线程仍在轮询已终止星云单的脚本，其既有告警均已 ACK；新监控通过实查后已关闭旧进程并核实文件锁已释放。
