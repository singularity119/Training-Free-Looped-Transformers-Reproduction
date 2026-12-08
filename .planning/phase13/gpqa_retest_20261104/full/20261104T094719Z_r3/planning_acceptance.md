# Gate F planning acceptance

2026-11-06（北京时间） · **PASS — ACQUISITION_ONLY**

执行聊天：`01a1a5b4-5753-7d22-b9a4-3595933fa33e`；规划聊天：`01a19b71-a6dc-7bb1-aaba-c3e385861a4c`。
接收回执已写`planning_received.json`，仅确认终态投递；本文件为正式验收决定。

## 验收对象及证据

任务5026023/job4451506，formal4，运行根20261104T094719Z_r3。已回读平台COMPLETED终态、执行方`final_audit.json`/`audit_execution.json`及`audit_raw.py`。采集目标完整达成，未发现影响本Gate接受的材料性矛盾。

规划独立轻量检查见`planning_verification.json`：

- 独立核计canonical_local_index全部8064唯一(group,source_index)，18组各448、同一identity集合；核所有本地raw文件存在且非空，并与每组实际records集合、原canonical索引一一对应，无额外/缺失/重复文件。
- 逐组重读coverage/group_complete：448有效，missing/invalid/duplicates均0；独立汇总截断462、EOS7602。截断保留原分母，不作采集缺陷，不授权重生成。
- 每组抽查一条raw，共18条，兼顾EOS和截断，核身份、真实prompt/token投影、8192/EOS终止、prefill/decode/cache、层调用倍数和残差runtime路由。复用执行方8064条完整逐条审计及exit0记录，没有重复跑27.78GB全量审计，也未读取gold或提取答案。
- 独立回读96份worker环境及对应完成回执：两批各48worker，每卡6独立batch1；Torch2.3.1+cu121、Transformers4.51.3、BF16、SDPA、A100-SXM4-80GB与模型来源字段一致。第一批各worker56条，第二批112条。
- 直接核对两批完成标记及远端对象时间：wave1封存2026-11-05 04:19:50，wave2首次环境回执04:33:11，先六组后十二组成立。全局状态RAW_COMPLETE_8064。
- 当前protected wrapper/config/strategies/cache直接diff为空，tracked历史dirty五文件保留。实际审阅源码是loopscope@014cb577加package中部署增量，不冒称已commit/push。
- 监控state.active=false，实际独占锁可获取并释放，终态后监控已停止。

## 已接受边界

旧OSS checkpoint由用户明确指定，model/tokenizer revision仍为UNVERIFIED_OSS_COPY；不得将本次PASS解释为精确HF revision证明。用户明确授权跳过独立预检、使用8A100×6worker；本次实际全量运行支持该配置在本面板完成，不外推其他模型或输入的显存安全。

三次无raw工程失败分别修复rank协调、Unicode JSONL读取和共享pyc；8064条全部来自formal4，不混失败attempt输出。失败OSS根按用户要求清理，本地失败证据保留，成功根与模型保留。正式成功attempt未见OOM/worker失败；环境安装成功不单独视为推理证明，实际raw及运行证据已闭合。

平台北京时间2026-11-04 17:55:32至2026-11-06 00:52:17，成功任务247.57申请GPU小时，含失败合计250.57；为平台起止×8估计，不是账单。17,404文件、27,777,803,404字节完整回读由执行方下载回执支持。每worker显存峰值不冒称单卡六worker同时峰值。

## 关闭与下一步

Gate F采集责任关闭，保留执行聊天及成功产物，无额外采集、补跑或模型操作授权。当前无答案提取、gold关联、ACC或排名结果；下一评分Gate须另行明确授权，保持18×448及462截断的固定分母，先封存预测再关联gold。此次为采集Gate验收，不是全Phase科学结论。
