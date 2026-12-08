# SFA首轮历史逐题对照核验

历史输入一致性检查：通过（仅技术核验，不是规划Gate PASS）

|bench|N|历史配置数|逐条raw核验数|评分口径|评测token上限|
|---|---:|---:|---:|---|---:|
|gpqa|448|18|8064|exact_final_line_v1|8192|
|mmlupro|1203|18|21654|exact_final_line_v1|2048|
|logiqa|256|18|4608|semantic_final_choice_v1|8192|
|bbh|256|18|4608|semantic_final_choice_v1|8192|

每个历史配置身份集合与本bench Native逐题相同，无重复。对每条raw与Native直接比较题ID/source_index、实际选项字段、完整prompt/user_message和input_token_ids；检查原生成8192、greedy、无gold加载。详细字段、配置和异常见history_audit.json。

reference_predictions.jsonl仅含Native、LoopK2及两种policy各λ=.1/.5/.9的8组历史预测，不含gold或outcome；实际评分接口history_predictions.jsonl含历史outcome、不含gold。current_t .5明确映射C2；两种λ=1均没有同强度SVD，记NA。SFA m1和m2均使用同一相应SVD对照。

模型来源仍为历史UNVERIFIED_OSS_COPY；本核验确认记录一致，不能升级为权重来源已验证。新SFA输入尚需与这些历史Native原文及token IDs逐题直接比较。

未重新评分历史、未读新输出gold、未采集推理、未修改历史工件。

## 评分入口索引

- history_predictions.jsonl：17,304条，只包含Native、LoopK2及六个K2 SVD对照；bench使用GPQA/MMLU-Pro/LogiQA/BBH，含prediction、outcome、raw_path，不复制gold。
- native_inputs.jsonl：2,163条，含bench、identity、raw_path、options、labels、task、source_index；LogiQA实际选项取冻结panel，BBH布尔标签保留True/False。
- MMLU历史解码器：资产/报告/phase13/mmlupro_B_2048_all18_20261116/decoder.py；使用资产/数据/phase12/gate_b_20261026T1040Z/tokenizer/tokenizer.json，decode(skip_special_tokens=False)。
- 本次全量历史读取已完成38,934条（18组）；后续复用仅需上述8组索引，无需再次全量审核其它历史组。
