# 已有640×6输出事后重评分

来源：phase13 control顶部用户明确重评分授权，executor01a19d74-98b1-7f32-bc54-2f664cfa234f。原严格结果保持；不涉及C的GPQA448扩展。

按以下优先顺序，只复用已固定诊断/人工记录，不新增提取规则、不按gold挑答案：
1. 原status ok/unique_valid且为规范option/literal/GPQA标签的1605条照用。依授权保留其中原本接受的13条truncated，不回溯剔除。
2. 原ok/kind=text的9条，使用既有scan的公开选项映射结果；须未截断、candidate_values恰1且unknown_payload_count=0。自动来源单列。
3. 原失败中2145条机械规则完成候选照用，错误候选同样保留计错；不把342条已知错误排除。
4. 15条已人工无gold确认的日期题非标准终答照用，仅取原manual_eos_review中stratum=date_understanding、review_status=explicit_nonstandard_final条目，不重新人工裁决。
5. 剩余66条未决：35截断无支持终答、3截断中途候选、12未完成终答、6真冲突、10其他未确定。保持详细分类，不猜答案；不称基础设施无效。

自动规则单独结果使用1–3，15条人工识别在该视图为未决。两个视图均保留全N，主点估计C/N，已解析错误W、未决U独列；上下界[C/N,(C+U)/N]只表示对未决任意赋正确性的可识别范围，不是置信区间/新生成预测，也不把已知错误当未决。

GPQA128、LogiQA256、BBH四任务各64；BBH等任务macro主、micro附列，本面板等量所以数值相同。不池化三基准ACC。严格ACC、主重评分、自动单独ACC同表。

原15比较一个Holm family，GPQA/LogiQA exact McNemar；BBH四任务内配对swap100000 seed20261103加一；配对percentile bootstrap10000 seed20261102，每比较重置PCG64，task顺序不变。主视图和自动视图分别列结果与各自15-family（自动为敏感性附表，不联合宣称新的确认性发现）。未决点估计按0，另列每个对比的未决最坏方向范围[(Ct-Cr-Ur)/N,(Ct+Ut-Cr)/N]，BBH按task宏平均。Loop-Native仅描述。

全部为看过结果后的敏感性分析，不是预注册新主结果。gold用既有exact gold_mapping；先建完整预测来源，再关联gold。全部脚本和证据仅本目录，输出仅外层rescore_20261103_existing目录；无原parser/sealed/代码/报告修改，无GPU/网络/重推理。
