# D4–D6 普通 LoopK2 逐题历史记录可用性

日期：2026-11-03。范围为 control 顶部追加的本地定向查找；未 SSH、云读取、下载、重推理或修改既有文件。本次不是仅据 raw 不在本地推断预测缺失，而是单独检查紧凑预测、正确性表、日志、归档和 Git 路径历史。

## 当前结论

相关本地入口未发现能把 D4/D5/D6 普通 LoopK2 的 448 个 identity 逐一关联到 S2 字母/正确性的历史实体。已找到三个真实历史预测输出路径和相应 closure/代码/验收记录，可作为最小远端只读取证入口。远端文件当前是否仍存在未核实。

因此此时无法列“当前对、历史错”的具体题目或对应历史原文，也不能把当前共同426中的230正确减历史全448中的226正确称为改对4题。即使分母相同，净差仍是改对数减改错数；这里还存在22题分母差异。

## 实际检查的本地入口

- `资产/报告/phase11/gpqa-results-inventory-20261022T103636/`：D4-8192-S2-S1-S0.json、D5-GPQA-only.json、D6-fresh12.json 为 cell/contrast 聚合。ZIP实际14个成员与这些聚合及平台状态一致，无逐题预测成员。
- `.planning/phase11/portable_results_20261021/`：manifest明确 `not_a_raw_archive=true`。本次重新读取 d4/d5/d6 CSV 表头和行数：D4 cells18/contrasts44；D5 cells42/contrasts30/reproduction42；D6 cells12/primary4/auxiliary10/cross_prompt5/length6。wrong_to_right、right_to_wrong、prediction_same_count 是聚合数，不附 identity 列表。
- 对 `.planning/phase11` 与 `资产/报告/phase11` 内路径匹配 d4/d5/d6、GPQA inventory、portable_results 的166个JSON递归检查：没有“identity/canonical_index/sample_id”与“prediction/predicted_label/correct/is_correct/S2/s2”同记录的逐题预测实体命中。对 D4–D6 元数据再次搜 prediction_index/predicted_label/changed identities/正确索引，命中的是核验脚本而非保存的逐题数组。
- `.planning/phase11/gate_d5_raw_prediction_closure_20261015.json`、`gate_d5_planning_verification_20261015.json`：确有远端predictions读取验收与逐题一致性计数，后者 `prediction_readback` 是摘要，不包含102796条实体。
- `.planning/phase11/gate_d6_s2_closure_receipt.json`：5376条/12 cell预测封存回执与exact路径，不包含预测行。
- `资产/报告/phase11/gate-d13-gpqa-output-review-20261022T110000/source/historical-inventory/`：读取本地来源盘点、local_evidence_availability和referenced_archive_paths。该2026-10-22盘点只作索引，本次另做上述当前检查。
- D13的`scoring/scored-rows.jsonl`确有逐题数据，直接计数只含D9/D11/D12各native/current_t_k2_l05/fixed_t0_k3_l09共9×448；没有D4–D6或普通Loop组，不能替代。
- Git只读 `git log --all --format= --name-only -- .planning/phase11` 路径历史：prediction/scored/correctness/per-item名称只命中D5 closure回执，未找到删除的预测JSONL路径。没有切换checkout或恢复文件。

## 已知远端精确入口（未访问）

共同前缀：`/hpc2hdd/home/xhuang225/workspaces/training_free_looped_transformers_loopscope/`

|阶段|紧凑逐题预测入口|目标组及绑定|
|---|---|---|
|D4|`artifacts/phase11-gate-d4-final-20261013T141800Z/analysis/predictions.jsonl`|`cell_id=gpqa_main-q4-w15-18-k2-loop`；每行identity、canonical_index、S2/S1/S0、end_reason。路径由final analysis的output_dir加实际producer `analyze_phase11_gpqa_8192.py:142`直接确定。|
|D5|`artifacts/phase11-gate-d5-20261014T031414Z/closure-attempt1/predictions.jsonl`|只提取`p11-instruct-gpqa`普通LoopK2的repeat1/repeat2；exact字段以closure/文件实际schema为准，不取其他基准。路径由raw_prediction_closure回执给出。|
|D6|`artifacts/phase11-gate-d6-20261015T033000Z/closure/predictions.jsonl`|`cell_key=cot_loop_k2`；代码`analyze_phase11_d6.py:126`写identity/canonical_index、S2解析字段、seed/end_reason。路径由s2_closure_receipt直接给出。|

配套历史gold/选项排列核验入口：`inputs/phase11-gate-a-20261008T094044Z/gpqa_main-prepared/sealed/gpqa_main-gold.jsonl`；输入选项：同父目录`gpqa_main-pool.json`。不得仅凭同448序号直接拼接，须核对identity与choice_labels/option_source_indices。

D4若需原文，`.planning/phase11/gate_d5_reference_binding.json` 的 `families/p11-instruct-gpqa/refs/gpqa_main-q4-w15-18-k2-loop/roots` 直接列79个原始分片根，起始是`runs/phase11-gate-d4-20261012T083857Z-full-p4-b000-child1`，末尾是`runs/phase11-gate-d4-long-20261013T023035Z/formal-t05-w04`。无需猜路径或全盘搜索。D6 closure的cells/root可用于同样定向定位。此处不宣称这些远端实体当前已回读。

## 最小补证需求

若后续授权远端只读取证，先取一个历史普通LoopK2组的448行紧凑预测（优先D4 final或D6 cot_loop_k2）及对应identity/选项排列侧车即可，不需GPU，也不必先下载所有raw。先确认448唯一identity、S2解析口径和全448正确226能复现，再与当前冻结426交集关联，输出四格翻转及另外22题覆盖差异。D5重复运行可后续按相同方式核对，不能仅凭聚合226把不同运行视为逐题相同。

确定翻转identity之后，仅提取这些题目的历史生成文本和当前已有raw，用于展示具体改答/格式/截断情况。没有原文时可以报告字母和正确性翻转，但不能编造推理变化。当前授权不含上述远端操作，本次未执行。
