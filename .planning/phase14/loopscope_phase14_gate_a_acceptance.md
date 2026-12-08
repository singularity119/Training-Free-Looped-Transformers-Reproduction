# Gate A 规划验收

2026-11-05（Asia/Shanghai）。

```text
GATE_A_AUDIT_DECISION
Decision=PASS
Planning=01a1a694-bf18-72c1-b457-800c1c80cf38
Audited_executor=01a1a6b2-475f-7731-a005-b285732e5e9d
Audited_run=a5_jinja_20261104T165600Z
Task=5026873
Job=4452343
Platform_status=COMPLETED
Executor_disposition=CLOSED_RETAIN_VISIBLE
Current_requested_CPU=0
Next_gate=B_LOCKED_NOT_AUTHORIZED
Phase_continuation_authorized=no
```

Gate A 的固定来源处理、过滤与划分、监督mask/长度/预算统计、远端持久化及独立回读已达到原合同验收条件。未发现需要返修的材料性问题；不扩大检查范围，不重跑数据或已完成的工程测试。此次PASS仅验收数据准备，不等于答案质量、GPQA等难性、训练有效性或正式训练配置批准。

## 验收对象与证据

- 执行包：[GATE_A_FINAL_AUDIT.json](gate_a/a5_jinja_20261104T165600Z/GATE_A_FINAL_AUDIT.json)；原执行报告：[结果报告](../../../资产/报告/phase14/gate_a_a5_jinja_20261104T165600Z/结果报告.md)。
- 源：MegaScience/MegaScience revision `8df5586005374acba25aecc4f5469ce30fec605c`，`data/train-00000-of-00001.parquet`。a5以manifest固定身份及1,878,947,811字节复用a4原始Parquet，并重新全量inspect。
- Tokenizer：Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`；实际Qwen2TokenizerFast，原生chat template，`truncation=false`。三份配置/来源/实际tokenizer证据一致。
- 代码：`loopscope`，HEAD `014cb577e387fde976bf9b649d066f3577686c9b`加指定dirty文件；真实执行版本位于 `gate_a/a5_jinja_20261104T165600Z/package/code/`。不是纯HEAD复现声明，无新commit/push。
- 成品根：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase14/data/a5_jinja_20261104T165600Z/`；对应Jindo根 `/jindofs_temp/users/557030/tflt/phase14/data/a5_jinja_20261104T165600Z/`。

## 规划直接复核的三项事实

1. **固定来源与计数。** 回读 `final_readback/source_manifest.json`、`source_reuse.json`、`tokenizer_evidence.json`、配置及inspect聚合；物理/化学/生物原始41,410/32,150/52,850，共126,410，均为textbook_reasoning。源版本和复用对象一致，未把未标注行补入目标学科。
2. **过滤、划分与预算守恒。** 直接读取producer的 `summary.json` 和独立 `verification.json`，由planning短脚本重新计算互斥过滤、长度视图、分层dev、train/dev条数与两类token加和、32M最短完整前缀和overshoot；逐项成立，producer/verifier关键聚合完全一致。只消费聚合，无真实题文或gold读取。
3. **持久化回读与资源闭合。** `complete.json` 的exit=0及independent_verifier_process=true，与单独 `verify_command.json` 的 `--from-persisted-output` / exit=0和VERIFIED结果一致；inspect/build/tokenizer预检也均exit=0。平台记录job4452343于01:06:02–01:11:01 COMPLETED，实际cgroup 32CPU/128GiB、0GPU。active账本为零活动作业/零CPU，completion事件已ack、watch active=false，planning一次ps确认PID97803不存在。锁释放由executor报告，不冒称planning独立锁验证。

规划不重新处理原始数据、不重复全套测试，也不将执行方64条重分词扩大解释为全量重分词。

| 数据阶段 | 条数 |
|---|---:|
| 原始源 | 1,253,230 |
| 显式理化生 | 126,410 |
| 目标学科reference缺失排除 | 44 |
| 内部精确题干重复排除 | 246 |
| Main448机械命中排除 | 0 |
| 完整候选 | 126,120 |
| 8,192长度视图 | 126,119 |
| train / dev | 124,619 / 1,500 |
| 约32M监督token候选前缀 | 77,205 |

全源过滤守恒：1,253,230 = 602,105缺subject + 524,715非目标subject + 44缺reference + 246重复 + 126,120候选。193个多解答重复组按冻结最小源行号规则保留；不推断保留答案质量更优。

独立回读覆盖1,253,230源identity，126,120条全部mask/结构检查；规范化重复、train/dev规范化题干交集、Main448机械remaining均0。确定性首末各32条共64条重分词一致。

8,192视图总tokens为62,510,764、监督tokens为52,318,553；train/dev加和一致。32M候选前缀为32,000,636监督tokens及38,230,412总tokens，超出636小于末条745，删除末条即不足目标；未循环凑数。完整126,120条均保留，其中唯一16,712-token样本未进入8,192或16,384视图。

## 接受的局限与后续边界

- a5 manifest的 `download_endpoint_evidence` 指向未使用的默认路径；实际源复用由source_reuse及a4完成字节/路径证据闭合。执行方将实际网络事件定位为a4 `bootstrap/network_events.jsonl`，报告称hf-mirror.com完成传输；planning未独立核实该域名，不把它列作已独立验证事实。此定位字段缺陷不改变源身份、数据或下阶段可用性，无需改封存产物或返工。
- 仅Main448机械精确/完整题干包含排重；不证明语义、改写、翻译零污染，不作答案质量或GPQA等难声明。没有教材/题目族隔离；重分词只覆盖64条，完整mask/结构检查覆盖全候选。
- 8,192/1,500已形成可复用数据视图；32M只是预算候选。正式训练长度、预算/seed、GPU平台/额度和B的运行时预检需后续明确授权与冻结，不由本PASS推定。
- Gate A executor权限关闭并保留聊天可见，监控不重启、任务不重提。B/C/D保持LOCKED；当前用户授权“先Gate A数据准备”已完成，本阶段整体尚未完成。

验收决定须回传exact executor并保留可见工具送达确认；控制入口为 [Phase14 control](loopscope_phase14_control.md)。
