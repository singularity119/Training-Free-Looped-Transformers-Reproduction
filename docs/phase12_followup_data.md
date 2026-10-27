# Phase12：五基准准备包消费

本包是 Gate A FOLLOWUP 数据与评分准备，不授权推理。原三基准 C/D 合同与当前运行不变；新五基准没有继承原面板、8192/greedy、采样次数、资源或统计family。

## 发布范围

固定父 URI：

```text
oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_followup_20261027T045509Z/
```

| 主数据文件 | 完整准备范围 | 记录数 |
|---|---|---:|
| inference/autologi.jsonl | 作者英文1575、中文883；两配置独立task |2458|
| inference/aime2025.jsonl | AIME2025-I和II各15；无其他年份 |30|
| inference/zebralogic.jsonl | 作者grid_mode/test；25种尺寸各40 |1000|
| inference/livecodebench.jsonl | 官方HF config v5/test5完整；非累计release_v5 |167|
| inference/supergpqa.jsonl | 作者SuperGPQA-all；不是GPQA/Diamond |26529|

共30184条主包记录；不能因此把不同语言、不同任务或benchmark混为独立同分布总分母。`auxiliary/zebralogic_mc/` 的3259条mc表示是独立辅助资产，不并入主包分母，也不授权两配置同时推理。

只下载当前被授权的推理prefix；不要递归拉取父prefix：

```bash
ossutil cp oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_followup_20261027T045509Z/inference/ ./phase12_followup_inputs/ -r --endpoint oss-cn-zhangjiakou.aliyuncs.com --retry-times 0 --connect-timeout 5 --read-timeout 30
```

`inference/metadata.json` 列出五套文件、每task数量、示例与来源metadata。各套 `*_examples.jsonl` 分清：AutoLogi逐题格式样例、LCB同题公开sample tests、Zebra原生solved demo、SuperGPQA未选择的5-shot参考，以及AIME空示例。不要把所有examples再次prepend到已渲染的user_message。

模型输入必须保留现成role内容：通常是user_message；LCB还提供作者system_message。后续Gate按实际模型原生chat模板绑定这些role，不把LCB system丢掉、不套Thinking模板、不自动裁剪原题或示例。当前没有tokenizer/input_ids或生成配置冻结。

`scoring/` 包含每套独立scoring JSONL及 `<suite>_assets/` 作者源码/最小依赖/执行规格/自造验证样例。全部gold、验证程序、Zebra完整solution、LCB私有测试仅评分侧。不得把raw或scoring复制给推理worker。独立辅助包也分别有inference/scoring子prefix。

## 身份与来源边界

每行保留identity、原生source_id、source_index、split/config及原序；全部派生文件不排序、不去重。AutoLogi identity按语言分命名空间；原lang原样保留，normalized_language解释英文文件误标。SuperGPQA保留原生UUID，其Hub train就是作者完整评测发行，不是训练授权。

LCB `v5`只指test5的167题，实际日期2024-09-22至2025-01-04；3个9月22成员保留。严格[2024-10-01,2025-02-01)164成员只作参考。累计release_v5的880题不在本包。标记 `REPORT_MEMBERSHIP_NOT_CONFIRMED`，不能声称精确复现Qwen报告的日期窗与数字。Zebra grid1000也不因本次选择就自动与报告精确同集；4B原版与Instruct2507继续区分。

固定revision、许可证声明与缺口、官方配置和原生prompt/scorer出处在 `inference/source_metadata/*.json`。来源license未声明或相互不一致会如实记录，不以第三方目录推断。

## CPU验证与重建

原始源/源产物位于外层 `资产/数据/phase12/gate_a_followup_20261027T045509Z/`，代码仓库不保存数据或大日志。

```bash
PYTHONPATH=src python3 scripts/loopscope/phase12_followup_prepare.py assemble --source-root /absolute/source-root --output-root /absolute/fresh-package
PYTHONPATH=src python3 scripts/loopscope/phase12_followup_prepare.py verify --package-root /absolute/complete-oss-readback --reference-root /absolute/fresh-package
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_phase12_followup*.py' -v
```

各套source adapter为 `phase12_followup_logic.py`、`phase12_followup_knowledge.py`、`phase12_followup_livecodebench.py`；固定raw成员名和源接口见对应 `.planning/phase12/gate_a_followup_*.md`。准备器不覆盖已有输出；重建须fresh路径。

验证读取全部membership、唯一identity、input/scoring顺序、字段隔离，OSS回读按分块完整比较实际字节，不生成摘要值。机器证据在资产root，包括源audit/consumption check、最终assembly、oss_commands与readback verification。原始失败尝试和草稿包保留，不替换为成功工件。

## 评分准备状态

AutoLogi采用作者合法格式与约束全部满足的语义；不与单个答案字符串比较。数据中的验证程序未在宿主执行，须后续隔离runtime验证。Zebra主指标是完整grid全对，cell accuracy为辅助；保留作者JSON提取和cell归一化提案，不能偷偷改为best-of-n。

AIME整数exact-match提案有合成证据，但不是OpenCompass当前含LLM judge的cascade评分复现；SuperGPQA保留作者原生评分参考，忠实全文fallback还是严格最终承诺解析仍需未来冻结。LCB代码提取和资产结构已静态/合成核实，官方完整代码执行与私有测试解码未在宿主运行；reliability_guard不是sandbox。

正式评分前仍需确定相应parser/失败口径、隔离镜像和依赖、timeout/resource实测；正式推理前另需模型、面板、prompt、预算、采样与统计合同。数据准备完成不表示这些下游准入已通过。
