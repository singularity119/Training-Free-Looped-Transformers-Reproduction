# FORMAT_DIAGNOSIS_FINAL

Executor `01a19d74-98b1-7f32-bc54-2f664cfa234f` → planning `01a19b71-a6dc-7bb1-aaba-c3e385861a4c`。
Result: 追加格式诊断完成，待规划验收。不是新Gate，不更改D/Phase13已完成状态。

授权：control顶部2026-11-03追加，exact原D绑定；已读取并按research-gate-orchestrator执行。仅新建本目录及外层报告目录。起止branch loopscope，commit均`3c665b80b5b0da7917336934f608d5b1939a0ab8`；无新commit/push。5项历史tracked dirty路径未动，历史untracked保留。

## 结论和边界

全3840 sealed/raw扫描，2226严格失败：2160完成输出有明确非标准格式答案（2145固定机械规则+15无gold人工补充识别）；35截断未检测到支持终答；3截断前有候选但继续推理；12未截断却未完成终答；6真实冲突；10未确定。全部计数按benchmark/arm及stratum可追踪。

LogiQA明确要求Answer: (X)，1508失败的全部Answer payload是裸字母，另4是句点/选项文本。因此模型确实违反精确格式，同时严格提取不代表语义能力。BBH实际prompt只有3-shot示例，无明文exact末行命令；parser对emoji/markdown/marker覆盖过窄。48 ambiguous_final中37显式标签规范化后相同、2真冲突、9未确定；不一律取最后答案。GPQA还存在大量真实预算截断/改答。

先保存RULES.md、scan.json和无gold复核，再另步读既有gold_mapping。仅核对2145机械识别且未截断候选：1803匹配/342不匹配（GPQA12/28、LogiQA1194/1512、BBH597/605）。这不是新全基准准确率或方法比较。15人工新增、3截断候选及未确定不评分。分析者历史GateD已见gold，不冒称完全盲评。格式可识别不保证推理自洽，两个同标签日期输出仍质疑题目年份，报告披露。

另有9条原status成功但kind=text未映射规范option（BBH）：不在2226失败分母内，单列不改原计数。6真冲突全截断：5反复改答、1字母/日期文本矛盾。未确定的9日期项含4条demo引用污染加年份质疑，另5条选项外答案/强制选择混用；保守保留。

## 工件和检查

报告：`/Users/singularity/Desktop/tflt_digai/资产/报告/phase13/format_diagnosis_20261103_followup/REPORT.md`。
同目录classification.json/CSV（2226逐条）、counts.json/CSV（18个benchmark×arm）、mechanisms.json、examples.json、inspection_evidence.json、posthoc_candidate_check.json/CSV、posthoc_candidate_counts.json/CSV、posthoc_gold_access.json。
本目录：RULES.md、PREGOLD_REVIEW.md、diagnose.py、scan.json、summarize.py、validate.py、prompt_audit.json、manual_eos_review.json、manual_conflict_review.json、validation_result.json、本packet及送达receipt。

全部命令在repo执行：

```sh
PYTHONDONTWRITEBYTECODE=1 python3 .planning/phase13/format_diagnosis/20261103_followup/diagnose.py
PYTHONDONTWRITEBYTECODE=1 python3 .planning/phase13/format_diagnosis/20261103_followup/summarize.py
PYTHONDONTWRITEBYTECODE=1 python3 .planning/phase13/format_diagnosis/20261103_followup/validate.py
git diff --check
```

全部exit0。9关键用例通过；4927候选行原文引用逐条验证；3840唯一pair与2226失败闭合；全部18分组计数、2145固定核对集合及1803/342计数闭合。人工无gold全文复核43条（28未识别EOS+15冲突/未知payload），主executor直接检查候选与重点上下文、整合报告；不冒称3840全文人工精读。两窄subagent只做当前追加的prompt/公开域及无gold人工复核，限写两个新review文件，无gold/网络/Git/终态权限。

原封存、parser、评分、原报告、规划文件均未修改；无GPU/新推理/云任务/SSH/VPN/下载/OSS上传/push/新Gate。当前交付仅解释失败机制，提出未来统一宽松规则敏感性分析方案但未执行。请求规划验收追加诊断；不自判PASS，不归档。
