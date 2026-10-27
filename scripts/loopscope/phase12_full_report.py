"""Human-readable Phase12 D report from immutable scored statistics."""
import argparse
import csv
import json
from pathlib import Path

LABELS=dict(zip(('native','loop_k2','current_t_k2_l05','loop_k3','fixed_t0_k3_l09'),('Native','LoopK2','C2','LoopK3','F3')))
NAMES=dict(logiqa2='LogiQA 2.0',math500='MATH-500',bbh='BBH')
REPO=Path(__file__).resolve().parents[2]

def report(root):
    v2=json.loads((root/'stats_v2.json').read_text());v1=json.loads((root/'stats_v1.json').read_text())
    seal=json.loads((root/'sealed/extraction_seal.json').read_text())
    access=json.loads((root/'gold_access_started.json').read_text())
    health=list(csv.DictReader((REPO/'.planning/phase12/gate_c_final_evidence_20261027/cell_health.csv').open()))
    text=['# Phase 12 原三基准全量结果（Gate D）','',
    '42,915/42,915 条评分完成。按用户修订的 v2 主口径，C2/F3 相对 Native 在三个基准上的点差均为负；BBH 上两者下降经冻结 12 项 Holm 校正后仍显著。相对同 K 普通 Loop 的全部正、零、负点差完整列在下表，没有任何比较经校正显著改善。当前结果不支持这两种固定配置在本实验三基准上产生准确率迁移增益。','',
    '本报告请求 planning 验收；executor 不自行判定 Gate PASS。新五基准、Phase11 D14、模型再推理均不属于本次执行。','',
    '## 主口径：v2','',
    'LogiQA 每组 N=1,572，MATH 每组 N=500，BBH 每组 N=6,511、固定 27 个原生任务文件。表内为百分数；BBH 主指标为任务等权 macro，正确数对应 micro 分子，不能用正确数/6,511替代 macro。','',
    '| 基准 | 组别 | 正确数 / N | 主准确率 % | micro % |','|---|---|---:|---:|---:|']
    for x in v2['summaries']:
        text.append(f"| {NAMES[x['benchmark']]} | {LABELS[x['cell_key']]} | {x['correct']} / {x['n']} | {100*x['accuracy']:.4f} | {100*x['micro_accuracy']:.4f} |")
    text+=['','## 冻结的 12 项配对比较','',
    'Δ 为候选减对照，单位 pp。95% CI 为逐项 percentile CI，非同时置信区间。W→R/R→W 是逐题翻转计数；BBH Δ 按任务等权，不能直接用总翻转数/总N替代。','',
    '| 基准 | 比较 | Δ pp | pointwise 95% CI | W→R / R→W | 原始 p | Holm p（12项） |','|---|---|---:|---|---:|---:|---:|']
    for x in v2['comparisons']:
        text.append(f"| {NAMES[x['benchmark']]} | {x['comparison']} | {x['delta_pp']:+.4f} | [{x['ci_low_pp']:+.4f}, {x['ci_high_pp']:+.4f}] | {x['wrong_to_right']} / {x['right_to_wrong']} | {x['p_raw']:.6g} | {x['p_holm']:.6g} |")
    text+=['',
    '统计按原合同：配对 bootstrap 10,000 次、seed 20261026；LogiQA/MATH 双侧 exact McNemar；BBH 固定27任务、任务内逐题配对交换标签，100,000次 Monte Carlo 双侧 macro 置换、加一修正、seed20261027。12项共用一个Holm family，α=.05。实现用 {-1,0,+1} 差值计数的等价多项分布重采样，置换用任务内不一致对的等价二项分布；numpy PCG64，每比较重置seed，任务名排序。','',
    '## 评分流程与信息边界','',
    'v2是在用户见到中途v1结果后修订，不能称前瞻冻结评分。E既有13,623条非数学决定（12,669脚本、954实际全文语义盲审）按identity+cell+原文逐条复用；2,500条MATH保持final-box+MathVerify0.9.0既定依赖和超时，复用既有成绩。D重新评分逐条复现E全部16,123个v1/v2结果。','',
    f"新增26,792条BBH按用户在D的最新指令全部只用确定性脚本：{seal['types']['CLEAR_FORMAT_SAFE_FINAL']:,}条匹配，{26792-seal['types']['CLEAR_FORMAT_SAFE_FINAL']:,}条未匹配/冲突，保留分母计错。该部分无人工/LLM语义决定。早前已产生的新人工决定仅留历史且从主评分输入显式排除，未作为逐条硬编码依据。未匹配不是已经完成的语义裁决；它表示脚本能力边界。旧部分script+semantic、新部分script-only的流程差异必须保留，不能宣称全量统一人工语义提取。",'',
    f"新增决定封存UTC {seal['utc']}；首次D gold读取UTC {access['utc']}。匿名视图仅含id/output/原生answer_spec，private join隔离。封存后未更改答案/规则，未用gold解决歧义。",'',
    '原生选项/text身份规则及源题面缺陷保持；MATH不替换成作者补充或clean-EM scorer。BBH词序列按合同仅折叠空白、保留拼写/大小写/次序：D侧对原生target直接做该规范化，避免旧合成helper的[A-Za-z]+限制拒绝含撇号/&的原生词。此最小source解析适配在gold读取前已用合成词序列验证，不改旧extractor/数值core，不按gold修预测；v1仍使用原封存严格提取。','',
    '## v1严格评分敏感性对照','',
    'v1结果完整保留。格式识别恢复不等于模型能力提高，尤其LogiQA严格Answer: (X)与实际无括号Answer: X之间的巨大差异。不得挑更有利口径报告。','',
    '| 基准 | 组别 | v1正确数 / N | v1主准确率 % | v2主准确率 % | 净评分恢复 pp |','|---|---|---:|---:|---:|---:|']
    for a,b in zip(v1['summaries'],v2['summaries']):
        assert (a['benchmark'],a['cell_key'])==(b['benchmark'],b['cell_key'])
        text.append(f"| {NAMES[a['benchmark']]} | {LABELS[a['cell_key']]} | {a['correct']} / {a['n']} | {100*a['accuracy']:.4f} | {100*b['accuracy']:.4f} | {100*(b['accuracy']-a['accuracy']):+.4f} |")
    text+=['','v1的12项CI/p/Holm另见 `stats_v1_comparisons.csv`，为同一原始输出的敏感性结果，不能替代v2主结论或扩成选择结果的第三套标准。逐题v1→v2增/损及解析原因见diagnostics.csv。','',
    '## 生成长度、截断与资源','',
    '| 基准 | 组别 | 平均新增token | p95 | EOS / 截断 | 平均单条秒 | 单worker峰值reserved GiB |','|---|---|---:|---:|---:|---:|---:|']
    for x in health:text.append(f"| {NAMES[x['benchmark']]} | {LABELS[x['cell_key']]} | {float(x['generated_mean']):.1f} | {float(x['generated_p95']):.1f} | {x['eos_n']} / {x['truncated_n']} | {float(x['elapsed_mean_seconds']):.2f} | {float(x['peak_reserved_GiB']):.3f} |")
    text+=['',
    '合计28,277,966个新增token；42,737 EOS、178截断全部保留。物理资源为16张A100（80GiB级），C1 packing1、C2每卡2个独立worker/batch1，共32worker但不是32张物理卡；worker OOM=0。最高单worker reserved11.111GiB，整卡60秒抽样最大22.966GiB（不是连续峰值）。生成token分布完整min/p50/p95/p99/max见C的full_acquisition_verification.json；D不重复C的token全量审计。','',
    'C1 job4415979由用户中断，已恢复16,123条；C2 job4417480只补26,792缺失项，2026-10-27 09:42:10至16:28:19（Asia/Shanghai）完成。C2物理GPU-hours108.307；C1准确停止时刻未知，用最后RUNNING和首次STOPPED括界154.550–155.226；合计262.857–263.533 GPU-hours（16物理卡×运行时长，不含排队，不是平台账单）。保留用户取消attempt，不把packing速度变化作单因素因果结论。','',
    'GPU预检由用户明确豁免，不能写成通过；模型来源为同一OSS副本 `UNVERIFIED_OSS_COPY`，不冒用HF revision。五组同模型/tokenizer/prompt、greedy、BF16、8192预算、batch1；K2/K3普通Loop与匹配C2/F3使用同一冻结窗[15,18]及full decode，其余科学配置沿合同。','',
    '## 结果解释与边界','',
    '1. **迁移**：在这三个固定benchmark的全量同题测量中，没有支持C2/F3优于Native的证据；BBH显示显著下降。不能把未显著差异说成等价，也不能从三个任务推出所有推理任务皆无效。','2. **超出重复计算的收益**：C2相对LoopK2在MATH/BBH分别为+0.2000/+0.4284pp，LogiQA为−1.1450pp；F3相对LoopK3分别为LogiQA−0.2545、MATH0、BBH+0.3063pp，均未通过Holm显著性。因此不能声称谱衰减带来已证实的额外准确率收益。','3. **任务类型、格式和截断**：任务级数值全列135行BBH表，只作描述；不挑子任务作为预声明主成功。v1/v2的大幅差异说明格式敏感性；新部分未匹配和截断保留原分母。按完成/可解析子集分析不是无偏因果证据，不能据此认定长推理是下降原因。','4. **论文与探索**：这是GPQA开发后冻结配置的跨benchmark迁移检验，不是在新任务上前瞻选出C2/F3。v2事后用户修订、旧/新提取流程混合、单次greedy、有限任务与模型provenance限制均需披露。若后续比较其他评分器，应独立授权并披露，不覆盖本结果。','',
    '原生重复全部保留：LogiQA14额外行、BBH4额外行；causal_judgement两组同题面异target不修标签。BBH81个demo题面与测试的精确/NFKC+空白比较零重叠，仅限该比较，非语义去重或预训练无污染证明。源题面ruin_names拆碎选项、snarks相同文字选项、movie_recommendation文字target按原合同typed规则保留，无gold-aware修补。','',
    '## 可追踪工件','',
    '- `per_question_scores.jsonl`：42,915条identity/cell/v1-v2正确性/提取状态/匿名决定链接。','- `stats_v2_summaries.csv`、`stats_v2_task_summaries.csv`、`stats_v2_comparisons.csv`：主结果、全部任务和12项统计；同名v1为敏感性对照。','- `diagnostics.csv/json`、`verification.json`：完整分母、配对、解析状态、翻转及加总核对。','- `sealed/extraction_seal.json`、`sealed/new_decisions.jsonl`、`gold_access_started.json`：纯脚本决定封存与gold顺序。','- `blind/all.jsonl`、`private/join.jsonl`、`private/e_reused_decisions.jsonl`、`acquisition/`：原文、join与只读原始seal；private内容不供盲匹配脚本阅读。','- `review/*script*`、`word_screen.py`、`choice_full_helper.py`、`literal_review_helper.py`：实际匹配实现/合成检查；旧E规则实现路径见代码。','',
    '仓库代码：scripts/loopscope/phase12_full_prepare.py、phase12_full_script_remaining.py、phase12_full_score.py、phase12_full_stats.py、phase12_full_report.py；CPU统计定向合成4项通过，无新GPU/调度/HPC/browser/模型推理操作。']
    with (root/'REPORT.md').open('x') as f:f.write('\n'.join(text)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',required=True,type=Path);a=p.parse_args();report(a.root)
