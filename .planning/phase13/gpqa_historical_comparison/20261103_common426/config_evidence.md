# GPQA历史配置与聚合证据核查

2026-11-03；只读本地合同、验收、聚合及当前配置/源码。未访问云、SSH或读取新gold，未重评分历史数据。下列历史完整448聚合不能替代当前426共同题逐条比较；后者由主执行线程另交付。

## 1. 历史优势确实存在，但先认清对照和评分版本

|实验/口径|Native|普通Loop K2|C2=current_t K2 λ0.5|备注|
|---|---:|---:|---:|---|
|D4，whole-output S2|225/448|226/448|244/448|完整18组；C2−Loop=18/448=4.017857pp|
|D5 repeat1，S2|225/448|226/448|244/448|fresh运行seed20261014|
|D5 repeat2，S2|225/448|226/448|244/448|fresh运行seed20261015|
|D6，原CoT+full，S2|225/448|226/448|244/448|seed20261015；勿混入direct或prefill-only|
|D11，whole-output S2|227/448|**无此臂**|237/448|第三臂为fixed_t0 K3 λ0.9=228/448，不能冒充Loop K2|

特别避免“两个244”混用：**D4/D5/D6 C2的244/448是旧S2；D11原S2 C2是237/448，D11后来D13最终选择才是244/448。** 两个244属于不同运行、不同parser，数值相等不构成复现证明。D11是否与当前同题raw一致，应依据主执行线程逐条结果，不能由聚合相等推断。

直接证据：
- [D4验收:19](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/loopscope_phase11_gate_d4_acceptance.md:19)给完整448计数；:21明确S2曾接受后有非装饰文本的64条及一条后续异字母未被语法识别，故S2不等于语义最终意图。
- [D5原聚合:500](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/portable_results_20261021/d5/analysis.json:500)起为GPQA；Loop reference/repeat1/repeat2正确数分别:533/:667/:801，C2分别:586/:720/:854。每条均N448、primary_metric=S2。[D5验收:10](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/loopscope_phase11_gate_d5_acceptance.md:10)确认两新轮预测及GPQA生成token相同；不是新题集证据。
- [D6原聚合:8](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/gate_d6_analysis_aggregate.json:8)Native225；:37 Loop226；:94 C2full244；:282 C2prefill-only238。直接作答Native153/Loop172/C2170在:152/:178/:230，属于不同prompt条件。
- [D11原聚合:1](/Users/singularity/Desktop/tflt_digai/资产/报告/phase11/gate-d11-instruct2507-20261022/analysis.json:1)固定1344=448×3且parser为D4-whole-output-GPQA-S2-v1；Native正确数:11、C2:58、F3:105。不得将后来D13的final-choice聚合混称D11原S2。

## 2. 相同、不同与未验证

|项目|D4/D5/D6原CoT full|D11|当前Phase13 GPQA|判定与直接证据|
|---|---|---|---|---|
|模型名称|Qwen3-4B-Instruct-2507|同名|同名|名称相同不证明权重一致|
|model/tokenizer revision|cdbee75f17c01a7cc42f958dc650907174af0554|UNVERIFIED_OSS_COPY|UNVERIFIED_OSS_COPY|D4 frozen source可验证；OSS对HF逐字节同一性未验证|
|题集/顺序|作者GitHub 56686c06… gpqa_main.csv，448原序|同一源/原序|同一源/原序|合同相同；当前raw共同题按identity对齐，不能直接混旧panel_index|
|选项shuffle|20261008，原448顺序一次RNG|同|复用D11已渲染输入|相同输入构建合同，不得子集重新shuffle|
|提示|0shot CoT、原生chat、保留Answer: Let's think step by step.，末行Final answer: (X)指令|D4 CoT原提示/Instruct原生模板|复用D11输入并用同renderer核对prompt和token IDs|当前代码明确核验，不以“同名模型”推断模板相同|
|生成|greedy、8192、native EOS、BF16、batch1|同|同|不是不同长度或sampling参数造成的显式合同变化|
|Loop与C2|inclusive15:18，K2，block damped_euler，alpha1 beta0，h1/K，cachefirst，decodefull|同C2；没有普通Loop K2|同；普通Loop回传原delta，C2调用Phase11Runtime current_t,K2,.5|算法参数相同；不冒称跨硬件逐位一致|
|方向/位置|FP32 exact reduced SVD rank1；自身prefill每轮干预前方向；current_t含t0；decode冻结bank、不重拟合，仅当前token残差|原rank1时序|C2复用legacy Phase11Runtime；额外谱统计不替换C2变换|当前实现直接确认|
|运行seed|D4原来源；D5新轮20261014/15；D6=20261015|基础20261018+canonical_index|本次所读phase13 runner未发现显式运行seed设置；不宣称与历史同seed|输入shuffle与运行seed分开；greedy仍不能替代数值确定性证明|
|硬件/软件|HPC2 A800；pinned torch2.3.1+cu121、transformers4.51.3|灵境A100，指定OSS；本核查未重新完整核验D11软件栈|灵境A100-SXM4-80GB；当前兼容证据torch2.10.0+cu128、transformers4.51.3、Python3.12.13|平台/torch发生差异；不能把结果差异单因果归给parser或方法|

精确来源：
- [D4实际闭合配置:15](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/gate_d4_final_execution_evidence_20261013T141800Z.json:15)：revision/dtype/batch/strategy/cache/decode/rank及方向域；[早期实际环境:11](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/gate_a_evidence.md:11)：torch2.3.1+cu121、transformers4.51.3、模型缓存revision、native EOS。
- [D5最高优先级seed修订:15](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/loopscope_phase11_gate_d5_handoff.md:15)；:37–41规定共用方法及GPQA输入/生成/S2。
- [D6固定合同:19](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/loopscope_phase11_gate_d6_handoff.md:19)及:28–34原CoT指令/scope；[D6验收:9](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/loopscope_phase11_gate_d6_acceptance.md:9)提醒direct仍残留Let's think前缀，不能叫完全无CoT干净对照。
- [Phase11方向语义:15](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/loopscope_phase11_contract_v1.md:15)。
- [D11输入/模型alignment:9](/Users/singularity/Desktop/tflt_digai/资产/报告/phase11/gate-d11-instruct2507-20261022/alignment.json:9)记录seed/448原序；:21–30记录OSS副本未绑定HF；[D11合同:10](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase11/loopscope_phase11_gate_d11_handoff.md:10)明确Instruct原生模板、whole输出S2、三臂及不做跨平台单因素因果；[实际seed规则:92](/Users/singularity/Desktop/tflt_digai/tflt/src/tflt/loopscope/phase11_instruct2507.py:92)。
- [当前兼容配置:7](/Users/singularity/Desktop/tflt_digai/tflt/.planning/phase13/gpqa_full/expand_20261103T024500Z/compatibility.json:7)环境；:53–109 Loop/C2参数。该文件顶部状态为OLD_768_COMPATIBLE_PENDING_NEW_RUNTIME_READBACK，是旧768兼容检查快照，不能单靠该状态宣称新1865运行验证完毕。
- [当前输入源:12](/Users/singularity/Desktop/tflt_digai/tflt/src/tflt/loopscope/phase13_runner.py:12)明确D11 instruct-pool；:111–119重新renderer/token核对；:130–135共用Loop配置；[当前C2 legacy初始化:102](/Users/singularity/Desktop/tflt_digai/tflt/src/tflt/loopscope/phase13_runtime.py:102)，:203–206 C2使用legacy而普通Loop直接返回delta。LoopK2配置表里出现lambda0=.5是共用元数据，不表示普通Loop施加谱衰减。

已知代码路径差别：[D11 worker:16](/Users/singularity/Desktop/tflt_digai/tflt/scripts/loopscope/phase11_instruct2507_worker.py:16)导入原run_phase11_accuracy.acquire_row，:89–107在指定OSS模型上调用该生成路径并逐题设置20261018+index；当前phase13_runner另设六臂统一采集入口，C2变换委托Phase11Runtime，LoopK2明确不做谱投影。这里确认的是当前本地实现及历史运行合同，未对D4与D11所有immutable源码逐行做跨版本diff，也没有发现足以单独解释ACC变化的已证实算法语义改动。因此已知差别仅能列为平台/来源绑定/运行seed/入口，不应写成“C2公式改了”。

## 3. 本地证据可用性与限制

D4/D5/D6本地有已验收聚合、统计及运行闭合证据；历史handoff明确raw留HPC，不下载Mac（D4 handoff:27，D5 handoff交付节，D6 handoff:58）。D4实际闭合证据的root/command从:4481起指向HPC。故本次未取得其原raw来按当前426共同题及最新语义规则重新计分；完整448旧优势可以确认，但不能据此回答同426差异或统一新规则后的优势。未对整个磁盘作穷尽raw存在性审计。

D11本地资产具有原聚合/closure/alignment，原raw读取与当前共同426逐题核验由主执行线程独立负责；本报告不代替其结果，也不读取该次新评分结果。

最直接解释边界：旧S2和最新明确最终选择是不同评分对象；当前完整448/共同426与旧128开发子集是不同分母；D4–D6到D11/Phase13还有HF revision未绑定、平台/torch变化。应分别展示同raw不同parser、同题同parser跨运行、完整448旧聚合三层，不能从单张ACC表认定唯一原因。
