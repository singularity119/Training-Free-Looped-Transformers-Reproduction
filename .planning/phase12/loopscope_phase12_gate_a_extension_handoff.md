# Gate A 五基准后续准备增补
STATE=AUTHORIZED_EXECUTION_GO
EXECUTOR=01a1774f-378d-71b2-94bf-2e20e43cd776
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
GATE=A_FOLLOWUP_PREPARATION

2026-10-27用户明确指定恢复原Gate A准备AutoLogi、AIME 2025、ZebraLogic、LiveCodeBench v5、SuperGPQA。本文件覆盖旧A关闭状态，仅重开该数据准备支线。原三基准PASS保持，C继续全量推理，D准入不变；不将五基准追加到当前42915条合同或统计family。后续模型/五组配置/预算/采样/资源/统计尚未正式授权，本Gate不提交推理。

沿原A handoff的技能、隔离、公开文本下载、OSS新prefix写及回读、Git明确文件提交不push、无HPC/SSH/VPN/browser/权重下载/GPU/调度/旧工件覆盖边界执行。先重读AGENTS、control和本增补；仓库/branch/HEAD/dirty现场核实，不依赖旧起点。用户指定原线程复用，不创建替代线程。完成后保持线程可见，不自动归档。

目标：五套官方来源数据及可实施prompt/scorer准备。核实来源URL/revision/license、split/语言/完整规模和原生IDs；保留重复并报告，不静默筛样。AIME仅2025完整I+II，核实30题及答案。LiveCodeBench明确v5(2024.10–2025.02)对应的官方版本/实际日期边界和完整成员，不自动换v6/当前全集；区分可进prompt的公开示例与隔离评分测试，隐藏测试或受限资产按官方可用方式记录，不绕过访问。SuperGPQA独立核实完整官方范围，不把Diamond当其替代。AutoLogi/ZebraLogic核实官方配置/难度/合法解与评分器，歧义选择报planning，其他准备继续。

交付gold-free输入、独立gold与评分资产、原生示例和精确prompt提案、稳定identity/manifest、来源及完整规模表。优先采用作者评分实现，锁版本与依赖，明确解析边界、失败分类、超时；少量合成/作者示例CPU验证，不运行模型或利用现有预测调规则。代码评分只准备隔离执行规格和公开合成样例，不在宿主机无隔离运行未知生成代码。评测标签可用于正确搬运，不入模型输入/选参。直接核对membership/字段隔离/示例重叠；不生成摘要值。

新数据：外层资产/数据/phase12/gate_a_followup_<fresh>/；报告：资产/报告/phase12/gate_a_followup_<fresh>/；机器证据.planning/phase12/gate_a_followup_*。OSS沿原授权仅新建phase12/data/gate_a_followup_<fresh>/，inference与scoring分离，并直接回读验证。新增代码用phase12_followup_*命名，不修改当前C runtime/scorer/launcher或旧数据文件；规划control/plan/handoff只读。

报告区分数据已准备、评分已验证、尚待科学决定。对Qwen3报告仅作来源参考：4B原版不同于2507；AIME多次采样与8192greedy不等价，不能本Gate替后续冻结。验收只需1–3项决定性检查，不重审旧Gate、不等待GPU。允许最多3个有界子agent，executor整合。

唯一终态GATE_A_FOLLOWUP_FINAL_AUDIT或材料性BLOCK，向上述planning ID主动回送并保留确认（原用户已授权Gate终态回送）。包括五套实际分母、源版本、隔离和OSS回读、prompt/scorer规格与检查、明确尚未准备项及最少待决事项；不自行PASS、不推进下一Gate。

## LiveCodeBench准备成员决定（2026-10-27）
用户选择版本名LiveCodeBench v5，故本数据准备主包采用固定官方版本v5/test5.jsonl完整成员，不按报告日期描述静默删题。按executor当前回读167题，最终N仍须完整membership验收。严格日期窗164题只保存membership参考，不另启动推理，不替代主包；release_v5累计集不自动纳入。记录官方loader/config的v5映射直接证据与三条越界源identity/date。Qwen报告2024.10–2025.02与数据日期不一致，标记REPORT_MEMBERSHIP_NOT_CONFIRMED，不宣称与报告54.2/21.3精确同集。后续正式实验合同再确认报告复现或官方v5版本评测目标；此差异不阻碍当前完整数据准备。AutoLogi源lang值保留，单独normalized_language按官方文件来源标明，不覆盖原字段；英中两套均准备，后续运行语言未冻结。

## ZebraLogic准备配置决定（2026-10-27）
本轮主包采用作者WildEval/ZebraLogic固定revision的grid_mode/test完整1000题，mc_mode/test完整3259条另作辅助表示资产，独立ID命名空间/manifest/评分资产；不得合并为4259独立puzzles，不自动授权两个配置推理。上述数量为executor源回读，最终验收核实。使用可合法公开获取的作者源完整solutions/answers，保存实际revision、配置映射、完整性证据；不以占位镜像充当可评分数据。grid提示与评分采用作者规格，solution不入推理输入。官方来源/版本可读不等于已确认Qwen报告同集；报告81.0/35.2与所选配置的对应若无直接证据标未确认，正式评测目标留后续合同。选择题资产与grid关联关系按可用源信息披露，不推断独立样本。
