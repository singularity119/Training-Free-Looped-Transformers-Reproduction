COLLABORATION_PROTOCOL=MANDATORY_RESEARCH_GATE_ORCHESTRATOR
GATE=A
EXECUTOR=01a1774f-378d-71b2-94bf-2e20e43cd776
CANONICAL_TITLE=第12阶段-Gate A-LoopScope-数据与OSS准备
PLANNING_THREAD=01a1774a-a09f-7100-834a-6aa8a756f91d
HOST=local
STATE=AUTHORIZED_EXECUTION_GO

必须按照 [$research-gate-orchestrator](/Users/singularity/.agents/skills/research-gate-orchestrator/SKILL.md) 协作约定执行，实际完整读取skill及references/protocol.md；问题及普通权限缺口报告planning，不绕过planning直接向用户停摆。只有planning可判PASS。用户明确授权规划创建执行线程、派发及推进，并包括按本协议终态回送规划线程；可send_message_to_thread到上述exact planning ID，保留确认。subagent最多3个当前Gate有界子任务，不可Git整合/远端写/GPU/调度/终态/再委派；executor负责整合。

## 准入、目标与边界
用户已授权Phase12与前期数据准备；读取AGENTS、当前control和plan，核对本机repo=/Users/singularity/Desktop/tflt_digai/tflt、branch=loopscope、起点503adc74abc06c4863a8ffe5c1dc59d03037fe90、祖先和dirty。Phase11既有dirty全部保留，禁止reset/stash/混入提交。绑定GO前只读。
目标：完成LogiQA2.0、MATH-500、BBH完整数据准备，适合OSS发布并由灵境读取；交付可冻结的具体实验合同证据与资源方案。不是模型推理Gate，不运行测试outcome/模型forward/GPU/调度，不进入B。

## 有序工作
1. 按plan核实官方源版本（可记录repo commit/revision但不要生成内容摘要）、语言/split、原始source IDs、实际数量；LogiQA英文MRC test、MATH500 test、BBH全部原生任务。下载公开文本到外层资产/数据/phase12/<fresh-attempt>/，代码仓库不存数据。源码/数据版本记录可读字段与来源URL。
2. 生成gold-free输入、独立gold、few-shot、任务清单和metadata；保持原生顺序/选项，稳定identity。BBH完整任务逐项列出N/答案类型/示例来源；核验示例与评测题不重叠。直接比较原文与规范化文本作重复检查，不要求内容摘要。重复题保留原分母并报告；任何需改变题集/示例/方案的材料性问题先报planning。
3. 补齐合同提案：LogiQA/MATH默认0-shot CoT；BBH作者原生CoT示例（预期3-shot需逐项核实）；逐任务精确prompt/最终答案格式、8192预算依据、parser规则及合成cases。Math采用成熟开源数学提取/等价实现，锁版本、选项和timeout，说明数值/集合/表达式处理，不自造宽松字符串或LLM judge。本Gate只需最小合成验证和可实施规格；B负责完整推理评分接入。不得读正式outcome决定规则。
4. 只读核对现有D11代码链、指定OSS模型metadata/tokenizer可用来源及灵境本机工具、可见资源/镜像/quota；不下载权重、不改全局环境、不打印凭据、不连接HPC。使用相关灵境skill需实际读取；主orchestrator禁止摘要值要求优先。可读原D11源/工件用于复用工程路径，不需重审历史结果。
5. 产出OSS消费包和最短runbook。允许使用既有ossutil凭据在 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/<fresh-attempt>/ 新建数据对象并回读（用户已授权新bench准备供OSS/灵境）；禁止覆盖、删除、ACL/public变更。若账号/写权限不可用，先交完整本地包和唯一待发布决定，不索取凭据。推理数据prefix仅含gold-free/示例/metadata；gold独立scoring prefix，后续worker不得下载gold。记录真实URI/文件名/行数/ID和直接回读，不生成摘要manifest。未来灵境按URI拉取，不依赖Mac绝对路径。

## 可写范围和Git
新增 .planning/phase12/gate_a_* 与 loopscope_phase12_contract_proposal.md；不能改planning-owned control/plan/handoff。
新增 src/tflt/loopscope/phase12_data.py、scripts/loopscope/prepare_phase12*、configs/loopscope/phase12*、tests/test_phase12_data*、docs/loopscope_phase12_data.md；仅本Gate必要文件。外层资产/数据/phase12、资产/报告/phase12/gate_a_<attempt>。
既有数值runtime/phase11/AGENTS/其他阶段只读；如确需跨范围修改先报告最小原因/diff。允许本Gate单目的Git提交，仅stage明确本Gate文件；不推送（本Gate无需远端部署），不操作Alibaba平台仓库。共享dirty或HEAD变化记录并核对相关路径，不能把他人变化纳入。

## Agility budget及验证
最小增量=三套公开文本数据规范化、gold隔离、OSS可消费目录和合同证据。关键检查=全量ID/行数/字段一致；示例和测试直接对比；gold-free字段/渲染；每种原生答案类型合成案例；一份OSS回读消费并核对完整membership。CLI --help及目标test、git diff --check足够，不跑全仓测试，不建通用评测平台。
针对下载失败/路径/编码/依赖/打包允许同科学内无限低风险修复、保留失败attempt后fresh路径重试；不改数据/模型/分母/评分选择绕过材料性问题。验收返回普通修复至多一轮，第二轮仅同根因或回归。证据充分即交付，不继续硬化。
本Gate不需要长GPU monitor；若数据传输长任务需继续在当前执行线程完成，不用planning轮询。将来job monitor按skill归executor，本Gate不得提前创建GPU heartbeat。

## 唯一终态
交付GATE_A_FINAL_AUDIT（真正权限/科学阻碍才BLOCK），包含exact身份、起止Git/dirty、改动、命令/退出码、数据版本/行数/完整BBH任务、示例重叠、OSS真实回读、模型版本核验状态、资源可见事实及尚缺用户决定、合同提案/报告路径、未做事项。向exact planning发送并保留成功响应；失败输出TERMINAL_DELIVERY_UNCONFIRMED及可直接转交包。不要自行PASS或进入B。
planning验收只检查完整数据与隔离、可消费资产、合同/资源证据三项。资源未授权不阻碍A完成；A不必等GPU答复。

## 2026-10-26 浏览器操作纠正
用户反馈Chrome反复computer use干扰；planning已要求Gate A及所有子agent停止cua/browser UI操作。后续用CLI/API/公开下载继续；资源若只能UI核实则记未核实并报告，不自动打开/接管浏览器，不关闭用户原有标签。数据准备继续，不影响D14。
