# Gate E GPQA18 preparation acceptance

2026-11-04 · DECISION=PASS · SCOPE=PREPARATION_ONLY

Executor: `01a1a597-cd74-79a2-89e9-2cff7647306e`。
Planning: `01a19b71-a6dc-7bb1-aaba-c3e385861a4c`。
审阅对象：`loopscope@014cb577e387fde976bf9b649d066f3577686c9b` 加本轮新增模块、worker/start/bootstrap、测试和 preparation 材料；未 commit/push，不声称为已部署版本。

## 决定与直接证据

准备阶段目标已满足。规划直接读取外层准备报告、`preparation/verification.json`、`preparation/EXECUTION.md`、环境 READINESS 与本轮实现；并独立执行默认 inspect（exit 0），确认18组、无lag1、第一批2688、第二批5376、总8064。该命令没有执行模型或提交任务。

- `phase13_gpqa_retest.py` 的固定组表、精确prompt和加载检查与计划相符。Native不挂wrapper，普通Loop无残差callback，旧谱组/C2复用Phase11Runtime，A/B/B-MN复用Phase13Runtime；K2/K3及窗口、greedy、BF16、8192正式预算保持。
- 采集只复用已有gold-free448题和实际展示选项，不读取或重建原始来源映射。新prompt由目标原生tokenizer后续投影，旧token序列不当新输入。
- 逐题写入关闭后回读；按group独立路径，448唯一有效记录才封组；start中第一批六组封存后再进入第二批。fresh attempt按顺序取首个有效记录；截断保留，不按解析或正确性重生成。
- 工程验证记录支持8/8针对性CPU测试及18组随机小型Qwen3实际generate路径。规划复用该记录，不重复全套测试。CPU Torch2.8.0结果只证明本地控制路径，不是目标cu121或A100验证；首次混合依赖导入失败不触发环境回退。
- 当前tracked差异仍为历史五个文件；protected wrapper/config/strategies/cache直接diff为空。新文件未提交，后续分发必须包含本轮实际源码及必要依赖，不以平台Git入口代替部署证据。

## 下阶段准入与权限

PASS不代表当前可直接提交。尚需：完整精确revision模型及挂载来源回读、448题实际tokenizer投影、云端代码/输入staging、实时额度与需求权限、目标镜像/隔离运行时CUDA验证，以及代表性长序列packing。64-token/单worker功能测试不能证明8192预算或每卡2/4/6worker显存安全。

资源保持单机8×A100、`A100-8x-640G`、`a100_agi_large_16`。优先cu121隔离方案；有具体不兼容及有界修复失败证据后可按用户已授权条件退回旧稳定cu128环境，18组统一环境。不能因本地CPU依赖问题提前回退。

用户“先不要提交”继续有效。关闭Gate E准备责任，保留聊天；不创建下一执行Gate，不下载模型、不写云资产、不提交预检/正式任务、不读取gold或评分。后续须有用户对模型获取/资产写入及云执行的明确授权，并由规划绑定下一Gate。无需因这些已声明的后续实测条件退回本准备Gate重复修复。
