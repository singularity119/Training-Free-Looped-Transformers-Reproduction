# Gate C：四组后端对照补充

2026-11-17。planning直接核验B聊天用户消息01a1e5a6-f983-7db1-a31e-d8e12a978c80授权，覆盖C原仅两组限制。executor仍为01a1e59a-9e0f-76b0-84c4-5cdba42fac22，Astra/medium；B执行权关闭。

## 顺序与范围

1. 现有native-linear/eager、fused-linear/eager继续完成并保留有效结果，不提前取消、覆盖或重复有效成员。
2. 之后提交native-linear/sdpa、fused-linear/sdpa。仅改变full attention `attn_implementation=sdpa`；同366成员/顺序、模型、prompt、BF16、EOS、生成预算、anchor、P0/Panswer及其他冻结参数不变。四组共1464(group,identity)。不得以数值不等价为由修改容差或回退eager后仍标SDPA。
3. C完成四组采集并统一交付终态；planning验收后由独立D执行四组选窗及比较。用户所称四组选窗按既有C采集→D选择边界完成，C不自行执行D算法或选择正式路线。

## SDPA准入与资源

B PASS只涵盖eager。C在现有两组完成后，于新增SDPA任务内做最低充分检查：确认实际full attention dispatch未回退eager，mask/cache与同路生成/回放、P0/Panswer探针路径有效，长序列资源可承载。记录SDPA实际选用的实现，不额外强制flash/math kernel，不要求跨后端输出等价。若需改变冻结科学配置则向planning报告；常规低风险工程修复沿原权限。

第二波仍两路各8A100、quota_project=a100_agi_large_16，总同时最多16卡，不与第一波叠加32卡。样本量/计算量在原两组基础上增加一倍；deadline根据第二波实际吞吐和剩余样本独立设置，不复用eager截止时间。沿既有C包上传及独立输出根权限，为sdpa组使用明确backend标记的新任务名、fresh输出子目录和ledger；保留旧eager路径。未改配置、模型/权重、包版本差异与必要启动修复须可直接对照。

终态分别列四组配置、真实dispatch、覆盖和缺失、共同identity/位置集合、job终态及资源耗用。D使用完全相同冻结selector/抽样规则分别产出四组结果，比较共同样本及coverage，不池化、不填补缺失、不访问正式outcome择优。普通debug静默，唯一C终态仍回planning，真实权限/科学阻塞才中途报告。其余路径、保护、重试和监控规则沿原handoff。
