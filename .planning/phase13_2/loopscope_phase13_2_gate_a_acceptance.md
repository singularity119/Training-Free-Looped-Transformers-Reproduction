# Gate A planning acceptance — PASS

2026-11-16，planning 01a1e477-3590-7042-ae01-13cb36a554ea。
绑定executor 01a1e47f-16f5-7263-a2f2-6ddd5335028b终态已收到。
验收commit b1cbaeee5e646b39c6baf0facb6a9738d62a284b。

独立关键核验：
1. 用隔离环境实际运行build_manifests.py --verify-dir gate_a/data/membership_v2_logiqa256，exit0：校准366、正式2143，identity/normalized question overlap均0，无target gold/旧token IDs。
2. 直接读取adapter/probe与CPU测试实现：四类缓存tensor克隆/恢复、原生每层mask路由、单次stash、多token测试、Panswer单token cache replay及末层norm/head闭合。executor最终专属测试28 passed/无skip，按Gate轻量验收不重复整套测试。真实4B/BF16/CUDA不由CPU测试代替。
3. git diff确认仅10个新增模块/测试/runbook，自有提交未改保护代码或旧dirty；直接读取preflight入口具备真实loader、结构、EOS、四相位K1/K2及证据输出，短合成输入的资源代表性局限已明确。

三项A出口满足。数据中LogiQA抽样保留2对同题为已披露原始行权重局限；未偷偷去重。Panswer语法是采集前待冻结的proposal，B真实step-logits比较、代表性长输入与成本为后续工作，不构成A返工。

Gate A执行权关闭，聊天保留不归档；独立Gate B进入准备子阶段。B云提交尚需exact资源/环境/路径补充授权；不得复制旧16卡/packing。下游C仍锁定。
