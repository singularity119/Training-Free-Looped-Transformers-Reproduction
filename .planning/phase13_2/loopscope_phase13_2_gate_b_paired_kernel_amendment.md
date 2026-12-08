# Gate B双kernel配对预检

## 最新覆盖：各8卡A100

2026-11-17 planning直接核验executor线程用户指令“两版改为各八卡a100重提”和原任务已终止确认。本条优先于下文各4卡历史授权：native/fused每任务申请A100总8卡、quota_project=a100_agi_large_16，合计16卡；使用已核实可用8卡实例（优先既有规格A100-8x-640G，提交前核对客户端/平台规格），train_node_num=8为GPU总数，不是节点数。

单进程batch1且实际使用平台首张分配GPU的执行映射保持不变，每任务申请8/实际1，其余卡不计算；多rank只主rank执行，容器首卡映射兼容UUID，不引入TP/DDP或扩样本，不宣称8卡吞吐，成本按8卡分配记录。调整可见卡数/申请数等工程参数以适配新形态，科学配置、full attention=eager、两版policy、容差、检查项不变。

executor核验旧4503851/4503852为用户终止后ACK并关闭旧observer，保留历史输出/回执；不把用户取消归因代码失败。新8卡任务使用fresh包/输出/名称与各自提交时间重建deadline；未运行旧包不作为成功证据。授权直接准备并重提两版，不需再请示8卡执行映射。DEBUG_POLICY继续，仅Gate最终统一回报。此例外不改变阶段其他任务默认资源规则。

## 最新资源覆盖：2026-11-17用户指定保障组各4卡

planning已直接核验executor线程用户原文：“小卡池没有空卡了，直接挂a100_agi_large_16各4卡预检吧”“原任务我已经终止”。从本条起覆盖下文每版单卡/默认小卡池与总两卡上限：native_torch与vendor_fused分别申请A100总4卡，quota_project=a100_agi_large_16，两任务合计8卡。选择平台真实支持的4卡A100实例（如A100-4x，规格先核验），train_node_num按总卡数4传入，不把组名16当本次卡数。

旧job4503829/任务页5088251及job4503830/任务页5088252按用户手动终止保留，executor回读终态并关闭/ACK旧observer，不归因工程/模型失败、不继续重投小卡池。新任务用fresh输出/名称与各自新deadline，描述注明因小卡池无余量改保障组各4卡。此为用户明确资源例外，不改本阶段其他任务默认规则。

冻结每条预检计算仍单卡batch1，先核实平台多卡启动方式，允许每任务只由一个进程/一张GPU运行既定工作，其余rank不重复执行；准确记录申请4与实际使用数，不为填满卡扩样本/重复推理、不引入未经验证的TP/DDP。若按已有独立检查项利用多卡，须证明与原单卡路径等价且无输出冲突，不改变模型/输入/精度/容差；最短可信路径优先单进程执行。环境兼容的可见卡数guard可以区分平台分配4与执行进程只见/使用1，不把硬编码visible=1导致的预期拒绝误当模型失败。配对两版保持相同执行方式。

保持其余科学合同、程序deadline与静默debug规则，分配成本按每任务4卡记账，不继续引用单卡GPU-hours估计。最终B统一报告两版，不逐次汇报普通受理/监控事件。

本次exact执行映射已确定：两版均A100-4x、train_node_num=4，每任务只运行一个预检进程、batch1，CUDA_VISIBLE_DEVICES保留平台原分配列表中的第一张设备（兼容UUID，不硬改宿主编号），实际使用1卡；其余三卡不运行计算。平台如启动多个rank，仅指定主rank执行，其他rank按平台要求正常退出且不得写同一输出。申请4/实际1分别记录，不宣称4卡吞吐。此选择保持原单卡数值检查，不做TP/DDP/四路临时拆分。executor只需核验此映射与实际启动回执，无需为该映射再次请示。

2026-11-17，planning已直接核验executor线程最新用户指令：“和原声torch各提交一版预检吧”（上下文为原生Torch与vendor fused）。本修订覆盖上一版vendor-fused-only选择，不追溯改变历史attempt。

绑定executor仍01a1e4b7-f632-7b43-b2cc-28c747a3884f，Astra/high；同Gate最终统一回报，不创建另一执行线程。

授权同一代码/commit显式kernel-policy的两版预检：vendor_fused与native_torch各一版，每版A100×1、完全省略quota_project默认小卡池。可同时提交两版，总两张A100在已授权≤4卡范围；也可按可用性串行，不为排队改卡/额度组。两版分别fresh包/输出/日志/deadline，名字明确区分，不合并覆盖。若先前已提交且完全符合一版配对合同，应保留作为该版证据，不能重复提交仅为命名整齐。

固定相同模型、模板与inputs、BF16、full attention=eager、Transformers5.3.0、原Torch/CUDA与预先数值容差/检查项、短合成及两条校准代表。先完成兼容检查再提交。vendor版使用镜像原配融合库；native版仅在自身进程显式禁用可选符号选择torch路径，不卸载包/修改共享镜像。记录每版环境、policy、符号和实际dispatch证据，不能只看可导入性。

原生generate与手写采集step/logits、缓存事务、双位置replay等各自在同policy内闭合；跨policy报告共同输入的数值差异、token/anchor一致性、耗时/峰值显存。自由生成若分歧，区分kernel数值差异与后续不同轨迹，不把不同前缀的logit直接当同条件误差。不得据结果放宽容差或以一版通过掩盖另一版失败。B终态完整报告两版和局限，后续C运行policy由planning据证据明确绑定，不自行按benchmark结果择优。

两版均沿现有/tmp依赖、pip180秒、各自提交+1500程序deadline与fresh输出边界；程序截止不保证平台资源释放。脚本监控使用一个executor拥有的job集合observer跟进两版，避免重复监控；attempt终态只唤醒executor，最终统一GATE_B_FINAL_AUDIT。低风险工程修复遵循DEBUG_POLICY，普通debug不回报，只有真正新科学/权限障碍才BLOCK。本授权不含正式评测、全366采集或跨Gate。
