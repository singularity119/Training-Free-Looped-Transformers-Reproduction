# Gate A 操作补充 2：固定版本小型依赖经 OSS 中转

2026-11-04。针对 a2 CPU32 attempt 的真实下载失败，明确现有 Gate A 工程修复范围；不改变数据、tokenizer版本、筛选、split、资源总额或执行身份。Executor仍为 `01a1a6b2-475f-7731-a005-b285732e5e9d`，planning为 `01a1a694-bf18-72c1-b457-800c1c80cf38`。

## 决定性证据

`gate_a/a2_cpu32_20261104T134000Z/failure_readback/` 已记录 job4451953 FAILED（21:49:01–21:52:02，fission21361463）、实际32CPU/128GiB/0GPU。`network_events.json` 显示官方站两个tokenizer文件为URLError/OSError errno99；镜像站 tokenizer.json 成功11,422,654字节，tokenizer_config.json为HTTP403。尚不能由错误类别确定更深层网络/权限根因，也未开始数据inspect/build。

## 可直接执行的最小修复

1. 允许 executor 用脚本在本机**内存中转**具名官方小文件到本阶段 fresh OSS 代码/依赖根：`Qwen/Qwen3-4B-Instruct-2507` revision `cdbee75f17c01a7cc42f958dc650907174af0554` 的 `tokenizer.json`、`tokenizer_config.json`、`vocab.json`、`merges.txt`、`config.json`。这是 tokenizer 及必需小型配置，不得下载模型权重或展示词表/文件正文。
2. 允许同样中转 MegaScience 固定revision `8df5586005374acba25aecc4f5469ce30fec605c` 的官方仓库/文件/schema/许可metadata；不获取预览行、题目、答案或数据正文。只报告文件名、可读来源、revision、字节数及传输/加载状态，不生成内容摘要值。
3. 小型依赖成功上传后，云端从已核实的OSS/Jindo路径加载，记录实际来源与版本。原始完整Parquet下载、读取、筛选、分词及验证继续全部在灵境CPU进行，完整数据不经过Mac。
4. 新attempt保持CPU32/24worker、0GPU及运行＋排队合计≤120的既有范围；保留失败尝试，fresh路径和唯一monitor接续。小文件预置是传输路径调整，不是更换tokenizer或MegaScience来源版本，无需再次向用户询问相同操作授权。

词表镜像成功不证明完整Parquet已可下载；新远端attempt应先确认真实固定Parquet路径的可读取响应，再进入流式完整下载。该检查属于原数据读取路径，不另起通用联网测试或额外Gate；失败时记录安全错误分类，不关闭证书、不改为main、不改数据来源，也不把下载工作转到Mac。

只重查受影响的启动/加载路径；既有13项合成串并行测试不因纯传输修复重复全套。完成下载后正常继续数据处理和独立成品回读，最终按原协作协议交付唯一Gate终态。

## 本次启动恢复期的监控间隔例外

针对已实际发生两次分钟级下载/启动失败，允许当前 a3 及同一下载根因的有界恢复阶段将**同一个后台脚本**改为每600秒检查一次，含等待启动期间；健康检查仍不唤醒模型、不发例行状态。确认云端真实完成必要下载/加载并进入inspect/build（通过既有聚合阶段/计数证据，不只凭平台RUNNING）后，恢复full每3600秒一次。

executor负责同实例配置切换；若实现需重启，先停止并确认原PID/锁释放，再启动唯一实例并验证一次成功查询，保留间隔切换证据。任务/查询失败分类、去重、终态恢复和原exact路由不变，不添加第二个observer或agent heartbeat。本例外只改变机械观察频率，不扩大CPU、重试、数据或下一Gate权限。
