# D9A 轻量验收 — PASS（一次修复后）

2026-10-21最终决定：PASS，仅代码准备及OSS源发布。复核repair source23aebc2、receipt HEAD e46cc2e：公开密码进入archive.read；统一bootstrap monotonic deadline贯穿安装/输入/launcher并清理自有进程组；人工加密zip及共享deadline定向测试有通过证据。新source-csv正常路径不重复下载。直接读取OSS publication.json，固定原作者来源、448原序五字段、288097bytes及readback一致记录与本地发布证据闭合。接受executor七项定向测试，不重复全套。旧问题已解决，不再追加非材料性修复。原题仅源准备例外接触，未推理/评分；无CPU/GPU任务。

D9A执行权关闭，保留线程/历史工件。新D9B按用户连续授权接手模型来源/部署准入、灵境短预检、8H20全量与评分。PASS不证明OSS权重revision或CUDA/容量通过。以下保留首次修复决定。

2026-10-21。executor=01a15da2-67ed-73f3-90ec-a2f5fb90511e。检查HEAD ce3311713d62877e7dfc7514b5b33c09775baa86、准备回执、实际输入/launcher/bootstrap/worker/scorer及提交配置。8卡分片按rank步进覆盖三组各448，复用原D8生成与评分、原单rng输入构建，保护核心未修改；这些无需重复全套审计。

同一executor一次打包修复两项正常路径问题：

1. prepare_phase11_d9_inputs.py::project_archive直接archive.read(member)，没有pwd。固定作者README明确dataset.zip为password-protected，公开密码deserted-untie-orchid，来源 https://raw.githubusercontent.com/idavidrein/gpqa/56686c06f5e19865c153de0fdb11be3890014df7/README.md 。这是用户指定真实源的必经路径，不是可选防御。使用公开发行密码，不改字段/题序；以本地人工内容的加密zip fixture验证解压，不下载真实题集Mac。
2. bootstrap将1740秒只传到launcher，后者在依赖安装/输入准备/回执等待之后才开始计时；不能满足声明的包含启动的<30分钟预检。以bootstrap入口开始设置统一deadline，约束等待、安装、输入准备、launcher及自有子进程清理，或使用有证据的平台端端到端硬超时；只需一个短超时假子进程测试，不做全面故障矩阵。正式运行也需明确可配置总时限，不能误套1740秒。

修复后重跑相关定向测试、原bundle导出并直接检查更新源码进入bundle，回传新commit/receipt。无CPU/GPU提交、无monitor；D9B暂不派发。模型revision、真实demand/debug映射、CUDA和上尾容量仍为后续执行准入项，不要求本地伪造通过。验收范围为代码准备；此次一轮修复完成后只复核上述两项及受影响路径。
