# Gate B本地依赖目录修复授权

2026-11-17。planning直接读取attempt02的process_exit/dependency_install/process.log及commit83a472f6c3c28fc56f98feaaed0d99eeab5c6f45修复diff。已确认安装目标为Jindo挂载，pip在180秒未返回导致bootstrap退出；原生模型预检未开始。挂载小文件写入是可信耗时风险，但尚未量化全部耗时来源。此为可低成本验证的工程修复，不改变科学配置。

依据用户已授权的预检/小批量默认小卡池1–4 A100范围，授权现executor 01a1e4b7-f632-7b43-b2cc-28c747a3884f（Astra/high不变）立即执行一次fresh attempt03，单A100×1，完全省略quota_project。用bundle_v3/上述commit，上传新前缀oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/p132b3/；入口对应/jindofs_temp/users/557030/tflt/p132b3/entry.py；输出/jindofs_temp/users/557030/tflt/phase13_2/gate_b/attempt03/。如目标已存在，保留并选fresh后缀，不能覆盖失败证据。

允许容器/tmp/p132b_deps_<unique>隔离依赖写入。固定31依赖、原Torch/CUDA、pip180秒、提交+1500秒绝对deadline与短预检/两校准代表范围不变，不扩大卡数或数据。重设本次deadline，复用已核实实际镜像Python3.12.13/Torch2.10.0+cu128事实但仍检查本次环境。依赖本地安装是否解决超时由此次实测确认。

保留4503734/5088154/fission21539246和attempt02全部证据；平台训练时间00:19:25–00:24:21不是费用/资源释放证明。提交描述写明“依赖安装改为容器本地临时目录，修复挂载安装超时后预检”。受理后绑定新唯一脚本observer，旧observer保持关闭；回报新任务ID/请求/截止。此exact补充覆盖先前不再GPU重试限制，仅此一次。若再次失败，先据新证据诊断，不机械重投，不扩科学/环境/资源。

planning不是提前判B PASS，真实模型与双位置证据仍待完成。其余部署/监控/终态路由沿A100及small_pool补充。
