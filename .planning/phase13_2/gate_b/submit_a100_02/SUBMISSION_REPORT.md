# Gate B A100/default受理与脚本监控

上海时间2026-11-16 23:59:36提交；2026-11-17完成受理后核验。
非终态，尚不声明真实权重预检通过或资源已分配。

- 任务名：expr_pb_q35_v1_t_20261116235936。
- 真实modelTrainingJobId：4503723。
- 任务页ID：5088142。
- 链接：https://aispace.alibaba-inc.com/#/train/traintask/detail/5088142。
- 请求：A100×1、quota_project=default、batch1/单进程，镜像为已批准quake Torch2.10/CUDA12.8。
- 回读：NEW，trainingStartTime/endTime/fissionJobId均null；没有实际运行或卡数证据。
  状态API未回显资源/描述字段，因此资源为明确提交值，不宣称独立确认实际分配。
- 程序绝对deadline：1794846276.754514，上海时间2026-11-17 00:24:36.754。
- 描述通过已核实CLI字段model_task_desc随请求提交：指定OSS Qwen3.5-4B BF16，
  P0/Panswer原生逐步生成/混合cache-first与两条校准长度代表；单A100/default，不跑正式评测。
  状态API无该字段，未独立核验任务页显示。

已部署bundle_v2：源commit b8b783f65aed23936bf1de8ffe26a7083a9a8705，
OSS指定p132b2前缀，19文件；6项入口、参数、输入、manifest逐字节回读一致。
模型只读挂载按exact补充，新输出为phase13_2/gate_b/attempt01。
未上传全项目、未push或SSH，未下载全模型至本机。

Git入口经alicode-api whoami及GET项目/分支核对：project3223065、hxt-tflt存在，
branch commit c5aae933dcf4e47649cb9486562c30a30e16a538。
第一次code.alibaba地址请求success=false/errorCode1008，无真实job回执，保留
submit_a100_01。API明确同项目ssh_url_to_repo仍为git@gitlab.alibaba-inc.com，故仅
将code_url改为该兼容别名、同repo/hxt-tflt后受理本次请求。未改变本地Git remote，
只有当前一个实际GPU attempt，不把前端字段拒绝算作GPU重跑。

监控脚本watch_attempt.py已启动，PID77698，root为本目录。
30秒机械只读查询、10秒timeout；真实成功查询、PID命令、单实例锁已核验。
正常状态静默；终态、连续3次查询失败或25min deadline持久化事件后暂停观察，
向exact executor01a1e4b7-f632-7b43-b2cc-28c747a3884f queue/resume一次，等待ACK。
planning fallback=01a1e477-3590-7042-ae01-13cb36a554ea。
CLI帮助和4项CPU监控测试通过；真实终态通知/ACK尚未发生，不能称端到端唤醒已验证。

脚本没有停止云job、重提或修改任务权限。deadline需人工停止时给本页精确链接；
程序退出不等于平台释放，仍没有有限的最坏GPU-hours或已核实价格。
受理信息已通过send_message_to_thread投递planning，返回同一threadId/isError=false。
Gate B后续仍须对真实输出做验收再发送唯一终态事件；当前无GATE_B_FINAL_AUDIT/BLOCK。
