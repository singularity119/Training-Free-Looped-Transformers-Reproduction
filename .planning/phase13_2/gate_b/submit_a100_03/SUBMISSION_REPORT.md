# Gate B默认小卡池修正重提受理

2026-11-17 00:12:45上海时间提交。非终态，依据最新small_pool_retry补充，仅此次有根因重提。

- 任务名expr_pb_q35_v1_t_20261117001245。
- 真实job4503734，任务页5088154。
- 链接：https://aispace.alibaba-inc.com/#/train/traintask/detail/5088154。
- 回执NEW；未宣称实际GPU分配、模型执行或预检通过。
- 请求A100×1，**完全省略quota_project**；common_config只含expireMinutes=20，
  无default/空串/同义额度字段。提交命令回读确认没有--quota_project。
- 已上传bundle_v2原样复用，云运行源commit b8b783f65aed23936bf1de8ffe26a7083a9a8705。
- 新输出/jindofs_temp/users/557030/tflt/phase13_2/gate_b/attempt02/，提交前OSS ls确认空。
- 新submission_started+1500截止1794847065.384626，上海时间00:37:45.384。
- model_task_desc注明“修正默认小卡池参数，省略quota_project后重提”，其余模型、数据、
  BF16/eager/fallback、单卡batch1及短预检范围未变。

用户提供的旧job4503723/页5088142错误139999：
`current projectName is not match resource, projectName:default`。
根因按用户平台证据记录；旧失败、旧deadline和空输出保留，不推断实际分配/费用为零。
最新补充明确覆盖旧一次attempt限制；这次修复不授予后续机械GPU重试。

唯一新observer PID80973，30秒只读轮询/10秒请求timeout，成功查询/PID命令/单实例锁
已验证；旧PID77698观察器active=false且已ACK退出。
回调executor01a1e4b7-f632-7b43-b2cc-28c747a3884f，planning fallback
01a1e477-3590-7042-ae01-13cb36a554ea。正常静默，失败/完成/deadline事件一次唤醒并ACK。
仍不把程序退出当平台释放，也不自动停止其他任务或使用未核实停止接口。

新受理已送planning，send_message_to_thread返回目标threadId且isError=false。
本地submit工具已同步省略参数语义；云包未改、无push/SSH/额外上传。
