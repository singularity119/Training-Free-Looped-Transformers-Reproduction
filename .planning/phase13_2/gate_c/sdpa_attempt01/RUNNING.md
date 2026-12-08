# SDPA第二波 attempt01

第一波两路COMPLETED且独立回读各366条完成；证据为attempt01/EAGER_VALIDATION.json、各terminal_status.json及observer/closed_verified.json。P0各366，Panswer native351/fused358，共同350；无OOM，1914+8192缓存及late replay闭合，8卡实际使用。第一波结果永久保留。

第二波使用commit ac4c464f87d0c28abda9cbc479787006b33ea44e、bundle_v2_sdpa、p132c2，22文件上传回读一致。唯一科学变更full attention=sdpa；新增兼容/dispatch检查，原冻结生成/探针/分片/样本/精度/linear policy不变。SDPA准入尚未实测，不因NEW声明通过。

- native+sdpa：4504100，任务页5088522，expr_sn_q35_v1_t_20261117040357，提交后16h程序截止上海2026-11-17 20:03:57。
- fused+sdpa：4504101，任务页5088523，expr_sf_q35_v1_t_20261117040417，提交后16h程序截止上海2026-11-17 20:04:17。
- 仍各8A100/a100_agi_large_16，同时16卡；第一波已结束，不叠加32卡。平台model_task_desc有中文目的、模型、范围和eager→SDPA差异。
- 挂载输出/jindofs_temp/users/557030/tflt/phase13_2/gate_c/{native_sdpa,fused_sdpa}/attempt01/，OSS对应sampool-bucket/deltalake/other_sample/前缀。各任务配置和命令在本目录native/fused下。
- 每任务先自身SDPA短oracle/真实dispatch与长形态检查，再8独立单GPU worker。程序deadline独立设置，沿8192最坏生成/回放及队列余量；非平台释放保证。
- 唯一observer脚本PID22012，本目录observer/，30秒机械查询，失败/连续查询错误/deadline/全成功时暂停并唤醒exact executor 01a1e59a-9e0f-76b0-84c4-5cdba42fac22，ACK后退出。旧observer已关闭。
- 收到事件后先ACK并核查，不机械重投；仅缺失/无效成员按原权限fresh续跑。四组1464齐且job/monitor终态后统一C最终回planning，不做D选窗或自行PASS。
