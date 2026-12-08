# Gate C attempt01

执行器 01a1e59a-9e0f-76b0-84c4-5cdba42fac22；规划 01a1e477-3590-7042-ae01-13cb36a554ea。
代码 loopscope/11aba9973337317f818084bd05355d82140ecbaa，bundle_v1，部署 p132c1；21文件直接回读一致，未push。

- native：4503979，任务页5088401，expr_cn_q35_v1_t_20261117023033。
- fused：4503982，任务页5088404，expr_cf_q35_v1_t_20261117023051。
- 两路各A100-8x-640G，总各8卡，quota_project=a100_agi_large_16；实际卡/运行/准入尚待工件证明，NEW不是已运行。
- 平台model_task_desc已随提交填写中文说明；名字cn/cf=校准native/fused，q35=用户OSS Qwen3.5-4B，v1=冻结模板，t=双位置轨迹。
- 输出挂载 /jindofs_temp/users/557030/tflt/phase13_2/gate_c/{native,fused}/attempt01/；OSS对应sampool-bucket/deltalake/other_sample前缀。
- 先最长样本1914token/完整8192生成预算、必要teacher-forced长缓存和late replay；通过后8个独立单卡worker，batch1。科学canary有效后计入366，缺失锚点不补题。
- 本次代码使用原B生成/探针，冻结anchor；目标gold和正式outcome均未读取。16项针对性CPU测试通过。
- 程序绝对截止分别为提交+57600秒，即2026-11-17上海18:30:33/18:30:51。B短测推算最坏约7–8小时，16小时含长序列、加载与排队余量；不是平台费用/释放保证。
- 唯一集合observer/manifest.json由watch_acquisition.py每30秒读取。任何任务失败、deadline、连续3次查询失败或全部成功时暂停云查询、codex queue --resume exact executor；本地ACK后observer退出。普通状态不通知planning。
- 恢复后先核对watch-state/任务证据并写ack-事件ID，保留失败路径，闭合故障后仅续无效/缺失pair；最终独立回读732成员/覆盖/资源/所有job与monitor终态后发唯一GATE_C_FINAL_AUDIT。不得自行PASS或进入D。

本地后台进程依赖本机在线；CLI入队不是已恢复执行证明，须由接收执行器ACK。最终收件规划线程与fallback见handoff。
