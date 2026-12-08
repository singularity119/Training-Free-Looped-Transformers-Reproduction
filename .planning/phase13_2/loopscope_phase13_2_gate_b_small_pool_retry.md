# Gate B默认小卡池参数修正与一次重提

2026-11-17，用户给出失败原文：错误码139999，current projectName is not match resource, projectName:default；随后明确“不加--quota_project参数，用的就是小卡池”。本补充为最新授权，覆盖A100补充中的显式default及先前禁止第二attempt限制，仅限下述一次有根因的修复重提。

绑定executor仍01a1e4b7-f632-7b43-b2cc-28c747a3884f，Astra/high不变。保留job4503723/任务页5088142/fission21539169的FAILED记录、请求与空输出证据。资源匹配错误来自用户提供的平台报错；不推断实际GPU分配/费用为零，也不诊断为OOM/模型错误。

立即按单A100、train_node_num=1重提一次，彻底省略--quota_project（不传default、不传空字符串，也不在payload/common_config里补同义额度字段）。这是用户指定默认小卡池的正确传参，不改变卡型、数量、镜像、模型、数据、科学参数或预检范围。使用已验证bundle_v2；输出采用fresh attempt02，提交前重设本次submission_started+1500绝对deadline，不复用上次已过期deadline。包若无需改动则复用已上传只读包，不覆盖失败输出。

记录参数差异和新任务名/任务页ID/真实job ID，中文描述加“修正默认小卡池参数，省略quota_project后重提”。明确拒绝且未创建真实job的纯字段修正可继续同一逻辑请求，响应不明先回读去重。此次真实job如再失败，先诊断回planning，不机械再提交。既有程序deadline、隔离依赖、短范围、脚本监控/ACK与人工停止兜底沿用。真实job存在后绑定唯一observer，旧失败observer保持关闭。

本阶段后续资源规则同步解释：预检/小批量A100总1–4卡使用默认小卡池，必须省略quota_project；全量16卡A100仍显式quota_project=a100_agi_large_16。无额外科学或跨Gate权限。
