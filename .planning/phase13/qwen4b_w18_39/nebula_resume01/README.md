# Qwen3-4B [18,22) 星云续跑包

来源为星云任务 01a2063ec16b7183d904afdb429d8a08。候选任务名为 expr_w18_q4b_g39_resume_20261123173641。提交器默认只打印配置，实际提交需要显式传入 --submit。

OSS 工作目录为 oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/q4w18g39_neb_20261123103121_resume01/ 。前两组完整结果位于 output/groups/，第三组核验通过的历史记录位于 seed/。新生成的题目先写独立记录，分片写完后发布 shard 和 done，80 份分片完成后发布组级 _SUCCESS.json。重启时按已发布的文件恢复，忽略临时文件。节点和子进程日志写入每次启动独有的 output/attempts/ 子目录。

沿用双节点共 16 张 L20Z、每卡 5 个独立进程、弹性队列、原生成参数和面板。恢复验证使用 test_restart.py，无需 GPU。历史复用与待生成题数见 reuse_audit.json。
