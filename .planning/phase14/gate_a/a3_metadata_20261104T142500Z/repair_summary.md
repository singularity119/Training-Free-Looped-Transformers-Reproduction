# Gate A a3：远端小型 metadata 下载修复

2026-11-04，替代已失败 a2，不改数据科学合同。

- a2 job4451953（task5026483）21:49:01–21:52:02 FAILED；实际32CPU、128GiB、零GPU，OSS/Jindo双向挂载、独立环境依赖安装正常。
- `network_events.json` 证明官方HF直连产生 URLError/OSError errno99；镜像成功下载 tokenizer.json 11,422,654 bytes，但 tokenizer_config.json 返回403。没有把errno99进一步猜测为DNS或证书问题，也没有进入源数据inspect/build。
- a2失败证据在 `../a2_cpu32_20261104T134000Z/failure_readback/`；完整保留旧路径。
- a3从官方固定revision脚本读取5个小型tokenizer/config文件及白名单数据源metadata，仅在host内存经过并上传本Gate新OSS根，无本地文件副本、无完整数据或模型权重。实际文件字节数/来源见 `small_metadata_staging.json`。
- 容器直接回读这些配置；完整parquet仍由灵境下载。保留固定repository/revision、源行号、筛选/排重/模板/split/seed和候选预算。
- 分词/筛选及verifier实现沿用已通过13项tiny合成与串并行一致性测试的版本；本次staging/bootstrap修改通过py_compile与diff检查，未重跑无关全仓测试。
- 新task5026570/job4452040，CPU-32、24worker、零GPU。旧job4451929与4451953均FAILED并释放CPU；运行＋排队总申请32/120。
- 唯一observer继续使用a1/monitor目录；旧PID70906已确认退出及锁释放，新PID74752与job4452040对应，启动后NEW查询成功且锁持有。尚无a3下载/数据完成证据。
