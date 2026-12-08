# c2：独立重载本地 scratch 恢复

c1 task `01a1add7de114c60fcbced8640d0bd09` 已实时确认为 FAIL，非用户停止。
16 rank 聚合预检覆盖459唯一成员、两次更新256/203，监督198458/有效234415 tokens，全部rank同步误差0；两步完整时间57.64/58.17秒。
rank0错误为TimeoutExpired、cuda_oom=false；独立reload子进程600秒超时。日志证明初始模型3个分片已加载完，未产生reload.json。正式epoch入口尚未开始。
具体阻塞调用栈未在c1记录，不能声称已证明唯一根因。

c2复用B已验证的工程路径：新脚本phase14_epoch_reload.py先将checkpoint和合成reference顺序复制到云节点临时scratch，再独立进程reload；保留600秒超时，增加阶段进度及180秒堆栈诊断。模型来源、训练数据、batch、LR、日程不变。c1路径与运行包保持原样。

本地两项epoch合成测试、py_compile、diff --check均exit0。
已提交task `01a1ae1019b576ebff6882c740f49842`，2worker×8GPU，弹性L20Z队列；真实运行结果待验证。
同一observer目录更新到c2，60分钟正常静默，exact executor与planning路由不变。
