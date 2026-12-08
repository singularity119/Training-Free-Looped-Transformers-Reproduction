# B_ATTEMPT_FAILED_REPAIR_READY — 非终态

2026-11-17，job4503734/任务页5088154/fission21539246。
平台独立回读FAILED，trainingStartTime=00:19:25、trainingEndTime=00:24:21。
这些是平台训练时间字段，不等于已闭合的资源分配/释放或计费时间。

## 直接证据与归因

从本次attempt02只读取回5个白名单文件至`attempt02_evidence/`：
base_environment.json、dependency_install.json、launch.json、process_exit.json、process.log。

- 入口已运行：Python3.12.13、镜像原Torch2.10.0+cu128，torch origin在/opt/conda。
  省略quota_project后已进入真实容器入口，不能再沿用前次139999资源匹配诊断。
- pip目标为`/jindofs_temp/users/557030/tflt/phase13_2/gate_b/attempt02/deps`，
  将31包的小文件安装到Jindo/OSS挂载。包下载和安装输出之后出现“Successfully installed”。
- 随后的确定性异常是bootstrap_env.py行47的subprocess.TimeoutExpired：
  pip进程在180秒内没有返回。process_exit为exit1、timed_out=false、elapsed181.066秒。
  timed_out=false表示外层程序deadline没有触发；是内层pip步骤自己的180秒超时。
- 源码在pip成功返回后才启动preflight；本次该条件未达到，没有runtime/loading_info/
  native_generation/cache_checks等证据。因此尚未执行模型加载或GPU数值验证。
- OSS存在依赖文件的部分写入。直接退出原因已明确；Jindo大量小文件目标移动/写入是
  有依据的耗时风险。没有性能采样，故不声称每一秒均已因果归于挂载IO，不把打印成功
  当作安装进程成功，也不把本次归为模型错误/OOM。

## 已完成最小本地修复

commit=`83a472f6c3c28fc56f98feaaed0d99eeab5c6f45`，未push。
新包`gate_b/bundle_v3.zip`，60,188 bytes，未上传。

bootstrap将pip --target改为新建容器本地`/tmp/p132b_deps_<unique>`，不在Jindo上
写依赖树；OSS仍保存命令/日志/路径和数值证据。每次新目录，不复用/覆盖旧失败deps。
Torch/CUDA原位置、31个依赖版本、no-deps/only-binary、180秒pip上限、提交+1500秒
绝对deadline、24分钟入口预算和终止宽限均不变。模型、数据、数值与预检范围不变。
这里只改安装目标，不通过放宽超时掩盖失败。需要下次运行验证本地安装是否足够快。

针对性CPU `tests/test_phase13_2_budget.py`：5 passed in0.09s，新增检查确保生成独立
/tmp目标且pip命令不含Jindo；git diff --check通过。没有重复A/模型数值套件。
新包按源文件直接逐字节构造；旧bundle_v2、failed output与依赖文件均保留。

## 权限与交接

ACK4503734_FAILED已落；PID80973已退出、锁释放、active=false，outbox为agent_acknowledged。
没有继续轮询、重提、上传新包或修改远端；不将程序退出视为平台资源释放。

请求planning审核本次有根因的最小修复，并明确是否授权bundle_v3新前缀p132b3、
fresh attempt03、容器/tmp隔离依赖写入及一次单A100默认小卡池重提（仍省略quota_project）。
当前small_pool_retry只授权已失败的这一次，故本executor不会自行再次提交。
这不是Gate终态；必须真实模型/双位置/缓存/代表性资源证据闭合才可提交最终审计。
