# c3 保存/重载/发布工程修复

c2 task `01a1ae1019b576ebff6882c740f49842` 已实时核为 FAIL，rank0 TimeoutExpired，非OOM。
reload_progress停在staging checkpoint/weights.pt，尚未进入独立reload；正式epoch没有开始。
只读OSS对象metadata确认weights.pt存在，大小8822979232 bytes。不能把存在视为内容或重载成功，也不宣称已获得底层文件系统阻塞栈。

c3将checkpoint直接保存到云节点/tmp新目录，fresh子进程读取本地checkpoint完成合成输入对齐后，顺序发布checkpoint/config/tokenizer/base_config及合成reference到fresh OSS输出根；逐文件记录大小，全部关闭且大小核对后才发布reload.json。
这避免同一作业立即从挂载回读刚保存的大文件；最终还须独立核对OSS持久化对象。训练配方、成员、LR、batch与scope保持冻结。

两项epoch合成测试、py_compile及diff --check exit0；新包本目录package，c1/c2历史包不改。终态仍由同一C executor负责，未进入D。
