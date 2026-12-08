# D4/D5/D6普通LoopK2真实producer与路由核查

2026-11-03。按control最新工程audit授权，只读本地Git对象及已保存运行证据；未切checkout、修改实现、执行模型、访问云/SSH。以下`commit:path:L`行号均实际用`git show <commit>:<path> | nl -ba`核对，不把当前文件名当历史版本。

## 核心发现

历史D4/D5/D6普通LoopK2的`make_runtime(cell)`均返回`None`；当前Phase13普通LoopK2则创建非空`Phase13Runtime("LoopK2")`。因此实际不同的是**strategies._damped_euler内None/非None分支与附加观测计算**，不是wrapper另选了窗口、KV策略或Euler公式。当前LoopK2分支最终`result = delta`，没有对模型残差施加谱投影。静态可以确认此分支差异存在；不能据此宣布它造成了ACC变化。

`wrapper.py`、`strategies.py`、`config.py`、`cache.py`从D4的ba218fc到D6的b1130f8及本次HEAD014cb577没有Git内容差异；本次这些路径也没有工作树dirty差异。D4两个批准producer之间的run_phase11_accuracy/phase11_runtime/phase11_panel/phase11_adapter及上述核心也无差异。这里是Git对象和工作树直接diff，不是模型数值等价实验。

## 1. 实际producer绑定

|实验|采集producer|直接运行绑定证据|不能混同|
|---|---|---|---|
|D4|5fc00f067773b2a20e355bf4def462781214b99f、ba218fc60cc7eb3bd0e45a7e30002549b4404357|`.planning/phase11/gate_d4_final_execution_evidence_20261013T141800Z.json:606–612`同时列observed source_commits与approved_source_commits|f40cd502是后续S2分析源码，不是所有raw采集producer|
|D5 GPQA repeat1/2|4d9bd140c9c8217252024a72651a90cd8ad3894c|`.planning/phase11/gate_d5_analysis_summary_20261015.json:35`明确raw_producer_commit；`gate_d5_recipe.json:1`GPQA条目source_commit同此，reference_producer_commit=ba218fc|bb7c147/dfdc881为分析修复版本；GPQA的reference_producer不是D5新采集source|
|D6|b1130f8ca66140d4c2d4add5078c6eab64b07535|`.planning/phase11/gate_d6_execution_binding.json:5–8`绑定source_commit/stage/source/run_root；git_archive_exit和deployment_exit均0；D6 acceptance:3再次记实现commit|a5405d27是终态证据提交，不是本次推断采集入口的依据|

D4源集合来自完整raw闭合摘要，不是逐条source本地映射；本核查未取得HPC raw重做绑定。但两个批准source相关路由相同，因此不影响“普通Loop为None路径”的结论。D5/D6有已保存source绑定及验收，本轮没有重新远端独立读取实际Python模块路径。

## 2. 历史调用路径（确切对象）

### D4：5fc00f0和ba218fc

1. `src/tflt/loopscope/phase11_panel.py:100–112`：Native独立；普通Loop cell=`gpqa_main-q4-w15-18-k2-loop`，arm=`Loop`、window `[15,18]`、boundaries `[15,19]`、k2、direction_policy=None、strength0、intervention_mode=None。Online C2是另一cell，arm=Online/current_t/strength.5。
2. `scripts/loopscope/run_phase11_accuracy.py:238–244`：`runtime=make_runtime(cell)`；只有Native跳过looped_model；普通Loop仍正常安装Loop wrapper。
3. `src/tflt/loopscope/phase11_runtime.py:188–195`：合法arm仅Native/Loop/Online；`arm != Online: return None`。所以普通Loop没有Phase11Runtime，不会拟合方向或调用谱干预。
4. `scripts/loopscope/run_phase11_accuracy.py:118–123`：LoopConfig使用cell window/k，block、damped_euler、alpha1、beta0、cachefirst、decodefull、residual_transform=runtime(None)。
5. 同producer`:258–273`：完整原token IDs，attention全1、greedy、num_beams1、use_cache=True、8192，进入generation_forward_context后model.generate。`phase11_adapter.py:54–118`监控完整prefill和逐token递增KV；runtime=None仍监控cache，但不建立方向question/forward context。

### D5：4d9bd14

- `scripts/loopscope/phase11_d5_instruct.py:15`导入上述`acquire_row/load_runtime`；`:18–29`从同build_panel选普通K2/K3与两个谱方法；`:161–163`直接调用共用acquire_row。
- 同文件`:93–98`要求非Online（包括普通Loop）telemetry不得出现online runtime字段。这是对正常路由的额外记录检查。
- 此commit的`run_phase11_accuracy.py`与`phase11_runtime.py`相关代码与ba218fc相同（直接Git diff为空）；因此同样None路径。D5变化为运行种子/独立输出及checkpoint绑定，不是把普通Loop改为Online。

### D6：b1130f8

- `scripts/loopscope/phase11_d6.py:16`导入共用acquire_row；`:20–40`从同build_panel映射`cot_loop_k2`和`direct_loop_k2`，只有Online臂增加full/prefill_only；普通Loop的damping_scope=`none`，arm仍Loop。
- 同文件`:202`调用共用acquire_row。`run_phase11_accuracy.py:245–251`仍make_runtime和非Native安装wrapper。
- `src/tflt/loopscope/phase11_runtime.py:194–201`普通Loop依旧return None。新增damping_scope参数只影响真正Online runtime，不能把普通Loop的none解释为decode_mode=bypass。
- `run_phase11_accuracy.py:118–123`仍cachefirst、decodefull、block、damped_euler。D6允许prefill-only的是谱衰减作用范围，普通Loop迭代保持full。

## 3. 与当前Phase13不同的真实分支

当前静态参照HEAD `014cb577e387fde976bf9b649d066f3577686c9b`；该HEAD是本轮读取工作树状态，不冒称所有云raw由此HEAD新生成。当前具体bundle/raw source绑定由主执行线程另核。

`src/tflt/loopscope/phase13_runner.py:148–149`：除Native外所有臂创建Phase13Runtime；`:130–135`传入residual_transform。故普通LoopK2也为非None。`phase13_runtime.py:102`只有C2创建legacy Phase11Runtime，普通LoopK2没有legacy。

在两时期共同不变的`src/tflt/strategies.py:58–69`：

```python
step = alpha / float(k)
if transform is None:
    for _ in range(k):
        x = x + step * residual(operator, x)
    return x
for t in range(k):
    delta = residual(operator, x)
    delta = transform(delta, t)
    x = x + step * delta
return x
```

`residual`在`:24–26`就是`operator(x)-x`。K2/alpha1均step=.5。None与identity-transform分支的张量主更新表达式相同；非None路径多callback而不是不同Euler阶数/多一次block调用。

当前callback正常路径额外工作：
- `phase13_runtime.py:171–200`prefill每轮从valid prompt positions提取行、FP32 exact SVD（fit_spectrum:30–39；CUDA driver=gesvd）、写bank/统计；LoopK2选择空basis/coeff，不用其投影变换。
- `:203–206`C2调用legacy，而LoopK2直接`result=delta`，原残差张量返回；不是clone/cast后替代delta。
- `:211–238`norm/变化/projection统计及详细诊断（如启用），最后`:240`返回result。`float(tensor)`及有限性检查有同步/额外计算开销；代码没有对LoopK2 delta原位修改。
- 附加SVD/内存分配/同步及生命周期状态可能改变执行时序与资源负载，但本轮无数值实验，**未证实这些导致生成token或ACC变化**。不能把此潜在影响写成已找到根因。

## 4. wrapper/KV/窗口未见由非None导致的分支变化

共同`wrapper.py:56–79`将inclusive15..18四层包成一个LoopBlockEntryWrapper，原后3位置为identity；不是循环15..17。`:146–180`固定run_loop，body snapshot/crop cache、然后cachefirst用原hidden_states作stash pass，输出hidden替换为looped结果。此处没有检查residual_transform是否None来选不同cache路径。`:297–298`decode_mode=full永不bypass。所以两轮都是K2 body计算加first stash，缓存路径静态相同。

`LoopConfig:36`明示inclusive，`:74–78`非None仅多callable/Euler-block参数验证；不会自动改window/k/alpha/cache。None与callback差异发生在strategy，不应泛称“wrapper分支换了”。

## 5. 有效结论及最小缺口

高置信静态结论：历史普通Loop=None，当前普通Loop=identity callback；所有主Loop/Euler/KV参数及共同核心代码一致；当前普通Loop没有实际谱衰减。C2一直有非None谱变换，当前把原Phase11Runtime委托保留，可作为相邻对照，但不证明普通Loop跨平台生成必然一致。

本轮没有运行任何模型或小数值试验。要将该路径差异从“实际静态差异”升级为“造成结果差异”，至少需要同输入/同模型/同环境下None与identity路径的生成或逐步hidden对比；当前授权禁止新推理，故仅报告缺口，不执行或提交。历史与当前模型权重同一性、真实attention backend及硬件软件差异也需由现存运行证据分别界定，不由此路由audit推断。
