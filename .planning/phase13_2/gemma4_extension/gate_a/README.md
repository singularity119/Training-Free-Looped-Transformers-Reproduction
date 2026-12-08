# Gemma 4 增量 Gate A 工程证据入口

2026-11-19。两个模型分别绑定，不复用 Qwen 模型适配器或缓存实现。源metadata/tokenizer
已读取；实际checkpoint未下载、未forward。随机CPU小模型只是工程正常路径证据。

| 模型 | 源配置与模板 | 运行参数 | 候选/366题复用 |
|---|---|---|---|
| E4B | e4b/SOURCE_PROFILE.md | e4b/runtime_binding.json | gemma-4-E4B-it/profile_v1/ |
| 12B | 12b/SOURCE_PROFILE.md | 12b/runtime_binding.json | gemma-4-12B-it/profile_v1/ |

每个profile_v1含profile.json、candidates.json、calibration_reuse.json、SOURCE_API.md。
E4B 13窗start13..25；12B 15窗start15..29。全部可Native打分，loop_verified当前全部false；
CPU结构测试不冒充真实权重候选循环准入。

隔离解释器：
`/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python`。
环境Transformers5.11.0、Torch2.10.0；完整freeze与元数据在同级外层资产目录。
在repo根执行：

```sh
../资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python -m pytest -q tests/test_gemma4_extension*.py
```

最终结果 **24 passed in 3.26s，exit0，无skip**：adapter11、probe7、profile6。
没有重跑整个项目测试或读取旧预测/轨迹。Git diff只包含新Gemma模块与测试。

## 本地适配接口

`profile.resolve_text_modules(model)`返回decoder/layers/norm/head；显式支持两模型的
ConditionalGeneration与CausalLM布局。真实加载应采用runtime_binding中的明确Conditional类，
BF16、eager、纯文本；源码仍使用past_key_values参数及输出字段。加载路径必须为B获权的
冻结副本本地路径，检查实际loading_info；本Gate没有作真实load验证。

`probe.RawBoundaryProbe(layers,norm,head,30.0)`对原始B0..BL执行norm、head、原生dtype
softcap30，再float64 softmax/H/KL。末层逐项对齐原生logits；投影按层归约以减少临时显存。
`generate_native_with_p0(...,max_new_tokens=8192,eos_token_ids=[1,106,50],suppress_token_ids=...)`
保存同条Native原始生成IDs、P0、stop_reason/terminal_token_id。12B suppress为两个源token，
E4B为空；抑制只作用于greedy选token，不作用于探针概率分布。源码generation_config的
do_sample=true按授权覆盖false；其top_k/top_p/temperature在greedy路径不参与。
`replay_answer_probe`按原始IDs逐token重建native cache。最终承诺解析直接复用冻结
`phase13_2.probe.locate_answer`，不改语法或截断策略，不重编码猜位置。

两模板均显式enable_thinking=False。E4B末端换行token107、12B空thought channel末端
token101都属于实际有效输入，P0不得剔除special token。生成后剥离已绑定终止IDs仅用于
解析文本，原始IDs仍保留。两个实际tokenizer的字母/boolean答案定位均验证通过。

`adapter.GemmaWindowAdapter(model,start,k=2,step=0.5)`仅用于当前工程循环验证；正式K/step
矩阵尚未授权。原生首遍逐层记录mask/rotary/PLE；虚拟pass回滚相同历史；stash只提交一次。
`WindowSnapshot`恢复受影响Cache.layers完整状态和当前forward的shared_kv_states；这两者
不能混为一个缓存。E4B第二positional arg是固定物理层PLE，复遍原样复用。

## 两个模型的决定性差别

E4B物理cache仅0..23，producer22保存sliding完整当前forward KV、producer23保存full KV；
24..41按层型消费共享映射。即使物理sliding cache已裁剪至window-1，共享映射仍必须保留
当前forward返回的完整KV，不能用裁剪后的cache替代。测试覆盖跨producer/consumer窗口、
窗外后续consumer看到stash后的KV、超过小模型滑窗的prefill和多token decode。

12B无跨层共享，local/global头数与head dim不同。固定5.11.0 DynamicCache存在零共享
`[:-0]`行为，因此默认lazy全长DynamicLayer而不是1024裁剪cache；本实现保持原生行为，
回滚同时处理新追加的lazy layer slots。mask仍按sliding/full生成。该差别已报规划并记入
control；B必须测实际保留长度和长序列峰值。若要更换cache实现，须明确记录并验证。

探针测试采用42/48层、缩小hidden/vocab的真实随机Conditional模型，验证native.generate
与手动greedy/suppress、softcap末层对齐和多个增量replay位置。adapter测试采用12层小型
对应模型验证状态事务。真实大权重、BF16/CUDA/eager实际dispatch、512/1024实长边界与
代表性长上下文资源均留B，不以这些CPU证据估计正式packing。
