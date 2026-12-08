# E4B profile / source API evidence

2026-11-19。绑定离线 config 的42层、hidden2560、per-layer-input256、shared18、sliding512；候选 B13…B29，width4，start13…25，共13窗。各候选 Native 可打分与真实 Loop 已验证分列；本证据所有 `loop_verified=false`。

固定 Transformers 5.11.0，源码位于外层 `资产/数据/phase13_2/gemma4_extension/source_v5_11_0/`，同路径文件与已安装5.11.0 wheel直接文本相等。官方入口：

- https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/models/gemma4/modeling_gemma4.py
- https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/cache_utils.py
- https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/masking_utils.py

`Gemma4TextAttention` 1180–1275行：shared起点为42−18=24。最后非shared同型层为22（sliding）、23（full），它们的 `store_full_length_kv=true`；24…41同型消费层直接读取 `shared_kv_states[layer_type]`，不调用 `past_key_values.update`。producer保存的是update返回的当前完整KV张量，不能用已经裁剪的缓存替代。跨窗口供给和消费依赖完整列于 `candidates.json`。

`Gemma4TextModel.forward` 为当前前向创建 `UserDict`，传给各层；per-layer input 是 `[batch,seq,layer,dim]` 的物理层切片，作为decoder第二个位置参数传入。重复该物理层时复用原来的切片，不以虚拟迭代次数换层，不重新拟合输入。full/sliding mask、rotary均按物理层型路由。原始边界为embedding输出及每个decoder输出；最终norm仅一次，head后原生dtype依次除30、tanh、乘30。

`DynamicCache` 有24个实际缓存层；sliding为 `DynamicSlidingWindowLayer`，global为 `DynamicLayer`。窗口事务需要保留 `Cache.layers` 的成员及lazy状态、`keys`/`values`、`is_initialized`、初始化时的dtype/device，sliding另有 `cumulative_length` 和 `_sliding_window_tensor`。跨滑窗后crop不能回滚丢失的KV。共享 `UserDict` 是另一份当前前向状态，必须在回滚时同步恢复，最终stash应让窗外消费层看到保留的第一次KV。

CPU验证命令：

```sh
PYTHONPATH=src ../资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python -m pytest -q tests/test_gemma4_extension_profile.py
```

6 passed，2.29s，exit0。包含实际小尺寸attention构造的42层producer/consumer字段对照与eager因果/滑窗mask。没有加载真实权重。完整Loop事务由主执行器测试，GPU dispatch与真实模型路径待B。

`calibration_reuse.json` 保留既有 `membership_v2_logiqa256/calibration.jsonl` 的原始366条identity顺序（70/256/20/20），仅轻量读取输入字段；没有重抽、读取预测或重算结果。
