# 12B profile / source API evidence

2026-11-19。绑定离线 config 的48层、hidden3840、per-layer-input0、shared0、sliding1024；候选 B15…B33，width4，start15…29，共15窗。各候选Native可打分，但本证据不将任何候选标为真实Loop已验证。

固定 Transformers 5.11.0，官方源码：

- https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/models/gemma4_unified/modeling_gemma4_unified.py
- https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/cache_utils.py
- https://github.com/huggingface/transformers/blob/v5.11.0/src/transformers/masking_utils.py

本地源码在外层 `资产/数据/phase13_2/gemma4_extension/source_v5_11_0/`，与已安装5.11.0 wheel直接文本相等。`Gemma4UnifiedTextAttention` 的sliding层使用8个KV heads×256维，full层使用1个KV head×512维，后者 `attention_k_eq_v=true`，K/V共用投影但随后各自norm处理。位置编码和mask都按层型路由。无per-layer输入、无共享KV消费者；源码仍会在最后同型层46/47写入当前前向共享dict，但没有后续层消费它。

重要的实际实现行为：`cache_utils.py` 1459–1460行在字段存在时做 `layer_types[:-num_kv_shared_layers]`。此模型值0使列表变空，随后原生 `DynamicCache` 使用lazy `DynamicLayer`，保留全长KV。当前实现未改HF源码或注入替代cache。1024仍是attention mask的滑窗宽度，不能据此假设缓存被截断至1024；B必须按全长实际缓存测显存。`profile.json`逐层明确实际cache类型和此限制。

CPU测试直接建立原生Unified config与DynamicCache，确认初始layers为空、update后为DynamicLayer，4-token合成滑窗下cache仍保存6token；同时确认eager full/sliding mask均返回有效4D加性mask，sliding屏蔽窗外token、full保留历史且屏蔽未来。测试也对48层原生attention的共享字段做对照。

```sh
PYTHONPATH=src ../资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python -m pytest -q tests/test_gemma4_extension_profile.py
```

6 passed，2.29s，exit0。原始边界经decoder.norm、lm_head后依次除30/tanh/乘30；真实末层logits对齐、GPU dispatch与Loop事务仍由各自证据给出，不由profile宣告完成。

`calibration_reuse.json`复用既有366题（70/256/20/20）及顺序，没有重抽或读取预测。两模型使用相同的原始任务正文，随后分别应用原生模板分词。
