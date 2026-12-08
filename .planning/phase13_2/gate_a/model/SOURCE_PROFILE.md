# Gate A 模型与源实现核验

日期：2026-11-16。本证据只覆盖小型 metadata、固定源码与 CPU 环境；没有下载 4B 权重，没有真实 GPU/权重加载。

## 来源与读取

- 用户指定 `oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3.5-4B/`，不推定与 HF 任一 revision 一致。
- `ossutil cp <上述前缀>/<文件> <本地目录>/<文件> --quiet --endpoint oss-cn-zhangjiakou.aliyuncs.com --retry-times 0 --connect-timeout 5 --read-timeout 30` 成功读取 config.json、tokenizer_config.json、chat_template.jinja、model.safetensors.index.json、tokenizer.json（各 exit 0）。本地目录为 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/model_metadata/`。
- generation_config.json 的 HEAD 返回不存在（exit 2）；运行须显式设置生成参数与 tokenizer EOS/pad，不能依赖不存在的生成配置。首次默认 endpoint 读取缓慢，显式 endpoint 后成功。
- `config.json` 声明的 `transformers_version=4.57.0.dev0` 不用作环境选择依据。固定采用可直接读取并安装的 `transformers==5.3.0` PyPI release；官方源入口 https://github.com/huggingface/transformers/tree/v5.3.0/src/transformers/models/qwen3_5 。wheel 源文件已提取到上述目录 `v5.3.0/transformers/models/qwen3_5/`。

## 架构与加载 profile

- `Qwen3_5ForConditionalGeneration`；text_config 为 32 层、hidden_size 2560、vocab_size 248320、BF16、32 层中 24 linear_attention 与 8 full_attention，按三线性加一 full 重复。max_position_embeddings 262144。
- full attention：16 query heads、4 KV heads、head_dim 256。linear attention：16 key heads、32 value heads、key/value head_dim 128、conv kernel 4。
- 权重索引 `metadata.total_size=9319737856` bytes，两分片；存在 15 个 `mtp` 张量。v5.3.0 源明确 `_keys_to_ignore_on_load_unexpected=[r"^mtp.*"]`，普通 forward/generate 不执行 MTP。B 必须保存真实 loading_info 并核验无意外缺失。
- 权重索引的实际 text layer 路径共 32 个，linear_attn 24 个、self_attn 8 个，与 config 一致；`model.language_model.norm.weight` 存在，独立 `lm_head.weight` 不存在，与 config 的 `tie_word_embeddings=true` 和 Conditional 类的 head/embed tied-weight 声明一致。
- 推荐先用明确的 `Qwen3_5ForConditionalGeneration.from_pretrained(local_model_dir, dtype=torch.bfloat16, attn_implementation="eager", output_loading_info=True)`，文本输入，不传图像/视频。此为 B 待验证命令路径，不是 Gate A 已完成加载。
- Conditional 模型的 text decoder 为 `model.model.language_model`，其中 `layers`、`embed_tokens`、`norm`；head 为 `model.lm_head`。`Qwen3_5ForCausalLM` 小随机 fixture 的 decoder 则为 `model.model`。final norm 在 TextModel 最后执行，raw 最终 residual 须在 norm 前采集。
- tokenizer 为 Qwen2Tokenizer；实际 tokenizer.json 的 eos `<|im_end|>` id 为 **248046**，pad `<|endoftext|>` id 为 **248044**。这与 text_config.eos_token_id=248044 有差异，且无 generation_config.json。已上报并由规划核对后冻结运行覆盖：单 EOS 248046、pad 248044，不改源 config，不添加字符串 stop，不设置双 EOS（control/contract 为授权依据）。模板 `enable_thinking=False` 显式渲染闭合空 `<think>\n\n</think>\n\n`。不得复用旧 input_ids。

## 原生缓存、mask 与生命周期

- `Qwen3_5DynamicCache` 所有实例字段：`layer_types`、`transformer_layers`、`last_linear_layer`、`key_cache`、`value_cache`、`conv_states`、`recurrent_states`。四个状态字段均为每层列表，空值为 None。
- `has_previous_state` 是从 last_linear_layer 的 conv_states 是否非 None 计算的 property，不存在独立可写 flag。`get_seq_length()` 从第一个 full-attention KV 长度读取，不是固定尺寸 linear state 的长度；本 release 无独立 seen-token counter。
- full attention KV 更新为拼接并替换列表元素。linear prefill 更新 conv/recurrent 列表元素；single-token cached decode 的 conv 更新可原地写 tensor。事务必须克隆状态内容，不能只保存引用或长度。
- linear cached 分支条件是 cache 存在、has_previous_state、seq_len==1 且 cache_position 非 None。多 token cached chunk 不等价于逐 token replay；Panswer 必须原生单 token 增量 replay。
- TextModel 创建 full causal mask 和单独 linear mask；每层按 layer_type 路由，传 `position_embeddings`、`attention_mask`、`position_ids`、`past_key_values`、`use_cache`、`cache_position` 与 kwargs。linear mask 在 cached decode 或全有效输入时为 None。每层 hook 保存该层原生 kwargs 可保留路由。
- Conditional 外层有 `model.model.rope_deltas` 可变状态；独立题目应清空，重新生成位置。无图像文本生成的 generation position 方法设零 rope_deltas。
- CPU 环境不安装 flash-linear-attention/causal-conv1d，使用源码提供的 torch fallback；真实 GPU 若改用融合 kernel，需要 B 用同一固定环境重新验证并冻结，不能将 CPU fallback 数值验证当作融合路径验证。

## B 最小预检建议（估计，不是测量）

先单卡、batch 1、BF16、eager/no fused linear kernel，以合成短 prompt 和固定 teacher-forced 8-token decode 运行 native、四相位 loop transaction、双位置 replay 及 final norm/head closure；随后加入代表性真实 prompt 长度测量峰值。只在获权 debug 资源内运行，总预算小于 30 分钟；短路径预计 5–15 分钟含加载，必须据实际环境修订。模型原始索引约 8.68 GiB，建议首次至少 24 GiB 可用显存，48/80 GiB 更便于代表性长 prompt；不以此确定正式 packing。KV cache 约每序列每 token 32 KiB，8K token 约 256 MiB，另有 linear state、事务副本、模型/activation/full-vocab logits 和 CUDA 开销；长 prefill eager attention 可远高于此，必须实测。正式 8192 生成和吞吐/费用不由此估计替代。

## 本地环境与实际 metadata 加载

隔离解释器 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/venv_gate_a/bin/python`，Python 3.12.14；由现有 Codex Python runtime 以 `-m venv` 创建，没有更改共享环境。

安装命令（exit 0）：`python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ transformers==5.3.0 torch==2.10.0 numpy==2.4.3 pyarrow==23.0.1 pytest==9.0.2`。最初 PyPI 直连下载过慢，终止该下载后改用相同固定版本镜像。完整依赖版本为 metadata 目录下自动生成的 `environment_freeze.txt`；`python -m pip check` exit 0，`No broken requirements found.`。

实际 import `Qwen3_5ForCausalLM`、`Qwen3_5TextConfig`、`Qwen3_5ForConditionalGeneration` 成功（exit 0）。只从上述本地 metadata 调用 `AutoTokenizer.from_pretrained(..., local_files_only=True)` 与 `AutoConfig.from_pretrained` 成功：实例分别为 TokenizersBackend 与 Qwen3_5Config；num_hidden_layers=32、tokenizer EOS=248046、pad=248044、config EOS=248044。实际 `apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)` 的 assistant 后缀为闭合空 think 段，与源模板一致。未实例化/加载真实 4B 权重。
