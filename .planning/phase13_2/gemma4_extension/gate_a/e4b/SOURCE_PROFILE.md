# Gemma 4 E4B-it · Gate A source profile

2026-11-19。冻结副本：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/frozen_ckpts/google/gemma-4-E4B-it/`。仅读取小型 metadata/tokenizer，无权重下载、真实 forward、GPU 或云写入。

## Metadata 与来源

已成功下载 config.json、generation_config.json、tokenizer_config.json、chat_template.jinja、FREEZE_MANIFEST.json、tokenizer.json，各命令 exit 0。读取方式：`ossutil cp <exact object> <external destination> --quiet --endpoint oss-cn-zhangjiakou.aliyuncs.com --retry-times 0 --connect-timeout 5 --read-timeout 30`。

本地文件位于 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/gemma4_extension/gemma-4-E4B-it/metadata/`。副本携带的 FREEZE_MANIFEST 声明 repository=`google/gemma-4-E4B-it`、revision=`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`，因此有副本来源记录。此为来源 manifest 声明；本 Gate 未独立比较 HF 权重内容或执行真实 load，不将其描述为独立权重一致性验证。manifest 记录单个 model.safetensors 为 15,992,595,884 bytes。

config 实际为 Gemma4ForConditionalGeneration / gemma4；text_config 42 层、hidden 2560、per-layer input 256、vocab 262144、sliding_window 512、尾部 num_kv_shared_layers=18。35 sliding 与 7 full，五 sliding 后一 full。头尺寸 local256/global512、num_attention_heads8、KV heads2、attention_k_eq_v=false。softcap=30，tie_word_embeddings=true，BF16。层数符合冻结候选定义。

## 生成和模板绑定

generation_config 的 EOS 为 `[1,106,50]`，pad=0、bos=2；tokenizer 对应 `<eos>`、`<turn|>`、`<|tool_response>`，pad `<pad>`、bos `<bos>`。顶层 config EOS `[1,106]`、text_config EOS1、tokenizer EOS1 是不同层级的配置；完整原生停止列表来自明确存在的 generation_config，不应只取 tokenizer.eos_token_id。源 do_sample=true、temperature1、top_k64、top_p0.95；按已授权实验显式 do_sample=false，保持 EOS 列表，采样参数不影响 greedy。本文件无 suppress_tokens、repetition penalty 或其他额外 logits processor 设置。

chat_template 的参数确为 enable_thinking，默认 false。文本 user 消息、add_generation_prompt=true、enable_thinking=false 的最终模型起始串为 `<|turn>model\n`；不套用 Qwen 空 think 字符串，不手动补 12B 的 thought marker。模板支持 reasoning 字段，但本次原始 user_message 不含这种模型推理字段。

## 固定源码与投影

采用 `transformers==5.11.0`，不是 config 中的 5.5.0.dev0 声明。已从该发行 wheel 提取源码，官方对应 tag 为 https://github.com/huggingface/transformers/tree/v5.11.0/src/transformers/models/gemma4 。本地固定源码在 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/gemma4_extension/source_5_11_0/transformers/`；含 gemma4、gemma4_unified、cache_utils.py 和 masking_utils.py。

Conditional 的 text decoder 是 `model.model.language_model`，其中 layers/norm/embed_tokens；LM head 是 `model.lm_head`。原始最后残差应在 text norm 前取得。官方 CausalLM/Conditional 均先执行 norm，再 lm_head，再依次 `logits / 30`、tanh、`* 30`；在原生 dtype 下完成 softcap 后才转换 float64 作全词表概率。generation 的停止和 logits processors 不属于原生投影，轨迹保留原生 softcap 后 logits。

per-layer input、共享 KV 和 cache 的具体执行绑定由同 Gate 的 profile/adapter 工程证据记录；共享 consumer 的当前前向 KV 与历史 cache 不可混为一组长度。eager 是当前冻结 attention 路线，真实 dispatch 和 GPU 数值闭合由 B 验证。

## 隔离环境

新环境路径 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python`，Python3.12.14，不修改原 Qwen 环境。安装命令 `python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ transformers==5.11.0 torch==2.10.0 numpy==2.4.3 pytest==9.0.2 pillow==12.1.1` exit0；`python -m pip check` exit0，无坏依赖。完整版本由 `../资产/数据/phase13_2/gemma4_extension/environment_freeze.txt` 保存。

实际 imports Gemma4ForCausalLM/TextConfig/ForConditionalGeneration 以及 Unified 对应类全部成功（exit0）。`AutoTokenizer/AutoConfig/GenerationConfig.from_pretrained(metadata,local_files_only=True)` 成功，实例 GemmaTokenizer/Gemma4Config，L42、generation EOS[1,106,50]、pad0、suppress=None。用合成 user 文本 `Give a final answer.` 实际渲染 thinking-off 模板末尾与上述一致，P0最后token为换行id107。这里仅运行分词器/配置，没有权重加载或forward。

固定5.11.0安装源码的模型forward参数和返回字段是 `past_key_values`，不是其他版本的 `cache`；E4B TextModel 逐层保留完整当前序列，LM head 才按 logits_to_keep 切片。工程实现必须以此固定版本为准。CPU fixture 由 executor 整合验证，不声称真实 checkpoint 已加载。
