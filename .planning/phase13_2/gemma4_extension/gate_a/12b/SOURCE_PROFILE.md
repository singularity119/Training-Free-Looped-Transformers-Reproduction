# Gemma 4 12B-it · Gate A source profile

2026-11-19。冻结副本：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/frozen_ckpts/google/gemma-4-12B-it/`。仅读取小型 metadata/tokenizer，无权重下载、真实 forward、GPU 或云写入。

## Metadata 与来源

已成功下载 config.json、generation_config.json、tokenizer_config.json、chat_template.jinja、FREEZE_MANIFEST.json、tokenizer.json，各命令 exit 0。读取方式：`ossutil cp <exact object> <external destination> --quiet --endpoint oss-cn-zhangjiakou.aliyuncs.com --retry-times 0 --connect-timeout 5 --read-timeout 30`。

本地文件位于 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/gemma4_extension/gemma-4-12B-it/metadata/`。副本携带的 FREEZE_MANIFEST 声明 repository=`google/gemma-4-12B-it`、revision=`43c9d014b231474fa7212dbb48a762566c2b255d`，因此有副本来源记录。此为来源 manifest 声明；本 Gate 未独立比较 HF 权重内容或执行真实 load，不将其描述为独立权重一致性验证。manifest 记录单个 model.safetensors 为 23,919,549,408 bytes。

config 实际为 Gemma4UnifiedForConditionalGeneration / gemma4_unified；text_config 48 层、hidden3840、per-layer input0、vocab262144、sliding_window1024、num_kv_shared_layers=0。40 sliding 与 8 full，五 sliding 后一 full。头尺寸 local256/global512、query heads16、local KV heads8/global KV heads1、attention_k_eq_v=true。softcap30，tie_word_embeddings=true，BF16。use_bidirectional_attention="vision" 不能被当作文本双向授权；本阶段纯文本 eager 路径。层数符合冻结候选定义。

## 生成和模板绑定

generation_config 的 EOS 为 `[1,106,50]`，pad0、bos2；tokenizer 对应 `<eos>`、`<turn|>`、`<|tool_response>`，pad `<pad>`、bos `<bos>`。顶层 config EOS `[1,106]`、text_config EOS1、tokenizer EOS1 是不同层级的配置；完整原生停止列表来自明确存在的 generation_config，不应只取 tokenizer.eos_token_id。源 do_sample=true、temperature1、top_k64、top_p0.95；按已授权实验显式 do_sample=false，保持 EOS 列表，采样参数不影响 greedy。

12B source generation_config 另有 `suppress_tokens=[258883,258882]`，对应 `<audio|>` 和 `<image|>`，没有 repetition penalty 等其他额外 processor 设置。手动 greedy 须在选下一 token 前复现该 suppress；H/KL 的原生投影使用 softcap 后、processor 前的 logits，不把 -inf suppress 后分布当作原生 LM 输出。

chat_template 的参数确为 enable_thinking，默认 false。文本 user 消息、add_generation_prompt=true、enable_thinking=false 的最终模型起始串为 `<|turn>model\n<|channel>thought\n<channel|>`；这是模板自身关闭 thinking 的结果，必须保留，与 E4B 结尾不同。不套用 Qwen 空 think 字符串。

## 固定源码与投影

采用 `transformers==5.11.0`，不是 config 中的 5.10.0.dev0 声明。已从该发行 wheel 提取源码，官方对应 tag 为 https://github.com/huggingface/transformers/tree/v5.11.0/src/transformers/models/gemma4_unified 。本地固定源码在 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/gemma4_extension/source_5_11_0/transformers/`；含 gemma4、gemma4_unified、cache_utils.py 和 masking_utils.py。

Conditional 的 text decoder 是 `model.model.language_model`，其中 layers/norm/embed_tokens；LM head 是 `model.lm_head`。原始最后残差应在 text norm 前取得。官方 CausalLM/Conditional 均先执行 norm，再 lm_head，再依次 `logits / 30`、tanh、`* 30`；在原生 dtype 下完成 softcap 后才转换 float64 作全词表概率。generation 的停止和 logits processors 不属于原生投影。

分层 DynamicCache、local/global mask 与位置编码由同 Gate profile/adapter 工程证据记录。当前副本无跨层 KV sharing；不可直接继承 E4B producer/consumer 约束，也不能混用两种层的 KV 头数和head dim。eager 是当前冻结 attention 路线，真实 dispatch 和 GPU 数值闭合由 B 验证。

## 隔离环境

新环境路径 `/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python`，Python3.12.14，不修改原 Qwen 环境。安装命令 `python -m pip install --index-url https://mirrors.aliyun.com/pypi/simple/ transformers==5.11.0 torch==2.10.0 numpy==2.4.3 pytest==9.0.2 pillow==12.1.1` exit0；`python -m pip check` exit0，无坏依赖。完整版本由 `../资产/数据/phase13_2/gemma4_extension/environment_freeze.txt` 保存。

实际 imports Gemma4UnifiedForCausalLM/TextConfig/ForConditionalGeneration 以及非 Unified 对应类全部成功（exit0）。`AutoTokenizer/AutoConfig/GenerationConfig.from_pretrained(metadata,local_files_only=True)` 成功，实例 GemmaTokenizer/Gemma4UnifiedConfig，L48、generation EOS[1,106,50]、pad0、suppress=[258883,258882]。用合成 user 文本 `Give a final answer.` 实际渲染 thinking-off 模板末尾与上述一致，P0最后token为 `<channel|>` id101，属于有效输入；不得按 special token 排除规则改位置。这里仅运行分词器/配置，没有权重加载或forward。

固定5.11.0安装源码的模型forward参数和返回字段是 `past_key_values`，不是其他版本的 `cache`。工程实现必须以此固定版本为准。CPU fixture 由 executor 整合验证，不声称真实 checkpoint 已加载。
