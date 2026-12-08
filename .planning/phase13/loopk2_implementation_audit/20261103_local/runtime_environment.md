# D4–D6 vs Phase13：模型、输入与运行环境本地核对

2026-11-03；只读本地工件与Git对象，未云查询/SSH/下载/安装/推理。本文只负责runtime环境与生成输入，普通Loop实现逐调用对照由主审计整合。

## 结论边界

已证实当前2633条来自不同于旧HPC运行的软件/硬件栈；这为数值差异提供可能机制，但没有证据把Loop排名变化因果归给它。模型同名，历史绑定HF revision，当前OSS copy没有HF revision证明；既不能声称权重相同，也不能声称权重改变。普通Loop无随机采样，seed差异本身不构成输出必然变化的证据。

当前旧768与新1865的输入token、运行版本和预算已逐文件核对一致。历史D4/D5/D6完整raw/prompt/token/env大多保留在HPC，本地只有闭合回执/配置/部分工程实测，因此不能把静态渲染逻辑一致说成跨历史运行448条token已逐条相等。

## 1. 实际producer及runtime绑定

|对象|直接本地证据|确认与限制|
|---|---|---|
|D4|`.planning/phase11/gate_d4_producer_evidence.json` L2；`gate_d4_final_execution_evidence_20261013T141800Z.json` raw_closure；`gate_d4_final_delivery_20261013T141800Z.json` packet|实际raw允许producer为`5fc00f067773b2a20e355bf4def462781214b99f`、`ba218fc60cc7eb3bd0e45a7e30002549b4404357`；前者原acquisition，后者packing相关。最终分析commit不能代替producer。闭合回执8064、448×18，cell模型revision/BF16/batch1/window等已记录。|
|D5|`gate_d5_setup.json`；`gate_d5_raw_prediction_closure_20261015.json`|raw producer `4d9bd140c9c8217252024a72651a90cd8ad3894c`；102796条/28cell闭合回执确认实际配置、原tokenization及有效seed核验。闭合器`dfdc881…`不是raw producer。GPQA实际raw/env不在本地，不能用base-MMLU环境条目代替。|
|D6|`gate_d6_local_verification.json`；`gate_d6_debug_verified.json` L85；`gate_d6_formal_first_verified.json`|source `b1130f8ca66140d4c2d4add5078c6eab64b07535`；debug GPU runtime完整env在本地，formal首12条回执确认source/packing/seed/lifecycle。注意debug A40不能冒称formal GPU。|
|Phase13 reused768|`gpqa_partial_parse/20261103_snapshot/members.json`→每条raw的worker目录`command_args.json`及`env.json`|本次逐一读取实际承载768条的101个worker目录；全部source `bf308cecf7551a66615523d5b446416d57549d9b`。|
|Phase13 new1865|同members→96个worker；`gpqa_full/expand_20261103T024500Z/formal_r1/readback/node-{0,1}/runs/worker-*/command_args.json`|全部source `fbe7f044db79d8c0861405a864ab34ac0378d720`。不是随后修复55任务的producer。|

以上路径未加前缀者均相对`/Users/singularity/Desktop/tflt_digai/tflt`，phase11工件位于`.planning/phase11`，Phase13相对条目位于`.planning/phase13`。

## 2. 模型metadata与来源

- D4 closure cell直接记录模型`Qwen/Qwen3-4B-Instruct-2507`，model/tokenizer revision均`cdbee75f17c01a7cc42f958dc650907174af0554`（D4 execution L16–18）。D6真实debug env同revision（`gate_d6_debug_verified.json` L90–91）。D5 producer调用同`phase11_panel`及`run_phase11_accuracy.load_runtime`，闭合回执说已核验configuration/provenance；本地没有独立GPQA正式env逐条复读，不把这层证据升级。
- 当前197个有关worker的env一致：model同名、model_dir `/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507`，model/tokenizer revision均`UNVERIFIED_OSS_COPY`。
- 当前OSS metadata的本地副本在外层`资产/数据/phase12/gate_a_resource_20261026/`。`commands.json`记录从同users/270228模型OSS根读取`config.json`等成功；config为Qwen3ForCausalLM、36层、hidden2560、32Q/8KV heads、head_dim128、intermediate9728、vocab151936、rope_theta5000000、context262144、rope_scaling=null、BF16、tie_word_embeddings=true、attention_dropout0。index metadata总weight size8045591552，3个safetensors分片。`transformers_version=4.51.0`是模型保存metadata，不是实际运行库版本。
- metadata足以核对架构/默认token，但不能证明权重字节与HF cdbee revision一致。当前load_runtime实际检查model_type/layers/hidden/context/rope_scaling/dtype/nativeEOS/pad；这些检查成功也不等于权重一致。
- 本地D4–D6没有找到绑定HF cdbee的完整`generation_config.json`或权重manifest；不能用当前OSS下载副本倒推历史HF generation默认值。

## 3. 生成、输入、RNG矩阵

|项|D4/D5/D6 CoT普通Loop|当前Phase13|实际差异判断|
|---|---|---|---|
|模型加载|HF名称+exact revision，local_files_only，BF16，`.to(cuda).eval()`；`run_phase11_accuracy.py`历史5fc对象L125–154|本地OSS映射目录，BF16/eval；`scripts/loopscope/phase12_worker.py` L96–121|来源绑定不同；权重是否不同未验证|
|greedy|`do_sample=False,num_beams=1,use_cache=True,max_new_tokens=8192`（历史acquire_row L263–270；D5/D6复用）|同四项，另显式`repetition_penalty=1.0,pad_token_id,eos_token_id`（`phase13_runner.py` L156–158）|显式参数集合确有静态差异；历史继承repetition_penalty未验证，不能说实际1.0相同或不同|
|EOS|加载时校验native `[151645,151643]`，generate继承native generation config|显式同两个id|有效EOS集合有证据一致。raw termination排序成`[151643,151645]`，只是记录顺序变化|
|pad|生成参数未显式传pad，来自model generation config|显式tokenizer.pad_token_id；当前load校验151643|历史实际pad未有独立本地config，通常继承但不推定|
|其他generation defaults|模型配置继承|当前OSS generation config含do_sample true、temperature.7/top_k20/top_p.8；调用覆写do_sample false|采样温度/top参数在greedy分支不采样；不要把config默认do_sample true误报实际随机采样|
|输入渲染|Question/Options A–D；`Answer: Let's think step by step.`；末指令`Final answer: (X)`；native user chat+generation prompt，0shot|同渲染函数；prepare_row对恢复pool prompt及input_ids做相等断言|静态CoT渲染相同；D6 direct是不同实验条件，不能混入CoT对照|
|输入token实测|本地无D4–D6全448 raw，闭合回执说原tokenization已验；D5 56项input admission通过|本次独立读2633 raw，以identity对齐formal_r1 prepared_inputs：2633/2633 input_token_ids完全相等，包括旧768。每条budget8192、EOS集合一致|确认当前两批无输入差异；历史跨平台token严格等同尚未直接复读|
|随机种子|D4模型加载后torch.manual_seed20261008；D5 python/numpy/torch/cuda_all seed20261014或20261015；D6加载前后seed20261015|Phase13 worker及acquire没有显式设seed|代码路径确有差异，但普通Loop greedy/eval无随机方向/采样；不能仅凭seed归因|
|batch/packing|batch1；D4历史有p1/p4/p5分批，不能说全部packing5；D5 batch工具上限5，需分工作组；D6 formal packing5|每个worker batch1；旧正式主批packing6，早canary/packing4少量复用；新formal为每卡6独立worker|packing是多个模型进程，不是单次generate batch6；env写packing1是loader常量，不代表GPU仅一进程|

旧/新2633条termination实际复核：旧768为719 EOS+49 length_limit；新1865为1762 EOS+103 length_limit。统计用于预算证据，不作准确率解释。

历史HF repetition_penalty需要最小补充证据：对应cdbee snapshot的generation_config（或当时model.generation_config.to_dict），不需新推理。当前OSS generation_config没有repetition_penalty键；当前调用显式1.0。因此真实生效差异仍未建立。

## 4. 硬件、库与attention

当前197 worker真实env全部为`NVIDIA A100-SXM4-80GB`、torch`2.10.0+cu128`、CUDA`12.8`、transformers`4.51.3`、BF16、Python3.12.13、Linux5.10/glibc2.34。示例精确路径：`formal_r1/readback/node-0/runs/worker-000/env.json` L4–18。旧768与新增1865没有发现上述字段差异。

D6实测debug（`gate_d6_debug_verified.json` L87–107）为torch`2.3.1+cu121`、transformers`4.51.3`、lm_eval`0.4.11`、NVIDIA A40、Linux5.4/glibc2.31；Python仅记录绝对venv解释器路径，不记录Python版本。formal任务`gate_d6_formal_first_submission.json`、remaining及终态回执绑定A800/同venv/source；不能将debug A40写成formal GPU。D4/D5正式scheduler也明确A800，同固定`.venv-loopscope-cu121-20260711/bin/python`，但本次本地未找到GPQA全部formal worker版本env，因此把D6 debug实测版本外推到D4/D5全部正式只能标“共享pinned解释器支持、缺逐worker直接复读”。D5 `gate_d5_native_drift_diagnostic_20261015.json`里的906bfd revision/环境属于Base MMLU，不是GPQA证据。

两代loader均未显式`attn_implementation`，env都不记录最终`model.config._attn_implementation`或GPU kernel。不能声称“历史eager当前SDPA”或实际Flash Attention切换。相同transformers不保证不同torch/CUDA选用相同底层kernel，硬件/library变化可改变BF16数值、greedy临界argmax并通过长自回归扩大；这是机制可能性而非本数据已证明的原因。

## 5. 针对普通Loop反转的解释力度

- 高置信：当前旧768/新1865不是因批次prompt/token/模型目录/torch版本变化而相互混杂；真实197worker一致，2633输入token一致。
- 高置信：历史/当前HF绑定方式、torch/CUDA/硬件平台、seed设置及显式generation参数集合不同。
- 未证实：权重改变、repetition_penalty实际不同、attention backend改变、这些变化是否解释Loop的230/426超过旧226/448。静态差异不能直接给性能因果结论。
- 最小缺口：D4/D5/D6 GPQA旧raw+env/command/config、HF cdbee generation_config、实际attention implementation字段；若要断言跨平台权重一致需来源绑定证据。当前授权只本地审计，本次未为此远程读取或重跑。
