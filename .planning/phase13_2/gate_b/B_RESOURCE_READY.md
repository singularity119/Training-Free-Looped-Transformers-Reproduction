# B_RESOURCE_READY — 非终态准备交付

2026-11-16。Gate B 尚未完成，未请求或宣称 PASS。

- Executor：01a1e4b7-f632-7b43-b2cc-28c747a3884f。
- Planning：01a1e477-3590-7042-ae01-13cb36a554ea。
- Repo：/Users/singularity/Desktop/tflt_digai/tflt，branch=loopscope。
- 授权起点 b1cbaeee5e646b39c6baf0facb6a9738d62a284b；准备提交
  5646cd67f8bf9b91d97c0f58bd11a40ac85557a2，未 push。
- 原 tracked dirty：.planning/README.md、phase11 control、AGENTS.md、PROJECT_MEMORY.md，
  以及历史 untracked 全部保留。control/contract/plan/handoff 未修改。

## 已完成的最小包

代码包 `gate_b/bundle_v1.zip`，57,003 bytes、17文件；展开目录 `gate_b/bundle_v1/`。
`package_manifest.json` 记录可读 source→package 文件映射与 commit；直接逐文件字节回读一致。
无模型权重、正式样本、gold、预测、Git凭据或环境秘密。bundle只复制 import 所需现有
config/schema文件，不修改保护runtime。入口 `entry.py` 调同包 `run_bounded.py`。

实现与冻结检查：

1. 独立 Transformers `model.generate` 原生路径，对照采集手写循环每个step的raw logits、
   greedy token IDs、EOS/stop reason；显式新GenerationConfig避免继承未知采样/惩罚参数。
   fixed eos=[248046]、pad=248044、thinking=false、BF16/eager/native torch fallback。
   执行前容差固定atol=0.02、rtol=0.02，argmax必须一致；记录实际最大差异。
2. 从模型原始生成IDs定位语义Panswer，使用增量cache replay与原生对应step logits闭合。
   另外检查0、2、末step的engineering replay，明确不替代缺失语义anchor。
   缺失语义Panswer时summary为SEMANTIC_ANCHOR_MISSING、exit2，不伪装成功。
3. 四相位start10..13 × K1/step1、K2/step0.5，prefill加两步连续decode。
   首次物理遍历、rollback前直接克隆缓存作oracle；不调用被测snapshot类生成oracle。
   逐步比较KV/conv/recurrent、初始化、长度与真实layer调用次数；K1比native logits/argmax。
4. 读取366条校准prompt-only记录，真实tokenizer模板重新渲染；不打开formal/gold/outcome。
   最终输入 `gate_b/inputs_v3/representatives.jsonl`，每bench最短/最长共8条。
   真实资源程序只运行全局最短GPQA192与最长MMLU58，各最多128新token。
   保存prefill/P0时间、cached decode吞吐、Panswer replay时间、峰值allocated/reserved显存。
   模型加载、短比较、缓存检查、代表输入分别落盘；失败不会覆盖已有证据。

366条长度：全局min111/max1914、P95=1250；MMLU778–1914，GPQA111–1060，
LogiQA112–385，BBH532–890。v1/v2准备产物保留；v3补齐options/choices及BBH
native_choice的字母元数据，成员、正文和长度不变。不能据此声称8192生成cache或formal
packing已测；长生成成本只能在B实测后按测量区间解释，C全量成本目前未闭合。

## CPU证据与已修问题

解释器 `../资产/数据/phase13_2/venv_gate_a/bin/python`。

```bash
PYTHONPATH=src ../资产/数据/phase13_2/venv_gate_a/bin/python -m pytest -q \
  tests/test_phase13_2_preflight_generation.py \
  tests/test_phase13_2_preflight_cache.py \
  tests/test_phase13_2_preflight_inputs.py tests/test_phase13_2_probe.py
python3 scripts/loopscope/phase13_2/preflight.py --help
python3 scripts/loopscope/phase13_2/run_bounded.py --help
python3 scripts/loopscope/phase13_2/cloud_entry.py --help
git diff --check
```

20 passed in3.45s、help/py_compile/diff检查exit0；没有重跑A全套或项目全套。
包独立PYTHONPATH import和entry help exit0。CPU实际调用包入口的
`gate_b/cpu_launcher_check_v1/` exit1为预期CUDA准入拒绝，3.90秒；failure.json与
process_exit.json已落盘，模型加载前拒绝。它不是失败GPU attempt，也不是GPU成功证据。
额外小随机BF16 CPU缓存检查：K1最大logits绝对误差0.0020751953125，argmax均一致。
修复A入口的TF5.3 apply_chat_template默认BatchEncoding返回值，显式return_dict=False。
三个子任务只做输入长度、缓存检查、只读资源核验，无GPU/远端写入/Git/终态委派。

## 精确单卡资源提案（尚未获权）

- 历史官方quake镜像候选：
  `reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0`。
  当前repo的configs/loopscope/phase12_lingjing.json和phase14_data_stage.py有该配置。
  这不是当日官方列表、拉取成功或模型兼容性证明。
- 首选 `gpu_type=H20`，`train_node_num=1`，batch1/单进程，region=zhangbei，
  shared_mem=16G、disk=128G、framework=pytorch、elastic=0、quota_project省略。
  历史规格H20单卡96GB/12CPU/48GB内存；A100单卡80GB仅为需再核实的备选，不自动换卡。
  申请卡数提案1，**实际申请0、实际使用0、job ID无**。
- 模型只读源：
  `oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3.5-4B/`，
  挂载 `/jindofs_temp/users/270228/huggingface/Qwen/Qwen3.5-4B/`。
  使用已存在模型挂载，代码不自动下载；若加载需临时复制，需在exact补充冻结目录。
- 挂载提案 `training_inputs=["/jindofs_temp:jindo:jindo-lake3:/other_sample"]`。
  包源提案 `/jindofs_temp/users/557030/tflt/p132b1/`，短入口
  `/jindofs_temp/users/557030/tflt/p132b1/entry.py` 为47 UTF-8字节。
  对应OSS包源 `oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/p132b1/`。
  全部还只在本地，没有上传。
- 新输出提案 `/jindofs_temp/users/557030/tflt/phase13_2/gate_b/attempt01/`，
  对应同bucket `.../users/557030/tflt/phase13_2/gate_b/attempt01/`。
- 真实命令提案：

```bash
python /jindofs_temp/users/557030/tflt/p132b1/entry.py \
  --checkpoint /jindofs_temp/users/270228/huggingface/Qwen/Qwen3.5-4B/ \
  --attempt-dir /jindofs_temp/users/557030/tflt/phase13_2/gate_b/attempt01/
```

`requirements_gpu.txt` 固定Transformers5.3.0、numpy2.4.3、tokenizers0.22.2、
huggingface_hub1.33.0、safetensors0.8.0；不安装/替换Torch/CUDA。
运行先回执实际Python/Torch/CUDA、1张可见GPU与fallback函数状态，再加载权重；
镜像Torch不是2.10.0或fused扩展启用即拒绝，不静默改运行时。
若需要Git入口，用户约定阿里仓库hxt-tflt；未push或调用阿里平台API。
旧配置hxt分支不沿用，服务端code_url域名接受性在exact部署补充中核验。

任务描述可用已核实的quakecmd `--model_task_desc`：
“使用指定OSS Qwen3.5-4B BF16权重，验证P0/Panswer原生逐步生成与混合cache-first事务，
并测量两条校准长度代表的显存及吞吐；单卡batch1，输出预检证据，不运行正式评测。”
建议任务名字段缩写 `expr_pb_q35_v1_t_<YYYYMMDDHHmmss>`，提交时生成时间戳，不提前建任务。

## 预算、重试与监控提案

初始attempt估计含模型加载/执行15–25分钟，非测量；模型索引约9.32GB，
最长真实校准prompt1914、三条生成各上限128、缓存事务只用短合成输入。
本程序1740秒硬上限，单次计算<0.5 GPU-hour；建议最多1次低风险工程修复新attempt，
两次总资源预算不超过1.0 GPU-hour。镜像拉取、容器启动、依赖安装及挂载耗时未知，
计费须按实际分配时长计入这1.0 GPU-hour，不能用进程计时抵扣。
exact补充需同时授权仅停止本Gate超预算/超时任务的方式，避免启动前卡住无界计费。
实际单价未取得，不编造人民币费用。新attempt用attempt02、保留旧证据，不机械重提；
数值/科学差异、卡型/预算变化、Panswer缺失需解释或规划决定，不能调容差掩盖。

真实job存在后使用script-task-monitor，600秒只读checker，正常静默，异常/完成唤醒
exact executor 01a1e4b7-f632-7b43-b2cc-28c747a3884f；接收后ack并核实证据。
planning fallback为01a1e477-3590-7042-ae01-13cb36a554ea。尚无job，不创建监控；
checker认证/状态接口、队列唤醒与ACK未做端到端验证，提交后必须按真实receipt绑定。

## 待planning补充的资源缺口

只读quakecmd帮助无镜像/余量查询子命令；train help确认model_task_desc/gpu_type/
train_node_num/quota_project等字段，exit255来自HelpScreenException而非提交。
IAB返回Browser is not available，未改用外部浏览器；官方镜像/资源网页不可读；
registry manifest HEAD 401，未取得镜像manifest。

因此以下未核实：当日官方镜像列表与可拉取性、实际Python/Torch/CUDA/fused依赖、
个人单卡权限/额度与实时库存、GPU单价。请求planning据此形成exact资源/部署/预算补充；
如需用户解决入口或权限，由planning处理。当前不上传、不push、不SSH、不提交GPU，
不进入C或读取正式outcome。准备包可审阅，资源可调度性不宣称已闭合。
