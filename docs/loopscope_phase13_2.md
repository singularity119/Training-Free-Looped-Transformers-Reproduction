# 第13-2阶段：Gate A 独立适配运行说明

本页是可执行路径说明，不授予后续 GPU 权限。权威状态、科学合同分别见
`.planning/phase13_2/loopscope_phase13_2_control.md` 与同目录 `contract_v1` 文件。

## 固定环境与模型

Gate A 使用独立 Python 3.12 环境：
`/Users/singularity/Desktop/tflt_digai/资产/数据/phase13_2/venv_gate_a/bin/python`。
主依赖为 `torch==2.10.0 transformers==5.3.0 numpy==2.4.3 pyarrow==23.0.1 pytest==9.0.2`。
完整安装版本清单在外层 `资产/数据/phase13_2/model_metadata/environment_freeze.txt`。
项目旧 `[eval]` extra 固定旧 Transformers，不适用于本独立环境；不升级共享环境。

模型来源是用户指定 OSS Qwen3.5-4B 副本，未声明 HF revision；真实权重在 Gate A
没有下载或加载。详细 metadata、原生状态字段和 source release 证据见
`.planning/phase13_2/gate_a/model/SOURCE_PROFILE.md`。
实际实例入口为 `Qwen3_5ForConditionalGeneration`，文本 decoder 为
`model.model.language_model`，head 为 `model.lm_head`。32 层以三 linear 加一 full 重复。
Gate A CPU fixture 同时覆盖 CausalLM 与 ConditionalGeneration 的小随机混合模型。

运行显式 `enable_thinking=False`、`eos_token_id=[248046]`、`pad_token_id=248044`；
源 config 的 eos=248044 与 tokenizer 不一致，已由规划核实并批准上述覆盖。
不改源 config，不加第二 EOS 或字符串 stop。生成接口返回原始 IDs（含实际 EOS）、
`terminal_token_id` 和 `stop_reason`。本地不安装 fused linear kernels，使用 torch fallback；
GPU 环境若改变 kernel，必须在 B 重新验证该实际路径。

## 适配与探针接口

`phase13_2.adapter.HybridWindowAdapter(model,start,width=4,k=2,step=0.5)` 为 scoped
context manager。K/step 是工程测试参数，正式矩阵另由规划冻结。
首次窗口遍历走原生层循环并保存每层独立 mask、position、rotary 路由；窗口出口完成
其余 Euler 虚拟遍历，每次恢复相同历史 KV/conv/recurrent 状态，最后从原始窗口入口
stash 一次。外部层照常运行，不替换旧 wrapper，不改变旧谱算法。
缓存 flag 与逻辑长度在固定源码中均由数组计算，不自行增加 seen-token counter。
仅做 inference；调用者应处于 `torch.no_grad()` 且 `model.eval()`。

`RawBoundaryProbe(layers,norm,head)` 在原始 block 输出处取 B0..BL，对每层单次应用
真实 final norm/head；最后投影和原生 logits 闭合，然后用 float64 全词表 softmax 计算
逐题 H/KL。P0 为实际 prompt 最后有效 token，包含 template/special tokens。
`generate_native_with_p0` 使用 greedy 原生 cache 逐 token 生成，保存 P0 与原始 IDs；
`replay_answer_probe` 重新建原生 prompt cache、按同一 IDs 单 token replay 到答案预测位置。
两入口每题清空 Conditional 的 `rope_deltas`；不用一次 no-cache 长前缀替代增量 replay。
采集入口当前只支持单条无 padding，`logits_to_keep=1` 避免分配全时间维词表 logits。

Panswer 可执行语法**建议**由 `locate_answer` 实现，待 C 前规划冻结：
终止于 `Final answer: (X)`、`Answer: (X)` 或 `So the answer is (X).`；括号可省略，
boolean 任务内容为 `True/False`。字母范围来自每题 options/answer_spec。
语法与四任务现有提示闭合；不按新输出成绩选择解析器。不同显式承诺值、非终止承诺、
无承诺、token 边界不稳定均记 missing。当前保守将所有预算耗尽而未 EOS 的响应记 missing，
即使末尾看似完整；这是覆盖定义建议，须在采集前明确接受。
从原始 IDs 的 decoded prefixes 定位内容 token，不重编码；marker/内容合 token 则返回
该 token 的前一预测位置并记录 `merged_marker`。此 grammar 是探针定位，不代替最终评分；
GPQA/MMLU 严格格式与 LogiQA/BBH 历史语义评分的差异仍须正式生成前冻结。

## CPU 验证与 manifest

在 repo 根目录运行：

```bash
../资产/数据/phase13_2/venv_gate_a/bin/python -m pytest -q tests/test_phase13_2*.py
PYTHONPATH=src ../资产/数据/phase13_2/venv_gate_a/bin/python scripts/loopscope/phase13_2/build_manifests.py --help
```

数据准备只读历史身份/题面/示例和固定官方源；新 manifest 不含 target gold、旧 input_ids
或旧 rendered prompt。新 tokenizer 必须按保留的 `user_message` 重新渲染。
MMLU calibration 为同域 leave-one-out 4-shot，正式保留 5-shot；GPQA 从 Main448 抽20，
正式留428；BBH每任务从原正式64之外且排除 CoT 同题的集合抽5。PCG64 seed20261116，
源按 identity 排序，无放回抽样顺序写入 evidence。完整 build/verifier 命令及实际成员结果
由 `.planning/phase13_2/gate_a/data/` 证据给出。`scalar_macro` 对每题标量按冻结 stratum
及 benchmark 等权聚合；缺失 stratum 报不可估计，不能重新分权冒充四 benchmark 闭合。

LogiQA 经用户2026-11-16修订：官方 dev1569 原始行先剔除与正式256完整同题的6行，
得到1563候选，再按 canonical identity 排序用独立 PCG64(seed20261116)无放回抽256。
保持正式旧256不变；总校准366、总正式2143。源中两个重复 native ID 对应不同题面，
另有14对同内容不同ID，均保留原始行身份，不擅自去重；重复权重是数据局限。
原始冲突诊断永久保留，不把早期 verifier exit1 隐藏成一次成功。

## B 真实预检准备包（未执行 GPU）

以下仅在 B 获得明确 GPU/环境/数据路径授权后运行；没有 scheduler 提交逻辑。

```bash
python scripts/loopscope/phase13_2/run_bounded.py \
  --checkpoint /authorized/local/Qwen3.5-4B \
  --representatives .planning/phase13_2/gate_b/inputs_v3/representatives.jsonl \
  --attempt-dir /authorized/fresh-run/attempt01 \
  --deadline-unix <在提交前固定的提交时间加1500秒>
```

当前入口在新的 attempt 目录记录命令/日志，先执行bootstrap_env依赖准备，再执行模型
预检。两者共用min(1440秒, absolute deadline剩余时间-5秒)的程序预算；超时先TERM、
5秒后KILL，仅针对自己创建的子进程组，不自动重试。排队/启动晚到使剩余预算缩短，
过截止才进入时不安装、不加载。此机制不能停止尚未启动入口的Pod，也不保证平台释放时间。
权重由已获权挂载提供，代码不下载或修改模型。
环境固定 Torch2.10.0、Transformers5.3.0、BF16、eager，单条无 padding；发现 fused
linear/conv/RMSNorm 扩展实际启用即在模型加载前报错，不卸载或替换 vendor 库。
平台不设置requirements_path，依赖安装唯一入口为bootstrap_env.py，在外层限时内执行
`python -m pip --isolated install --no-deps --no-compile --only-binary=:all: --target
/tmp/p132b_deps_<unique> --index-url https://mirrors.aliyun.com/pypi/simple/ --timeout 15 --retries 0
-r <bundle>/scripts/loopscope/phase13_2/requirements_gpu.txt`，子步骤上限180秒。
requirements固定A环境的Transformers默认依赖闭包；无Torch/CUDA/FLA，且no-deps阻止
自动解析加装。新target覆层与镜像包隔离，安装前后核对Torch import origin未变。
attempt02真实安装在Jindo/OSS target上于180秒超时、未启动模型；准备修复将大量小文件
只写容器本地新/tmp目录，OSS仅保存命令/日志等证据。固定依赖和180秒/总deadline不变；
新包需要planning针对下一attempt明确部署/运行授权，不能由本地修复自动触发重提。
基础镜像Python<3.11/Torch非2.10.0直接拒绝；没有为适配镜像升级vendor栈。

顺序为：真实 loading_info/32层绑定；短合成题最多128-token原生 `model.generate`；
独立采集手写循环与每个原生step的raw logits/greedy IDs比较；语义Panswer anchor的
cache-aligned replay；四相位start10..13的K1/step1、K2/step0.5及两步连续decode。
缓存oracle直接在首次物理遍历、adapter rollback前克隆，不调用被测snapshot原语；
逐步记录KV/conv/recurrent差异、初始化、逻辑长度、真实每层调用次数。
容差预先固定atol=0.02、rtol=0.02，argmax须一致，不在看结果后放宽。
Panswer缺失保留为missing；engineering replay不能代替语义闭合，summary返回非零。

校准366条只读prompt经实际tokenizer测得111–1914 tokens、P95=1250。每benchmark
最短/最长共8条代表在inputs_v3；真实测量只取全局111与1914两条，分别最多128新token，
记录P0、必要的语义replay、计时/吞吐/峰值显存。未实现8192生成cache的上尾需求，
不外推formal packing，不把prompt长度当生成长度或GPU实测。

单卡H20 96GB为资源提案，历史官方quake Torch2.10/CUDA12.8镜像配置有据，但实时
额度、当前镜像列表/可拉取性和实装Python/依赖未闭合。预算提案含加载与运行约15–25分钟，
**原“单次<0.5、两次≤1GPU-hour硬上限”提案已撤回**：它漏算平台初始化和释放。
程序入口后依赖/预检预算最多24分钟加5秒终止宽限；完整分配时间及价格须实测。
已见客户端common_config.expireMinutes字段，但起算点/服务端释放上界未核实，
未找到可验证停止API；不能据此宣称整次分配硬截止。更新建议先单次受监督准入、
无自动重试，若用户要求严格资源硬上限则在平台截止/停止能力补齐前不提交。
exact补充前不上传、不push、不提交。包根entry.py为短平台入口，调用同一run_bounded。

Gate A 不运行正式推理、选窗、outcome 或评分，不声明真实4B/GPU路径通过。

Gate B明确在模型构造前选择Transformers5.3.0已有的native torch linear dispatch：记录镜像原有可选fused符号，再将本进程五个可选符号设None并关闭fast-path标志；不卸载或修改镜像包。构造后数值验证仍使用原容差。

2026-11-17用户覆盖：Gate B使用官方镜像自带fused linear kernels，保留eager full attention。先前强制native dispatch方案未运行，现撤销；保留历史包。检查五个符号、实际调用签名与来源/包版本，不替换Torch/CUDA/vendor包；实际GPU执行和缓存数值仍须真实预检，接口可绑定不等于数值已通过。

用户最新配对预检：同包显式--kernel-policy fused/native各一版，单卡A100。两版输入/容差/预算相同，分别留实际dispatch与调用证据。

用户调整额度：paired两版各A100-4x/4卡、a100_agi_large_16；保持单worker单GPU batch1，不引入TP/DDP。入口跳过非零rank并映射平台首个可见GPU，记录申请4、实际1和设备映射；四卡分配成本不按一卡计算。

用户再次调整：两版各A100-8x-640G/8卡，额度组不变；单worker/实际1卡映射不变，按每任务8卡分配计费。旧四卡任务用户手动终止，未启动。

K1/step1等价对照直接返回首遍原生output，避免BF16的x+(y-x)舍入破坏恒等性；缓存事务和K2阻尼公式不变。FP32与BF16四起点连续decode均验证，不放宽容差。
