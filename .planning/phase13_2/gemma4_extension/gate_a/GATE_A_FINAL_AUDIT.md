# GATE_A_FINAL_AUDIT — Gemma 4 E4B-it / 12B-it

2026-11-19。Result：AUDIT_REQUESTED。两个模型分别请求规划验收 PASS；执行器未自行裁决。

Executor `01a1e47f-16f5-7263-a2f2-6ddd5335028b`；planning
`01a1e477-3590-7042-ae01-13cb36a554ea`。用户显式复用本聊天，当前control绑定A；
运行中规划已按用户设置本执行聊天为gpt-6.2-astra/medium。

## 对象与状态

repo `/Users/singularity/Desktop/tflt_digai/tflt`，branch `loopscope`。
开始HEAD `2f9b25b55ab6dbb03342ee855b6112c65c86dfe3`；最终单一提交
`054d77a9d4f871e7c58b3e446f0416cb21404ced`，最终本地ahead19，未push。
基础复现祖先和本轮起点祖先检查exit0；stage在提交后为空。

提交只新增7文件：Gemma专属`__init__.py`、`adapter.py`、`probe.py`、`profile.py`及
`tests/test_gemma4_extension_{adapter,probe,profile}.py`。Qwen代码/资产、原冻结checkpoint
均只读；旧tracked dirty `.planning/README.md`、phase11 control、AGENTS.md、PROJECT_MEMORY.md
继续保留，没有被提交或覆盖。既有未跟踪资产未整理。当前Gemma control/brief仍归规划所有。

## 逐模型交付

| 决定项 | E4B-it | 12B-it |
|---|---|---|
| 实际冻结config | gemma4，L42，hidden2560，PLE256，共享18 | gemma4_unified，L48，hidden3840，PLE0，共享0 |
| 源证据 | e4b/SOURCE_PROFILE.md | 12b/SOURCE_PROFILE.md |
| 运行绑定 | e4b/runtime_binding.json | 12b/runtime_binding.json |
| 候选、依赖、原序身份 | gemma-4-E4B-it/profile_v1/ | gemma-4-12B-it/profile_v1/ |
| 候选数量及start | 13；13..25 | 15；15..29 |
| 校准复用 | 原366题及原序，无重抽 | 原366题及原序，无重抽 |
| Native打分/Loop准入 | 可打分；真实Loop未验证 | 可打分；真实Loop未验证 |
| 关键状态 | cache层0..23；22/23供给24..41；PLE按物理层复用 | local/global头数和head_dim不同；固定源码保留全长lazy缓存 |

两份FREEZE_MANIFEST分别声明Google源revision
`4ecc2ba63bcac23ba4a767fc87025b1450f84c9c`、`43c9d014b231474fa7212dbb48a762566c2b255d`；
仅作为副本来源记录，不声称A独立核验过权重一致性。config、generation_config、tokenizer、
template、manifest从exact OSS小文件读取成功，未下载权重。

两模型运行固定Transformers5.11.0、eager纯文本、BF16意图、greedy、8192。
源generation_config EOS `[1,106,50]`、pad0、bos2完整保留；12B的suppress
`[258883,258882]`只作用于选token。H/KL使用norm→head→原生dtype softcap30之后、
generation processor之前的全词表logits。enable_thinking=false按各自原模板渲染，
E4B末换行107、12B末`<channel|>`101均是P0有效位置，不剔除special token。

## CPU验证与命令

隔离解释器为外层
`资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python`。
完整环境freeze、固定发行wheel源码、metadata均在该外层增量目录。

```sh
../资产/数据/phase13_2/gemma4_extension/venv_gate_a/bin/python -m pytest -q tests/test_gemma4_extension*.py
git diff --cached --check
git commit -m "Add isolated Gemma 4 native probe and cache transaction support"
git merge-base --is-ancestor 2f9b25b55ab6dbb03342ee855b6112c65c86dfe3 HEAD
```

最终专属suite：**24 passed in 3.26s，exit0，无skip**。其余列出命令exit0。
没有执行全项目测试或旧预测重算。此前独立组件测试均通过：adapter11、probe7、profile6。

- probe使用42/48层真实随机Conditional小模型，验证同配置native.generate与手动greedy、
  suppress、末层softcap全词表对齐、P0与多个Panswer增量replay位置、跨小滑窗和题间重置。
- adapter使用12层真实随机对应模型，覆盖K1原生prefill/多token decode及卸载、K2虚拟遍历、
  stash单次提交、滑窗已丢弃前缀时的完整恢复、lazy cache slots回滚、PLE路由、共享边界及
  窗外consumer读取提交后的当前forward KV。没有crop-only回滚。
- profile逐层核对原生attention的共享flags、KV供给、实际DynamicCache类型和eager mask；
  精确half-up候选映射与366身份/顺序只读复用闭合。父线程另回读13/15候选及全部loop未验证标记。
- 两份实际tokenizer用合成letter/boolean承诺完成原始ID答案定位检查；纯anchor复用既有冻结函数，
  不改变语法、截断处理、不用gold，不读取任何真实校准轨迹。

## 材料发现与B边界

固定5.11.0源码里，12B的num_kv_shared_layers=0触发`layer_types[:-0]`，默认创建lazy
DynamicLayer。CPU已确认其保留全长KV，而sliding/full mask仍按各层生成。本实现保持这个
原生行为；未patch Transformers或换cache路线。该发现已投递规划并写入control。
B须实测实际cache类/每层长度、1024跨界及长序列显存，不能按本地滑窗裁剪估packing。

E4B当前forward的共享KV与跨token cache是两种状态。即使物理sliding cache只剩window-1，
producer返回的完整KV仍须交给共享consumer。A已用小模型验证此路径；真实512跨度、实际
E4B shared boundary与全部候选循环准入仍由B闭合。

本地torch2.10 CPU测试不是BF16 CUDA/eager dispatch或真实权重验证。B按逐模型准入进行真实
加载/原生步进/双位置回放/softcap闭合/缓存与成本测量，直接复用本Gate运行绑定与接口即可。
不因完整谱干预矩阵开发延误Native探针。本Gate没有移植完整谱算法、运行selector/bootstrap/
绘图，也没有改变Gate D的数学规则。

## 责任与终态

三个窄子任务分别负责只读metadata/隔离环境、probe、profile；主执行器负责缓存adapter、
整合、最终测试及Git提交。无子任务Git/远端写入/GPU/终态权限或嵌套委派。
本Gate未执行GPU、SSH/VPN、云写入、权重推理、校准采集、正式面板、评分或跨Gate操作。
无需长任务monitor。终态发送规划一次，投递回执另存TERMINAL_DELIVERY.md。
