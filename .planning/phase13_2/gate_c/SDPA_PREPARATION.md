# SDPA第二波本地准备

仅本地准备，尚未上传或提交SDPA任务。现有eager运行包p132c1/commit11aba9973337317f818084bd05355d82140ecbaa不变。

准备commit ac4c464（完整revision见Git），在同一采集器增加attention-backend参数，默认eager；SDPA组保存明确backend字段，续跑按backend隔离，旧eager记录使用provenance.runtime.attention识别。资源、batch1、模型、样本/顺序、prompt、BF16、生成/anchor/回放参数不变。submit工具新增sn/sf命名标签。

最低充分SDPA检查已写入但尚无GPU证据：实际text config必须sdpa；计数真实torch.nn.functional.scaled_dot_product_attention的prefill/decode调用并保存mask/causal形态；短native GenerationMixin与现有生成/逐token回放对照保持0.02容差；CPU profiler记录真实执行的aten SDPA kernel family，不强制flash/math；继续原长形态/late replay准入。无跨backend等价要求，不回退eager冒充SDPA。源码依据为本地实际TF5.3.0 sdpa_attention.py及Qwen3.5支持声明/接口。

11项采集/launcher/后端隔离CPU测试通过，py_compile和diff检查通过。第二波必须等第一波两路有效采集完成与任务终态；收到observer终态后先验收/修复eager，再用新包/新输出根/新deadline提交SDPA两路，仍同时最多16A100。不得因eager732齐就发最终Gate包；最终1464四组后统一C交付，D独立选窗。
