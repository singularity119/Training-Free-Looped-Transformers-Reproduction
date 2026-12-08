# Gate B镜像原配fused kernels修订

2026-11-17。planning已直接读取executor线程用户原文：“那就用镜像自带的 fused kernels，跟规划线程同步修改这个限制。先把环境和代码兼容性检查清楚，再重提 Gate B，仍然单卡 A100，只在 Gate 最终结果时回报。”这是新授权，覆盖之前用户暂缓重提及各handoff/补充中的native torch fallback-only、检测到fused扩展即拒绝的限制。

EXECUTOR=01a1e4b7-f632-7b43-b2cc-28c747a3884f，Astra/high不变。使用已选镜像原配的linear attention/conv/recurrent fused kernels；保留full attention=eager、BF16、Transformers5.3.0、原Torch2.10.0+cu128、模型/数据/模板/EOS/容差/候选/短预检范围。不得借此改为flash full attention、升级替换vendor Torch/CUDA/融合库、改变精度或放宽数值阈值。运行记录区分“可导入”与“实际调用”，不将CPU fallback验证作为fused路径已通过证据。

先完成环境/接口/状态更新与现有adapter兼容检查，调整本阶段独立guard与调用兼容代码及最小针对性测试；不重审旧Gate或扩展成通用框架。实际fused GPU数值、原生generate逐step闭合、缓存回滚/stash、P0/Panswer等仍由新真实预检验收。若发现数值或科学配置必须变化，报planning；一般接口/launcher修复仍在现DEBUG_POLICY内自主处理。

允许兼容检查通过后，以fresh包前缀/attempt目录重新提交Gate B，单A100×1、完全省略quota_project、/tmp隔离依赖、既定程序deadline及唯一脚本observer不变。记录新commit/包/实装融合模块版本与路径、实际启用函数及关键检查。不得使用已上传但未提交的强制fallback bundle_v4作为本次执行包。

保留attempt03/job4503786/task5088206失败证据：executor报告/tmp安装成功、A10080G/TF5.3.0及融合符号导入通过，后被fallback guard阻止、模型未加载；这是历史attempt证据，不作模型兼容通过结论。旧observer已关闭由executor保留ACK。新attempt失败按DEBUG_POLICY内部诊断，不逐次报告，只有Gate最终或真正新决定/权限障碍才送planning。
