# Gate A supplement 2：LogiQA source identity
2026-10-26 planning批准；executor 01a1774f-378d-71b2-94bf-2e20e43cd776。
执行者报告LogiQA English test原生id存在4组碰撞，首次CPU构建失败且未输出package。具体数量/记录待Gate A验收直接核对。
批准全部LogiQA test行统一identity = logiqa2/test/{native_id}/row-{zero_based_source_index:04d}。source_id另存原生id，source_index保存原始文件零起始行序；绑定源版本/文件后不重排、不重编号，不以去重或修复ID改变样本集合。原始内容和标签完整保留，所有输入/gold/预测/评分采用同一identity；gold-free与gold分别按identity一对一连接。
此为正式冻结前修复原生ID非唯一的工程标识设计，不改变科学分母、题集或评分。记录原生ID碰撞、精确/规范化题面重复及其区别，保留失败attempt。最低验证：原始行数保持、identity全唯一、source_id/source_index能逐行回溯、gold-free与gold membership一致。合成测试覆盖相同source_id的两行均保留且identity不同；不额外扩大测试。
BBH继续task+原始行序；其他数据不因本补充擅自修改。后续重新获取不同source revision不能沿旧绑定静默替换。继续Gate A，无GPU/模型推理/正式评分授权。
