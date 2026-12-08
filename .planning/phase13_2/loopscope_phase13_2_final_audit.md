# Phase 13-2 综合审计

2026-11-18，规划裁决 Gate E PASS，执行权关闭，阶段完成。两个任务分别完成后已独立保存原始输出、封存预测、逐题分数和报告。跨窗汇总及本次综合验收完成阶段剩余交付。

A 建立 Qwen3.5-4B 混合层适配与面板，366 个校准成员与 2143 个正式成员隔离。B 完成有界真实预检。C 在四个后端组合上取得 1464 份轨迹，四组 Panswer 共同样本为 345。D 按冻结规则在两个位置均弃权，限制到共同样本后仍弃权。E 按用户指定的两个窗口运行 native linear + SDPA 的四 benchmark 十八组矩阵。

规划从两份逐题 CSV 直接核对 77148 个窗口/配置/题目组合的唯一性，两窗配置、题目和 gold 映射一致。两份封存记录均早于各自首次读取 gold。逐题重计的 C/W/U、分母及准确率与每窗 162 行汇总一致，两窗拼接表共 324 行，与源表逐行一致。评分保留截断及未解析题。Gate E 执行审计记录两任务 COMPLETED，各 64 个 worker 完成、OOM 为 0。生产版本 A100 为 56a4737180d63d97507055af93cf48c0f3ee1efc，H20 为 2f9b25b55ab6dbb03342ee855b6112c65c86dfe3。

主要分析比较 fixed_t0 与同 K 普通 Loop 的 2143 题微平均准确率。[13,17) 的六种配置均有提升，幅度 +0.233 至 +1.353 个百分点。[15,19) 三升三降，范围 −0.280 至 +0.653 个百分点。两窗分别使用 H20、A100，跨窗差异包含硬件和生成轨迹影响。上述结果为预指定面板上的描述性比较。

完整结果见 [两窗评分表](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gate_e/two_window_summary.csv)、[A100 单窗报告](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gate_e/w15_19/REPORT.md)、[H20 单窗报告](/Users/singularity/Desktop/tflt_digai/资产/报告/phase13_2/gate_e/w13_17/REPORT.md)。
