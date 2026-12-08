# SFA 首轮 CPU 增量核验

2026-11-18，macOS arm64，Python 3.9.6，PyTorch 2.8.0，设备 CPU。四项测试全部通过，实际张量计算耗时约 0.05 秒。测试使用本轮 `code/sfa_runtime.py` 和 LogiQA/BBH 历史 repair5 作业包中的 Python 源码。

| 核验项 | 实测结果 |
|---|---|
| 16 个配置的方向和输出 | 以独立局部生成器重建 FP32 Gaussian，并在小矩阵上逐行逐列用 FP64 标量求和做参考。两种 m、两种策略、四个 λ 的方向分量在 2e-6 容差内闭合。对原始 BF16 prefill 逐元素核对历史投影公式的回写；FP32 decode 的 λ=1 沿所选方向的残留绝对值小于 3e-6，正交分量保留。全部 SFA 调用期间将 torch.linalg.svd 设为抛错。 |
| 掩码、拟合和使用 | 长度 5 的 prompt 在位置 0、2、4 分别放特殊 token、被掩码 token、pad，保留 1、3 两行，只改位置 3。每题发生 1 次 prefill 和 2 次单 token decode。fixed_t0 在 t0 拟合一次，3 次 t1 使用。current_t 在 prefill 的 t0/t1 各拟合一次，3 次 t0 和 3 次 t1 使用。decode 都只改位置 0，零重拟合。current_t 的 t1 残差由 t0 的实际输出构造，实测 λ=0.1 和 1.0 得到的 t1 方向不同。 |
| RNG、状态与退化输入 | 全部配置执行前后的 Python 和 torch 全局 RNG state 相同。用两个独立解释器，PYTHONHASHSEED 取 71、711，合成 GPQA 题的种子均为 4334901513608696819。换 bench 或题 ID 改变派生种子。零矩阵、NaN、Inf 均产生有题 ID、步骤和原因的拟合错误，释放 bank，同一对象从异常中恢复，接续三题没有残余方向。 |
| cache-first、full decode、SVD 默认 | 在历史 LoopBlockEntryWrapper 和 generation_forward_context 上使用 4 个合成层，3 次 forward 中每个原始层实际执行 9 次。各 forward 的第三次 stash 均收到原始 block 输入，两个 decode 的临时 cache 均回滚，持久 cache 从 0→5→6→7。未设置 estimator、显式 svd 时均生成原 Phase11Runtime，并在实际 torch SVD 上观测到 fixed_t0 一次、current_t 两次。越界 m、强度、K、policy 均被 SFA 入口拒绝。 |

三套历史作业包和当前仓库的 `wrapper.py`、`strategies.py`、`cache.py`、`phase11_adapter.py`、`phase11_runtime.py`、`phase13_gpqa_retest.py` 均逐字节一致。比对的历史路径在 `.planning/phase13/` 下为：

- `gpqa_retest_20261104/full/20261104T094719Z_r3/package/runtime/src`
- `mmlupro10_20261110/formal1_20261110024825/package/runtime/src`
- `logiqa_bbh18_20261110/repair5_20261116165627/package/runtime/src`

从 tflt repo root 运行实测命令：

```sh
PYTHONPATH="/private/tmp/jev-token-map-venv/lib/python3.9/site-packages:/private/tmp/codex-embedding-paper-deps:.planning/phase13/logiqa_bbh18_20261110/repair5_20261116165627/package/runtime/src" \
    python3 .planning/phase13/sfa_round1_20261118/code/test_sfa_runtime.py
```

CPU 核验使用合成题和合成层，方向耗时仅验证 CPU wall 毫秒及空 GPU event 字段。云端真权重、生成 token ID、实际 CUDA 事件与逐题端到端耗时由本轮采集执行方的作业包 smoke 回执提供。
