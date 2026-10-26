# Phase12 五组推理与冻结评分

科学协议由 `.planning/phase12/loopscope_phase12_contract_v1.md` 与 plan 冻结；执行权只由当前 control/handoff 授予。模型与 tokenizer 均为指定 OSS 副本，revision 标记 `UNVERIFIED_OSS_COPY`。本入口不打开真实 gold，也不自动评分。

五组为 `native / loop_k2 / current_t_k2_l05 / loop_k3 / fixed_t0_k3_l09`。Native 与普通 Loop 的 residual_transform 为 None；C2/F3 调用原 Phase11 数值 runtime，prefill 与 decode 均衰减，decode 使用同题 prefill 方向。窗口 zero-based15..18，block/damped_euler/alpha1/beta0/cachefirst/decodefull，BF16，batch1、packing1。实际原生层调用与 cache 生命周期记录于每条 raw 的 runtime_evidence。

CPU 命令（设置 `PYTHONPATH=src`）：

```bash
python scripts/loopscope/phase12_pipeline.py tokenizer --inference-dir INPUT --tokenizer-path TOKENIZER --tokenizer-source OSS_SOURCE --output tokenizer.json
python scripts/loopscope/phase12_pipeline.py shards --inference-dir INPUT --world-size 16 --output shards.json
python -m pytest -q tests/test_phase12_pipeline.py tests/test_phase12_scoring.py tests/test_phase12_worker.py
```

`INPUT` 只包含已发布 inference 的 `logiqa2.jsonl/math500.jsonl/bbh.jsonl`；不得递归下载包的父目录。Tokenizer 使用单 user 原生 chat_template、add_generation_prompt=True，验证完整 text/token 投影且 input+8192≤262144，不截断。

Gate B 的 `build_phase12_bundle.py` 只导出已提交代码，生成一个 H20、无 quota_project 的小卡池 submission。`phase12_start.py` 总截止1740秒，约束镜像自带 accelerator 包，安装 transformers4.51.3/jinja2，构建10条人工输入，通过同一个 launcher/worker 运行五组，新增 token 上限256，随后只封存 raw/盲提取。它不会运行正式输入或关联 gold。长人工输入与256输出不能证明8192完整长形态容量。

正式资源方案留给新 Gate C executor：`H20-8x-640G`、16卡、quota_project=`h20_agi_large`，预期双节点8+8，独立单卡 worker，packing1。实际外层 WORLD_SIZE/RANK/LOCAL_RANK、每节点8张H20与子进程单卡可见性由 launcher 直接检查；单卡 smoke 不能代替双节点拓扑验证。

```bash
python scripts/loopscope/phase12_launch.py --inference-dir INPUT --model-dir MODEL --output-dir FRESH_RUN --total-gpus 16 --timeout-seconds AUTHORIZED_SECONDS --source-commit COMMIT
```

正式调度按全局 canonical_index 与 cell_index 的 `(index*5+cell_index)%16` 分片，总42915。各 rank 按 canonical 顺序执行 LogiQA→MATH→BBH；五组每题同seed20261026+index、同prompt、同greedy/EOS、同8192预算。不得按先完成表现取消后续。C 应先验证最小可保留正式 canary 的拓扑、8192上限输入路径与峰值；成功预测保留，扩大只补剩余未运行配置。正式 canary 的确切样本/分片与时限由 C handoff 冻结，本 Gate 没有提交它。

`--selection-file` 可传入显式 `{canonical_index,cell_key}` 列表，仅筛选冻结调度中的配置。各rank取自身交集，顺序/seed/生成规则不变。C可用它声明可保留canary，以及其后仅运行剩余或无效配置；不能用它改变最终42915总体。

每benchmark完整五组后可调用 `phase12_pipeline.py seal --benchmark BENCHMARK`（传该benchmark全部分片raw）。全部benchmark封存后用 `close-phase --benchmark-seals ... --output phase_seal.json` 闭合；也可一次性 `seal` 全部raw。缺失记录报错，工程失败保留分母，不删除难题。续跑必须保留失败attempt，以fresh路径仅补缺失/无效配置；本版 worker 不自动重试。

只有 Gate D 显式授权后独立调用：

```bash
python scripts/loopscope/phase12_score.py score --inputs INPUT --sealed-manifest SEALED/phase_seal.json --gold GOLD_JSONL --output FRESH_SCORED_JSONL
```

评分直接读封存的全部 raw/盲提取，不接收另行改写的正式 extraction。LogiQA只识别规定最终格式；BBH按原生typed域；MATH先隔离最后boxed，再按 `phase12_math_requirements.txt` 与合同固定选项在独立CPU子进程执行，外层15秒/库内5秒。gold解析错误显式报错。统计与最终报告由 Gate D 按冻结的12比较Holm family实现和交付。
