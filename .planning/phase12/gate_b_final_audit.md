# GATE_B_FINAL_AUDIT

Project/phase: LoopScope Phase12
Gate: B
Executor: 01a1776a-bde8-7bb3-b04d-fbab73fb132e
Planning: 01a1774a-a09f-7100-834a-6aa8a756f91d
Result: AUDIT_REQUESTED — CPU implementation complete; GPU-preflight wait/PASS prerequisite waived by latest user instruction. Only planning decides PASS/PASS_WITH_FIXES/BLOCK.

## Current scope and provenance

2026-10-26用户最新明确“预检任务一直排队，不要管了，直接上全量，额度组a100_agi_large_16 16卡a100”。遵从planning转发：立即停止等待/轮询，不新增预检、不重投、不取消旧job；正式提交由独立C执行。旧formal H20提案被本次A100选择覆盖。

Source commit: c8fad86370a1c441f1c9a8850d8060e8231b21ff，13个Phase12新增文件；starting HEAD d85154c44ef9e0b8da67d5df6338094e75907886，A accepted71ba4b519efe7eac119f5fc71bcc9003fb674a05。
Final shared HEAD: d0a25b2aa1a45f22d3ddc3a269765358a4a02241，branch loopscope，dedicated root /Users/singularity/Desktop/tflt_digai/tflt。c8fad86之后5个其他D14提交保留，Phase12交付文件从c8fad86到当前HEAD无diff。原有 .planning/README.md、phase11 control dirty与全部untracked bundle保留；本Gate没有reset/stash/覆写并行变化。未推送（OSS代码包不依赖远端Git），未改变任何protected core/phase11数值runtime。

Changed source: src/tflt/loopscope/phase12_pipeline.py、phase12_scoring.py；scripts/loopscope/phase12_pipeline.py、phase12_score.py、phase12_worker.py、phase12_launch.py、phase12_start.py、build_phase12_bundle.py；configs/loopscope/phase12_lingjing.json；tests/test_phase12_pipeline.py、test_phase12_scoring.py、test_phase12_worker.py；docs/loopscope_phase12_runtime.md。

## Decisive CPU evidence

1. 完整指定OSS tokenizer回读并真实渲染8583条gold-free输入；单user原生chat模板、add_generation_prompt=True、text/token投影一致、无截断、五组复用同题输入。LogiQA1572/max582，MATH500/max824，BBH6511/max2451；全部input+8192≤262144。最大合计10643。未进行真实题模型forward。
2. 五组矩阵与16rank调度完整42915、无重复/遗漏：rank0..2各2683，其余各2682；同题seed20261026+canonical_index。Native/Loop实际make_runtime=None，无方向拟合；C2/F3复用未修改的Phase11 current_t/fixed_t0数值路径。GPU层调用/cache/方向proof已接入，但本Gate尚无真实CUDA验证。
3. 合成评分/封存相关20 tests +17 subtests通过，exit0（2.98s）。覆盖严格LogiQA、BBH原生所有type、选项文字碰撞/typed identity/同答案不同标点/同一行矛盾final、最后box/损坏末box、实际固定MathVerify依赖、外层timeout、缺失/失败保留分母、两阶段封存、16rank双节点leader路由与explicit selection-file。MATH依赖为math-verify0.9.0、latex2sympy2_extended1.11.0、ANTLR4.13.2、sympy1.14.0、mpmath1.3.0。

Actual evidence root: /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_b_20261026T1040Z/
- tokenizer_validation.json、shards16.json、tests_integrated.log、source.json、下载/install日志；venv内为实际CPU验证依赖。
- .planning/phase12/gate_b_cpu_evidence.json 汇总CPU证据。

Exact validation command (exit0):
```bash
PYTHONPATH=src /Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_b_20261026T1040Z/venv/bin/python -m pytest -q tests/test_phase12_pipeline.py tests/test_phase12_scoring.py tests/test_phase12_worker.py
```
Tokenizer/shards命令见docs及外层tokenizer_validation_retry.log；首次因缺jinja2失败，安装jinja2==3.1.6后原命令成功。py_compile与git diff --check/cached --check均exit0。未重复全仓测试/重审A数据。

## One pending smoke attempt and monitor closure

Submitted once: modelTrainingJobId4413527 / page4980504 / fissionJobId21226693 / modelTaskName expr_sy_i4_b1_r_20261026170632 / scheduler jobName tj20261026170702-d63193f6。
Last bounded observation: 2026-10-26 23:19 Asia/Shanghai，WAITING，trainingStartTime/endTime均null。用户指令到达后没有重新查询。
Requested: H20×1，小卡池，命令完全没有--quota_project；batch1/packing1；bootstrap总截止1740秒；仅人工synthetic10题×五组，短生成上限256。客户端90秒等待超时，已按精确任务名/API核实真实job并保存receipt，没有盲重提。未观察到RUNNING；不能把该状态宣称GPU smoke PASS、已分配卡时0或CUDA已验收。

Automation phase12-gate-b-h20-smoke 已删除；工具返回 Deleted automation in the app / deleteStatus=deleted / isError=false。确认保存在bundle/monitor_deleted_user_waiver.json。旧排队job没有取消、修改或重投；它之后仍可能按已提交1740秒入口执行，但B不再监控它。

No GPU-generated raw/seal readback, peak memory, throughput, observed GPU-hours, EOS distribution or OOM proof is available. These are NOT_MEASURED, not zero. CPU合成seal验证不冒称真实GPU产物。formal GPU-hours预算没有实测依据；351559680新增token只是全42915配置的预算上界，不能充当GPU成本。

## Reusable bundle and Gate C launch boundary

Local bundle: /Users/singularity/Desktop/tflt_digai/tflt/.planning/phase12/gate_b_bundle_b1_20261026T090632Z/
OSS: oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/gate_b/b1_20261026T090632Z/
Cloud root: /jindofs_temp/users/557030/tflt/phase12/gate_b/b1_20261026T090632Z
Includes runtime.tar.gz (committed c8fad86 source), start.py, experiment.json, submission.json, bundle-info.json, receipt_from_query.json/local client-timeout & deployment commands. Upload5objects与入口/config/source identity回读均exit0、直接内容相等；无新增digest。现有start.py与builder是单H20 synthetic-only，不能原样当A100 formal入口。

Gold-free正式输入唯一prefix：oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase12/data/gate_a_20261026T0910Z/inference/ 。模型mount=/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507，UNVERIFIED_OSS_COPY；不递归父prefix或scoring/。

C资源提案见gate_b_formal_a100_proposal.json：A100-8x-640G总16、quota a100_agi_large_16、预期8+8、batch1/packing1、同既有torch2.10/CUDA128镜像。实际实例/额度/镜像资格/拓扑未核实，由C当前服务端响应与实际运行核实。用户豁免等待GPU预检PASS，B不自行添加新的前置预检要求。

可复用核心正式launcher命令（C先做下列A100接入并封存fresh bundle后才可执行；本Gate未执行）：
```bash
PYTHONPATH=FRESH_CODE/src python FRESH_CODE/scripts/loopscope/phase12_launch.py --inference-dir INFERENCE_ONLY_MOUNT --model-dir /jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507 --output-dir FRESH_FORMAL_RUN --total-gpus 16 --timeout-seconds C_AUTHORIZED_SECONDS --source-commit C_COMMIT
```
Frozen生成仍8192/greedy/BF16/EOS151645,151643。--selection-file为显式{canonical_index,cell_key}调度子集，可供C按其handoff声明可保留初始分片或missing-only fresh retry，不改变最终42915总体。每benchmark全部五组raw+盲提取可独立seal，全部三benchmark闭合才输出phase_seal；不自动读gold。独立score命令仅留D授权后使用，最终统计按已冻结12项Holm family由D交付。

C必须处理的现存工程接入点（不属于科学未定）：phase12_worker.py:69硬要求H20，phase12_launch.py:46同样检查H20；应按最新exact A100授权改为A100校验并更新相应测试/config。build_phase12_bundle.py只导出single-H20 smoke submission；phase12_start.py始终构建人工池、synthetic256及smoke seal。C需使用fresh formal启动入口/打包配置，读取发布inference输入、调用16-rank launcher、封存raw，绝不能误用smoke start或D11自动评分入口。现有代码已提供完整五组单卡producer、16rank路由、explicit selection、盲提取与seal，可直接复用这些组件；不能声称现存smoke bundle无需改动即可运行A100正式。

## Requested decision

请planning按最新用户豁免，验收代码与CPU结果并关闭B，向独立C派发新A100资源授权及上述最小接入工作。没有formal提交、真实测试forward/gold访问；没有HPC/SSH/VPN/Chrome/UI/D14管理。GPU证据缺失明确保留为用户豁免的限制，不伪报通过。此文件为本Gate唯一GATE_B_FINAL_AUDIT；直接跨线程投递后保存工具确认。
