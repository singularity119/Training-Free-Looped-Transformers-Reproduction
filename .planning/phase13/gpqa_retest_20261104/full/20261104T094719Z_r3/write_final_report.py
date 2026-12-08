"""Render the completed acquisition audit and exact planning handoff."""
import datetime
import json
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[4]
audit = json.loads((ROOT/'final_audit.json').read_text())
old = json.loads((ROOT/'failed_attempt_platform_times.json').read_text())
fmt = '%Y-%m-%d %H:%M:%S'
for row in old:
    row['requested_gpu_hours'] = 8*(datetime.datetime.strptime(row['trainingEndTime'],fmt)
        - datetime.datetime.strptime(row['trainingStartTime'],fmt)).total_seconds()/3600
failed_hours = sum(x['requested_gpu_hours'] for x in old)
total_hours = audit['requested_gpu_hours_platform'] + failed_hours
audit.update(failed_attempt_requested_gpu_hours=failed_hours,
             total_requested_gpu_hours_all_attempts=total_hours)
(ROOT/'final_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
dest = REPO.parent/'资产/报告/phase13'/('gpqa_retest_full_'+ROOT.name)
dest.mkdir(parents=True,exist_ok=True)
rows = '\n'.join('| '+g['group_id']+' | 448/448 | '+str(g['truncated'])+' | '+
    f"{100*g['truncated']/448:.2f}%"+' |' for g in audit['groups'])
peak_a=max(g['peak_worker_allocated_bytes'] for g in audit['groups'])/2**30
peak_r=max(g['peak_worker_reserved_bytes'] for g in audit['groups'])/2**30
report=f'''# Phase 13 Gate F：GPQA18全量采集完成

任务[5026023 / job4451506](https://aispace.alibaba-inc.com/#/train/traintask/detail/5026023)已完成。独立回读并逐条核验 **8064/8064条**，18组均覆盖448个原始题目；缺失、无效记录、重复均为0。本报告是采集交付，等待规划验收，不包含答案提取、gold访问、准确率或排名。

## 覆盖与截断

**462条（{462/8064*100:.2f}%）达到8192 token上限**，其余7602条以原生EOS/EOT结束。截断记录保留在原分母内，没有因此重生成。这里的“有效”表示生成记录及输入、配置、终止信息完整，不表示答案正确。

| 组别 | 完整记录 | 截断条数 | 截断比例 |
|---|---:|---:|---:|
{rows}

## 实际运行

- 北京时间{audit['platform_start']}至{audit['platform_end']}，平台运行约{audit['platform_hours']:.2f}小时。
- 单机8×NVIDIA A100-SXM4-80GB，每卡6个独立batch1 worker。两批各48个worker，共96份模型加载环境回执及96份完成回执，全部核验一致。
- Python3.10.10、Torch2.3.1+cu121、CUDA12.1、Transformers4.51.3、BF16、SDPA；所有18组使用同一环境。未回退cu128，未降低packing。
- 第一批六组封存时间：{audit['phase1_sealed_at']}；第二批首次worker环境回执：{audit['first_wave2_environment_at']}。两批屏障符合约定。
- 正式成功尝试未发现worker失败或OOM；每worker记录的最大allocated显存为{peak_a:.2f}GiB，最大reserved为{peak_r:.2f}GiB。它们不代表同一卡六个worker的同时峰值。
- 成功任务按平台起止×8估算申请卡时{audit['requested_gpu_hours_platform']:.2f}GPU小时；生成launcher自身记录{audit['requested_gpu_hours_generation_launcher']:.2f}GPU小时。三次失败尝试另计{failed_hours:.2f}GPU小时，合计{total_hours:.2f}GPU小时。此为申请资源时长估算，不是结算账单或GPU利用率。

## 核验范围与来源边界

逐条核对identity、source_index、题目及选项顺序、精确prompt、input token投影、冻结组配方、greedy设置、输出token数及EOS/截断闭合。复核每组canonical index与448条raw、逐条关闭回读回执、层15–18调用倍数、prefill/decode数量、cache增长及残差运行时路由。Native/普通Loop无残差callback；C2/旧谱组为Phase11Runtime，A/B/B-MN为Phase13Runtime；全部残差bank释放、decode无重拟合。没有读出或统计最终答案字母。

模型仍为用户指定的既有OSS路径`/jindofs_temp/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507`，模型及tokenizer来源记为`UNVERIFIED_OSS_COPY`。文件齐全、成功加载及环境一致不构成HF revision来源证明。本机未下载模型。独立GPU预检按用户明确授权跳过。

源码基点`loopscope@014cb577e387fde976bf9b649d066f3577686c9b`加本轮未提交入口及部署增量；实际部署源码保存在本运行目录`package/`和`readback/`。平台hxt仓库仅作为bootstrap路由。未commit/push，protected wrapper/config/strategies/cache无diff，既有dirty保留。

## 失败尝试与修复

| 尝试 | job | 根因 | 处理 |
|---|---:|---|---|
| formal1 | 4451394 | 多platform rank争建协调目录 | 复用旧包LOCAL_RANK0单协调及拓扑核验 |
| formal2 | 4451417 | splitlines误拆JSON字符串内U+2028 | 改为JSONL实际文件行读取，题目/token不变 |
| formal3 | 4451458 | 共享Jindo字节码导入EOFError | 复用旧包节点本地源码及禁写pyc |

前三次均无推理raw；正式8064条全部来自formal4新生成。三个失败OSS目录已按用户要求删除并核验为空，本地回执与诊断保留。当前成功OSS根保留。针对性工程回归16项：14通过、2个tensor测试因本地环境跳过；本轮全量真实运行及逐条审计已完成。

## 交付路径

- [完整审计JSON]({ROOT/'final_audit.json'})
- [每组覆盖CSV]({dest/'group_coverage.csv'})
- [本地canonical索引：8064条]({ROOT/'canonical_local_index.jsonl'})
- [完整raw及运行输出目录]({ROOT/'terminal_readback/output'})
- [bootstrap与实际设备证据]({ROOT/'terminal_readback/bootstrap'})
- [逐条核验脚本]({ROOT/'audit_raw.py'})
- OSS根：`oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/phase13/gpqa_retest/{ROOT.name}/output/`。

17404个输出/运行证据文件已下载并核验大小，共约27.78GB；大部分体积来自原始逐步诊断。每组保留原始index、coverage及group_complete，不改写云端结果。唯一后台监控已确认完成事件并停止；下一评分Gate需规划另行授权。
'''
(dest/'采集完成报告.md').write_text(report)
shutil.copyfile(ROOT/'group_coverage.csv',dest/'group_coverage.csv')
packet=f'''GATE_F_FINAL_AUDIT

Project/phase: LoopScope Phase13 GPQA18 retest
Gate: F
Execution thread: 01a1a5b4-5753-7d22-b9a4-3595933fa33e
Planning: 01a19b71-a6dc-7bb1-aaba-c3e385861a4c
Result: AUDIT_REQUESTED

任务5026023/job4451506 COMPLETED；北京时间{audit['platform_start']}—{audit['platform_end']}。完整8064raw已本地回读并逐条验证，18×448，missing/invalid/duplicate=0；462截断、7602EOS，截断保留原分母，无重生成。96worker环境及完成回执一致：8A100×6batch1、Torch2.3.1+cu121/Transformers4.51.3/BF16/SDPA；同环境两批屏障闭合，正式尝试无OOM/失败。所有输入/token/config、终止/层调用/cache/残差路由及每组canonical index已验证。无gold/答案提取/ACC/排名。模型旧OSS，UNVERIFIED_OSS_COPY。

机器证据：{ROOT}
独立审计：{ROOT/'final_audit.json'}
完整raw：{ROOT/'terminal_readback/output'}
本地索引：{ROOT/'canonical_local_index.jsonl'}
中文报告：{dest/'采集完成报告.md'}
源码：loopscope@014cb577加package内已回读的未提交增量；no commit/push，protected core diff空，旧dirty保留。入口/config/test变化见package及DIAGNOSIS.md。14tests pass/2tensor skips；独立全量audit_raw.py通过。成功任务申请卡时{audit['requested_gpu_hours_platform']:.2f}GPUh，含三次失败总计{total_hours:.2f}GPUh（平台起止×8估计，非账单）。17,404证据文件27.78GB完整回读。

偏差/修复：用户明确授权旧OSS模型、不独立预检、packing6；三次无raw工程失败分别修复rank协调、Unicode JSONL与共享pyc；最后复用旧成功包本地源码+禁字节码写。用户要求清理的三个旧失败OSS根已删除，本地证据留存，成功根保留。唯一监控completion事件已ack并停止/锁释放，无后台后续采集；不越评分Gate。

Decision requested: 请按原Gate F范围轻量验收，给出PASS/PASS_WITH_FIXES/BLOCK；若需修复仍回本exact executor。下一评分Gate另行授权。
请在本地创建{ROOT/'planning_received.json'}，记录本包已收到及规划chat ID，以确认跨聊天终态投递。该回执仅确认接收，不代替验收。
'''
(ROOT/'GATE_F_FINAL_AUDIT.md').write_text(packet)
print(dest/'采集完成报告.md')
print(json.dumps(dict(total_gpu_hours=total_hours,peak_allocated_gib=peak_a,peak_reserved_gib=peak_r)))
