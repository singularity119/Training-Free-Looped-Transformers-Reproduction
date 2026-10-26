# Gate A：D11 复用路径、模型小文件与资源事实

2026-10-26；本文件是 Gate A 有界只读子任务证据。执行身份和权限由本阶段 control/handoff 唯一决定；没有新增计算授权。

## 结论

- 指定 OSS 模型目录可通过现有 ossutil 凭据读取，五个小文件实际下载成功，模型和 tokenizer 的精确 HF revision 仍为 `UNVERIFIED_OSS_COPY`。
- D11 的 prompt、BF16、8192、原生 EOS、逐题 prefill/decode 及谱衰减实现有可读来源，可供 Gate B 隔离复用。D11 worker 不是现成的 Phase12 五组 worker，不能原样套用。
- 本机存在 quakecmd 和 ossutil；CLI help 不提供资源/配额查询命令。当前账号 A100/H20 独立 quota、余量、镜像访问资格和库存均未核实。历史 D11 资源配置不证明今天可用；这些未知不妨碍 Gate A CPU 数据准备交付。

## 模型小文件实际回读

来源：`oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/`。

本地：`/Users/singularity/Desktop/tflt_digai/资产/数据/phase12/gate_a_resource_20261026/`。逐条命令及退出码见该目录 `commands.json`。仅下载以下五个小文件，没有下载权重或完整 tokenizer：

| 文件 | 字节 | 直接读到的事实 |
|---|---:|---|
| config.json | 727 | Qwen3ForCausalLM；qwen3；BF16；36 decoder layers；hidden 2560；32 heads；8 KV heads；head_dim128；262144 native context；rope_scaling=null |
| generation_config.json | 238 | EOS `[151645,151643]`；pad151643；原生 do_sample=true、temperature=.7/top_p=.8/top_k20，未来冻结 greedy 必须显式覆盖 do_sample=false |
| tokenizer_config.json | 10824 | Qwen2Tokenizer；model_max_length262144；eos `<\|im_end\|>`；pad `<\|endoftext\|>`；add_bos_token=false；原生 chat_template 存在 |
| README.md | 8168 | 名称 Qwen3-4B-Instruct-2507，non-thinking，native262144；包含公开 Hugging Face 来源链接 |
| model.safetensors.index.json | 32819 | 声明三片权重及 total_size=8045591552；只读索引，没有下载权重 |

tokenizer_config 的 `add_generation_prompt` 分支仅追加 `<|im_start|>assistant\n`。单一 user 消息的可读模板为 `<|im_start|>user\n{content}<|im_end|>\n<|im_start|>assistant\n`；该分支不引入 thinking 前缀。这里只读模板，没有加载 tokenizer、模型或 tokenization runtime。系统 Python 未安装 jinja2，因此未进行模板执行；Gate B 在实际 tokenizer 上验证 text/token projection。

文件名、config 和 README 支持模型架构及模板相符，不能证明 OSS 权重对应任何 HF revision。继续使用 `UNVERIFIED_OSS_COPY`，不代入历史 `cdbee75...`。未读取目录里的历史摘要文件，也未生成或比较内容摘要。

## OSS 连接路径

本机默认配置仅投影 endpoint/region 后读到 `oss-cn-zhangjiakou-internal.aliyuncs.com` / `cn-zhangjiakou`；没有打印或复制凭据。默认 endpoint 的两次只读 `ls` 无输出挂起；已终止本子任务自己的两个本地 ls 进程，不涉及远端作业。

使用公网 endpoint 的有界命令成功，退出0：

```bash
/Users/singularity/.local/bin/ossutil ls oss://sampool-bucket/deltalake/other_sample/users/270228/huggingface/Qwen/Qwen3-4B-Instruct-2507/ --endpoint oss-cn-zhangjiakou.aliyuncs.com --retry-times 0 --connect-timeout 5 --read-timeout 10
```

小文件逐个回读（五次均退出0，实际文件名列表见上表；不传递凭据参数）：

```text
/Users/singularity/.local/bin/ossutil cp <上述模型prefix><文件名> <上述本地目录>/<文件名> --endpoint oss-cn-zhangjiakou.aliyuncs.com --retry-times 0 --connect-timeout 5 --read-timeout 10
```

默认 ls 会展示服务端摘要列；未保存/比较该列，后续 membership 列举应使用仅文件名/字节/mtime的投影或 short format。

## D11 实际代码链

1. `scripts/loopscope/phase11_instruct2507_start.py`（D11 bundle 中也有 start.py）使用指定 model_mount，依次调用 `prepare_phase11_instruct2507_inputs.py`、`phase11_instruct2507_launch.py`、worker。原 start 在 full 后会自动评分；Phase12 不得复用其自动 unseal/评分流程。
2. `src/tflt/loopscope/phase11_instruct2507.py`：MODEL 指定 Instruct-2507、REVISION 为 UNVERIFIED_OSS_COPY，`MAX_NEW_TOKENS=8192`、`MAX_LENGTH=262144`，SAMPLING 为 do_sample=false/num_beams1/repetition_penalty1。`prepare_pool` 使用原生 `apply_chat_template(...,add_generation_prompt=True)`，要求 text/token rendering 一致、输入加8192不超上下文、prompt 不含 think markers。
3. `scripts/loopscope/phase11_instruct2507_worker.py` 的 load_runtime 要求单卡可见、A100、lm_eval0.4.11、transformers4.51.3；BF16 local-only 加载，校验36层/hidden2560/native262144/rope_scaling null及 EOS `[151645,151643]`。这是 D11 冻结限制，并非 Phase12 卡型授权。
4. worker 调 `scripts/loopscope/run_phase11_accuracy.py::acquire_row`。Native 使用 nullcontext；非Native 调 `make_loop_config` 后进入 `looped_model`。config 固定 block/damped_euler/alpha1/beta0/cachefirst/decodefull，将 runtime 作为 residual_transform。同路径 `model.generate` 明确 use_cache=true、do_sample=false、num_beams1及 max_new_tokens，并由 D11 SAMPLING 补 repetition_penalty1。
5. `src/tflt/wrapper.py::apply_loop_wrapper` 使用 `range(start,end+1)`；[15,18] 包含0-based layers15/16/17/18，边界[15,19]。
6. `phase11_runtime.py` 的 current_t K2 schedule 为每步用本步 raw residual 拟合方向并应用；fixed_t0 K3 在t0拟合但不衰减，在t1/t2用t0方向。rank1方向来自 own prefill 的合法非special prompt位置；prefill最后合法位置和decode当前位置被衰减。`damping_scope=full` 时两者均应用；decode 不重拟合，复用 prefille bank，题目结束释放。
7. `phase11_adapter.py::generation_forward_context` 强制完整未缓存 prefill、随后连续单token cached decode，监测cache增长、每步K callbacks和题目生命周期。

Gate B 直接复用的具体限制：D11 selected_cells 只有Native/C2/F3，COUNT固定448、task固定gpqa_main；`instruct2507_contract.py::validate_bundle` 对非Online要求window None，因此直接加入普通Loop会失败。应在 Phase12 隔离代码建立完整五组和新数据schema，复用数值调用链并做合成预检；不修改既有phase11/core。

## 资源事实与尚缺决定

`command -v quakecmd` -> `/Users/singularity/.local/bin/quakecmd`；`command -v ossutil` -> `/Users/singularity/.local/bin/ossutil`，exit0。

`quakecmd --help`、`quakecmd train --help` 均完整显示帮助后因 HelpScreenException 返回255，符合已有skill已知客户端行为。主命令没有资源列表、quota、镜像查询命令；没有虚构/尝试 status、logs 或 quota 子命令。train help 明确 train_node_num 是卡数，支持 gpu_type/quota_project/training_image_path/benchmark等字段；A100要求benchmark字段。

只读 D11 历史 `.planning/phase11/gate_d11_bundle_20261022_a100meta/submission.json` 可见：

- A100-8x-640G、16 cards、quota_project=a100_agi_large_32、region=zhangbei。
- 镜像 `reg.docker.alibaba-inc.com/algorithm/quake:torch-2.10-cuda128-cudnn9-rocky9-train-v2.0`。
- `/jindofs_temp` 使用 jindo-lake3 的 `/other_sample` mount。

以上只证明历史配置，不能作为当前资源授权、quota余量、镜像资格或可运行性的证据。已读取 `quake-train` 与 `lingjing-h20-eval` skill及2026-10-14资源规格参考；其A10080G/H2096G规格是历史快照。

曾为当前规格核查领取并读取用户已打开的灵境资源规格页 `https://aispace.alibaba-inc.com/#/train/trainInstance/list`，页面显示共72项；未新建页面、未关闭任何标签。一次 stale元素点击未生效，随后只读DOM。收到用户停止Chrome UI指令后立即停止全部UI调用，并向父executor确认落实；后续偏好为必要时使用内置浏览器，本子任务没有再开启UI。该页没有形成当前A100/H20具体行或账号quota闭合，故不以72项替代资源可用性。

后续计算前仍需明确独立卡型、总卡数、quota、并发上限，并由Gate B同路径小smoke核实实际镜像版本、峰值显存及吞吐；不继承D14额度、不管理D14。资源未知不阻止A完成。

## 本子任务未做

没有HPC/SSH/VPN探测、模型forward、GPU/调度、训练/推理提交、OSS写入、完整权重下载、全局环境改动、凭据输出或Git整合。没有读取D11或D14新outcome；没有更改任何既有phase11/core文件。
