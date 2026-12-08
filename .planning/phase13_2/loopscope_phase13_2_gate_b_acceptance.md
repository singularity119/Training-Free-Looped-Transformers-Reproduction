# Gate B planning acceptance：PASS（有限预检范围）

2026-11-17，planning01a1e477-3590-7042-ae01-13cb36a554ea；终态sender匹配授权executor01a1e4b7-f632-7b43-b2cc-28c747a3884f。共同commit179ce15717c9523e47075ad96f6bbb4dc03d3d3a/bundle_v9；native4503930/5088352、fused4503937/5088359。

轻量独立验收三类事实：
1. 直接回读两版readback_complete/loading_info、process_exit：四类loading问题均空，exit0且无deadline触发；constructed_dispatch确认native为transformers原生类、fused为FLA类，机器汇总含实际kernel调用。最终ledger13真实job全部终态，7failed/4用户停止/2completed，监控关闭/ACK见executor终态证据。
2. 直接读取cache_checks与runtime/summary/representative结果：各版四相位K1/K2、prefill/两步decode，原生生成、P0/Panswer在本policy内闭合；保留既定0.02容差，没有以跨policy误差放宽内部检查。BF16 K1修复仅恢复恒等路径，K2公式不变。两条长度111/1914代表各生成128，最长cache2041，无OOM；短合成语义anchor闭合。
3. planning直接加载两份common_first_logits.pt（仅248320维，不重跑模型），断言common_first_input相同，独立重算maxabs0.21875、70593元素超atol/rtol=.02、argmax不同。跨policy不等价成立，不能归因后续不同前缀。不同生成轨迹的时延比较仅描述，不证明kernel准确率或普适速度优势。

结论：满足用户最新配对、有限短预检合同，PASS。executor执行权关闭，聊天保留不归档。两条真实代表均截断/Panswer缺失，8192缓存形态与长答案回放/packing未验证；这些不得被PASS掩盖。C正式全量前须同选定policy完成代表性长序列/资源准入，先最小可保留canary，不能据128-token短测量直接满额packing。

下一准入尚未满足：用户需明确一种kernel贯穿选窗/Panswer/正式评测。已呈现fused或native选择，推荐fused仅基于已验证实际路径及短代表描述性吞吐，不根据正式答案准确率择优。等待答复时不启动C模型采集，不创建未来executor。C handoff还须冻结anchor语法、完整生成/回放成本与资源形态，不能把准备估计称实测。此为所需科学选择，不是B返工或Gate BLOCK。

历史尝试平台训练区间×申请卡数合计5.6131GPUh为区间统计，不是账单/实际释放保证；未知区间不计零成本。无正式outcome读取，无保护runtime修改或push。
