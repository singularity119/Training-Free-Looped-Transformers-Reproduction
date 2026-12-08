# FULL原pilot平台自动终止与用户停止恢复决定

用户2026-11-05提供星云通知，精确匹配task01a1a921f2b70fe0817ee08f4442814d、expr_ms1m_qwen4b_v1_reg_full_20261105083525、secureagi_common_l20z_cn1040：近3小时GPU利用率峰值11.7%、卡数加权平均8.1%，低于1卡50%规约阈值，告警缓冲期过后平台自动终止。来源为用户提供的通知，不是本地测量或CUDA OOM。

用户明确“先推进新的容量扫描实验吧，这个不用重提”。停止该原pilot的恢复/重提，不申请白名单，不改变现有三条容量扫描。保留17个完整pilot及FULL FROB beta2中断证据，不能称18/18完成，不能据缺失结果完成FULL FROB选参。B最终验收需planning据用户新范围处理未完成项，不由executor自行PASS。
