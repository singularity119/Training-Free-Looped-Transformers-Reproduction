# Final pre-submission selection

Use GPQA panel57/82/52/10, input lengths810/622/561/548, all six arms=24 unique pairs. These are the four longest remaining GPQA inputs after completed88. Selection uses input length and task family only, never target gold or these outputs. The initial local-only global-input draft selected short-answer BBH; it was replaced before upload/submission to better exercise long decoding. Prior longest2819 and full8192 measurements remain the conservative per-worker bound. If this run does not realize long decoding, do not equate observed smaller peaks with the worst-shape bound.

Allocation4 A100 GPUs using A100-4x-400G, packing6 (24workers) provides host memory for independent models. Expected30–45min, program90min cap6GPUh. Four-card allocation is fully active. Same source/launcher/runtime/model/BF16/8192 as passing preflight. CUDA/context overhead must fit alongside conservative6×10.92GB reserved; do not infer7 safe merely from6 success.
