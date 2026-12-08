#!/bin/bash
set -euo pipefail
d=$(cd "$(dirname "$0")" && pwd)
cd "$d/../../../../.."
ossutil -e oss-cn-zhangjiakou.aliyuncs.com ls oss://sampool-bucket/deltalake/other_sample/users/557030/tflt/ll32k2p02/output/groups/Loop_K2/ > "$d/result_objects.txt"
python3 "$d/download.py"
python3 "$d/prepare_blind.py"
python3 "$d/review.py"
