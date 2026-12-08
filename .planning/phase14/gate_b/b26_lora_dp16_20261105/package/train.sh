#!/usr/bin/env bash
set -euo pipefail
python3 -m pip install -r requirements.txt --quiet
exec python3 scripts/loopscope/phase14_train_start.py --config config.json
