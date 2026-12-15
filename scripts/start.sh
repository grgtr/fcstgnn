#!/bin/bash
set -eo pipefail
cd "$(dirname "$0")/.."
export TZ=Europe/Moscow
export OPENBLAS_NUM_THREADS=2
export OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
.venv/bin/python -c 'import torch; print(torch.cuda.get_device_name())'
.venv/bin/python scripts/run_queue.py run --max-seeds 10 --gpu-hours 3 --resume --wait-isruc 1200 2>&1 | tee -a logs/queue.log
