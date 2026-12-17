#!/bin/bash
# Train, evaluate best.pt on test (own masks + field-only target) and on the 1946 masks, segment 15 1946 tiles.
#   GPU=<uuid or index> bash run_train.sh            (launch in screen: screen -dmS swiss_train bash -c 'GPU=... bash run_train.sh')
#   WAIT_FOR_FREE_GPU=1 bash run_train.sh            (poll every 5 min until a GPU other than SKIP_GPU has
#                                                     < FREE_MEM_MIB used and < 20 % load, then use it)
set -u
cd "$(dirname "$0")"
PY=${PY:-python}   # python of the environment in requirements.txt
RUN=${RUN:-dinov2_base_hist}
OUT=output/$RUN
mkdir -p "$OUT"
LOG=$OUT/run.log

if [ "${WAIT_FOR_FREE_GPU:-0}" = 1 ]; then
  echo "$(date) waiting for a free GPU (not ${SKIP_GPU:--1})" >> "$LOG"
  while true; do
    GPU=$(nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader,nounits |
          awk -F', ' -v m="${FREE_MEM_MIB:-4000}" -v skip="${SKIP_GPU:--1}" '$1 != skip && $3 < m && $4 < 20 {print $2; exit}')
    [ -n "$GPU" ] && break
    sleep 300
  done
fi
export CUDA_VISIBLE_DEVICES=$GPU
echo "$(date) start on GPU $GPU" >> "$LOG"
$PY -W ignore train_instance.py --override output_dir=$OUT ${EXTRA:-} >> "$LOG" 2>&1
$PY -W ignore eval_split.py --ckpt $OUT/best.pt --split test --per-tile >> "$LOG" 2>&1
$PY -W ignore eval_split.py --ckpt $OUT/best.pt --split test --target fields >> "$LOG" 2>&1
$PY -W ignore eval_1946.py --ckpt $OUT/best.pt >> "$LOG" 2>&1
$PY -W ignore predict_previews.py --ckpt $OUT/best.pt --n 15 >> "$LOG" 2>&1
echo "$(date) RUN_TRAIN_DONE" >> "$LOG"
