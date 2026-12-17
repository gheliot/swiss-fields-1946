#!/bin/bash
# Ablation: baseline recipe trained on plain modern greyscale (gray_aug: BT.601 grey + flips/rotations, NO HistAugment).
# Isolates what the 1946-style augmentation adds. Evaluated on modern grey test, on 1946-style test, and on 1946.
#   GPU=<index or uuid> bash run_gray.sh
set -u
cd "$(dirname "$0")"
PY=${PY:-python}   # python of the environment in requirements.txt
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=output/gray
mkdir -p $OUT
LOG=$OUT/run.log
echo "$(date) start on GPU $CUDA_VISIBLE_DEVICES" >> $LOG
$PY -W ignore train_instance.py --override output_dir=$OUT train_mode=gray_aug val_mode=gray num_workers=16 >> $LOG 2>&1
$PY -W ignore eval_split.py --ckpt $OUT/best.pt --split test --mode gray --per-tile >> $LOG 2>&1
$PY -W ignore eval_split.py --ckpt $OUT/best.pt --split test --mode gray --target fields >> $LOG 2>&1
$PY -W ignore eval_split.py --ckpt $OUT/best.pt --split test --mode hist_fixed --target fields >> $LOG 2>&1
$PY -W ignore eval_1946.py --ckpt $OUT/best.pt >> $LOG 2>&1
echo "$(date) RUN_GRAY_DONE" >> $LOG
