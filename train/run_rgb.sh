#!/bin/bash
# Colorization side experiment: train on modern RGB (no 1946-style augmentation), baseline config otherwise,
# then evaluate on the modern RGB test split. Colorized-1946 evaluation: eval_1946_color.py.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}   # python of the environment in requirements.txt
export CUDA_VISIBLE_DEVICES=${GPU:-0}
OUT=output/rgb
mkdir -p $OUT
LOG=$OUT/run.log
echo "$(date) start on GPU $CUDA_VISIBLE_DEVICES" >> $LOG
$PY -W ignore train_instance.py --override output_dir=$OUT train_mode=rgb_aug val_mode=rgb num_workers=16 >> $LOG 2>&1
$PY -W ignore eval_split.py --ckpt $OUT/best.pt --split test --mode rgb --per-tile >> $LOG 2>&1
$PY -W ignore eval_split.py --ckpt $OUT/best.pt --split test --mode rgb --target fields >> $LOG 2>&1
echo "$(date) RUN_RGB_DONE" >> $LOG
