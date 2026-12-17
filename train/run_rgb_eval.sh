#!/bin/bash
# Waits for run_rgb.sh to finish, then scores the RGB model on colorized and on grey 1946 tiles and prints a table.
set -u
cd "$(dirname "$0")"
PY=${PY:-python}   # python of the environment in requirements.txt
export CUDA_VISIBLE_DEVICES=${GPU:-0}
LOG=output/rgb/run.log
until grep -q RUN_RGB_DONE $LOG 2>/dev/null; do sleep 300; done
for i in color grey; do $PY -W ignore eval_1946_color.py --ckpt output/rgb/best.pt --input $i >> $LOG 2>&1; done
$PY - >> $LOG 2>&1 <<'PYEOF'
import json
from pathlib import Path
rows = [("baseline (grey-trained)", "1946 grey", "output/dinov2_base_hist/eval_1946_grey.json"),
        ("baseline (grey-trained)", "1946 colorized", "output/dinov2_base_hist/eval_1946_color.json"),
        ("rgb (colour-trained)", "1946 colorized", "output/rgb/eval_1946_color.json"),
        ("rgb (colour-trained)", "1946 grey", "output/rgb/eval_1946_grey.json"),
        ("baseline (grey-trained)", "modern test (fields)", "output/dinov2_base_hist/eval_test_hist_fixed_fields.json"),
        ("rgb (colour-trained)", "modern RGB test (fields)", "output/rgb/eval_test_rgb_fields.json")]
print("COLOR_EXPERIMENT_SUMMARY")
for model, data, f in rows:
    r = json.loads(Path(f).read_text())
    print(f"{model:25s} {data:26s} F1 {r['f1']:.3f}  P {r['precision']:.3f}  R {r['recall']:.3f}  field IoU {r['field_iou']:.3f}")
PYEOF
echo "$(date) RUN_RGB_EVAL_DONE" >> $LOG
