#!/bin/bash
# Full dataset build: all sampled tiles, then split + index + summary. Resumable: just rerun.
# Launch detached:  screen -dmS swiss_fields bash run_full.sh
set -u
cd "$(dirname "$0")/scripts"
PY=${PY:-python}   # python of the environment in requirements.txt
LOG=../data/logs/run_full_$(date +%Y%m%d_%H%M%S).log
echo "start $(date)" > "$LOG"
$PY -W ignore 04_build_tiles.py >> "$LOG" 2>&1
$PY -W ignore 05_split_index.py >> "$LOG" 2>&1
echo "RUN_FULL_DONE $(date)" >> "$LOG"
