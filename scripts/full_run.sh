#!/usr/bin/env bash
# Full label run, B in {256, 1024, 2048}, K=4 (run via scripts/wsl.sh). Resumable: re-run to continue.
# val is already labelled by the smoke test. Progress: runs/full_run.log
set -eo pipefail
log() { echo "[$(date '+%F %T')] $*" | tee -a runs/full_run.log; }
python scripts/regrade.py runs/val/gen.jsonl | tee -a runs/full_run.log
for s in probe_train test_math500 test_gsm8k; do
  log "start $s"
  bash scripts/run_split.sh $s 2>&1 | tee -a runs/full_run.log
  log "done $s"
done
log "FULL RUN DONE"
