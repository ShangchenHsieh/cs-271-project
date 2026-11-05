#!/usr/bin/env bash
# Smoke test chain (run via scripts/wsl.sh). Logs to runs/smoke.log.
set -eo pipefail
F='it/s|s/it|Processed prompts'
log() { echo "[$(date +%T)] $*" | tee -a runs/smoke.log; }
gen() { python scripts/generate.py "$@" 2>&1 | grep --line-buffered -vE "$F" >> runs/smoke.log; }
mkdir -p runs/pilot runs/val runs/probe_train
log "pilot boxed";  gen --split data/splits/pilot.jsonl --out runs/pilot/gen.jsonl --save-text
log "pilot full (same traces)"; gen --split data/splits/pilot.jsonl --out runs/pilot/gen_full.jsonl \
    --traces runs/pilot/gen.jsonl.traces.jsonl --answer-mode full --save-text
log "val boxed (250)"; gen --split data/splits/val.jsonl --out runs/val/gen.jsonl
for s in val probe_train; do
  log "hidden $s"; python scripts/extract_hidden.py --split data/splits/$s.jsonl --out runs/$s/hidden.npz 2>&1 | grep -vE "$F|Loading" >> runs/smoke.log
done
log "SMOKE DONE"
