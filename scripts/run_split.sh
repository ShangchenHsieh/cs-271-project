#!/usr/bin/env bash
# Full workflow for one split: label generation -> hidden states. Resumable (generate.py skips done ids).
# From Windows:
#   wsl -d Ubuntu -u root -- bash /mnt/c/Users/seank/Downloads/cs271-ttc-project/scripts/wsl.sh bash scripts/run_split.sh val
# Then analyze (any split set):
#   ... wsl.sh python scripts/analyze.py --gen runs/val/gen.jsonl --hidden runs/val/hidden.npz --outdir runs/val
set -eo pipefail
SPLIT=${1:?split name, e.g. pilot | val | probe_train | test_math500 | test_gsm8k}
shift || true
mkdir -p runs/$SPLIT
python scripts/generate.py --split data/splits/$SPLIT.jsonl --out runs/$SPLIT/gen.jsonl --max-num-seqs 32 "$@" 2>&1 \
  | grep --line-buffered -vE 'it/s|s/it' | tee -a runs/$SPLIT/generate.log | grep --line-buffered -E '^\[chunk|problems,|Error|Traceback'
# Hidden states depend only on the prompt, so an existing file is reused (delete it to re-extract).
if [ -f runs/$SPLIT/hidden.npz ]; then
  echo "runs/$SPLIT/hidden.npz exists, skipping hidden-state extraction"
else
  python scripts/extract_hidden.py --split data/splits/$SPLIT.jsonl --out runs/$SPLIT/hidden.npz 2>&1 | grep -vE 'it/s|Loading'
fi
