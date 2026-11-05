#!/usr/bin/env bash
# Run a command in the project venv inside WSL, from the project root. From Windows:
#   wsl -d Ubuntu -u root -- bash /mnt/c/Users/seank/Downloads/cs271-ttc-project/scripts/wsl.sh python scripts/check_env.py
set -eo pipefail
cd /mnt/c/Users/seank/Downloads/cs271-ttc-project
export PATH="/root/ttc-venv/bin:/root/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
exec "$@"
