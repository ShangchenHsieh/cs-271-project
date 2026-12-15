#!/usr/bin/env bash
# Run a command in the project venv (~/ttc-venv), from the project root.
# From Windows (WSL2):  wsl -d Ubuntu -u root -- bash <path-to-repo>/scripts/wsl.sh python scripts/check_env.py
# On native Linux:      bash scripts/wsl.sh python scripts/check_env.py
set -eo pipefail
cd "$(dirname "$(readlink -f "$0")")/.."
export PATH="$HOME/ttc-venv/bin:$HOME/.local/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/lib/wsl/lib"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
exec "$@"
