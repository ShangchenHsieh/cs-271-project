#!/usr/bin/env bash
# One-time setup on Linux or inside WSL2 Ubuntu.
# From Windows (WSL2):  wsl -d Ubuntu -u root -- bash <path-to-repo>/scripts/setup_wsl.sh
# On native Linux:      bash scripts/setup_wsl.sh
# The venv lives on the Linux filesystem (~/ttc-venv) for speed.
set -euo pipefail
PROJ="$(cd "$(dirname "$(readlink -f "$0")")/.." && pwd)"
# torch.compile/Triton need a C compiler
command -v gcc >/dev/null 2>&1 || { export DEBIAN_FRONTEND=noninteractive; apt-get update -qq; apt-get install -y -qq build-essential python3-dev; }
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
[ -d "$HOME/ttc-venv" ] || uv venv "$HOME/ttc-venv" --python 3.12
uv pip install --python "$HOME/ttc-venv/bin/python" vllm transformers pyarrow math-verify numpy scikit-learn pandas matplotlib
# precompiled FlashInfer kernels (the sampler needs them; no CUDA toolkit in WSL)
PATH="$HOME/ttc-venv/bin:$PATH" vllm download-kernels
uv pip freeze --python "$HOME/ttc-venv/bin/python" > "$PROJ/requirements-lock.txt"
"$HOME/ttc-venv/bin/python" -c "import torch, vllm, transformers; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('vllm', vllm.__version__, 'transformers', transformers.__version__)"
