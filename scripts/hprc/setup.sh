#!/bin/bash
# One-time setup on TAMU HPRC (run on a LOGIN node, from the repo folder in $SCRATCH).
# Creates .venv with Python 3.12 and the pinned packages (CPU-only PyTorch, as in CI).
# $SCRATCH is used for everything because $HOME is small.
#   cd $SCRATCH/SmartEV2GFleetChargingSystem && bash scripts/hprc/setup.sh
set -euo pipefail

export UV_CACHE_DIR="$SCRATCH/.cache/uv"                       # keep caches out of $HOME
export UV_PYTHON_INSTALL_DIR="$SCRATCH/.local/share/uv/python"

# uv = fast Python installer (the same tool CI uses); it can also fetch Python 3.12 itself,
# so we do not depend on which Python modules the cluster offers.
if ! command -v uv >/dev/null 2>&1; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
    export PATH="$HOME/.local/bin:$PATH"
fi

uv venv --python 3.12 .venv
# shellcheck disable=SC1091
source .venv/bin/activate
uv pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install -r requirements.txt -r requirements-dev.txt
mkdir -p results/logs

python -c "import torch, ev2gym, smartev2g; print('setup OK, torch', torch.__version__)"
