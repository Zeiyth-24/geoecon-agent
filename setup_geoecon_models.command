#!/bin/zsh
# Explicit, one-time online step. Does not alter the original project's Python environment.
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
export HF_HUB_DISABLE_XET=1
export UV_PROJECT_ENVIRONMENT="$PWD/.venv-v2"
if ! .venv-v2/bin/python -c "import torch, transformers, sentencepiece" >/dev/null 2>&1; then
  uv sync --frozen --python 3.12
  uv pip install --python .venv-v2/bin/python 'torch>=2.6,<2.11' 'transformers>=4.57,<5' 'sentencepiece>=0.2' 'protobuf>=4'
fi
.venv-v2/bin/python -m src.v2.training
for component in e5 rank nli intent; do
  .venv-v2/bin/python -m src.v2.setup_models "$component"
done
.venv-v2/bin/python -m src.v2 status
touch .venv-v2/ready
