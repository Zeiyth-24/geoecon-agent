#!/bin/zsh
# Optional development adapter for Role 6 (WTO Specialist query expansion) on Apple Silicon MLX/Metal.
# Uses pre-quantized 4-bit MLX weights and family-disjoint training_v2/wto splits without touching Role 2 classifier.
set -eu
cd -- "${0:A:h}"
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
command -v mlx_lm.lora >/dev/null
.venv/bin/python -m src.v2.data_audit
cp -f data/processed/v2/training_v2/wto/val.jsonl data/processed/v2/training_v2/wto/valid.jsonl
mkdir -p models/v2
if [[ ! -e models/v2/wto-mlx/config.json ]]; then
  .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id="mlx-community/Qwen2.5-3B-Instruct-4bit",
    local_dir="models/v2/wto-mlx",
    allow_patterns=["*.json", "*.safetensors", "*.txt", "*.jinja", "*.tiktoken", "*.model"],
)
PY
fi
if [[ -e models/v2/wto-adapter/READY ]]; then
  print 'Adapter sudah ada. Training tidak diulang.'
  exit 0
fi
resume_args=()
if [[ -s models/v2/wto-adapter/adapters.safetensors ]]; then
  resume_args=(--resume-adapter-file models/v2/wto-adapter/adapters.safetensors)
fi
mlx_lm.lora --model models/v2/wto-mlx --data data/processed/v2/training_v2/wto --train \
  --fine-tune-type lora --mask-prompt --num-layers 4 --batch-size 1 --iters 200 \
  --save-every 50 --adapter-path models/v2/wto-adapter "${resume_args[@]}"
test -s models/v2/wto-adapter/adapters.safetensors
touch models/v2/wto-adapter/READY
