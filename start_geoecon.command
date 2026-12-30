#!/bin/zsh
# Primary macOS double-clickable launcher for GeoEcon (Apple Silicon Metal + offline-ready).
set -eu
cd -- "${0:A:h}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"

python_bin=.venv/bin/python
if [[ -x .venv-v2/bin/python && -f .venv-v2/ready ]]; then
  python_bin=.venv-v2/bin/python
fi

if [[ ! -x "$python_bin" ]]; then
  print -u2 'Lingkungan Python belum siap. Jalankan: uv sync --frozen --python 3.12'
  exit 1
fi

"$python_bin" -m src.v2 prepare
exec "$python_bin" -m streamlit run app/geoecon_v2.py \
  --server.address=127.0.0.1 \
  --browser.serverAddress=127.0.0.1 \
  --browser.gatherUsageStats=false \
  --server.headless=false \
  --server.port=8512
