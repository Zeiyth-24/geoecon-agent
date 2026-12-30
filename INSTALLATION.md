# Installation & macOS Setup Guide

GeoEcon is optimized for macOS on Apple Silicon (verified on Apple M5, 16 GB Unified Memory, arm64) and runs completely offline once local dependencies and checkpoints are prepared.

## 1. Prerequisites

Install Homebrew tools required for Python 3.12 package management and local GGUF/MLX inference:

```zsh
brew install uv llama.cpp mlx mlx-lm
```

Verify available binaries:

```zsh
uv --version
llama-completion --version
```

Ensure `Qwen2.5-7B` is available locally either via Ollama's local blob store (`ollama pull qwen2.5:7b`, no background daemon required at runtime) or by pointing `GEOECON_QWEN7_GGUF` to a local Qwen2.5 7B Instruct GGUF file.

## 2. Core Environment Setup (`.venv`)

From `/Users/juppar/Documents/GitHub/geoecon-agent`:

```zsh
uv sync --frozen --python 3.12
.venv/bin/python -m src.v2 prepare
.venv/bin/python -m src.v2 status
```

`prepare` builds the 84,334-passage SQLite FTS5 index (`data/processed/v2/passages-v1.sqlite`) and fits the compact TF-IDF + LinearSVC WTO classifier (`data/processed/v2/wto-word-v1.joblib`) if not already present.

## 3. Optional Neural Specialist Environment (`.venv-v2`)

To install PyTorch (with Apple MPS acceleration) and download/configure the four multilingual Transformer specialists (`XLM-RoBERTa`, `multilingual-e5-small`, `mmarco-mMiniLMv2-L12-H384-v1`, and `mDeBERTa-v3-base-mnli-xnli`) in an isolated environment without altering `.venv`:

```zsh
./setup_geoecon_models.command
```

Note on version compatibility: `setup_geoecon_models.command` pins `torch>=2.6,<2.11` alongside `transformers>=4.57,<5` so `DebertaV2ForSequenceClassification` retains `torch.jit.script` compatibility on Python 3.12.

To train and calibrate the improved, family-separated v2 specialist checkpoints (`models/v2/{nli-v2,intent-v2,rank-v2}`):

```zsh
.venv-v2/bin/python -m src.v2.data_audit
.venv-v2/bin/python -m src.v2.model_improvements
```

## 4. Refreshing World Bank WDI Macroeconomic Snapshots

Snapshots for all 20 tracked economies are already stored in `data/processed/v2/snapshots/`. To fetch newer dated snapshots when online (sending only ISO-3 and WDI indicator codes, never user queries):

```zsh
.venv/bin/python -m src.v2 refresh IDN JPN USA CHN EUU KOR AUS SGP
```

## 5. Launching the Application

### Option A: Finder Double-Click Launcher (Recommended on macOS)
Double-click `start_geoecon.command` (or `start_geoecon_v2.command`) in `/Users/juppar/Documents/GitHub/geoecon-agent`. The script automatically selects `.venv-v2` when ready (or falls back to `.venv`), enforces `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`, enables Apple Silicon Metal GPU offloading by default, and opens the workspace at `http://127.0.0.1:8512`.

### Option B: Terminal CLI & Web Server

```zsh
# Launch Streamlit web interface
./start_geoecon.command

# Run CLI query (full 9-agent local inference with Metal GPU)
.venv-v2/bin/python -m src.v2 ask "Apa ketentuan asal barang dalam perjanjian Indonesia dan Jepang?"

# Run CLI query (fast offline extractive evidence mode, <0.5s)
.venv/bin/python -m src.v2 ask "Kapan perjanjian Korea Selatan dan AS berlaku?" --mode evidence

# Force CPU-only GGUF execution (disabling Metal GPU)
GEOECON_METAL=0 .venv/bin/python -m src.v2 ask "Kapan perjanjian Korea Selatan dan AS berlaku?"
```

## 6. Running Automated Regression Tests

```zsh
.venv/bin/python -m unittest discover -s evals/v2 -t . -v
```
