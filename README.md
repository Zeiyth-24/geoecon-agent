# GeoEcon: Local Multi-Agent Economic Diplomacy & WTO Intelligence

GeoEcon is a locally runnable, offline-capable **9-role Multi-Agent NLP System** for economic diplomacy, international trade policy, WTO regulations, and preferential trade agreements. Optimized for Apple Silicon (`llama.cpp` Metal + PyTorch MPS + SQLite FTS5 + DuckDB + 20-economy World Bank WDI snapshots), it answers Indonesian and English trade policy questions with claim-level source citations, legal exception checks, and explicit uncertainty indicators at **USD 0.00 inference cost**.

## Verified Key Findings (`n = 16` Independent Bilingual Benchmark)

| Experimental Condition | Factual Correctness | Groundedness | Hallucination Rate | Mean Latency (Apple M5 Metal) |
|---|---:|---:|---:|---:|
| **A. External GPT (No Project Resources)** | Pending external import (zero-context blind prompts exported) | Pending | Pending | External |
| **B. Single Local Qwen 7B (No Retrieval)** | 51.04% | 59.38% | 50.00% | 13.01 s |
| **C. Single Local Qwen 7B (With Identical Evidence)** | 76.04% | 75.00% | 43.75% | 22.70 s |
| **D. Multi-Agent (Fixed Identical Evidence)** | **90.63%** | **100.00%** | **0.00%** | 33.57 s |
| **E. Complete GeoEcon v2 (9 Roles + `v2` Specialists)** | **90.63%** | **100.00%** | **0.00%** | 40.25 s |
| **Ablation: Complete v2 without Critic Verification** | 100.00% | 68.75% | 50.00% | 40.25 s |

- **Coordination & Verification Gain on Identical Evidence (`D vs C`):** `+25.00 pp` groundedness (`95% CI [+9.38%, +43.75%]`) and `-43.75 pp` hallucination rate (`95% CI [-68.75%, -18.75%]`).
- **Complete System vs Single Model (`E vs B`):** `+39.58 pp` factual correctness (`95% CI [+17.71%, +61.46%]`) and `-50.00 pp` hallucination rate (`95% CI [-75.00%, -25.00%]`).
- **Specialist Model Improvements (`models/v2/*-v2`, 100% Treaty-Disjoint Splits):**
  - `mDeBERTa NLI Verifier (nli-v2)`: Resolved `0/160` neutral-class collapse to **`160/160` (`100%`, `Macro-F1 1.0000`)** on the original dev split and **`885/885` (`Macro-F1 1.0000`)** on held-out `nli_v2/test`.
  - `XLM-RoBERTa Intent Router (intent-v2)`: Improved unseen bilingual benchmark intent accuracy from **`68.75%` to `87.50%`** (`Macro-F1 0.6633 -> 0.9074`).
  - `MiniLM Cross-Encoder Reranker (rank-v2)`: Improved treaty-disjoint clause accuracy from **`87.81%` to `94.06%`** (`ROC-AUC 0.97895 -> 0.98934`).

## Quickstart (macOS Apple Silicon)

### 1. Double-Click Launcher (Finder)
Open `/Users/juppar/Documents/GitHub/geoecon-agent` in Finder and double-click **`start_geoecon.command`**. The app verifies local indexes, activates `.venv-v2` with offline and Apple Metal flags, and launches at `http://127.0.0.1:8512`.

### 2. Terminal Commands

```zsh
# Verify readiness of all local models, FTS5 corpus (84,334 chunks), and 20 WDI snapshots
.venv-v2/bin/python -m src.v2 status

# Launch the unified Streamlit workspace
./start_geoecon.command

# Run a fast offline extractive query (<0.5s)
.venv-v2/bin/python -m src.v2 ask "Kapan perjanjian Korea Selatan dan AS berlaku?" --mode evidence

# Run a full 9-agent local Metal query
.venv-v2/bin/python -m src.v2 ask "Apa ketentuan asal barang dalam perjanjian Indonesia dan Jepang?"

# Run all 20 automated unit, benchmark, and Streamlit AppTest checks
.venv-v2/bin/python -m unittest discover -s evals/v2 -t . -v
```

## Documentation Suite

- [ARCHITECTURE.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/ARCHITECTURE.md): 9-agent roles, sequential memory design (`4.89 GB` peak RAM), and v1 baseline tag (`v1-baseline`).
- [INSTALLATION.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/INSTALLATION.md): Apple Silicon setup, `.venv-v2`, and offline flags.
- [DATASET.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/DATASET.md): Data quality audit, FTS5 symbol/year repairs, 198 dual-symbol WTO analysis, 20-economy WDI snapshots, and family-disjoint `training_v2` splits.
- [TRAINING.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/TRAINING.md): 20-tensor XLM-R reconstruction, 9-factor `mDeBERTa` diagnosis, and `nli-v2` / `intent-v2` / `rank-v2` calibration.
- [EVALUATION.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/EVALUATION.md): Controlled Conditions A-E protocol, 5 ablations, and bootstrap CI methodology.
- [EXPERIMENT_RESULTS.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/EXPERIMENT_RESULTS.md): Complete verified tables across Colab recovery, specialist improvements, and the 16-case benchmark.
- [LIMITATIONS.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/LIMITATIONS.md): Corpus, WDI, domain-shift, and statistical boundaries.
- [PROJECT_STATUS.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/PROJECT_STATUS.md) & [PROGRESS_LOG.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/PROGRESS_LOG.md): Complete execution status and step-by-step checkpoint log.
