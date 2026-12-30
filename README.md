# GeoEcon: Local Multi-Agent Economic Diplomacy & WTO Intelligence

GeoEcon is a locally runnable, offline-capable **9-role Multi-Agent NLP System** for economic diplomacy, international trade policy, WTO regulations, and preferential trade agreements. Built for Apple Silicon (`llama.cpp` Metal + PyTorch MPS + SQLite FTS5 + DuckDB + local World Bank WDI snapshots), it answers Indonesian and English trade policy questions with claim-level source citations, legal exception verification, and explicit uncertainty reporting at **USD 0.00 inference cost**.

## Highlights

- **Nine Measurable Agent Roles:** Query Understanding (`XLM-RoBERTa` + bilingual ISO/lexicon router), WTO Classification (`Qwen2.5-3B QLoRA` + `LinearSVC`), Orchestrator (`Qwen2.5-7B`), Treaty Retrieval (`ToTA` 42,242 clauses via SQLite FTS5), Economic Analysis (`DuckDB` WB-DTA/DESTA + **20/20 economies** World Bank WDI snapshots), WTO Specialist (`42,092` WTO passages + optional MLX 4-bit adapter), Evidence Reranker (`Multilingual E5` + fine-tuned `MiniLM rank-v2`), Policy Brief Writer (`Qwen2.5-7B`), and Fail-Closed Critic Verifier (deterministic numeric/exception/cross-reference gates + calibrated `mDeBERTa NLI` + `Qwen2.5-7B`).
- **Apple Silicon M5 Optimized:** Automatic Metal GPU acceleration (`4.9x - 5.5x` faster GGUF inference) and sequential MPS tensor unloading keep peak memory around **4.88 GB** on a 16 GB Mac.
- **Audited & Family-Separated Datasets:** Zero truncated `G/A` WTO symbols, zero future-year outliers in FTS5 (`84,334` passages), `20/20` tracked economies cached offline with honest missing-value preservation, and strictly document-family-disjoint training/validation/test splits (`data/processed/v2/training_v2/`).
- **Unified Streamlit Workspace:** Research Assistant, FTS5 Corpus & Treaty Explorer, Accessible WDI Plotly Charts, 9-Agent Execution Trace, Model Diagnostics, Controlled Benchmark Dashboard, and Markdown/JSON Export.

## Quickstart (macOS Apple Silicon)

### 1. Double-Click Launcher (Finder)
Open `/Users/juppar/Documents/GitHub/geoecon-agent` in Finder and double-click **`start_geoecon.command`**. The app prepares local indexes if needed and opens at `http://127.0.0.1:8512`.

### 2. Terminal Commands

```zsh
# Check local model, corpus, and WDI snapshot readiness
.venv-v2/bin/python -m src.v2 status

# Launch the Streamlit workspace
./start_geoecon.command

# Ask a trade policy question from CLI (fast extractive evidence mode)
.venv-v2/bin/python -m src.v2 ask "Kapan perjanjian Korea Selatan dan AS berlaku?" --mode evidence

# Ask a trade policy question from CLI (full 9-agent local Metal inference)
.venv-v2/bin/python -m src.v2 ask "Apa ketentuan asal barang dalam perjanjian Indonesia dan Jepang?"

# Run the automated regression test suite (20 unit, benchmark, and AppTest checks)
.venv-v2/bin/python -m unittest discover -s evals/v2 -t . -v
```

## Documentation Map

- [ARCHITECTURE.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/ARCHITECTURE.md): 9-agent architecture, data flow, fail-closed verification, and v1 baseline preservation.
- [INSTALLATION.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/INSTALLATION.md): macOS Apple Silicon setup, `.venv` / `.venv-v2`, and offline operation.
- [DATASET.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/DATASET.md): Corpus audit, metadata repairs, dual-symbol WTO findings, 20-economy WDI coverage, and family-disjoint `training_v2` splits.
- [TRAINING.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/TRAINING.md): 20-tensor XLM-R reconstruction, 9-factor `mDeBERTa` NLI diagnosis, `rank-v2` / `nli-v2` / `intent-v2` training, and MLX LoRA adapter setup.
- [EVALUATION.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/EVALUATION.md): Controlled Conditions A-E benchmark design, 5 ablation experiments, and paired bootstrap CIs.
- [EXPERIMENT_RESULTS.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/EXPERIMENT_RESULTS.md): Verified Colab parity, held-out `rank-v2` (`94.06%` acc) & family-disjoint WTO (`94.90%` acc) metrics, Metal speedups, and controlled pilot benchmark scores.
- [LIMITATIONS.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/LIMITATIONS.md): Honest corpus, WDI, model download, and statistical boundaries.
- [PROJECT_STATUS.md](file:///Users/juppar/Documents/GitHub/geoecon-agent/PROJECT_STATUS.md): Live checkpoint of completed tasks, pending downloads, model locations, and exact resume commands.
