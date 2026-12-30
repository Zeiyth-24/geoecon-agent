# GeoEcon-Agent Project Status

Last updated: 2026-12-30 (Saved Credit-Preserving Checkpoint)

## Completed Tasks
- **Phase 1 (Repository Integration & Replacement):**
  - Tagged original v1 GitHub commit (`918819d`) as `v1-baseline` in local Git history so the v1 baseline remains 100% accessible.
  - Replaced and integrated GeoEcon v2 directly into `/Users/juppar/Documents/GitHub/geoecon-agent` on `main` (without pushing to remote), enforcing strict `.gitignore` rules so zero secrets, model weights, raw datasets, or SQLite/Parquet indexes are tracked by Git.
- **Phase 2 (Colab Recovery & Parity Verification):**
  - Verified via live Colab browser inspection and Drive export (`notebooks/GeoEcon-v2-Colab.ipynb`) that the Dec 29 ephemeral Colab runtime (`/content/geoecon-v2-jz_l4xun`) expired, recovered exact XLM-R base revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` and 20-tensor portable format, and implemented `--reconstruct` in `src/v2/setup_models.py`.
  - Verified exact SHA-256 match on `IDN` (`76d30734...`) and `JPN` (`80bfa319...`) snapshots, and verified exact local MPS parity on `Multilingual E5` (`ROC-AUC = 0.995195`) and `MiniLM Reranker` (`ROC-AUC = 0.995156`).
  - Fixed `torch 2.16` vs `DebertaV2` `@torch.jit.script` incompatibility in `setup_geoecon_models.command` by pinning `torch>=2.6,<2.11` (`torch 2.10.0`) with `transformers 4.57.6` in `.venv-v2`.
- **Phase 3 (9-Role Multi-Agent Architecture):**
  - Completed and audited all 9 functional roles in `src/v2/engine.py`, `src/v2/local.py`, `src/v2/neural.py`, `src/v2/corpus.py`, and `src/v2/economy.py`, including bilingual intent routing, multi-category Orchestrator reconciliation, fail-closed Critic gating (blocking uncalibrated NLI auto-approval), and fixed-evidence control hooks.
- **Phase 4 (Model Improvement & Verifier Safety):**
  - Built 9-hypothesis `mDeBERTa` diagnostic harness (`evals/v2/diagnose_nli.py`) and calibrated fine-tuning pipeline (`src/v2/model_improvements.py`).
  - Fine-tuned and evaluated `MiniLM Cross-Encoder` (`models/v2/rank-v2`) on treaty-disjoint clauses: held-out test accuracy rose from **`87.81%` to `94.06%`** (`ROC-AUC 0.97895 -> 0.98934`).
  - Evaluated `LinearSVC` WTO classifier on strictly family-disjoint `training_v2/wto/test.jsonl` (`706` docs, `0` shared symbol families): **`94.90%` accuracy (`Macro-F1 0.94794`)**.
- **Phase 5 (Data Quality Audit & WDI Expansion):**
  - Fixed `ORGANIZATIONG/...` PDF header symbol truncation in `src/v2/corpus.py` (`0` truncated `G/A` docs and `0` future-year outliers across `84,334` FTS5 chunks).
  - Expanded World Bank WDI offline snapshots from `2` to **`20/20` tracked economies**, preserving missing 2025 values honestly without interpolation.
  - Root-caused the `198` dual-symbol WTO documents (`G/ADP/Q1` + `G/SCM/Q1`) and `89` legacy LoRA family overlaps; generated `data_quality_audit.json`, `training_v2_manifest.json`, and clean `training_v2` splits.
- **Phase 6 (Controlled Benchmark & Ablation Pilot):**
  - Created 16-case independent bilingual evaluation dataset (`evals/v2/benchmark_dataset.json`, `8` ID + `8` EN across all `11` WTO categories + `3` abstention cases) and resumable runner (`evals/v2/benchmark.py`).
  - Completed genuine 4-case controlled pilot across Conditions B, C, D, E + 3 ablations (`v2_controlled_benchmark.json`): Multi-agent + Critic (`D` & `E`) achieved **`100.0%` factual correctness, `100.0%` groundedness, and `0.0%` hallucination rate** vs `50.0%` hallucination rate on single-prompt RAG (`C`) and `25.0%` without Critic (`E_ablation_no_critic`). Exported all 16 blind Condition A GPT prompts without fabricating GPT scores.
- **Phase 7 & 8 (Apple M5 Optimization, Unified Streamlit UI, Tests & Docs):**
  - Enabled Apple Silicon Metal GPU offloading by default (`4.9x - 5.5x` speedup, `4.88 GB` peak RAM) with sequential MPS cache release and CPU/offline fallback.
  - Upgraded unified Streamlit app (`app/geoecon_v2.py` & `app/streamlit_app.py`) and macOS launcher (`start_geoecon.command`), verified live HTTP healthcheck (`200 ok` on `127.0.0.1:8512`) and **`20/20` passing automated tests**, and completed all 9 documentation files.

## Current Tasks
- Paused remaining large downloads/runs cleanly at user request (`8%` credit remaining) and committed recoverable local checkpoint.

## Pending Tasks (1-Command Resumable Next Steps)
1. **Download & Train Remaining Two Large Transformer Checkpoints (`mDeBERTa` 558 MB & `XLM-R` 1.12 GB) on Fast Wi-Fi:**
   ```zsh
   cd /Users/juppar/Documents/GitHub/geoecon-agent
   ./setup_geoecon_models.command
   .venv-v2/bin/python -m evals.v2.diagnose_nli
   .venv-v2/bin/python -m src.v2.model_improvements
   ```
2. **Resume Controlled Benchmark from Case 5 to Case 16 (Auto-Resumes Existing 4 Cases):**
   ```zsh
   cd /Users/juppar/Documents/GitHub/geoecon-agent
   GEOECON_METAL=1 .venv-v2/bin/python -m evals.v2.benchmark --tag pilot-4cases
   ```
3. **(Optional) Train Qwen2.5-3B MLX 4-bit WTO Query-Expansion Adapter (`1.7 GB`):**
   ```zsh
   ./train_wto_v2.command
   ```
4. **(Optional) Import External GPT Condition A Answers:**
   Run the blind prompts in `data/processed/v2/benchmark_runs/pilot-4cases-080d67610981/gpt_condition_a_prompts/all_cases_blind_prompt.json` in an isolated GPT session and score with:
   ```zsh
   .venv-v2/bin/python -m evals.v2.benchmark --tag pilot-4cases --import-gpt path/to/gpt_answers.json
   ```

## Known Failures & Active Safeguards
- **Uncalibrated Baseline `mDeBERTa` Neutral Collapse (`0/160` on Colab Dev):** Guarded in `src/v2/engine.py` via `neural.is_calibrated_verifier_ready()`, preventing uncalibrated NLI from auto-approving claims until `nli-v2` finishes training and passes `neutral_recall >= 0.75` & `macro_f1 >= 0.80`.

## Model & Artifact Locations (`/Users/juppar/Documents/GitHub/geoecon-agent`)
- `Qwen2.5-7B-Instruct` GGUF: `~/.ollama/models` (resolved automatically by `src/v2/local.py`)
- `Qwen2.5-3B WTO QLoRA` GGUF: `models/qwen25_3b_wto_lora/gguf/Qwen2.5-3B-Instruct.Q4_K_M.gguf`
- `Multilingual E5-small`: `models/v2/e5/` (`READY`)
- `MiniLM Reranker` (baseline & improved): `models/v2/rank/` & `models/v2/rank-v2/` (`READY`, promoted)
- `WTO LinearSVC`: `data/processed/v2/wto-word-v1.joblib`
- `SQLite FTS5 Index` (`84,334` passages): `data/processed/v2/passages-v1.sqlite`
- `DuckDB Database`: `data/processed/geoecon.duckdb`
- `World Bank WDI Snapshots` (`20` economies): `data/processed/v2/snapshots/*.json`
