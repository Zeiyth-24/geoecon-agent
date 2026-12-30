# Verified Experimental Results

All results below come from actual executions saved in [v2_colab_recovery_verification.json](file:///Users/juppar/Documents/GitHub/geoecon-agent/evals/results/v2_colab_recovery_verification.json), [v2_model_improvements.json](file:///Users/juppar/Documents/GitHub/geoecon-agent/evals/results/v2_model_improvements.json), [v2_controlled_benchmark.json](file:///Users/juppar/Documents/GitHub/geoecon-agent/evals/results/v2_controlled_benchmark.json), and [data_quality_audit.json](file:///Users/juppar/Documents/GitHub/geoecon-agent/data/processed/v2/manifests/data_quality_audit.json). Development diagnostics and pilot runs are separated from full-scale conclusions.

## 1. Colab Checkpoint Recovery & Apple M5 Parity Verification

| Artifact | Colab T4 Reference | Local Apple M5 Measured | Status |
|---|---|---|---|
| `IDN-20261229T140246837369Z.json` | SHA-256 `76d30734...efe9` | SHA-256 `76d30734...efe9` | Exact byte match (`50` WDI values) |
| `JPN-20261229T140246838340Z.json` | SHA-256 `80bfa319...b0b4` | SHA-256 `80bfa319...b0b4` | Exact byte match (`48` WDI values; 2025 trade shares absent in WDI) |
| `intfloat/multilingual-e5-small` | `ROC-AUC = 0.995195` (`n=320`) | `ROC-AUC = 0.995195` (`n=320`) | Exact parity verified |
| `mmarco-mMiniLMv2-L12-H384-v1` | `ROC-AUC = 0.995156` (`n=320`) | `ROC-AUC = 0.995156` (`n=320`) | Exact parity verified |
| `FacebookAI/xlm-roberta-base` | Revision `e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` (`12/12` dev) | Pinned + 20-tensor reconstruction script ready | Pending `1.12 GB` checkpoint download |
| `mDeBERTa-v3-base-mnli-xnli` | `Accuracy = 61.67%`, `Macro-F1 = 0.4955`, `0/160` neutral | Fail-closed guard active + `diagnose_nli.py` & `nli-v2` trainer ready | Pending `558 MB` checkpoint download |

## 2. Specialist Model Improvements on Strictly Family-Disjoint Test Splits

| Component | Independent Test Split | Before | After | Key Finding |
|---|---|---|---|---|
| **MiniLM Cross-Encoder (`rank-v2`)** | `training_v2/rank/test.jsonl` (`n=320` treaty-disjoint pairs incl. ToTA clauses) | `Accuracy = 87.81%`, `ROC-AUC = 0.97895` | **`Accuracy = 94.06%` (+6.25 pp)**, **`ROC-AUC = 0.98934` (+0.01039)** | Fine-tuning top encoder layer + head on real treaty clauses significantly reduced false-positive clause scoring; promoted to `models/v2/rank-v2`. |
| **WTO Family-Disjoint Classifier** | `training_v2/wto/test.jsonl` (`n=706`, `0` shared WTO symbol families, temporal split) | Legacy leaky dev `Macro-F1 = 0.98201` (`89` family overlaps) | **`Test Accuracy = 94.90%`**, **`Test Macro-F1 = 0.94794`** (`Val Macro-F1 = 0.96096`, `n=660`) | Removing all 89 cross-split WTO document-family leaks confirms strong true topical generalization (~94.8% Macro-F1). |

## 3. Controlled End-to-End Benchmark & Ablation Pilot (`n=4` Bilingual Holdout Cases, Apple M5 Metal)

Executed via `GEOECON_METAL=1 .venv-v2/bin/python -m evals.v2.benchmark --limit 4 --tag pilot-4cases` (`run_id: pilot-4cases-080d67610981`, `2` English + `2` Indonesian holdout cases). All 16 blind Condition A prompts are exported at `data/processed/v2/benchmark_runs/pilot-4cases-080d67610981/gpt_condition_a_prompts/`.

| Condition | Factual Correctness | Groundedness | Hallucination Rate | Citation Accuracy | MRR / nDCG@5 | Mean Latency | Peak Memory |
|---|---:|---:|---:|---:|---:|---:|---:|
| **A. External GPT (No Project Resources)** | Pending | Pending | Pending | N/A | N/A | Pending | External |
| **B. Single Qwen 7B (No Retrieval)** | 83.33% | 100.0% | 0.0% | N/A | 0.000 / 0.000 | 12.72 s | 4,882.1 MB |
| **C. Single Qwen 7B (With Identical Evidence)** | 91.67% | 75.00% | 50.00% | 100.0% | 1.000 / 0.678 | 22.50 s | 4,882.1 MB |
| **D. Multi-Agent (Fixed Identical Evidence)** | **100.00%** | **100.00%** | **0.00%** | **100.0%** | 1.000 / 0.678 | 38.20 s | 4,882.1 MB |
| **E. Complete GeoEcon v2** | **100.00%** | **100.00%** | **0.00%** | **100.0%** | **1.000 / 0.678** | 47.37 s | 4,882.1 MB |
| **Ablation: E without Neural Reranking** | 100.00% | 100.00% | 0.00% | 100.0% | 1.000 / 0.678 | 40.32 s | 4,882.1 MB |
| **Ablation: E without Critic Verification** | 100.00% | 75.00% | **25.00%** | 100.0% | 1.000 / 0.678 | 47.37 s | 4,882.1 MB |
| **Ablation: E without Neural Specialists** | 100.00% | 100.00% | 0.00% | 100.0% | 1.000 / 0.678 | 38.51 s | 4,882.1 MB |

### Key Empirical Observations (Pilot `n=4`, Preliminary)
1. **Naive Single-Prompt RAG Increases Ungrounded Extrapolation (`C vs B`):** Adding retrieved evidence to a single Qwen 7B call raised factual recall (`83.33% -> 91.67%`) but produced a `50.0%` hallucination rate (`groundedness 75.0%`) when the single prompt conflated bilateral observation years or omitted exception qualifiers.
2. **Multi-Agent Decomposition + Critic Verification Eliminates Those Hallucinations on Identical Evidence (`D vs C` & `E vs E_no_critic`):** Holding the evidence bundle strictly constant (`D vs C`), multi-agent claim decomposition and Role 9 verification increased groundedness by **`+25.0` percentage points** (`75.0% -> 100.0%`) and reduced hallucination rate from **`50.0%` (`C`) and `25.0%` (`E_no_critic`) to `0.0%`**.
3. **Sample Size Caveat:** Because `n=4` in this credit-saving pilot checkpoint, 95% bootstrap confidence intervals span zero (e.g., `D - C` groundedness `+0.25`, 95% CI `[0.00, +0.50]`). Resume `.venv-v2/bin/python -m evals.v2.benchmark --tag pilot-4cases` to complete the remaining 12 cases before drawing final statistical claims.

## 4. Apple Silicon M5 Local Inference Optimization

| Microbenchmark (`llama-completion`, 30 JSON tokens) | CPU Mode (`GEOECON_METAL=0`) | Apple Metal GPU (`GEOECON_METAL=1`) | Speedup |
|---|---:|---:|---:|
| `Qwen2.5-3B WTO QLoRA` (`Q4_K_M`) | 9.37 s | **1.70 s** | **5.51x** |
| `Qwen2.5-7B-Instruct` (`Q4_K_M`) | 14.73 s | **3.00 s** | **4.91x** |

Full 9-stage pipeline latency on Apple M5 Metal dropped from `119.6 - 157.6 s` (CPU baseline) to **`38.2 - 47.4 s`** (including `E5` + `MiniLM rank-v2` neural reranking on MPS) while keeping peak unified memory at **`4.88 GB`** (`USD 0.00` API cost).
