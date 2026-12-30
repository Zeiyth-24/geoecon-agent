# Controlled Evaluation & Benchmark Methodology

GeoEcon v2 separates development diagnostics from final evaluation to test whether a specialized, evidence-grounded multi-agent architecture outperforms single-model baselines on domain-specific economic diplomacy and WTO tasks.

## 1. Separation of Development vs Independent Evaluation Data

- **Development Diagnostics (Excluded from Final Claims):**
  - `evals/golden_scenarios.json` (`10` historical scenarios containing category hints).
  - `data/processed/v2/training/` (synthetic template splits used for initial Colab T4 pilot checks).
- **Independent Final Benchmark (`evals/v2/benchmark_dataset.json`):**
  - **`16` corpus-verified scenarios** balanced **50/50 bilingual** (`8` Bahasa Indonesia + `8` English).
  - Covers **all `11` WTO policy categories** (`RTA`, `IP`, `ADP`, `SPS`, `TBT`, `SVC`, `SG`, `AG`, `SCM`, `TPR`, `DS`) and all **`3` query intents** (`legal`, `economic`, `mixed`).
  - Includes **`3` explicit abstention / insufficient-evidence stress cases** (`GBR-BRA` non-existent bilateral FTA, `JPN` unreported 2025 WDI export/import shares, and `IDN-THA` unreported HS-8703 bilateral dollar flows).
  - All benchmark agreements (`18` WBIDs and `16` ToTA treaty documents) are strictly held out from `data/processed/v2/training_v2/`.

## 2. Controlled Experimental Conditions

| Condition | Configuration | Scientific Purpose |
|---|---|---|
| **A. External GPT (No Project Resources)** | Question + format prompt only; zero corpus, tools, or examples (`gpt_condition_a_prompts/`). | General-purpose frontier LLM baseline without curated domain retrieval. |
| **B. Single Local Qwen 7B (No Retrieval)** | `Qwen2.5-7B-Instruct` answering from parametric weights only. | Measures parametric starting point of the exact local backbone model. |
| **C. Single Local Qwen 7B (With Retrieval)** | Single `Qwen2.5-7B-Instruct` prompt receiving the **exact same evidence packet** as Condition D. | Measures pure contribution of curated domain retrieval (`C vs B`). |
| **D. Multi-Agent (Fixed Identical Evidence)** | Multi-agent roles consuming the **exact identical evidence packet** supplied to Condition C. | Isolates contribution of multi-agent coordination and Critic verification (`D vs C`). |
| **E. Complete GeoEcon v2** | All 9 roles active with trained/calibrated `v2` specialists (`XLM-R`, `Qwen 3B QLoRA`, `LinearSVC`, `E5`, `MiniLM`, `mDeBERTa NLI-v2`). | Evaluates full end-to-end specialized system. |

## 3. Ablation Suite

1. **Retrieval Contribution:** `C vs B` and `E vs B`.
2. **Agent Coordination Contribution:** `D vs C` (identical evidence packet, bounded token budget).
3. **Fine-Tuning Contribution:** `E` vs `E_ablation_no_finetune` (`use_neural=False, enable_specialist=False`).
4. **Reranking Contribution:** `E` (BM25 + Multilingual E5 + MiniLM cross-encoder) vs `E_ablation_no_rerank` (BM25 + structural features only).
5. **Critic Verification Contribution:** `E` (deterministic legal/numeric checks + calibrated NLI/LLM Critic) vs `E_ablation_no_critic` (unfiltered draft claims).

## 4. Metrics & Statistical Testing

- **Classification:** Accuracy, Macro-Precision, Macro-Recall, Macro-F1 (11-class WTO taxonomy & 3-class Intent).
- **Retrieval & Reranking:** `Recall@2`, `Recall@5`, `MRR`, `nDCG@5` against ground-truth document/treaty patterns.
- **Factuality & Grounding:**
  - **Factual Correctness:** Proportion of primary-source-verified `required_facts` matched per scenario.
  - **Citation Accuracy:** Proportion of inline `[ID]` citations resolving to an actual supplied evidence record.
  - **Groundedness:** Proportion of emitted claims passing source-presence, numeric-subset, and legal-exception checks.
  - **Hallucination Rate:** Proportion of scenarios containing unsupported numerical assertions, forbidden date/figure fabrications, or unverified claims on abstention scenarios.
- **Systems Telemetry:** Mean, median, and p95 wall-clock latency (seconds), peak process memory (MB), and inference API cost (`USD 0.00` locally).
- **Paired Confidence Intervals:** Case-paired mean differences with **95% paired bootstrap confidence intervals** (`5,000` resamples, `seed=42`).

## 5. Reproducing the Benchmark

```zsh
# Execute all local conditions (B, C, D, E) + all ablations with resumable per-case checkpoints
.venv-v2/bin/python -m evals.v2.benchmark

# Score genuine external Condition A GPT responses once collected (never fabricated)
.venv-v2/bin/python -m evals.v2.benchmark --import-gpt path/to/gpt_responses.json
```
