# GeoEcon Architecture

GeoEcon is a locally runnable, offline-capable multi-agent system for economic diplomacy, international trade policy, WTO law, and preferential trade agreements. All inference, retrieval, macroeconomic analysis, and claim verification execute locally on Apple Silicon without calling paid cloud LLM APIs or remote vector databases.

## System Topology (Nine Functional Roles)

```mermaid
flowchart TD
    Q["User Query (Indonesian / English)"] --> R1["1. Query Understanding Agent (XLM-RoBERTa + ISO-3 & Bilingual Lexicon)"]
    R1 --> R2["2. WTO Classification Agent (Qwen2.5-3B QLoRA GGUF + TF-IDF LinearSVC)"]
    R1 --> R3["3. Orchestrator Agent (Qwen2.5-7B Planning & Category Reconciliation)"]
    R2 --> R3
    R3 --> R4["4. Treaty Retrieval Agent (ToTA 42,242 Clauses via SQLite FTS5 BM25)"]
    R3 --> R5["5. Economic Analysis Agent (DuckDB DTA/DESTA + 20 World Bank WDI Snapshots)"]
    R3 --> R6["6. WTO Specialist Agent (WTO 42,092 Passages + Optional Qwen2.5-3B MLX Adapter)"]
    R4 --> R7["7. Evidence Reranking Agent (BM25 + Multilingual E5-small + mMiniLMv2 Cross-Encoder)"]
    R5 --> R7
    R6 --> R7
    R7 --> R8["8. Policy Brief Writer Agent (Qwen2.5-7B Atomic Cited Synthesis)"]
    R8 --> R9["9. Critic & Verification Agent (Numeric/Exception/Cross-Ref Checks + Calibrated mDeBERTa NLI + Qwen2.5-7B)"]
    R9 --> OUT["Verified Policy Brief + Uncertainty Warnings + Plotly WDI Charts + Audit Trace"]
```

## Measurable Role Specifications

| Role | Module | Backing Model / Engine | Input -> Output Contract | Measurable Purpose |
|---|---|---|---|---|
| **1. Query Understanding** | [engine.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/engine.py) / [neural.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/neural.py) | `FacebookAI/xlm-roberta-base` (`intent-v2`) + bilingual lexicon + ISO-3 parser | Raw user prompt -> `(countries, year, intent, English expansion)` | Routes pure macroeconomic queries vs treaty-law queries (`intent_accuracy`, `intent_macro_f1`). |
| **2. WTO Classification** | [engine.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/engine.py) / [learn.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/learn.py) | `Qwen2.5-3B-Instruct` QLoRA (`Q4_K_M` GGUF) + `LinearSVC` (`100k` n-grams) | Expanded query -> primary WTO code + lexical/SVM secondary signals | Predicts 11-class WTO taxonomy (`accuracy`, `macro_f1`) and flags classifier disagreement. |
| **3. Orchestrator** | [engine.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/engine.py) | `Qwen2.5-7B-Instruct` (`llama-completion` JSON grammar) | `(question, countries, intent, classifier signals)` -> `(English search query, up to 3 WTO categories)` | Expands multi-category WTO search when Role 2 signals diverge, preventing single-category retrieval misses. |
| **4. Treaty Retrieval** | [corpus.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/corpus.py) | SQLite FTS5 (`unicode61`, weighted BM25) over ToTA | `(legal_query, exact ISO-3 party tokens)` -> candidate treaty articles | Enforces exact party matching (`parties:"IDN" AND parties:"JPN"`) and EU title guards to eliminate false-party treaty leakage. |
| **5. Economic Analysis** | [economy.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/economy.py) | DuckDB (`geoecon.duckdb`) + dated WDI JSON snapshots | `(ISO-3 codes, optional year)` -> deduplicated WB-DTA, DESTA depth, and 5 WDI series | Separates treaty entry-into-force dates from bilateral observation years and discloses unreported WDI years honestly. |
| **6. WTO Specialist** | [engine.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/engine.py) / [local.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/local.py) | SQLite FTS5 WTO search + optional `Qwen2.5-3B` MLX 4-bit LoRA adapter (`wto-adapter`) | `(query, reconciled WTO categories)` -> expanded WTO corpus candidates | Adds domain-specific multilateral WTO legal terminology without overwriting the Role 2 classifier weights. |
| **7. Evidence Reranking** | [engine.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/engine.py) / [neural.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/neural.py) | Reciprocal Rank Fusion over BM25 + `multilingual-e5-small` + `mmarco-mMiniLMv2` | Candidate ToTA and WTO chunks -> top deduplicated excerpts (`T1..T2`, `W1..W2`) + full rank order | Maximizes top-2 passage relevance (`Recall@2`, `MRR`, `nDCG@5`) under a bounded 5,800-character writer context window. |
| **8. Policy Brief Writer** | [engine.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/engine.py) | `Qwen2.5-7B-Instruct` (schema-constrained JSON) | `(question, bounded evidence packet)` -> two atomic cited claims + one conditional policy action | Forces explicit per-claim source binding (`fact1 -> ref1`, `fact2 -> ref2`), inclusive threshold wording, and `INSUFFICIENT` abstention. |
| **9. Critic & Verification** | [engine.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/engine.py) / [neural.py](file:///Users/juppar/Documents/GitHub/geoecon-agent/src/v2/neural.py) | Deterministic legal/numeric gates + calibrated `mDeBERTa-v3-base-mnli-xnli` (`nli-v2`) + `Qwen2.5-7B` tie-breaker | `(draft claims, cited source documents)` -> per-claim labels + uncertainty warnings | Blocks unsupported numbers, omitted legal exceptions (`notwithstanding`/`except`), unresolved cross-references, and unverified extrapolations (`groundedness`, `hallucination_rate`). |

## Design Decisions Against Unnecessary Model Duplication

1. **Shared 7B Backbone Across Reasoning Roles:** Roles 3 (Orchestrator), 8 (Writer), and 9 (LLM tie-breaker) reuse the single local `Qwen2.5-7B` GGUF artifact already stored on disk rather than duplicating multiple 7B models.
2. **Sequential Process & Tensor Lifecycle on 16 GB Unified Memory:** `llama-completion` runs sequentially under a thread lock (`src/v2/local.py`) and exits cleanly after each stage; PyTorch MPS Transformer checkpoints in `src/v2/neural.py` explicitly unload tensors and flush `torch.mps.empty_cache()` in a `finally` block so Transformer weights never coexist in unified memory with `Qwen2.5-7B`.
3. **Fail-Closed Hybrid Verification:** An uncalibrated NLI model is never permitted to auto-approve claims unilaterally. Deterministic checks (citation existence, numeric subset match, treaty exception retention, cross-reference detection) execute before neural NLI, and neural NLI gating requires a calibrated checkpoint (`verified_for_gating=true` on held-out test neutral recall).
4. **Graceful Offline Degradation:** When `.venv-v2` neural models or local GGUFs are absent, the system degrades cleanly to `Bukti saja` (extractive FTS5 + LinearSVC + DuckDB + WDI snapshots) with zero network calls.

## Preservation of v1 Baseline

The original cloud-hybrid v1 implementation (`src/agents/`, `src/rag/`, `src/mcp_server/`, `src/classifier/`, `src/llm/`) remains intact in `src/` and tagged in Git history at `v1-baseline` (`918819d`) for historical auditability, while the local v2 architecture in `src/v2/` and `app/geoecon_v2.py` serves as the primary application of the repository.
