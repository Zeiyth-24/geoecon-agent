# Remaining Limitations & Methodological Scope

GeoEcon v2 reports verified capabilities and remaining limitations transparently so development diagnostics and pilot evaluations are never overstated as universal claims.

## 1. Corpus & Macroeconomic Data Boundaries

1. **Aggregate vs Bilateral Trade Flows:** World Bank WDI indicators (`NE.EXP.GNFS.ZS`, `NE.IMP.GNFS.ZS`) measure total national merchandise and services exports/imports as a percentage of national GDP, not bilateral trade flows or HS-code product schedules. When users ask for product-level bilateral dollar flows not present in the local corpus, the writer and verifier are instructed to abstain (`INSUFFICIENT`) rather than extrapolate.
2. **Bilateral Treaty Text Coverage in ToTA:** Texts of Trade Agreements (ToTA) indexes 450 ratified preferential trade agreements (42,242 article chunks). Country pairs without a bilateral FTA in ToTA (e.g., `USA-CHN`, `IDN-EUU`, `GBR-BRA`) return `0` ToTA clauses by design and trigger an explicit corpus-coverage warning. Newer agreements ratified after the ToTA XML snapshot (such as CPTPP consolidated amendments or RCEP full annexes) appear in World Bank DTA metadata (`geoecon.duckdb`) rather than full-text ToTA XML.
3. **World Bank WDI Reporting Lag:** Official WDI series for the most recent calendar year (`2025`) are partially unreported for certain economies (for example, Japan's `2025` export and import shares of GDP). GeoEcon preserves missing years without interpolation and explicitly flags unreported indicators when a specific year is queried.
4. **DTA Horizontal Flags vs Binding Legal Obligations:** Binary coverage flags in `wb_dta_wto_plus_ac` indicate whether a policy area is mentioned in an agreement; they do not specify substantive legal thresholds, exceptions, or dispute enforceability.

## 2. Model & Verification Boundaries

1. **Pending Large Checkpoint Downloads on Slow Connections:** `Multilingual E5` (`models/v2/e5`) and `MiniLM Cross-Encoder` (`models/v2/rank` & fine-tuned `rank-v2`) are installed and verified locally in `.venv-v2`. Complete local download and fine-tuning of `mDeBERTa-v3-base-mnli-xnli` (`558 MB`, for `nli-v2`) and `FacebookAI/xlm-roberta-base` (`1.12 GB`, for `intent-v2`) require running `./setup_geoecon_models.command` followed by `.venv-v2/bin/python -m src.v2.model_improvements` on a stable connection. Until `nli-v2` passes held-out neutral-recall verification (`verified_for_gating=true`), `src/v2/engine.py` enforces a fail-closed deterministic + `Qwen2.5-7B` verification path and blocks uncalibrated NLI auto-approval.
2. **Bounded Writer Output Contract:** To keep claim-by-claim verification tractable and latency practical on a 16 GB laptop, Role 8 (`Policy Brief Writer`) emits two atomic cited claims (`fact1`, `fact2`, `<45` words each) plus one conditional action (`action`), backed by primary excerpts and database records. Complex multi-chapter legal opinions still require human legal review of full treaty annexes.
3. **External GPT Baseline (Condition A):** No paid OpenAI API calls were executed without explicit user authorization and credentials, and zero fake GPT scores were generated. Locked zero-context blind prompts for all 16 independent bilingual benchmark cases are exported in `data/processed/v2/benchmark_runs/*/gpt_condition_a_prompts/` and ready for deterministic scoring via `.venv-v2/bin/python -m evals.v2.benchmark --import-gpt <file.json>`.

## 3. Runtime & Hardware Constraints

1. **Single-Turn Stateless Execution:** Each `analyze()` call is stateless and isolated (`no implicit conversation carryover` or hidden network refresh) to prevent cross-query contamination during policy research and benchmarking.
2. **Sequential Memory Scheduling on 16 GB Unified Memory:** Models execute sequentially (releasing PyTorch MPS memory before invoking `llama-completion` on Apple Metal) to prevent swap thrashing on 16 GB Macs. On Apple M5 Metal (`GEOECON_METAL=1`), end-to-end 9-stage local queries typically complete in `12-25` seconds (`~5x` faster than CPU-only mode).
