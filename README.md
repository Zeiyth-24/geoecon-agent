# GeoEcon-Agent: Multi-Agent Economic Diplomacy & Trade Intelligence

An end-to-end **Multi-Agent NLP System** for International Political Economy and Trade Diplomacy analysis. Combines **Hybrid RAG (Dense BGE-small + Sparse BM25 RRF)**, a custom **Model Context Protocol (MCP) Server** over **DuckDB** & **Live World Bank API v2**, a **QLoRA Fine-Tuned `Qwen2.5-3B-Instruct` WTO Policy Classifier**, persistent **SQLite Core & Archival Memory**, a **Critic Fact-Verification Loop**, and a **3-Tab Streamlit Demo**.

![GeoEcon-Agent Architecture & Verified Benchmarks](assets/00_geoecon_architecture_and_benchmarks.png)

---

## Multi-Agent Workflow

```mermaid
flowchart LR
    U["User Query / Scenario"] --> O["1. Orchestrator Agent (Task Decomposition)"]
    M["Core & Archival Memory (SQLite)"] <--> O
    O --> W1["2a. Treaty & WTO RAG Agent (Qdrant Hybrid: BGE-small + BM25)"]
    O --> W2["2b. Economic & Treaty MCP Agent (DuckDB + Live World Bank API)"]
    O --> W3["2c. Policy Classifier Agent (Fine-Tuned QLoRA via Ollama)"]
    W1 --> WR["3. Policy Brief Writer Agent (Chained Grounded Synthesis)"]
    W2 --> WR
    W3 --> WR
    WR --> CR["4. Critic & Verifier Agent (Faithfulness Audit Loop)"]
    CR -->|"Faithfulness < 0.85 -> 1 Revision"| WR
    CR -->|"Verified"| OUT["Economic Diplomacy Brief + Plotly Macro Charts + Citations"]
    OUT --> M
```

---

## Interactive Streamlit Demo

The web interface (`app/streamlit_app.py`) organizes four interactive workspaces in a unified sidebar: **Research Assistant (`Asisten Riset`)** with Multi-Agent, Single-Agent Baseline, and Compare modes, **Policy Classifier Lab**, **Evaluation & Benchmark Lab**, and **Settings & System (`Pengaturan & Sistem`)** exposing Core Memory defaults and honest infrastructure diagnostics (`DuckDB` 9 tables, `Qdrant` RAG config, `Ollama` LoRA with automatic `LLMRouter` fallback).

### Research Assistant Workspace & Live Multi-Agent Execution Trace (`Indonesia ↔ EU`, Critic `1.00`, `13/13` Claims Verified)
![GeoEcon-Agent Research Assistant Home](docs/screenshots/01_research_assistant_home.png)

![GeoEcon-Agent Live Multi-Agent Execution Trace](docs/screenshots/04_live_execution_trace.png)

### Live World Bank API v2 Macroeconomic Charts & Policy Classifier Lab
![GeoEcon-Agent Live World Bank Macro Charts](docs/screenshots/07_live_evidence_worldbank_charts.png)

![GeoEcon-Agent Policy Classifier Lab](docs/screenshots/09_classifier_lab.png)

### Evaluation & Benchmark Dashboard (`660`-Doc QLoRA 11-Class F1 & Loss Curve)
![GeoEcon-Agent Evaluation and Benchmark Dashboard](docs/screenshots/10_eval_qlora_n660.png)

> Full 15-screenshot live walkthrough (Policy Brief prose, Qdrant WTO citation expansion, World Bank Plotly charts, Critic audit, Prompt Engineering vs. LoRA, and Pairwise LLM-as-a-Judge views) and 4 evaluation rubric charts (`docs/charts/`) are documented in [`docs/LIVE_DEMO_WALKTHROUGH.md`](docs/LIVE_DEMO_WALKTHROUGH.md).

---

## Verified Dataset Ecosystem

| Dataset | Scope & Size | Storage & Role |
| :--- | :--- | :--- |
| **ToTA (Texts of Trade Agreements)** | 450 full-text XML preferential trade agreements -> **42,242 article chunks** | Qdrant Hybrid RAG (`source="tota"`) + DuckDB `tota_treaties` |
| **PleIAs/WTO-Text (Curated EN)** | 16,670 balanced English WTO docs across 11 categories -> **42,092 chunks** | Qdrant Hybrid RAG (`source="wto"`) + DuckDB `wto_documents_meta` + Anti-leakage LoRA dataset |
| **World Bank Deep Trade Agreements (DTA 1.0 v2)** | 400 agreements, 391 `WTO+`/`WTO-X` policy mappings, 294,165 bilateral rows | DuckDB (`wb_dta_*`, 6 MB bundled) queried via MCP Server |
| **DESTA v02_03** | 1,410 treaties, 692 depth indices, 20,569 country dyads | DuckDB (`desta_*`) queried via MCP Server |
| **World Bank Indicators API v2** | Live GDP, GDP Growth %, Exports/Imports (% GDP), FDI (% GDP) | Live HTTP Tool in MCP Server |

**Anti-Leakage LoRA Dataset Design:** 6,600 stratified samples across 11 WTO policy categories (`TBT`, `SPS`, `SCM`, `DS`, `IP`, `AG`, `SVC`, `TPR`, `ADP`, `SG`, `RTA`) split 80/10/10 (`5,280 train / 660 val / 660 test`). WTO document symbols (e.g., `G/TBT/N/...`), committee headers, and boilerplate were stripped so the classifier learns semantic trade-policy instruments rather than memorizing header prefixes.

---

## Verified Benchmark Results

### 1. PEFT / QLoRA Fine-Tuning on 660 Anti-Leakage Test Docs (Colab T4)
Base model: `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (`r=16`, `lora_alpha=32`, 2 epochs, **29.9M / 3.11B parameters = 0.96% trained**).

| Model | Accuracy | Macro-F1 | JSON Schema Validity | Avg Latency |
| :--- | :---: | :---: | :---: | :---: |
| **Base Qwen2.5-3B (Zero-Shot)** | `32.12%` | `28.38%` | `80.30%` | `1,127.25 ms` |
| **Fine-Tuned QLoRA (`geoecon-wto-lora`)** | **`86.67%`** (`+54.55`) | **`90.99%`** (`+62.61`) | **`89.70%`** (`+9.40`) | **`1,062.27 ms`** |

![Qwen2.5-3B-Instruct QLoRA Training & Validation Loss Curve](evals/results/lora_loss_curve.png)

### 2. Cloud Prompt Engineering vs. Local 3B QLoRA (33 Stratified Samples, Seed 42)

| Approach | Model / Backend | Accuracy | Macro-F1 | JSON Validity | Avg Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `base_zero_shot` | `gemini-3.5-flash-lite` | `90.91%` | `90.65%` | `100.0%` | `3,601.3 ms` |
| `base_few_shot` | `gemini-3.5-flash-lite` | `90.91%` | `90.06%` | `100.0%` | `3,376.7 ms` |
| `base_cot` | `gemini-3.5-flash-lite` | `90.91%` | `90.65%` | `100.0%` | `3,581.9 ms` |
| **`finetuned_lora`** | **Local `geoecon-wto-lora` (3B Q4)** | **`90.91%`** | **`92.27%`** | `96.97%` | **`985.2 ms` (3.6× faster)** |

### 3. Multi-Agent vs. Single-Agent Baseline (Component Evals + Unbiased Pairwise LLM-as-a-Judge)
Evaluated on 5 cross-domain diplomatic scenarios (`TBT`, `RTA`, `SCM`, `SPS`, `ADP`) with randomized A/B position assignment and Verified Reference Evidence:

- **Multi-Agent Win Rate:** **80.0%** (4 Wins / 0 Ties / 1 Loss vs. Single-Agent Baseline)
- **Average Rubric Scores (1.0 to 5.0):**
  - Faithfulness & Grounding: **4.60** vs. `3.60`
  - Legal & Data Specificity: **4.60** vs. `3.50`
  - Completeness: **4.70** vs. `4.32`
  - Actionability: **4.46** vs. `4.30`
- **Component Reliability:** `8.0` avg RAG citations/query · **100%** World Bank API success · **100%** DuckDB MCP success · **100%** LoRA JSON validity · **1.00** avg Critic Faithfulness.
- **Honest Failure-Mode Audit (`scn_03_usa_chn_scm`):** On the US-China EV subsidy scenario, the judge penalized the multi-agent brief for citing a generic `[WTO-DB]` placeholder tag not present in the reference prompt. Fixing strict citation-key allow-listing inside the Critic agent is the top next engineering iteration.

![Overall LLM-as-a-Judge Rubric Averages (n=5 Scenarios)](docs/charts/slide1_overall_rubric.svg)

---

## Repository Structure

```text
geoecon-agent/
├── app/streamlit_app.py                  # 3-Tab Demo UI (Analyst, LoRA Lab, Evals Dashboard)
├── src/
│   ├── config.py                         # Pydantic Settings (.env)
│   ├── llm/router.py                     # Gemini primary + Groq fallback + SQLite cache
│   ├── rag/hybrid_retriever.py           # Qdrant Hybrid Search (BGE-small + BM25 RRF)
│   ├── classifier/lora_classifier.py     # Ollama LoRA client + Base prompt strategies
│   ├── mcp_server/                       # Custom MCP Server (stdio) + DuckDB + World Bank API
│   ├── memory/store.py                   # Core Memory & Archival Memory (SQLite)
│   └── agents/                           # Orchestrator, Parallel Workers, Critic, Baseline
├── scripts/                              # Dataset download, DuckDB build, RAG & LoRA prep
├── notebooks/                            # Google Colab T4 notebooks (QLoRA + Qdrant upsert)
├── data/processed/geoecon.duckdb         # Pre-built DuckDB trade database (6 MB)
├── models/qwen25_3b_wto_lora/            # Ollama Modelfile & PEFT adapter config (weights excluded)
├── evals/                                # Golden scenarios, benchmarks & verified JSON results
├── docs/                                 # Live demo walkthrough, screenshots & rubric charts
│   ├── LIVE_DEMO_WALKTHROUGH.md
│   ├── charts/                           # 4 presentation SVG rubric charts (n=5 historical eval)
│   └── screenshots/                      # 15 desktop Light Mode screenshots across all workspaces
├── assets/                               # Architecture visual & initial UI reference
├── pyproject.toml & uv.lock              # Reproducible Python 3.12 environment
├── .env.example                          # Clean environment template (no secrets committed)
└── LICENSE                               # MIT License
```

---

## Quickstart (Local Mac / Linux)

1. **Install dependencies with `uv` (Python 3.12):**
   ```bash
   uv sync --python 3.12
   ```
2. **Configure environment variables:**
   Copy `.env.example` to `.env` and fill in `GEMINI_API_KEY`, `GROQ_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY`.
3. **(Optional) Build or register the fine-tuned LoRA GGUF in Ollama:**
   Run `notebooks/01_finetune_lora_colab.ipynb` to produce the Q4 GGUF weights, place the `.gguf` file beside `models/qwen25_3b_wto_lora/gguf/Modelfile`, and register:
   ```bash
   cd models/qwen25_3b_wto_lora/gguf
   ollama create geoecon-wto-lora -f Modelfile
   ```
   *(If Ollama is not running locally, `LoRAPolicyClassifier` falls back gracefully to `LLMRouter`.)*
4. **Launch the Streamlit Web Demo:**
   ```bash
   uv run streamlit run app/streamlit_app.py
   ```
5. **Run the standalone MCP Server (`stdio`):**
   ```bash
   uv run python -m src.mcp_server.server
   ```
6. **Re-run Benchmarks:**
   ```bash
   uv run python evals/run_prompt_benchmark.py
   uv run python evals/run_agent_evals.py --limit 5
   ```

---

## Author

**Zufar Ahmad Maulidy**
Computer Science Student, Universitas Pendidikan Indonesia (UPI)
GitHub: [@Zeiyth-24](https://github.com/Zeiyth-24) | LinkedIn: [linkedin.com/in/zufarahmad](https://www.linkedin.com/in/zufarahmad/)
