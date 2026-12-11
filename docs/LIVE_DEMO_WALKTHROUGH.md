# GeoEcon-Agent — Live 3-Tab Walkthrough & Screenshots

All screenshots below were captured live on a **13-inch MacBook Air viewport (`1470 × 956`)** against real local and cloud infrastructure (`DuckDB` 9 tables, `Qdrant Cloud` 84,334 hybrid chunks, `Ollama` fine-tuned `geoecon-wto-lora`, `World Bank Indicators API v2`, and `LLMRouter`).

---

## Tab 1 — Multi-Agent Analyst (End-to-End Live Run)

### 1. Scenario Setup & Infrastructure Sidebar
![Tab 1 Multi-Agent Analyst Input Preset](screenshots/09_analyst_input_preset.png)

### 2. Live 6-Step Multi-Agent Execution Trace & Critic Verification
Scenario: **Indonesia ↔ European Union: Non-Tariff & Environmental Sustainability Standards (`TBT`)**
- **Policy Classification:** `TBT` (*Non-Tariff Regulatory Barrier*)
- **Critic Faithfulness:** **`1.00`** (`13/13` claims verified, `passed=True`, `2,331 ms`)
- **RAG Grounding:** **`8`** passages retrieved from Qdrant Dense (`BGE-small`) + Sparse (`BM25`) RRF
- **Cold-Start End-to-End Latency:** `109.6 s` (includes initial FastEmbed model load + live World Bank MCP queries)

![Live 6-Step Multi-Agent Execution Trace and Critic Verification](screenshots/01_live_multiagent_trace.png)

### 3. Grounded Economic Diplomacy Policy Brief
Generated with inline evidence tags (`[WB-API]`, `[DTA-DB]`, `[CIT-1, CIT-6]`) and 2025 World Bank macro indicators.

![Live Grounded Policy Brief with Inline Citations](screenshots/02_live_policy_brief.png)

### 4. Live World Bank API v2 Macroeconomic Charts
Interactive Plotly time-series comparing Indonesia vs. European Union (Annual GDP Growth %, Exports % GDP, Imports % GDP, Net FDI Inflows % GDP).

![Live World Bank API Macroeconomic Charts](screenshots/03_live_worldbank_charts.png)

### 5. Qdrant Hybrid RAG Legal Citations (`WTO / ToTA`)
Expanded `[CIT-1] G/TBT/N/BDI/267/A` (WTO TBT notification on edible palm oil specification, score `0.7000`) alongside treaty clauses `[CIT-2]`–`[CIT-7]`.

![Expanded Qdrant Hybrid RAG WTO Citations](screenshots/04_live_rag_citations.png)

---

## Tab 2 — LoRA Policy Classifier Lab (Local Ollama QLoRA vs. Cloud LLM)

Side-by-side live classification on *EU Carbon Battery Regulation (`TBT`)* with all 4 infrastructure backends active (`DuckDB Ready`, `Qdrant Configured`, `Ollama LoRA Active`, `LLM Router`):
- **Local `geoecon-wto-lora` (3B Q4 via Ollama):** `TBT` · `JSON Valid: True` · **`1,989.5 ms`**
- **Cloud `gemini-3.5-flash-lite` (`zero_shot`):** `TBT` · `JSON Valid: True` · **`2,469.4 ms`**

![Live Local Ollama QLoRA vs Cloud Base LLM Comparison](screenshots/05_live_lora_vs_cloud.png)

---

## Tab 3 — Evaluation & Benchmark Lab

### 1. QLoRA Fine-Tuning Experiment (`n = 660` Anti-Leakage Test Docs)
![QLoRA Evaluation Dashboard with 11-Class F1 Chart and Loss Curve](screenshots/06_eval_qlora_dashboard.png)

### 2. Prompt Engineering (`Zero-Shot`, `Few-Shot`, `CoT`) vs. Local QLoRA (`n = 33`)
![Prompt Engineering vs Fine-Tuned LoRA Benchmark Dashboard](screenshots/07_eval_prompt_benchmark.png)

### 3. Single-Agent vs. Multi-Agent Component Evals & Pairwise LLM-as-a-Judge (`n = 5`)
![Single-Agent vs Multi-Agent LLM-as-a-Judge Rubric Dashboard](screenshots/08_eval_llm_judge.png)
