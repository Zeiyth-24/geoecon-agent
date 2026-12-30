# GeoEcon-Agent — Live Demo Walkthrough, Screenshots & Rubric Charts

All UI screenshots below were captured on a **desktop widescreen viewport (`1440 × 900`, Light Mode)** against local and cloud infrastructure (`DuckDB` 9 tables, `Qdrant Cloud` 84,334 hybrid chunks, `World Bank Indicators API v2`, and `LLMRouter`; `Ollama` was offline during capture, so the UI explicitly discloses `llm_fallback`).

> **Evidence distinction:** Screenshots `03`–`08` are a **live run capture** (`Indonesia ↔ European Union`, predicted `TBT` via `llm_fallback`, Critic `1.00`, `13/13` claims verified, `109.4 s` wall-clock), separate from the **frozen historical benchmark** (`evals/results/*.json`) shown in screenshots `10`–`14` and `docs/charts/*.svg`.

---

## 1. Research Assistant (`Asisten Riset`) — End-to-End Live Run

### 1.1 Default Workspace & Preset Composer
![Research Assistant Home](screenshots/01_research_assistant_home.png)

![Research Assistant Composer Pre-filled with Indonesia-EU TBT Scenario](screenshots/02_research_composer_filled.png)

### 1.2 Grounded Economic Diplomacy Policy Brief & 6-Step Parallel Trace
Scenario: **Indonesia ↔ European Union: Non-Tariff & Environmental Sustainability Standards (`TBT`)**
- **Policy Classification:** `TBT` (*Technical Barriers to Trade*, `llm_fallback` via `gemini/gemini-3.5-flash-lite`)
- **Critic Internal Audit:** **`1.00`** (`13/13` claims checked, `passed=True`)
- **RAG Grounding:** **`5` cited / `8` retrieved** passages from Qdrant Dense (`BGE-small`) + Sparse (`BM25`) RRF
- **Wall-Clock Duration:** `109.4 s` (Orchestrator `5.7 s`, parallel RAG `2.9 s` / MCP World Bank API `94.5 s` / Classifier `3.7 s`, Writer `7.5 s`, Critic `1.7 s`)

![Live Grounded Policy Brief Top](screenshots/03_live_policy_brief_top.png)

![Expanded 6-Step Multi-Agent Execution Trace](screenshots/04_live_execution_trace.png)

![Policy Brief Metadata Strip and Evidence Action Controls](screenshots/05_live_brief_meta_and_actions.png)

### 1.3 Evidence Inspector: RAG Citations, World Bank Macro Charts & Critic Audit
![Evidence Inspector RAG Citations](screenshots/06_live_evidence_rag_citations.png)

![Evidence Inspector Live World Bank Plotly Macro Charts](screenshots/07_live_evidence_worldbank_charts.png)

![Evidence Inspector WTO Classification and Critic Internal Audit](screenshots/08_live_evidence_classifier_critic.png)

---

## 2. Policy Classifier Lab & Settings (`Core Memory` + Infrastructure)

![Policy Classifier Lab](screenshots/09_classifier_lab.png)

![Settings Core Memory and System Infrastructure Status](screenshots/15_settings_core_memory_infra.png)

---

## 3. Evaluation & Benchmark Lab (`Recorded Evaluation — No Live Inference`)

### 3.1 QLoRA Fine-Tuning Experiment (`n = 660` Anti-Leakage Test Split)
![QLoRA Evaluation Dashboard n=660](screenshots/10_eval_qlora_n660.png)

### 3.2 Prompt Engineering (`Zero-Shot`, `Few-Shot`, `CoT`) vs. Local QLoRA (`n = 33`)
![Prompt Engineering vs Fine-Tuned QLoRA Benchmark n=33](screenshots/11_eval_prompt_vs_lora_n33.png)

### 3.3 End-to-End System Evaluation & Failure Audit (`n = 5`, Seed `42`)
![End-to-End System Evaluation Overview n=5](screenshots/12_eval_system_n5_overview.png)

![All 5 Recorded Scenarios Summary Table](screenshots/13_eval_system_n5_table.png)

![Observable Failure Case Detail: US vs China SCM](screenshots/14_eval_system_n5_scm_failure.png)

---

## 4. Presentation Rubric Charts (`docs/charts/`, Recorded Historical Benchmark)

| Chart | Scope | Preview |
|---|---|---|
| Overall Rubric (`n = 5`) | Full Multi-Agent vs. Tool-Free Single-Agent (`4/5` wins) | ![Overall Rubric](charts/slide1_overall_rubric.svg) |
| Case A — Success (`ADP`) | South Korea vs. US (`ADP/ADP`, Multi-Agent wins) | ![Case A ADP](charts/slide2_case_adp.svg) |
| Case B — Observable Failure (`SCM`) | US vs. China (`SCM/SCM`, Critic `1.00`, Single-Agent wins) | ![Case B SCM](charts/slide3_case_scm.svg) |
| Case C — Hidden Failure (`TBT`) | Indonesia vs. EU (`TBT -> TPR` mismatch, Multi-Agent wins) | ![Case C TBT](charts/slide4_case_tbt.svg) |
