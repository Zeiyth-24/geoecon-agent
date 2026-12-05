from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.baseline import SingleAgentBaseline
from src.agents.orchestrator import GeoEconMultiAgent
from src.agents.schemas import PolicyBriefReport
from src.classifier.lora_classifier import LoRAPolicyClassifier
from src.config import get_settings
from src.llm.router import LLMRouter
from src.mcp_server.tools_impl import COUNTRY_ALIASES
from src.memory.store import AgentMemoryStore

st.set_page_config(
    page_title="GeoEcon-Agent | International Trade & Diplomacy AI",
    page_icon="🌐",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; }
      div[data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, 0.22);
        border-radius: 10px;
        padding: 0.75rem 1rem;
        background-color: rgba(128, 128, 128, 0.04);
      }
      .geoecon-badge {
        display: inline-block;
        padding: 0.2rem 0.6rem;
        border-radius: 6px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid rgba(37, 99, 235, 0.35);
        background-color: rgba(37, 99, 235, 0.08);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def _get_runtime_services() -> tuple[
    GeoEconMultiAgent,
    SingleAgentBaseline,
    LoRAPolicyClassifier,
    AgentMemoryStore,
]:
    settings = get_settings()
    llm_router = LLMRouter(settings)
    multi_agent = GeoEconMultiAgent(settings=settings, llm_router=llm_router)
    baseline = SingleAgentBaseline(settings=settings, llm_router=llm_router)
    classifier = LoRAPolicyClassifier(settings=settings, llm_router=llm_router)
    memory_store = AgentMemoryStore(settings=settings)
    return multi_agent, baseline, classifier, memory_store


@st.cache_data(ttl=120)
def _load_golden_scenarios() -> list[dict[str, Any]]:
    path = PROJECT_ROOT / "evals" / "golden_scenarios.json"
    if not path.exists():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")))


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


@st.cache_data(ttl=30)
def _check_system_status() -> dict[str, str]:
    settings = get_settings()
    duckdb_status = "Missing"
    if settings.duckdb_path.exists():
        try:
            with duckdb.connect(str(settings.duckdb_path), read_only=True) as con:
                table_count = len(con.execute("SHOW TABLES").fetchall())
            duckdb_status = f"Ready ({table_count} tables)"
        except duckdb.Error:
            duckdb_status = "Error"

    ollama_status = "Offline (LLM Fallback active)"
    try:
        resp = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=2.0)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            has_lora = any(settings.ollama_lora_model in m for m in models)
            ollama_status = (
                f"Active ({settings.ollama_lora_model})"
                if has_lora
                else "Online (LoRA model missing)"
            )
    except httpx.HTTPError:
        pass

    qdrant_status = "Configured" if settings.qdrant_url and settings.qdrant_api_key else "Missing Keys"
    router_status = f"{settings.primary_gemini_model} -> Groq fallback"
    return {
        "DuckDB": duckdb_status,
        "Qdrant RAG": qdrant_status,
        "Ollama LoRA": ollama_status,
        "LLM Router": router_status,
    }


def _render_macro_charts(macro_series: dict[str, Any]) -> None:
    if not macro_series:
        st.info("Tidak ada data makro World Bank untuk skenario ini.")
        return

    chart_specs = [
        ("NY.GDP.MKTP.KD.ZG", "Pertumbuhan PDB Tahunan (%)"),
        ("NE.EXP.GNFS.ZS", "Ekspor Barang & Jasa (% dari PDB)"),
        ("NE.IMP.GNFS.ZS", "Impor Barang & Jasa (% dari PDB)"),
        ("BX.KLT.DINV.WD.GD.ZS", "Arus Masuk FDI Netto (% dari PDB)"),
    ]

    cols = st.columns(2)
    for idx, (indicator_code, chart_title) in enumerate(chart_specs):
        rows: list[dict[str, Any]] = []
        for country_bundle in macro_series.values():
            country_name = country_bundle.get("country", "Country")
            series = (
                country_bundle.get("indicators", {})
                .get(indicator_code, {})
                .get("series", [])
            )
            for point in series:
                rows.append(
                    {
                        "Tahun": point["year"],
                        "Nilai": point["value"],
                        "Negara": country_name,
                    }
                )
        with cols[idx % 2]:
            if rows:
                df_plot = pd.DataFrame(rows)
                fig = px.line(
                    df_plot,
                    x="Tahun",
                    y="Nilai",
                    color="Negara",
                    markers=True,
                    title=chart_title,
                )
                fig.update_layout(height=300, margin=dict(l=10, r=10, t=40, b=10))
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.caption(f"{chart_title}: data tidak tersedia di World Bank API.")


def _render_agreements_and_citations(report: PolicyBriefReport) -> None:
    agreements = report.agreements_summary or {}
    wb_dta = agreements.get("worldbank_dta_agreements", [])
    desta = agreements.get("desta_depth_records", [])
    tota = agreements.get("tota_fulltext_treaties", [])

    subtab_treaties, subtab_citations = st.tabs(
        [
            f"Perjanjian Dagang (DTA/DESTA/ToTA: {len(wb_dta) + len(desta) + len(tota)})",
            f"Sitasi Pasal & Dokumen WTO ({len(report.citations)})",
        ]
    )

    with subtab_treaties:
        if wb_dta:
            st.markdown("**World Bank Deep Trade Agreements (WTO+ & WTO-X Coverage)**")
            df_wb = pd.DataFrame(wb_dta)[
                ["rta_name", "type", "entry_year", "wto_plus_count", "wto_plus_clauses", "wto_x_highlights"]
            ]
            st.dataframe(df_wb, use_container_width=True, hide_index=True)
        if desta:
            st.markdown("**DESTA Depth Indices**")
            st.dataframe(pd.DataFrame(desta), use_container_width=True, hide_index=True)
        if tota:
            st.markdown("**ToTA Full-Text Treaties Tersedia di RAG**")
            st.dataframe(pd.DataFrame(tota), use_container_width=True, hide_index=True)
        if not (wb_dta or desta or tota):
            st.info(
                "Tidak ditemukan perjanjian FTA bilateral aktif langsung antar pasangan negara ini di basis data DTA/DESTA/ToTA "
                "(analisis bertumpu pada kerangka multilateral WTO & regulasi terkait)."
            )

    with subtab_citations:
        if not report.citations:
            st.info("Tidak ada sitasi RAG pada mode ini.")
            return
        for cit in report.citations:
            header = (
                f"[{cit['citation_key']}] {cit['title']} — {cit['section']} "
                f"| {cit['source'].upper()} / {cit['policy_category']} | Score: {cit['score']:.4f}"
            )
            with st.expander(header):
                st.caption(
                    f"Doc ID: `{cit['doc_id']}` | Parties: `{cit.get('parties') or '-'}` | Year: `{cit.get('year') or '-'}`"
                )
                st.write(cit["text"])


def _render_multi_agent_report(report: PolicyBriefReport, key_prefix: str = "main") -> None:
    lora_info = report.lora_classification or {}
    critic = report.critic_verdict

    col1, col2, col3, col4 = st.columns(4)
    col1.metric(
        "Klasifikasi LoRA",
        lora_info.get("policy_category", "-"),
        lora_info.get("instrument_group", ""),
    )
    col2.metric(
        "Critic Faithfulness",
        f"{critic.faithfulness_score:.2f}" if critic else "-",
        f"{critic.verified_claims}/{critic.total_claims} klaim terverifikasi" if critic else "",
    )
    col3.metric("Sitasi RAG", len(report.citations), "Qdrant Dense + BM25")
    col4.metric("Total Latency", f"{report.total_latency_ms / 1000:.1f} s", f"{len(report.trace)} tahap")

    with st.expander("Live Multi-Agent Execution Trace (Klik untuk lihat langkah kerja agen)", expanded=True):
        for step in report.trace:
            with st.expander(
                f"Step {step.step_number} · {step.agent_name} — {step.summary} ({step.latency_ms:.0f} ms)"
            ):
                st.json(step.details)

    st.markdown("### Economic Diplomacy Policy Brief")
    st.markdown(report.markdown_brief)

    st.download_button(
        label="Download Policy Brief (.md)",
        data=report.markdown_brief,
        file_name=f"geoecon_brief_{report.brief_id or key_prefix}.md",
        mime="text/markdown",
        key=f"dl_{key_prefix}_{report.brief_id or 'latest'}",
    )

    st.markdown("### Data Makroekonomi Live (World Bank API)")
    _render_macro_charts(report.macro_series)

    st.markdown("### Bukti Sumber Hukum & Basis Data Perjanjian")
    _render_agreements_and_citations(report)


def _render_sidebar(memory_store: AgentMemoryStore) -> dict[str, str]:
    st.sidebar.title("GeoEcon-Agent")
    st.sidebar.caption("Multi-Agent International Political Economy & Trade Intelligence")

    status_map = _check_system_status()
    with st.sidebar.expander("Status Infrastruktur", expanded=True):
        for label, val in status_map.items():
            st.markdown(f"**{label}:** `{val}`")

    st.sidebar.divider()
    st.sidebar.subheader("Core Memory (Preferensi Sesi)")
    core_mem = memory_store.get_core_memory()

    country_options = sorted({profile.display_name for profile in COUNTRY_ALIASES.values()})
    focus_default = core_mem.get("focus_country", "Indonesia")
    partner_default = core_mem.get("partner_country", "European Union")
    lang_default = core_mem.get("analysis_language", "Indonesian")

    focus_idx = country_options.index(focus_default) if focus_default in country_options else 0
    partner_idx = country_options.index(partner_default) if partner_default in country_options else 0
    lang_options = ["Indonesian", "English"]
    lang_idx = lang_options.index(lang_default) if lang_default in lang_options else 0

    new_focus = st.sidebar.selectbox("Negara Fokus Default", country_options, index=focus_idx)
    new_partner = st.sidebar.selectbox("Mitra Dagang Default", country_options, index=partner_idx)
    new_lang = st.sidebar.selectbox("Bahasa Output", lang_options, index=lang_idx)

    if st.sidebar.button("Simpan Core Memory", use_container_width=True):
        memory_store.set_core_memory("focus_country", new_focus)
        memory_store.set_core_memory("partner_country", new_partner)
        memory_store.set_core_memory("analysis_language", new_lang)
        st.sidebar.success("Core Memory tersimpan.")
        core_mem = memory_store.get_core_memory()

    st.sidebar.divider()
    st.sidebar.subheader("Archival Memory (Riwayat Brief)")
    recent_briefs = memory_store.list_recent_briefs(limit=6)
    if not recent_briefs:
        st.sidebar.caption("Belum ada Policy Brief tersimpan.")
    else:
        for brief in recent_briefs:
            label = f"[{brief.get('policy_category') or 'GEN'}] {brief['focus_country']}"
            if brief.get("partner_country"):
                label += f" ↔ {brief['partner_country']}"
            with st.sidebar.expander(label):
                st.caption(f"ID: `{brief['brief_id']}` | Faithfulness: `{brief.get('faithfulness_score')}`")
                st.write(brief["query"][:180])

    return core_mem


def _render_tab_analyst(
    multi_agent: GeoEconMultiAgent,
    baseline: SingleAgentBaseline,
    core_mem: dict[str, str],
) -> None:
    scenarios = _load_golden_scenarios()
    preset_titles = ["(Custom / Tanya Bebas)"] + [s["title"] for s in scenarios]
    selected_preset = st.selectbox("Pilih Skenario Siap Pakai (Opsional):", preset_titles)

    country_options = ["(Auto-detect)"] + sorted({p.display_name for p in COUNTRY_ALIASES.values()})
    default_query = ""
    default_focus = core_mem.get("focus_country", "Indonesia")
    default_partner = core_mem.get("partner_country", "European Union")

    if selected_preset != "(Custom / Tanya Bebas)":
        matched = next((s for s in scenarios if s["title"] == selected_preset), None)
        if matched:
            default_query = matched["query"]
            default_focus = matched["focus_country"]
            default_partner = matched["partner_country"]

    col_f, col_p, col_m = st.columns([1, 1, 1.4])
    focus_idx = country_options.index(default_focus) if default_focus in country_options else 0
    partner_idx = country_options.index(default_partner) if default_partner in country_options else 0
    chosen_focus = col_f.selectbox("Negara Fokus", country_options, index=focus_idx)
    chosen_partner = col_p.selectbox("Negara Mitra", country_options, index=partner_idx)
    run_mode = col_m.radio(
        "Mode Sistem",
        ["Multi-Agent (RAG + MCP + LoRA + Critic)", "Single-Agent Baseline", "Bandingkan Keduanya"],
        horizontal=True,
    )

    user_query = st.text_area(
        "Pertanyaan / Kasus Diplomasi Ekonomi:",
        value=default_query
        or (
            "Analisis risiko ekonomi bagi Indonesia jika Uni Eropa memperketat regulasi teknis dan "
            "standar keberlanjutan lingkungan terhadap ekspor komoditas sawit Indonesia, serta strategi diplomasinya."
        ),
        height=105,
    )

    if st.button("Jalankan Analisis", type="primary"):
        focus_arg = None if chosen_focus == "(Auto-detect)" else chosen_focus
        partner_arg = None if chosen_partner == "(Auto-detect)" else chosen_partner
        lang = core_mem.get("analysis_language", "Indonesian")

        if run_mode == "Multi-Agent (RAG + MCP + LoRA + Critic)":
            with st.status("Menjalankan Orkestrasi Multi-Agent...", expanded=True) as status:
                st.write("1. Orchestrator memecah tugas & menyiapkan query...")
                st.write("2. Paralel: Hybrid RAG (Qdrant) + MCP Tools (DuckDB & World Bank) + LoRA Classifier...")
                st.write("3. Writer menyusun Policy Brief + Critic memverifikasi klaim...")
                report = multi_agent.analyze(
                    query=user_query,
                    focus_country=focus_arg,
                    partner_country=partner_arg,
                    language=lang,
                    save_to_memory=True,
                )
                status.update(label="Analisis Multi-Agent Selesai!", state="complete", expanded=False)
            st.session_state["last_multi_report"] = report
            st.session_state["last_mode"] = "multi"

        elif run_mode == "Single-Agent Baseline":
            with st.status("Menjalankan Single-Agent Baseline...", expanded=True) as status:
                base_report = baseline.analyze(
                    query=user_query,
                    focus_country=focus_arg,
                    partner_country=partner_arg,
                    language=lang,
                )
                status.update(label="Baseline Selesai!", state="complete", expanded=False)
            st.session_state["last_single_report"] = base_report
            st.session_state["last_mode"] = "single"

        else:
            with st.status("Menjalankan Perbandingan Multi-Agent vs Single-Agent...", expanded=True) as status:
                st.write("Menjalankan Multi-Agent (RAG + MCP + LoRA + Critic)...")
                report = multi_agent.analyze(
                    query=user_query,
                    focus_country=focus_arg,
                    partner_country=partner_arg,
                    language=lang,
                    save_to_memory=True,
                )
                st.write("Menjalankan Single-Agent Baseline (LLM polos)...")
                base_report = baseline.analyze(
                    query=user_query,
                    focus_country=focus_arg,
                    partner_country=partner_arg,
                    language=lang,
                )
                status.update(label="Perbandingan Selesai!", state="complete", expanded=False)
            st.session_state["last_multi_report"] = report
            st.session_state["last_single_report"] = base_report
            st.session_state["last_mode"] = "compare"

    last_mode = st.session_state.get("last_mode")
    if last_mode == "multi" and "last_multi_report" in st.session_state:
        _render_multi_agent_report(st.session_state["last_multi_report"], key_prefix="single_tab")
    elif last_mode == "single" and "last_single_report" in st.session_state:
        base_r: PolicyBriefReport = st.session_state["last_single_report"]
        st.warning("Mode Single-Agent Baseline: tidak memakai RAG, MCP DuckDB, World Bank API, LoRA, ataupun Critic.")
        st.metric("Latency", f"{base_r.total_latency_ms / 1000:.1f} s", "LLM Memory Only")
        st.markdown(base_r.markdown_brief)
    elif last_mode == "compare":
        left_col, right_col = st.columns(2)
        with left_col:
            st.subheader("Multi-Agent (Grounded + Critic)")
            _render_multi_agent_report(st.session_state["last_multi_report"], key_prefix="cmp_multi")
        with right_col:
            base_r = st.session_state["last_single_report"]
            st.subheader("Single-Agent Baseline (LLM Polos)")
            st.metric("Latency", f"{base_r.total_latency_ms / 1000:.1f} s", "Tanpa RAG / MCP / Critic")
            st.markdown(base_r.markdown_brief)


def _render_tab_lora_lab(classifier: LoRAPolicyClassifier) -> None:
    st.subheader("LoRA Policy Classifier Lab: Fine-Tuned Qwen2.5-3B vs Base LLM + Prompt")
    st.caption(
        "Uji langsung model PEFT/QLoRA (`geoecon-wto-lora`) yang dilatih di Google Colab terhadap teks kebijakan dagang baru "
        "dan bandingkan akurasi skema JSON-nya melawan Base LLM + Prompt."
    )

    sample_presets = {
        "EU Carbon Battery Regulation (TBT)": (
            "The European Union notifies a new technical regulation establishing mandatory carbon footprint "
            "declarations, durability thresholds, and conformity assessment procedures for imported industrial "
            "batteries and electric vehicle components."
        ),
        "Clean-Energy Export Subsidies (SCM)": (
            "The government provides preferential state-owned bank loans, corporate tax exemptions, and "
            "below-market land grants conditioned on domestic content and export performance for solar panel manufacturers."
        ),
        "Poultry Quarantine & Residue Limits (SPS)": (
            "The Ministry of Agriculture introduces revised maximum residue limits for veterinary drugs and "
            "mandatory cold-chain phytosanitary border inspections on imported frozen poultry products to prevent avian disease."
        ),
        "Hot-Rolled Steel Anti-Dumping Margin (ADP)": (
            "Following a dumping petition by domestic steel producers, the investigating authority calculates "
            "a 34.8% dumping margin comparing export prices with normal value in the exporting country and imposes provisional duties."
        ),
    }

    preset_choice = st.selectbox("Contoh Teks Kebijakan:", list(sample_presets.keys()))
    excerpt_input = st.text_area("Teks Kutipan Kebijakan Dagang (Bahasa Inggris):", value=sample_presets[preset_choice], height=130)
    base_strategy = st.radio(
        "Strategi Prompt untuk Base LLM Pembanding:",
        ["zero_shot", "few_shot", "cot"],
        horizontal=True,
    )

    if st.button("Bandingkan Fine-Tuned LoRA vs Base Prompt", type="primary"):
        col_lora, col_base = st.columns(2)
        with col_lora:
            with st.spinner("Menjalankan model Fine-Tuned LoRA (Ollama)..."):
                lora_res = classifier.classify(excerpt_input)
            st.markdown("#### Fine-Tuned QLoRA (`geoecon-wto-lora` 3B)")
            st.metric("Kategori Prediksi", lora_res.policy_category, lora_res.category_name)
            st.caption(
                f"Backend: `{lora_res.backend}` | JSON Valid: `{lora_res.json_valid}` | Latency: `{lora_res.latency_ms:.1f} ms`"
            )
            st.code(lora_res.raw_output, language="json")

        with col_base:
            with st.spinner(f"Menjalankan Base LLM ({base_strategy})..."):
                base_res = classifier.classify_with_base_prompt(excerpt_input, strategy=base_strategy)
            st.markdown(f"#### Base LLM + Prompt (`{base_strategy}`)")
            st.metric("Kategori Prediksi", base_res.policy_category, base_res.category_name)
            st.caption(
                f"Model: `{base_res.model}` | JSON Valid: `{base_res.json_valid}` | Latency: `{base_res.latency_ms:.1f} ms`"
            )
            st.code(base_res.raw_output, language="json")


def _render_tab_evals() -> None:
    st.subheader("Evaluation & Experiment Dashboard (Sesuai Modul NLP)")

    lora_eval = _load_json_if_exists(PROJECT_ROOT / "evals" / "results" / "lora_eval_results.json")
    prompt_bench = _load_json_if_exists(PROJECT_ROOT / "evals" / "results" / "prompt_vs_lora_benchmark.json")
    agent_eval = _load_json_if_exists(PROJECT_ROOT / "evals" / "results" / "agent_eval_results.json")
    loss_curve_path = PROJECT_ROOT / "evals" / "results" / "lora_loss_curve.png"

    # Experiment 1: Full 660-sample QLoRA Colab Benchmark
    st.markdown("### 1. Eksperimen QLoRA Fine-Tuning (660 Dokumen Uji Anti-Leakage — Colab T4)")
    if lora_eval:
        base_m = lora_eval["base_model_zero_shot"]
        lora_m = lora_eval["finetuned_lora"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Accuracy (LoRA vs Base)", f"{lora_m['accuracy']*100:.2f}%", f"+{(lora_m['accuracy']-base_m['accuracy'])*100:.2f} pts vs Base")
        c2.metric("Macro-F1 (LoRA vs Base)", f"{lora_m['macro_f1']*100:.2f}%", f"+{(lora_m['macro_f1']-base_m['macro_f1'])*100:.2f} pts vs Base")
        c3.metric("JSON Schema Validity", f"{lora_m['json_schema_validity']*100:.1f}%", f"+{(lora_m['json_schema_validity']-base_m['json_schema_validity'])*100:.1f} pts")
        c4.metric("Avg Latency", f"{lora_m['avg_latency_ms']:.0f} ms", f"Base: {base_m['avg_latency_ms']:.0f} ms")

        col_chart, col_loss = st.columns([1.3, 1])
        with col_chart:
            wto_classes = [k for k in lora_m["per_class_report"] if k not in ("accuracy", "macro avg", "weighted avg")]
            f1_rows = []
            for cls in wto_classes:
                f1_rows.append({"Kategori": cls, "Model": "Base Qwen2.5-3B (Zero-Shot)", "F1-Score": base_m["per_class_report"][cls]["f1-score"]})
                f1_rows.append({"Kategori": cls, "Model": "Fine-Tuned QLoRA (r=16)", "F1-Score": lora_m["per_class_report"][cls]["f1-score"]})
            fig_f1 = px.bar(
                pd.DataFrame(f1_rows),
                x="Kategori",
                y="F1-Score",
                color="Model",
                barmode="group",
                title="Per-Class F1 Score (11 Kategori Kebijakan WTO)",
            )
            fig_f1.update_layout(height=360, yaxis_range=[0, 1.05])
            st.plotly_chart(fig_f1, use_container_width=True)
        with col_loss:
            if loss_curve_path.exists():
                st.image(str(loss_curve_path), caption="Training & Validation Loss Curve (QLoRA 2 Epochs)", use_container_width=True)
    else:
        st.info("File `evals/results/lora_eval_results.json` belum ditemukan.")

    st.divider()

    # Experiment 2: Prompt Engineering vs Fine-Tuning LoRA
    st.markdown("### 2. Benchmark Prompt Engineering (Zero-Shot, Few-Shot, CoT) vs Fine-Tuned LoRA")
    if prompt_bench:
        df_pb = pd.DataFrame(prompt_bench["approaches"])[
            ["approach", "model", "num_samples", "accuracy", "macro_f1", "json_schema_validity", "avg_latency_ms"]
        ]
        st.dataframe(df_pb, use_container_width=True, hide_index=True)

        melted = df_pb.melt(
            id_vars=["approach"],
            value_vars=["accuracy", "macro_f1", "json_schema_validity"],
            var_name="Metrik",
            value_name="Skor",
        )
        fig_pb = px.bar(
            melted,
            x="approach",
            y="Skor",
            color="Metrik",
            barmode="group",
            title=f"Perbandingan Teknik Prompting vs LoRA ({prompt_bench['total_samples']} Sampel Uji Stratified)",
        )
        fig_pb.update_layout(height=340, yaxis_range=[0, 1.05])
        st.plotly_chart(fig_pb, use_container_width=True)

        if prompt_bench.get("qualitative_cases"):
            with st.expander("Contoh Kasus: Base Prompt Gagal vs LoRA Benar"):
                st.dataframe(pd.DataFrame(prompt_bench["qualitative_cases"]), use_container_width=True, hide_index=True)
    else:
        st.info("Jalankan `uv run python evals/run_prompt_benchmark.py` untuk mengisi benchmark ini.")

    st.divider()

    # Experiment 3: Single-Agent vs Multi-Agent (Component Evals + LLM-as-a-Judge)
    st.markdown("### 3. Single-Agent vs Multi-Agent: Component Evals & Pairwise LLM-as-a-Judge")
    if agent_eval:
        js = agent_eval["judge_summary"]
        cs = agent_eval["component_summary"]
        j1, j2, j3, j4 = st.columns(4)
        j1.metric("Multi-Agent Win Rate", f"{js['multi_agent_win_rate']*100:.1f}%", f"{js['multi_agent_wins']}W / {js['ties']}T / {js['single_agent_wins']}L")
        j2.metric("Rata-rata Sitasi RAG", f"{cs['avg_citations']:.1f}", f"MCP DB OK: {cs['mcp_db_success_rate']*100:.0f}%")
        j3.metric("Critic Faithfulness", f"{cs['avg_critic_faithfulness']:.2f}", f"World Bank Live OK: {cs['wb_macro_success_rate']*100:.0f}%")
        j4.metric("LoRA JSON Validity", f"{cs['lora_json_validity_rate']*100:.0f}%", f"Avg Latency: {cs['avg_multi_latency_ms']/1000:.1f}s")

        score_rows = []
        for metric_key in js["avg_multi_scores"]:
            score_rows.append({"Kriteria": metric_key, "Sistem": "Multi-Agent (RAG+MCP+LoRA+Critic)", "Skor (1-5)": js["avg_multi_scores"][metric_key]})
            score_rows.append({"Kriteria": metric_key, "Sistem": "Single-Agent Baseline", "Skor (1-5)": js["avg_single_scores"][metric_key]})
        fig_judge = px.bar(
            pd.DataFrame(score_rows),
            x="Kriteria",
            y="Skor (1-5)",
            color="Sistem",
            barmode="group",
            title="Rata-rata Skor Rubrik LLM-as-a-Judge (Posisi A/B Diacak untuk Bebas Bias)",
        )
        fig_judge.update_layout(height=350, yaxis_range=[0, 5.2])
        st.plotly_chart(fig_judge, use_container_width=True)

        with st.expander("Detail Keputusan LLM-as-a-Judge per Skenario"):
            for sc in agent_eval["scenarios"]:
                st.markdown(f"**{sc['title']}** — Winner: `{sc['judge']['winner']}` (Slot Multi-Agent: `{sc['judge']['multi_assigned_slot']}`)")
                st.caption(
                    f"Component: citations={sc['component_metrics']['citation_count']}, "
                    f"LoRA={sc['component_metrics']['lora_category_predicted']}, "
                    f"Critic={sc['component_metrics']['critic_faithfulness_score']}"
                )
                st.write(sc["judge"]["explanation"])
    else:
        st.info("Jalankan `uv run python evals/run_agent_evals.py --limit 5` untuk mengisi hasil LLM-as-a-Judge.")


def main() -> None:
    multi_agent, baseline, classifier, memory_store = _get_runtime_services()
    core_mem = _render_sidebar(memory_store)

    st.title("GeoEcon-Agent: Economic Diplomacy & Trade Intelligence")
    st.caption(
        "Sistem Multi-Agent berbasis Hybrid RAG (ToTA + WTO), Custom MCP Server (DuckDB DTA/DESTA + World Bank API), "
        "Fine-Tuned QLoRA (`Qwen2.5-3B`), dan Critic Anti-Halusinasi."
    )

    tab_analyst, tab_lora, tab_evals = st.tabs(
        [
            "Multi-Agent Analyst",
            "LoRA Policy Classifier Lab",
            "Evaluation & Benchmark Lab",
        ]
    )

    with tab_analyst:
        _render_tab_analyst(multi_agent, baseline, core_mem)
    with tab_lora:
        _render_tab_lora_lab(classifier)
    with tab_evals:
        _render_tab_evals()


if __name__ == "__main__":
    main()
