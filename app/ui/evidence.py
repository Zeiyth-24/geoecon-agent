from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.theme import apply_geoecon_chart_layout, get_chart_palette
from src.agents.schemas import AgentTraceStep, PolicyBriefReport

_CIT_GROUP_PATTERN = re.compile(r"\[([^\]]*CIT-\d+[^\]]*)\]")
_CIT_KEY_PATTERN = re.compile(r"CIT-\d+")
_GENERIC_SOURCE_TAGS: tuple[tuple[str, str], ...] = (
    ("[WTO-DB]", "Statistik dokumen WTO dari basis data DuckDB (penanda kategori sumber, bukan pasal spesifik)"),
    ("[DTA-DB]", "Rekam perjanjian dagang World Bank DTA / DESTA / ToTA dari DuckDB (penanda kategori sumber)"),
    ("[WB-API]", "Indikator ekonomi makro dari World Bank API (penanda kategori sumber)"),
)

MACRO_CHART_SPECS: tuple[tuple[str, str, str], ...] = (
    ("NY.GDP.MKTP.KD.ZG", "Pertumbuhan PDB Tahunan (% annual)", "%"),
    ("NE.EXP.GNFS.ZS", "Ekspor Barang & Jasa (% dari PDB)", "% PDB"),
    ("NE.IMP.GNFS.ZS", "Impor Barang & Jasa (% dari PDB)", "% PDB"),
    ("BX.KLT.DINV.WD.GD.ZS", "Arus Masuk FDI Netto (% dari PDB)", "% PDB"),
)

_PARALLEL_WORKER_NAMES = {
    "Treaty & WTO RAG Agent",
    "Economic & Treaty MCP Agent",
    "Policy Classifier Agent (LoRA)",
}


@dataclass(frozen=True)
class CitationAnalysis:
    """Reconciliation of inline citation keys in the brief against retrieved report passages."""

    cited_keys_ordered: list[str]
    cited_resolved: list[tuple[str, dict[str, Any]]]
    cited_missing: list[str]
    retrieved_not_cited: list[dict[str, Any]]
    generic_tags_found: list[tuple[str, str]]


@dataclass(frozen=True)
class AuditSummary:
    """Honest representation of internal Critic audit state."""

    label: str
    tone: str  # "pass" | "warn" | "err" | "neutral"
    score_text: str
    claims_text: str
    caveat: str
    is_applicable: bool


def extract_citation_analysis(report: PolicyBriefReport) -> CitationAnalysis:
    """Parse inline [CIT-n] and generic markers safely and reconcile against report.citations."""
    markdown_text = report.markdown_brief or ""
    seen_keys: set[str] = set()
    ordered_keys: list[str] = []

    for group_match in _CIT_GROUP_PATTERN.finditer(markdown_text):
        for key_match in _CIT_KEY_PATTERN.finditer(group_match.group(1)):
            cit_key = key_match.group(0)
            if cit_key not in seen_keys:
                seen_keys.add(cit_key)
                ordered_keys.append(cit_key)

    by_key: dict[str, dict[str, Any]] = {}
    for citation in report.citations:
        key_val = str(citation.get("citation_key") or "").strip()
        if key_val:
            by_key[key_val] = citation

    cited_resolved: list[tuple[str, dict[str, Any]]] = []
    cited_missing: list[str] = []
    for cit_key in ordered_keys:
        if cit_key in by_key:
            cited_resolved.append((cit_key, by_key[cit_key]))
        else:
            cited_missing.append(cit_key)

    retrieved_not_cited = [
        citation
        for citation in report.citations
        if str(citation.get("citation_key") or "").strip() not in seen_keys
    ]

    generic_tags_found = [
        (tag, description)
        for tag, description in _GENERIC_SOURCE_TAGS
        if tag in markdown_text
    ]

    return CitationAnalysis(
        cited_keys_ordered=ordered_keys,
        cited_resolved=cited_resolved,
        cited_missing=cited_missing,
        retrieved_not_cited=retrieved_not_cited,
        generic_tags_found=generic_tags_found,
    )


def describe_critic_status(report: PolicyBriefReport) -> AuditSummary:
    """Derive a truthful audit summary without fabricating verification or default 1.00 scores."""
    if report.mode == "single_agent":
        return AuditSummary(
            label="Tidak berlaku (Single-Agent tanpa Critic)",
            tone="neutral",
            score_text="Tidak berlaku",
            claims_text="Tidak berlaku",
            caveat="Mode Single-Agent Baseline tidak menjalankan retrieval maupun audit Critic.",
            is_applicable=False,
        )

    verdict = report.critic_verdict
    if verdict is None:
        return AuditSummary(
            label="Audit tidak tersedia",
            tone="warn",
            score_text="Tidak tersedia",
            claims_text="Tidak tersedia",
            caveat="Payload audit Critic tidak tersedia pada laporan ini. Status verifikasi tidak diketahui.",
            is_applicable=True,
        )

    score_text = f"{verdict.faithfulness_score:.2f}"
    claims_text = (
        f"{verdict.verified_claims}/{verdict.total_claims} klaim diperiksa"
        if verdict.total_claims > 0
        else "Jumlah klaim tidak tercatat"
    )
    if verdict.passed:
        return AuditSummary(
            label="Audit internal Critic lolos",
            tone="pass",
            score_text=score_text,
            claims_text=claims_text,
            caveat=(
                "Skor Critic internal dihasilkan oleh audit LLM terhadap Evidence Bundle, "
                "bukan persentase kebenaran faktual atau verifikasi hukum independen."
            ),
            is_applicable=True,
        )

    return AuditSummary(
        label="Audit internal Critic gagal",
        tone="err",
        score_text=score_text,
        claims_text=claims_text,
        caveat=(
            "Critic menemukan klaim yang belum didukung Evidence Bundle atau skor di bawah ambang lulus. "
            "Tinjau klaim yang belum terverifikasi sebelum menggunakan laporan."
        ),
        is_applicable=True,
    )


def _format_duration(latency_ms: float) -> str:
    if latency_ms >= 1000.0:
        return f"{latency_ms / 1000.0:.1f} dtk"
    return f"{latency_ms:.0f} ms"


def _is_parallel_worker_step(step: AgentTraceStep) -> bool:
    return step.agent_name in _PARALLEL_WORKER_NAMES


def render_activity_trace(
    report: PolicyBriefReport,
    *,
    key_prefix: str,
    expanded: bool = False,
) -> None:
    """Render collapsible execution trace from real report.trace without fabricating steps."""
    steps = report.trace or []
    duration_label = _format_duration(report.total_latency_ms)
    if not steps:
        with st.expander(f"Aktivitas riset · Trace tidak tersedia · {duration_label}", expanded=False):
            st.caption("Laporan ini tidak memuat catatan langkah eksekusi.")
        return

    all_ok = all(step.status == "completed" for step in steps)
    status_word = "Selesai" if all_ok else "Selesai dengan catatan"
    expander_title = f"Aktivitas riset · {status_word} · {len(steps)} langkah · Total wall-clock {duration_label}"

    with st.expander(expander_title, expanded=expanded, key=f"{key_prefix}_activity_exp"):
        st.caption(
            f"Total waktu eksekusi (wall-clock): {duration_label}. "
            "Durasi masing-masing worker paralel tidak dijumlahkan sebagai total waktu."
        )

        parallel_header_shown = False
        for idx, step in enumerate(steps):
            is_parallel = _is_parallel_worker_step(step)
            if is_parallel and not parallel_header_shown:
                st.markdown("**Tahap paralel (dijalankan bersamaan)**")
                parallel_header_shown = True
            elif not is_parallel and parallel_header_shown:
                parallel_header_shown = False

            step_duration = _format_duration(step.latency_ms)
            parallel_tag = " [Paralel]" if is_parallel else ""
            status_tag = step.status or "unknown"

            st.markdown(
                f"**{step.step_number}. {step.agent_name}**{parallel_tag} · `{status_tag}` · `{step_duration}`"
            )
            st.write(step.summary)

            if step.details:
                with st.expander(
                    f"Detail teknis langkah {step.step_number} (JSON)",
                    expanded=False,
                    key=f"{key_prefix}_step_json_{step.step_number}_{idx}",
                ):
                    st.json(step.details)

            if idx < len(steps) - 1:
                st.divider()


def _render_single_citation(citation: dict[str, Any], *, citation_key: str) -> None:
    title = str(citation.get("title") or "Dokumen tanpa judul")
    section = str(citation.get("section") or "-")
    source = str(citation.get("source") or "-").upper()
    category = str(citation.get("policy_category") or "-")
    score_val = citation.get("score")
    score_part = f" · Skor RRF: {float(score_val):.4f}" if isinstance(score_val, (int, float)) else ""

    with st.expander(f"[{citation_key}] {title} ({source} / {category}){score_part}", expanded=False):
        doc_id = str(citation.get("doc_id") or "-")
        parties = str(citation.get("parties") or "-")
        year = str(citation.get("year") or "-")
        st.caption(
            f"Bagian: {section} | Doc ID: {doc_id} | Pihak: {parties} | Tahun: {year}"
        )
        if isinstance(score_val, (int, float)):
            st.caption(
                f"Skor RRF retrieval: {float(score_val):.4f} "
                "(peringkat relevansi pencarian, bukan probabilitas kebenaran klaim)."
            )

        raw_url = str(citation.get("url") or "").strip()
        if raw_url.startswith(("http://", "https://")):
            st.markdown(f"Tautan sumber: {raw_url}")

        excerpt_text = str(citation.get("text") or "").strip()
        if excerpt_text:
            st.write(excerpt_text)
        else:
            st.caption("Kutipan teks tidak tersedia pada payload sitasi ini.")


def render_sources_tab(report: PolicyBriefReport, *, key_prefix: str) -> None:
    """Render retrieved vs cited passages with explicit missing-citation handling."""
    del key_prefix  # Kept in signature for consistent tab helper interfaces.
    analysis = extract_citation_analysis(report)

    total_retrieved = len(report.citations)
    st.caption(
        f"Potongan diambil oleh RAG: {total_retrieved} (Writer menerima maksimal 6 potongan teratas; "
        "pengambilan dokumen tidak berarti seluruh potongan disitasi atau mendukung klaim)."
    )

    if analysis.cited_missing:
        missing_list = ", ".join(f"[{key}]" for key in analysis.cited_missing)
        st.warning(
            f"Sitasi tidak tersedia pada laporan ini (Source not available in this report): {missing_list}. "
            "Kunci sitasi muncul di teks brief tetapi tidak ditemukan pada daftar sumber laporan."
        )

    if analysis.cited_resolved:
        st.markdown(f"**Disitasi dalam jawaban ({len(analysis.cited_resolved)})**")
        for cit_key, citation in analysis.cited_resolved:
            _render_single_citation(citation, citation_key=cit_key)
    elif total_retrieved > 0:
        st.info("Tidak ada kunci sitasi [CIT-n] yang cocok terdeteksi di isi teks laporan.")

    if analysis.retrieved_not_cited:
        st.markdown(
            f"**Potongan lain yang diambil RAG, tidak disitasi langsung ({len(analysis.retrieved_not_cited)})**"
        )
        for citation in analysis.retrieved_not_cited:
            cit_key = str(citation.get("citation_key") or "CIT-?")
            _render_single_citation(citation, citation_key=cit_key)

    if total_retrieved == 0 and not analysis.cited_missing:
        st.info("Tidak ada potongan dokumen RAG pada laporan ini.")

    if analysis.generic_tags_found:
        st.markdown("**Penanda kategori sumber dalam jawaban**")
        for tag, description in analysis.generic_tags_found:
            st.caption(f"{tag}: {description}")


def render_macro_section(
    macro_series: dict[str, Any],
    *,
    key_prefix: str,
    columns_count: int = 2,
) -> None:
    """Render World Bank macroeconomic charts with accessible styling and honest empty states."""
    if not macro_series:
        st.info("Data ekonomi tidak tersedia untuk laporan ini (Economic data unavailable for this report).")
        return

    palette = get_chart_palette()
    latest_rows: list[dict[str, Any]] = []
    tool_errors: list[str] = []
    any_chart_data = False

    for country_bundle in macro_series.values():
        if not isinstance(country_bundle, dict):
            continue
        country_name = str(country_bundle.get("country") or "Negara")
        indicators = country_bundle.get("indicators") or {}
        for code, info in indicators.items():
            if not isinstance(info, dict):
                continue
            if info.get("error"):
                tool_errors.append(f"{country_name} ({code}): {info['error']}")
            series = info.get("series") or []
            latest = info.get("latest")
            years = [int(pt["year"]) for pt in series if pt.get("year") is not None]
            period_label = f"{min(years)}-{max(years)}" if years else "-"
            if latest and latest.get("value") is not None:
                latest_rows.append(
                    {
                        "Negara": country_name,
                        "Indikator": str(info.get("label") or code),
                        "Kode": code,
                        "Nilai Terbaru": latest["value"],
                        "Satuan": str(info.get("unit") or "-"),
                        "Tahun Terbaru": latest.get("year", "-"),
                        "Periode Observasi": period_label,
                    }
                )

    chart_payloads: list[tuple[str, str, str, list[tuple[str, list[int], list[float]]]]] = []
    for indicator_code, chart_title, y_unit in MACRO_CHART_SPECS:
        country_traces: list[tuple[str, list[int], list[float]]] = []
        for country_bundle in macro_series.values():
            if not isinstance(country_bundle, dict):
                continue
            country_name = str(country_bundle.get("country") or "Negara")
            series = (
                (country_bundle.get("indicators") or {})
                .get(indicator_code, {})
                .get("series", [])
            )
            points = [
                (int(point["year"]), float(point["value"]))
                for point in series
                if point.get("year") is not None and point.get("value") is not None
            ]
            points.sort(key=lambda pair: pair[0])
            if points:
                any_chart_data = True
                country_traces.append(
                    (country_name, [p[0] for p in points], [p[1] for p in points])
                )
        chart_payloads.append((indicator_code, chart_title, y_unit, country_traces))

    if not any_chart_data and not latest_rows:
        st.info("Data ekonomi tidak tersedia untuk laporan ini (Economic data unavailable for this report).")
        if tool_errors:
            with st.expander("Catatan error World Bank API", expanded=False):
                for err_line in tool_errors[:8]:
                    st.caption(err_line)
        return

    cols = st.columns(columns_count) if columns_count > 1 else [st.container()]
    for idx, (indicator_code, chart_title, y_unit, country_traces) in enumerate(chart_payloads):
        target_col = cols[idx % len(cols)]
        with target_col:
            if not country_traces:
                st.caption(f"{chart_title}: data tidak tersedia dari World Bank API.")
                continue

            fig = go.Figure()
            for trace_idx, (country_name, years, values) in enumerate(country_traces):
                color = palette.series_colors[trace_idx % len(palette.series_colors)]
                dash = palette.series_dashes[trace_idx % len(palette.series_dashes)]
                symbol = palette.series_symbols[trace_idx % len(palette.series_symbols)]
                fig.add_trace(
                    go.Scatter(
                        x=years,
                        y=values,
                        mode="lines+markers",
                        name=country_name,
                        connectgaps=False,
                        line=dict(color=color, width=2.2, dash=dash),
                        marker=dict(color=color, size=6, symbol=symbol),
                        hovertemplate=f"{country_name}: %{{y:.2f}} {y_unit} (%{{x}})<extra></extra>",
                    )
                )

            st.markdown(f"**{chart_title}**")
            apply_geoecon_chart_layout(
                fig,
                yaxis_title=y_unit,
                xaxis_title="Tahun",
                height=290,
            )
            st.plotly_chart(
                fig,
                width="stretch",
                theme="streamlit",
                key=f"macro_chart_{key_prefix}_{indicator_code}",
                config={"displayModeBar": False},
            )

    if latest_rows:
        with st.expander("Tabel ringkasan indikator terbaru (World Bank API)", expanded=False):
            st.dataframe(
                pd.DataFrame(latest_rows),
                width="stretch",
                hide_index=True,
                key=f"macro_table_{key_prefix}",
            )

    st.caption(
        "Sumber: World Bank API (data tahunan terbaru yang tersedia, bukan real-time). "
        "Indikator makro memberikan konteks ekonomi umum dan tidak membuktikan dampak kausal langsung suatu regulasi."
    )


def render_agreements_and_wto_tab(report: PolicyBriefReport, *, key_prefix: str) -> None:
    """Render World Bank DTA, DESTA, ToTA treaty records and WTO corpus statistics."""
    agreements = report.agreements_summary or {}
    wb_dta = agreements.get("worldbank_dta_agreements") or []
    desta = agreements.get("desta_depth_records") or []
    tota = agreements.get("tota_fulltext_treaties") or []

    st.markdown("**Perjanjian Dagang (DuckDB: World Bank DTA, DESTA, ToTA)**")
    if wb_dta:
        st.caption("World Bank Deep Trade Agreements (cakupan WTO+ dan WTO-X)")
        df_wb = pd.DataFrame(wb_dta)
        preferred_cols = [
            col
            for col in ("rta_name", "type", "entry_year", "wto_plus_count", "wto_plus_clauses", "wto_x_highlights")
            if col in df_wb.columns
        ]
        st.dataframe(
            df_wb[preferred_cols] if preferred_cols else df_wb,
            width="stretch",
            hide_index=True,
            key=f"wb_dta_{key_prefix}",
        )

    if desta:
        st.caption("DESTA Depth Indices")
        st.dataframe(
            pd.DataFrame(desta),
            width="stretch",
            hide_index=True,
            key=f"desta_{key_prefix}",
        )

    if tota:
        st.caption("ToTA Full-Text Treaties")
        st.dataframe(
            pd.DataFrame(tota),
            width="stretch",
            hide_index=True,
            key=f"tota_{key_prefix}",
        )

    if not (wb_dta or desta or tota):
        st.info(
            "Tidak ditemukan perjanjian FTA bilateral langsung pada basis data DTA/DESTA/ToTA "
            "untuk pasangan negara ini."
        )

    st.divider()
    st.markdown("**Statistik Dokumen WTO (DuckDB)**")
    wto_stats = report.wto_stats or {}
    breakdown = wto_stats.get("category_breakdown") or []
    matching_docs = wto_stats.get("matching_documents") or []

    if breakdown:
        st.caption("Distribusi kategori dokumen pada korpus WTO terkurasi")
        st.dataframe(
            pd.DataFrame(breakdown),
            width="stretch",
            hide_index=True,
            key=f"wto_breakdown_{key_prefix}",
        )
    if matching_docs:
        st.caption("Sampel metadata dokumen WTO yang cocok")
        st.dataframe(
            pd.DataFrame(matching_docs),
            width="stretch",
            hide_index=True,
            key=f"wto_docs_{key_prefix}",
        )
    if not breakdown and not matching_docs:
        st.caption("Statistik dokumen WTO tidak tersedia pada laporan ini.")


def render_classification_and_audit_tab(report: PolicyBriefReport, *, key_prefix: str) -> None:
    """Render policy classification provenance and Critic verification details transparently."""
    del key_prefix
    st.markdown("**Klasifikasi Instrumen Kebijakan (WTO Taxonomy)**")
    lora_info = report.lora_classification
    if not lora_info:
        st.caption("Klasifikasi kebijakan tidak tersedia pada mode atau laporan ini.")
    else:
        category = str(lora_info.get("policy_category") or "Tidak tersedia")
        cat_name = str(lora_info.get("category_name") or "-")
        group = str(lora_info.get("instrument_group") or "-")
        backend = str(lora_info.get("backend") or "tidak diketahui")
        model_name = str(lora_info.get("model") or "-")
        json_valid = lora_info.get("json_valid")
        latency_val = lora_info.get("latency_ms")

        st.markdown(f"**{category}** · {cat_name}")
        st.caption(f"Kelompok instrumen: {group}")
        meta_parts = [f"Backend: {backend}", f"Model: {model_name}"]
        if isinstance(json_valid, bool):
            meta_parts.append(f"JSON valid: {'Ya' if json_valid else 'Tidak'}")
        if isinstance(latency_val, (int, float)):
            meta_parts.append(f"Latency: {latency_val:.1f} ms")
        st.caption(" | ".join(meta_parts))

        if backend != "ollama_lora":
            st.warning(
                f"Klasifikasi dijalankan melalui fallback ({backend}), bukan model fine-tuned QLoRA lokal di Ollama."
            )

        raw_out = str(lora_info.get("raw_output") or "").strip()
        if raw_out:
            with st.expander("Raw JSON klasifikasi", expanded=False):
                st.code(raw_out, language="json")

    st.divider()
    st.markdown("**Audit Internal Critic**")
    audit = describe_critic_status(report)
    if audit.tone == "err":
        st.error(f"{audit.label} · Skor Critic internal: {audit.score_text} ({audit.claims_text})")
    elif audit.tone == "warn":
        st.warning(f"{audit.label} · Skor Critic internal: {audit.score_text}")
    elif audit.tone == "pass":
        st.success(f"{audit.label} · Skor Critic internal: {audit.score_text} ({audit.claims_text})")
    else:
        st.info(audit.label)

    st.caption(audit.caveat)

    verdict = report.critic_verdict
    if verdict is not None:
        if verdict.unverified_claims:
            st.markdown("**Klaim belum terverifikasi**")
            for claim in verdict.unverified_claims:
                st.write(f"- {claim}")
        if verdict.revision_notes:
            st.markdown("**Catatan audit Critic**")
            st.write(verdict.revision_notes)


def render_evidence_panel(
    report: PolicyBriefReport,
    *,
    key_prefix: str,
    default_tab: str | None = None,
    chart_columns: int = 2,
) -> None:
    """Render full tabbed evidence inspector bound strictly to actual report payloads."""
    analysis = extract_citation_analysis(report)
    agreements = report.agreements_summary or {}
    treaty_count = (
        len(agreements.get("worldbank_dta_agreements") or [])
        + len(agreements.get("desta_depth_records") or [])
        + len(agreements.get("tota_fulltext_treaties") or [])
    )

    tab_labels = [
        f"Sumber & Sitasi ({len(report.citations)})",
        "Data Ekonomi",
        f"Perjanjian & WTO ({treaty_count})",
        "Klasifikasi & Audit",
        f"Aktivitas ({len(report.trace)})",
    ]

    chosen_default: str | None = None
    if default_tab == "sources":
        chosen_default = tab_labels[0]
    elif default_tab == "macro":
        chosen_default = tab_labels[1]
    elif default_tab == "treaties":
        chosen_default = tab_labels[2]
    elif default_tab == "audit":
        chosen_default = tab_labels[3]
    elif default_tab == "activity":
        chosen_default = tab_labels[4]

    tab_sources, tab_macro, tab_treaties, tab_audit, tab_activity = st.tabs(
        tab_labels,
        default=chosen_default,
        key=f"ev_tabs_{key_prefix}",
    )

    with tab_sources:
        render_sources_tab(report, key_prefix=f"{key_prefix}_src")
    with tab_macro:
        render_macro_section(report.macro_series, key_prefix=f"{key_prefix}_macro", columns_count=chart_columns)
    with tab_treaties:
        render_agreements_and_wto_tab(report, key_prefix=f"{key_prefix}_trt")
    with tab_audit:
        render_classification_and_audit_tab(report, key_prefix=f"{key_prefix}_aud")
    with tab_activity:
        render_activity_trace(report, key_prefix=f"{key_prefix}_act", expanded=True)

    # Surface missing citation warning prominently even if user opens another tab first
    if analysis.cited_missing and default_tab not in (None, "sources"):
        st.caption(
            f"Perhatian: {len(analysis.cited_missing)} kunci sitasi di jawaban tidak ditemukan di daftar sumber "
            "(lihat tab Sumber & Sitasi)."
        )


@st.dialog("Evidence Inspector", width="medium", position="right", dismissible=True)
def open_evidence_drawer(report: PolicyBriefReport, *, request_id: str, initial_tab: str = "sources") -> None:
    """Native right-side drawer for inspecting citations, charts, treaties, and audit alongside the brief."""
    st.caption(
        "Panel bukti dari laporan terpilih. Seluruh data berasal dari payload laporan aktual."
    )
    render_evidence_panel(
        report,
        key_prefix=f"drawer_{request_id}",
        default_tab=initial_tab,
        chart_columns=1,
    )
