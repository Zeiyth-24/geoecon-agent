from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st

from app.ui.evidence import (
    describe_critic_status,
    extract_citation_analysis,
    open_evidence_drawer,
    render_activity_trace,
    render_evidence_panel,
)
from app.ui.state import (
    AUTO_DETECT_LABEL,
    MODE_DESCRIPTIONS,
    MODE_LABELS,
    AnalysisMode,
    ResearchEntry,
    apply_scenario_preset,
    find_entry,
    get_active_thread,
    load_archive_as_draft,
    make_thread_title,
    queue_research_request,
    queue_retry_request,
    sanitize_error_message,
)
from src.agents.baseline import SingleAgentBaseline
from src.agents.orchestrator import GeoEconMultiAgent
from src.agents.schemas import PolicyBriefReport
from src.mcp_server.tools_impl import COUNTRY_ALIASES

_SUGGESTED_SCENARIO_IDS: tuple[str, ...] = (
    "scn_01_idn_eu_tbt",
    "scn_02_idn_jpn_rta",
    "scn_03_usa_chn_scm",
    "scn_08_kor_usa_adp",
)


def _country_selector_options() -> list[str]:
    return [AUTO_DETECT_LABEL] + sorted({profile.display_name for profile in COUNTRY_ALIASES.values()})


def _format_duration_short(latency_ms: float) -> str:
    if latency_ms >= 1000.0:
        return f"{latency_ms / 1000.0:.1f} dtk"
    return f"{latency_ms:.0f} ms"


def _render_compact_meta_strip(items: list[tuple[str, str]]) -> None:
    """Render static escaped metadata items below a report without putting raw user content in HTML."""
    parts = [
        f'<span class="geoecon-meta-item"><strong>{html.escape(label)}:</strong> {html.escape(value)}</span>'
        for label, value in items
    ]
    st.markdown(f'<div class="geoecon-meta-strip">{"".join(parts)}</div>', unsafe_allow_html=True)


def _execute_pending_request(
    multi_agent: GeoEconMultiAgent,
    baseline: SingleAgentBaseline,
) -> None:
    """Execute one queued submission synchronously with honest planned-workflow status."""
    pending: dict[str, str] | None = st.session_state.pop("pending_execution", None)
    if not pending:
        return

    request_id = pending.get("request_id", "")
    _, entry = find_entry(request_id)
    if entry is None or entry.status != "submitted":
        return

    entry.status = "running"
    st.session_state["running_request_id"] = entry.request_id

    mode_name = MODE_LABELS[entry.mode]
    with st.container(key="geoecon_running_shell"):
        with st.status(f"Menjalankan analisis ({mode_name})...", expanded=True, state="running") as status_box:
            st.caption("Alur kerja yang direncanakan (Planned workflow):")
            if entry.mode == "multi":
                st.write(
                    "1. Orchestrator menyiapkan rencana riset. "
                    "2. Worker paralel: Hybrid RAG (Qdrant), MCP Data (DuckDB & World Bank API), "
                    "dan LoRA Classifier. "
                    "3. Writer menyusun brief, lalu Critic mengaudit terhadap Evidence Bundle."
                )
            elif entry.mode == "single":
                st.write("Menjalankan Single-Agent Baseline (LLM saja, tanpa retrieval, MCP tools, LoRA, atau Critic).")
            else:
                st.write(
                    "Menjalankan Multi-Agent + Tools terlebih dahulu, kemudian Single-Agent Baseline "
                    "sebagai perbandingan."
                )
            st.caption("Eksekusi berjalan secara sinkron. Jejak langkah aktual akan tampil setelah proses selesai.")

            try:
                if entry.mode == "multi":
                    entry.multi_report = multi_agent.analyze(
                        query=entry.prompt,
                        focus_country=entry.context.focus_country,
                        partner_country=entry.context.partner_country,
                        language=entry.context.language,
                        save_to_memory=True,
                    )
                elif entry.mode == "single":
                    entry.single_report = baseline.analyze(
                        query=entry.prompt,
                        focus_country=entry.context.focus_country,
                        partner_country=entry.context.partner_country,
                        language=entry.context.language,
                    )
                else:
                    entry.multi_report = multi_agent.analyze(
                        query=entry.prompt,
                        focus_country=entry.context.focus_country,
                        partner_country=entry.context.partner_country,
                        language=entry.context.language,
                        save_to_memory=True,
                    )
                    entry.single_report = baseline.analyze(
                        query=entry.prompt,
                        focus_country=entry.context.focus_country,
                        partner_country=entry.context.partner_country,
                        language=entry.context.language,
                    )

                entry.status = "completed"
                entry.error_message = None
                st.session_state["draft_text"] = ""
                st.session_state["draft_preset_title"] = None
                st.session_state["composer_revision"] = int(st.session_state.get("composer_revision", 0)) + 1
                status_box.update(label="Analisis selesai.", state="complete", expanded=False)
            except Exception as exc:
                entry.status = "failed"
                entry.error_message = sanitize_error_message(exc)
                # Preserve the failed prompt in draft so the user can edit or retry easily
                if not str(st.session_state.get("draft_text", "")).strip():
                    st.session_state["draft_text"] = entry.prompt
                    st.session_state["composer_revision"] = int(st.session_state.get("composer_revision", 0)) + 1
                status_box.update(label="Analisis gagal.", state="error", expanded=False)
            finally:
                st.session_state["running_request_id"] = None

    st.rerun()


def _render_multi_response(
    report: PolicyBriefReport,
    *,
    request_id: str,
    compact_compare: bool = False,
) -> None:
    """Render a Multi-Agent report following Section 6.4 reading hierarchy: trace -> brief -> metadata -> evidence."""
    render_activity_trace(report, key_prefix=f"multi_{request_id}", expanded=False)

    st.markdown(report.markdown_brief)

    lora_info = report.lora_classification or {}
    category_code = str(lora_info.get("policy_category") or "Tidak tersedia")
    backend_name = str(lora_info.get("backend") or "")
    category_display = (
        f"{category_code} (fallback: {backend_name})"
        if backend_name and backend_name != "ollama_lora"
        else category_code
    )
    cit_analysis = extract_citation_analysis(report)
    audit = describe_critic_status(report)

    sources_meta = f"{len(cit_analysis.cited_resolved)} disitasi · {len(report.citations)} diambil RAG"
    if cit_analysis.cited_missing:
        sources_meta += f" · {len(cit_analysis.cited_missing)} tidak ditemukan"

    _render_compact_meta_strip(
        [
            ("Kategori", category_display),
            ("Sumber", sources_meta),
            ("Audit internal", f"{audit.label} ({audit.score_text})"),
            ("Durasi", _format_duration_short(report.total_latency_ms)),
        ]
    )

    if audit.tone == "err":
        st.error(f"{audit.label}: tinjau tab Klasifikasi & Audit sebelum memakai klaim laporan.")
    elif audit.tone == "warn":
        st.warning(f"{audit.label}: payload verifikasi tidak lengkap pada laporan ini.")
    if cit_analysis.cited_missing:
        missing_str = ", ".join(f"[{k}]" for k in cit_analysis.cited_missing)
        st.warning(f"Sitasi tidak tersedia pada laporan ini: {missing_str}.")

    # Action bar: Evidence drawer shortcuts + exact report Markdown download
    with st.container(horizontal=True, gap="small", wrap=True):
        if st.button(
            f"Sumber ({len(report.citations)})",
            key=f"btn_insp_src_{request_id}",
            icon=":material/menu_book:",
            type="secondary",
        ):
            open_evidence_drawer(report, request_id=request_id, initial_tab="sources")

        if st.button(
            "Data ekonomi",
            key=f"btn_insp_macro_{request_id}",
            icon=":material/show_chart:",
            type="secondary",
        ):
            open_evidence_drawer(report, request_id=request_id, initial_tab="macro")

        if st.button(
            "Audit & perjanjian",
            key=f"btn_insp_audit_{request_id}",
            icon=":material/fact_check:",
            type="secondary",
        ):
            open_evidence_drawer(report, request_id=request_id, initial_tab="audit")

        st.download_button(
            label="Unduh brief (.md)",
            data=report.markdown_brief,
            file_name=f"geoecon_brief_{report.brief_id or request_id}.md",
            mime="text/markdown",
            icon=":material/download:",
            key=f"dl_multi_{request_id}",
            on_click="ignore",
        )

    with st.expander(
        "Detail bukti lengkap (sumber, grafik makro, perjanjian & audit)",
        expanded=False,
        key=f"inline_ev_{request_id}",
    ):
        render_evidence_panel(
            report,
            key_prefix=f"inline_{request_id}",
            chart_columns=1 if compact_compare else 2,
        )


def _render_single_response(report: PolicyBriefReport, *, request_id: str) -> None:
    """Render a Single-Agent Baseline report with honest Not Applicable tool/audit labels."""
    render_activity_trace(report, key_prefix=f"single_{request_id}", expanded=False)
    st.caption(
        "Mode Single-Agent Baseline (LLM saja): tanpa retrieval RAG, DuckDB, World Bank API, "
        "klasifikasi LoRA, maupun audit Critic."
    )
    st.markdown(report.markdown_brief)

    _render_compact_meta_strip(
        [
            ("Sumber RAG/MCP", "Tidak berlaku"),
            ("Klasifikasi LoRA", "Tidak berlaku"),
            ("Audit Critic", "Tidak berlaku"),
            ("Durasi", _format_duration_short(report.total_latency_ms)),
        ]
    )

    st.download_button(
        label="Unduh brief baseline (.md)",
        data=report.markdown_brief,
        file_name=f"geoecon_baseline_{request_id}.md",
        mime="text/markdown",
        icon=":material/download:",
        key=f"dl_single_{request_id}",
        on_click="ignore",
    )


def _render_entry(thread_id: str, entry: ResearchEntry) -> None:
    """Render one user request and its assistant response inside the active thread."""
    with st.chat_message("user"):
        st.write(entry.prompt)
        st.caption(
            f"{MODE_LABELS[entry.mode]} · {entry.context.format_summary()} · {entry.created_at}"
        )

    with st.chat_message("assistant"):
        if entry.status == "failed":
            st.error(
                f"Analisis gagal dijalankan ({entry.error_message or 'kesalahan tidak diketahui'})."
            )
            st.caption(
                "Prompt dan riwayat sebelumnya tetap dipertahankan. Jika layanan API atau internet "
                "sedang tidak tersedia saat demo, gunakan Evaluation Lab untuk meninjau hasil "
                "benchmark terekam secara offline."
            )
            with st.container(horizontal=True, gap="small", wrap=True):
                if st.button(
                    "Coba lagi",
                    key=f"retry_{entry.request_id}",
                    type="primary",
                    icon=":material/refresh:",
                ):
                    if queue_retry_request(thread_id, entry.request_id):
                        st.rerun()
                if st.button(
                    "Buka Evaluation Lab (Offline)",
                    key=f"fallback_eval_{entry.request_id}",
                    type="secondary",
                    icon=":material/bar_chart:",
                ):
                    st.session_state["active_page"] = "evaluation"
                    st.rerun()
            return

        if entry.status in ("submitted", "running"):
            st.info("Permintaan sedang diproses...")
            return

        if entry.mode == "multi":
            if entry.multi_report is not None:
                _render_multi_response(entry.multi_report, request_id=entry.request_id)
            else:
                st.warning("Laporan Multi-Agent tidak tersedia pada entri ini.")
            return

        if entry.mode == "single":
            if entry.single_report is not None:
                _render_single_response(entry.single_report, request_id=entry.request_id)
            else:
                st.warning("Laporan Single-Agent tidak tersedia pada entri ini.")
            return

        # Compare mode: both real reports preserved, no fabricated winner or live Judge claim
        st.caption(
            "Perbandingan langsung dua konfigurasi eksisting. Hasil live ini tidak dinilai oleh "
            "LLM-as-a-Judge dan tidak memilih pemenang otomatis. Untuk hasil evaluasi historis, "
            "buka Evaluation Lab."
        )
        tab_side, tab_multi, tab_single = st.tabs(
            ["Berdampingan", "Multi-Agent + Tools", "Single-Agent (LLM only)"],
            key=f"compare_view_{entry.request_id}",
        )
        with tab_side:
            col_left, col_right = st.columns(2, gap="large")
            with col_left:
                st.markdown("#### Multi-Agent + Tools")
                if entry.multi_report is not None:
                    _render_multi_response(
                        entry.multi_report,
                        request_id=f"{entry.request_id}_side",
                        compact_compare=True,
                    )
                else:
                    st.warning("Output Multi-Agent tidak tersedia.")
            with col_right:
                st.markdown("#### Single-Agent (LLM only)")
                if entry.single_report is not None:
                    _render_single_response(
                        entry.single_report,
                        request_id=f"{entry.request_id}_side",
                    )
                else:
                    st.warning("Output Single-Agent tidak tersedia.")

        with tab_multi:
            if entry.multi_report is not None:
                _render_multi_response(
                    entry.multi_report,
                    request_id=f"{entry.request_id}_full",
                )
            else:
                st.warning("Output Multi-Agent tidak tersedia.")

        with tab_single:
            if entry.single_report is not None:
                _render_single_response(
                    entry.single_report,
                    request_id=f"{entry.request_id}_full",
                )
            else:
                st.warning("Output Single-Agent tidak tersedia.")


def _render_archive_summary_view(brief: dict[str, Any]) -> None:
    """Display an archived SQLite summary transparently without re-running the query."""
    with st.container(key="geoecon_reading_shell"):
        st.info(
            "Ringkasan arsip tersimpan (SQLite). Arsip ini hanya memuat metadata dan ringkasan "
            "singkat; jejak agen, grafik ekonomi, dan paket sitasi lengkap tidak tersimpan di arsip."
        )

        category = brief.get("policy_category") or "Tidak tercatat"
        focus_name = brief.get("focus_country") or "-"
        partner_name = brief.get("partner_country") or "-"
        faithfulness = brief.get("faithfulness_score")
        score_display = f"{float(faithfulness):.2f}" if isinstance(faithfulness, (int, float)) else "Tidak tersedia"

        st.markdown(f"### {focus_name} ↔ {partner_name} ({category})")
        st.caption(
            f"Brief ID: {brief.get('brief_id', '-')} · Tanggal: {brief.get('created_at', '-')} · "
            f"Skor Critic internal tercatat: {score_display}"
        )

        st.markdown("**Permintaan asli**")
        st.write(str(brief.get("query") or "-"))

        st.markdown("**Ringkasan tersimpan**")
        raw_summary = str(brief.get("executive_summary") or "Ringkasan tidak tersedia.")
        # Archival summaries are sliced from brief Markdown headers; strip heading hashes so body text stays proportional.
        clean_summary = re.sub(r"(?:^|\s)#{1,6}\s+", " ", raw_summary).strip()
        with st.container(border=True):
            st.write(clean_summary or "Ringkasan tidak tersedia.")

        with st.container(horizontal=True, gap="small", wrap=True):
            if st.button(
                "Gunakan sebagai draf baru",
                key="archive_use_as_draft_btn",
                type="primary",
                icon=":material/edit:",
            ):
                load_archive_as_draft(brief)
                st.rerun()

            if st.button(
                "Kembali ke Asisten Riset",
                key="archive_back_btn",
                type="secondary",
                icon=":material/arrow_back:",
            ):
                st.session_state["selected_archive_brief"] = None
                st.rerun()


def _render_composer(
    core_memory: dict[str, str],
    scenarios: list[dict[str, Any]],
) -> None:
    """Render the ChatGPT-inspired rounded composer with compact Context, Mode, and Preset controls."""
    country_options = _country_selector_options()
    current_focus = st.session_state.get("draft_focus", core_memory.get("focus_country", "Indonesia"))
    current_partner = st.session_state.get("draft_partner", core_memory.get("partner_country", "European Union"))
    if current_focus not in country_options:
        current_focus = AUTO_DETECT_LABEL
    if current_partner not in country_options:
        current_partner = AUTO_DETECT_LABEL

    current_mode: AnalysisMode = st.session_state.get("draft_mode", "multi")
    if current_mode not in MODE_LABELS:
        current_mode = "multi"

    output_language = core_memory.get("analysis_language", "Indonesian")
    revision = int(st.session_state.get("composer_revision", 0))
    textarea_key = f"composer_input_rev_{revision}"
    if textarea_key not in st.session_state:
        st.session_state[textarea_key] = str(st.session_state.get("draft_text", ""))

    def _sync_draft() -> None:
        st.session_state["draft_text"] = st.session_state.get(textarea_key, "")
        if st.session_state["draft_text"].strip():
            st.session_state["validation_error"] = None

    is_running = st.session_state.get("running_request_id") is not None

    with st.container(key="geoecon_composer_shell"):
        with st.container(border=True, key="geoecon_composer_box"):
            prompt_value = st.text_area(
                "Pertanyaan riset kebijakan perdagangan",
                key=textarea_key,
                on_change=_sync_draft,
                placeholder="Tanyakan analisis regulasi dagang, perjanjian FTA, atau dampak ekonomi makro...",
                height=96,
                label_visibility="collapsed",
                disabled=is_running,
            )
            st.session_state["draft_text"] = prompt_value

            left_col, right_col = st.columns([4, 1], vertical_alignment="center")
            focus_widget_key = f"composer_focus_rev_{revision}"
            partner_widget_key = f"composer_partner_rev_{revision}"
            mode_widget_key = f"composer_mode_rev_{revision}"

            def _sync_focus() -> None:
                st.session_state["draft_focus"] = st.session_state[focus_widget_key]

            def _sync_partner() -> None:
                st.session_state["draft_partner"] = st.session_state[partner_widget_key]

            def _sync_mode() -> None:
                st.session_state["draft_mode"] = st.session_state[mode_widget_key]

            with left_col:
                with st.container(horizontal=True, gap="small", wrap=True):
                    focus_short = "Auto" if current_focus == AUTO_DETECT_LABEL else current_focus
                    partner_short = "Auto" if current_partner == AUTO_DETECT_LABEL else current_partner
                    with st.popover(
                        f"{focus_short} ↔ {partner_short}",
                        icon=":material/public:",
                        help="Atur negara fokus, negara mitra, dan bahasa output",
                    ):
                        chosen_focus = st.selectbox(
                            "Negara fokus",
                            country_options,
                            index=country_options.index(current_focus),
                            key=focus_widget_key,
                            on_change=_sync_focus,
                        )
                        chosen_partner = st.selectbox(
                            "Negara mitra",
                            country_options,
                            index=country_options.index(current_partner),
                            key=partner_widget_key,
                            on_change=_sync_partner,
                        )
                        st.session_state["draft_focus"] = chosen_focus
                        st.session_state["draft_partner"] = chosen_partner
                        st.caption(
                            f"Bahasa output mengikuti Core Memory: {output_language}. "
                            "Ubah default permanen di Pengaturan & Sistem."
                        )

                    with st.popover(
                        MODE_LABELS[current_mode],
                        icon=":material/tune:",
                        help="Pilih konfigurasi pipeline analisis",
                    ):
                        mode_keys: list[AnalysisMode] = ["multi", "single", "compare"]
                        chosen_mode = st.radio(
                            "Pipeline analisis",
                            options=mode_keys,
                            index=mode_keys.index(current_mode),
                            format_func=lambda key: MODE_LABELS[key],
                            key=mode_widget_key,
                            on_change=_sync_mode,
                        )
                        st.session_state["draft_mode"] = chosen_mode
                        st.caption(MODE_DESCRIPTIONS[chosen_mode])

                    if scenarios:
                        with st.popover(
                            "Skenario",
                            icon=":material/bookmark_border:",
                            help="Isi draf dari skenario kasus yang tersedia (tidak langsung menjalankan API)",
                        ):
                            st.caption("Memilih skenario hanya mengisi draf dan konteks negara.")
                            for scenario in scenarios:
                                short_title = make_thread_title(str(scenario["title"]), max_len=48)
                                if st.button(
                                    short_title,
                                    key=f"preset_menu_{scenario['scenario_id']}",
                                    type="tertiary",
                                    width="stretch",
                                ):
                                    apply_scenario_preset(scenario)
                                    st.rerun()

            with right_col:
                send_clicked = st.button(
                    "Kirim",
                    key="composer_send_btn",
                    type="primary",
                    icon=":material/arrow_upward:",
                    width="stretch",
                    disabled=is_running,
                )

        if send_clicked:
            queued = queue_research_request(
                prompt=str(st.session_state.get("draft_text", "")),
                mode=st.session_state.get("draft_mode", "multi"),
                focus_label=st.session_state.get("draft_focus", current_focus),
                partner_label=st.session_state.get("draft_partner", current_partner),
                language=output_language,
            )
            if queued is not None:
                st.rerun()

        if st.session_state.get("validation_error"):
            st.warning(str(st.session_state["validation_error"]))
        elif st.session_state.get("draft_preset_title"):
            st.caption(
                f"Draf diisi dari skenario: {st.session_state['draft_preset_title']}. "
                "Tinjau lalu tekan Kirim untuk menjalankan analisis."
            )


def render_research_page(
    multi_agent: GeoEconMultiAgent,
    baseline: SingleAgentBaseline,
    core_memory: dict[str, str],
    scenarios: list[dict[str, Any]],
) -> None:
    """Render the default ChatGPT-inspired GeoEcon Research Assistant workspace."""
    _execute_pending_request(multi_agent, baseline)

    active_mode: AnalysisMode = st.session_state.get("draft_mode", "multi")
    active_focus = st.session_state.get("draft_focus", core_memory.get("focus_country", "Indonesia"))
    active_partner = st.session_state.get("draft_partner", core_memory.get("partner_country", "European Union"))
    active_lang = core_memory.get("analysis_language", "Indonesian")

    # Compact workspace top line (identity + active pipeline/context)
    top_left, top_right = st.columns([1.4, 1], vertical_alignment="center")
    with top_left:
        st.markdown(f"**GeoEcon** · {MODE_LABELS.get(active_mode, 'Multi-Agent')}")
    with top_right:
        st.caption(f"Konteks: {active_focus} ↔ {active_partner} · {active_lang}")

    selected_archive = st.session_state.get("selected_archive_brief")
    if isinstance(selected_archive, dict):
        _render_archive_summary_view(selected_archive)
        return

    active_thread = get_active_thread()

    if active_thread is None or not active_thread.entries:
        # Empty state: calm greeting, composer front and center, 4 real suggested prompts
        with st.container(key="geoecon_empty_shell"):
            st.markdown(
                """
                <div class="geoecon-greeting">
                  <h1>Apa yang sedang Anda teliti?</h1>
                  <p>Telusuri regulasi perdagangan, perjanjian dagang, dan bukti ekonomi makro berbasis sumber.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        _render_composer(core_memory, scenarios)

        # Suggested prompts drawn directly from evals/golden_scenarios.json (max 4, populates draft only)
        suggested = [
            sc for sc in scenarios if sc.get("scenario_id") in _SUGGESTED_SCENARIO_IDS
        ] or scenarios[:4]

        if suggested:
            with st.container(key="geoecon_reading_shell"):
                st.caption("Contoh kasus riset (memilih kasus hanya mengisi draf):")
                cols = st.columns(2)
                for idx, scenario in enumerate(suggested[:4]):
                    short_label = make_thread_title(str(scenario["title"]), max_len=46)
                    with cols[idx % 2]:
                        if st.button(
                            short_label,
                            key=f"suggested_prompt_{scenario['scenario_id']}",
                            type="secondary",
                            width="stretch",
                        ):
                            apply_scenario_preset(scenario)
                            st.rerun()
    else:
        has_compare = any(entry.mode == "compare" for entry in active_thread.entries)
        thread_container = (
            st.container()
            if has_compare
            else st.container(key="geoecon_reading_shell")
        )
        with thread_container:
            st.caption(
                "Setiap analisis dijalankan dengan permintaan saat ini; referensi percakapan "
                "sebelumnya belum otomatis diteruskan ke backend."
            )
            for entry in active_thread.entries:
                _render_entry(active_thread.thread_id, entry)

        st.space("small")
        _render_composer(core_memory, scenarios)

    st.markdown(
        '<div class="geoecon-disclaimer">Riset berbantuan AI. Verifikasi dokumen hukum dan data sumber asli sebelum mengambil kesimpulan.</div>',
        unsafe_allow_html=True,
    )
