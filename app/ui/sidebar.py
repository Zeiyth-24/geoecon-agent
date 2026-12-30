from __future__ import annotations

from typing import Any

import streamlit as st

from app.ui.state import (
    PageId,
    ResearchThread,
    make_thread_title,
    start_new_research,
)
from src.memory.store import AgentMemoryStore

NAV_ITEMS: tuple[tuple[PageId, str, str], ...] = (
    ("research", "Asisten Riset", ":material/chat_bubble_outline:"),
    ("classifier", "Classifier Lab", ":material/label:"),
    ("evaluation", "Evaluation Lab", ":material/bar_chart:"),
    ("settings", "Pengaturan & Sistem", ":material/tune:"),
)


def _matches_search(query: str, *fields: str | None) -> bool:
    needle = query.strip().lower()
    if not needle:
        return True
    haystack = " ".join(part.lower() for part in fields if part)
    return needle in haystack


def render_sidebar(
    memory_store: AgentMemoryStore,
    core_memory: dict[str, str],
) -> None:
    """Render ChatGPT-inspired compact sidebar focused on navigation and research history."""
    with st.sidebar:
        st.markdown(
            """
            <div class="geoecon-brand-header">
              <div class="geoecon-brand-mark" aria-hidden="true">GE</div>
              <div>
                <div class="geoecon-brand-name">GeoEcon</div>
                <div class="geoecon-brand-sub">Trade Policy Research</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        def _on_new_research_click() -> None:
            start_new_research(core_memory, force=False)

        def _on_confirm_new_yes() -> None:
            start_new_research(core_memory, force=True)

        def _on_confirm_new_no() -> None:
            st.session_state["confirm_new_research"] = False

        st.button(
            "Penelitian baru",
            key="nav_new_research_btn",
            icon=":material/edit_square:",
            type="secondary",
            width="stretch",
            on_click=_on_new_research_click,
        )

        if st.session_state.get("confirm_new_research"):
            st.caption("Draf aktif belum dikirim. Mulai penelitian baru?")
            c_yes, c_no = st.columns(2)
            c_yes.button(
                "Ya, mulai baru",
                key="confirm_new_yes",
                type="primary",
                width="stretch",
                on_click=_on_confirm_new_yes,
            )
            c_no.button(
                "Batal",
                key="confirm_new_no",
                type="secondary",
                width="stretch",
                on_click=_on_confirm_new_no,
            )

        st.markdown('<div class="geoecon-sidebar-section-label">Ruang kerja</div>', unsafe_allow_html=True)
        active_page: str = st.session_state.get("active_page", "research")
        for page_id, label, icon in NAV_ITEMS:
            is_active = active_page == page_id
            if st.button(
                label,
                key=f"nav_page_{page_id}",
                icon=icon,
                type="secondary" if is_active else "tertiary",
                width="stretch",
            ):
                if active_page != page_id:
                    st.session_state["active_page"] = page_id
                    st.session_state["confirm_new_research"] = False
                    st.rerun()

        threads: dict[str, ResearchThread] = st.session_state.get("threads", {})
        recent_briefs: list[dict[str, Any]] = memory_store.list_recent_briefs(limit=6)

        st.divider()
        st.markdown('<div class="geoecon-sidebar-section-label">Riset terbaru</div>', unsafe_allow_html=True)

        if threads or recent_briefs:
            search_query = st.text_input(
                "Cari riwayat riset",
                key="history_search_query",
                placeholder="Cari riwayat...",
                label_visibility="collapsed",
            )
        else:
            search_query = ""

        # 1. Active session threads (full reports with trace, citations, charts, download)
        active_thread_id = st.session_state.get("active_thread_id")
        filtered_threads = [
            thread
            for thread in reversed(list(threads.values()))
            if _matches_search(
                search_query,
                thread.title,
                *(entry.prompt for entry in thread.entries),
            )
        ]

        if filtered_threads:
            st.caption("Sesi ini (laporan lengkap)")
            for thread in filtered_threads:
                is_selected = (
                    active_page == "research"
                    and active_thread_id == thread.thread_id
                    and st.session_state.get("selected_archive_brief") is None
                )
                entry_count = len(thread.entries)
                suffix = f" ({entry_count})" if entry_count > 1 else ""
                if st.button(
                    f"{thread.title}{suffix}",
                    key=f"sidebar_thread_{thread.thread_id}",
                    icon=":material/chat_bubble:" if is_selected else ":material/chat_bubble_outline:",
                    type="secondary" if is_selected else "tertiary",
                    width="stretch",
                ):
                    st.session_state["active_page"] = "research"
                    st.session_state["active_thread_id"] = thread.thread_id
                    st.session_state["selected_archive_brief"] = None
                    st.session_state["confirm_new_research"] = False
                    st.rerun()
        elif not search_query:
            st.caption("Belum ada sesi riset aktif.")

        # 2. Archived brief summaries stored in SQLite (summary-only, never re-runs inference)
        filtered_archives = [
            brief
            for brief in recent_briefs
            if _matches_search(
                search_query,
                brief.get("query"),
                brief.get("focus_country"),
                brief.get("partner_country"),
                brief.get("policy_category"),
            )
        ]

        if filtered_archives:
            st.caption("Ringkasan arsip (SQLite)")
            selected_archive = st.session_state.get("selected_archive_brief")
            selected_archive_id = selected_archive.get("brief_id") if isinstance(selected_archive, dict) else None
            for brief in filtered_archives:
                category = brief.get("policy_category") or "GEN"
                focus_name = brief.get("focus_country") or "-"
                partner_name = brief.get("partner_country")
                pair_label = f"{focus_name} ↔ {partner_name}" if partner_name else focus_name
                btn_label = make_thread_title(f"[{category}] {pair_label}", max_len=36)
                is_archive_open = active_page == "research" and selected_archive_id == brief["brief_id"]
                if st.button(
                    btn_label,
                    key=f"sidebar_archive_{brief['brief_id']}",
                    icon=":material/description:",
                    type="secondary" if is_archive_open else "tertiary",
                    width="stretch",
                    help="Buka ringkasan arsip tersimpan (tanpa menjalankan ulang analisis)",
                ):
                    st.session_state["active_page"] = "research"
                    st.session_state["selected_archive_brief"] = brief
                    st.session_state["confirm_new_research"] = False
                    st.rerun()
        elif search_query and not filtered_threads:
            st.caption("Tidak ada riwayat yang cocok.")

        st.divider()
        focus_pref = core_memory.get("focus_country", "Indonesia")
        partner_pref = core_memory.get("partner_country", "European Union")
        lang_pref = core_memory.get("analysis_language", "Indonesian")
        st.caption(f"Default Core Memory: {focus_pref} ↔ {partner_pref} ({lang_pref})")
