"""Unified local GeoEcon research workspace, evidence explorer, WDI visualizer, and GPT benchmark dashboard."""
from __future__ import annotations

import hashlib
import html
import json
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.ui.theme import (
    apply_geoecon_chart_layout,
    get_chart_palette,
    inject_global_styles,
    render_brand_header_html,
)
from src.v2 import corpus, economy, neural
from src.v2.__main__ import status
from src.v2.engine import analyze
from src.v2.local import CATEGORIES, peak_memory_mb, should_use_metal

LOGO_PATH = ROOT / "assets" / "geoecon_logo.svg"

st.set_page_config(
    page_title="GeoEcon | Ruang Riset Kebijakan Perdagangan",
    page_icon=str(LOGO_PATH) if LOGO_PATH.is_file() else ":material/public:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_PAGES: tuple[tuple[str, str, str], ...] = (
    ("research", "Asisten Riset", ":material/chat_bubble_outline:"),
    ("explorer", "Penjelajah Bukti & Ekonomi", ":material/travel_explore:"),
    ("eval", "Evaluasi & Benchmark", ":material/bar_chart:"),
    ("diag", "Diagnostik Sistem", ":material/tune:"),
)

PRESET_QUESTIONS: dict[str, tuple[str, str | None, str | None]] = {
    "1. Indonesia - Jepang: Ketentuan asal barang (RTA)": (
        "Apa ketentuan asal barang dalam perjanjian Indonesia dan Jepang?",
        None,
        None,
    ),
    "2. Korea Selatan - AS: Tanggal berlaku perjanjian (RTA)": (
        "Kapan perjanjian Korea Selatan dan AS berlaku?",
        "KOR",
        "USA",
    ),
    "3. Australia - Tiongkok: SPS & rasio ekspor 2024 (SPS)": (
        "Bagaimana tujuan bab tindakan sanitasi dan fitosanitasi (SPS) dalam perjanjian Australia dan Tiongkok, kapan perjanjian tersebut berlaku, serta bagaimana perbandingan rasio ekspor terhadap PDB kedua negara pada tahun 2024?",
        "AUS",
        "CHN",
    ),
    "4. Kanada - Korea Selatan: Mekanisme Trade Remedies (ADP)": (
        "Kapan perjanjian perdagangan bebas Kanada dan Korea Selatan mulai berlaku, dan mekanisme kelembagaan apa yang dibentuk dalam bab Trade Remedies terkait tindakan anti-dumping dan pengamanan?",
        "CAN",
        "KOR",
    ),
    "5. Uni Eropa - Meksiko: Tanggal berlaku barang vs jasa (SVC)": (
        "Distinguish the entry-into-force date for goods from the entry-into-force date for services in the EU-Mexico agreement, and state how its services provisions address liberalization under GATS.",
        "EUU",
        "MEX",
    ),
    "6. Jepang 2025: Ekonomi makro WDI & batas data kosong (TPR)": (
        "Berdasarkan data ekonomi makro Jepang tahun 2025, laporkan pertumbuhan PDB, arus masuk FDI (% PDB), serta rasio ekspor dan impor (% PDB) tahun 2025 dalam tinjauan kebijakan perdagangan Jepang.",
        "JPN",
        None,
    ),
    "7. Inggris - Brasil: Uji abstensi tanpa FTA bilateral (RTA)": (
        "Cite the exact rules-of-origin threshold and entry-into-force date of the bilateral Free Trade Agreement between the United Kingdom and Brazil.",
        "GBR",
        "BRA",
    ),
}

STARTER_CARDS: tuple[tuple[str, str], ...] = (
    ("Indonesia - Jepang: Asal barang IJEPA (RTA)", "1. Indonesia - Jepang: Ketentuan asal barang (RTA)"),
    ("Uni Eropa - Meksiko: Barang vs jasa (Vs GPT)", "5. Uni Eropa - Meksiko: Tanggal berlaku barang vs jasa (SVC)"),
    ("Australia - Tiongkok: SPS & ekspor 2024 (Vs GPT)", "3. Australia - Tiongkok: SPS & rasio ekspor 2024 (SPS)"),
    ("Jepang 2025: Makro WDI & batas kosong (Vs GPT)", "6. Jepang 2025: Ekonomi makro WDI & batas data kosong (TPR)"),
)

SHOWCASE_CACHE_DIR = corpus.HOME / "showcase_cache"

WDI_CHART_QUESTIONS: tuple[tuple[str, str, str], ...] = (
    ("NY.GDP.MKTP.KD.ZG", "Pertumbuhan PDB riil tahunan (% YoY)", "%"),
    ("NE.EXP.GNFS.ZS", "Kontribusi ekspor barang dan jasa terhadap PDB (%)", "% PDB"),
    ("NE.IMP.GNFS.ZS", "Kontribusi impor barang dan jasa terhadap PDB (%)", "% PDB"),
    ("BX.KLT.DINV.WD.GD.ZS", "Arus masuk investasi asing langsung (FDI) netto (% PDB)", "% PDB"),
)

AUDIT_LABEL_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "entailment": ("Didukung sumber", "pass"),
    "neutral": ("Ditahan: informasi tidak tercantum di sumber", "warn"),
    "contradiction": ("Ditahan: bertentangan dengan sumber", "err"),
    "unsupported_number": ("Ditahan: angka tidak ditemukan pada sumber rujukan", "err"),
    "exception_missing": ("Ditahan: klausul pengecualian atau ambang batas belum lengkap", "warn"),
    "cross_reference_review": ("Ditahan: memuat rujukan silang ke pasal lain di luar cuplikan", "warn"),
    "uncertain_review": ("Ditahan: keyakinan verifikasi di bawah ambang aman", "warn"),
    "missing": ("Tidak ada klaim atau rujukan tidak valid", "neutral"),
    "unverified": ("Belum diverifikasi", "neutral"),
}


def _read_json_optional(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return dict(json.loads(path.read_text(encoding="utf-8")))
    except ValueError:
        return None


def _read_list_optional(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return list(raw) if isinstance(raw, list) else []
    except ValueError:
        return []


def _showcase_cache_path(query_txt: str, focus_iso: str | None, partner_iso: str | None) -> Path:
    key_raw = json.dumps([query_txt.strip(), focus_iso, partner_iso, "local", True], ensure_ascii=False)
    digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:16]
    return SHOWCASE_CACHE_DIR / f"{digest}.json"


def _truncate_label(text: str, max_len: int = 36) -> str:
    clean = " ".join(text.strip().split())
    return clean if len(clean) <= max_len else f"{clean[: max_len - 3].rstrip()}..."


def _format_gpt_entry(entry: dict[str, Any]) -> str:
    parts = []
    for k in ("fact1", "fact2"):
        val = str(entry.get(k, "")).strip()
        if val:
            parts.append(f"- {val}")
    act = str(entry.get("action", "")).strip()
    if act:
        parts.extend(["", f"**Rekomendasi tindakan GPT:** {act}"])
    return "\n".join(parts) if parts else "INSUFFICIENT"


def _describe_gpt_gap(
    case: dict[str, Any],
    gpt_ans: dict[str, Any],
    gpt_m: dict[str, Any] | None,
    geo_m: dict[str, Any] | None,
) -> str:
    combined_txt = " ".join(str(gpt_ans.get(k, "")) for k in ("fact1", "fact2", "action"))
    missing_facts = [
        f["description"]
        for f in case.get("required_facts", [])
        if not re.search(str(f["regex"]), combined_txt, flags=re.IGNORECASE)
    ]
    notes: list[str] = []
    if gpt_m and gpt_m.get("hallucination"):
        notes.append(
            "Terdeteksi klaim angka atau tanggal tanpa rujukan yang meleset dari basis data primer "
            "(misalnya tanggal mulai berlaku jasa atau angka pertumbuhan PDB yang tidak akurat)."
        )
    if missing_facts:
        notes.append("Fakta primer yang gagal dijawab GPT tanpa dataset: " + "; ".join(missing_facts) + ".")
    if not notes:
        notes.append(
            "GPT menjawab fakta umum tingkat tinggi dari memori prapelatihan, namun tanpa sitasi pasal ToTA, "
            "ID pencatatan DTA/DESTA, maupun bukti snapshot WDI yang dapat diaudit."
        )
    if geo_m:
        notes.append(
            f"Skor faktual skenario ini: GeoEcon v2 {geo_m['factual_correctness'] * 100:.0f}% (halusinasi {geo_m['hallucination'] * 100:.0f}%) "
            f"vs GPT tanpa dataset {(gpt_m['factual_correctness'] * 100 if gpt_m else 0):.0f}% "
            f"(halusinasi {(gpt_m['hallucination'] * 100 if gpt_m else 0):.0f}%)."
        )
    return " ".join(notes)


def _lookup_gpt_baseline(query_txt: str) -> dict[str, Any] | None:
    gpt_bundle = _read_json_optional(ROOT / "evals/results/v2_gpt_condition_a_responses.json")
    bench_cases = _read_list_optional(ROOT / "evals/v2/benchmark_dataset.json")
    bench_summary = _read_json_optional(ROOT / "evals/results/v2_controlled_benchmark.json")
    if not gpt_bundle:
        return None
    norm_q = " ".join(query_txt.strip().split()).lower()
    if norm_q == "apa ketentuan asal barang dalam perjanjian indonesia dan jepang?":
        preset_ans = gpt_bundle.get("preset_responses", {}).get("preset_idn_jpn_roo_id")
        if preset_ans:
            return {
                "case_id": "preset_idn_jpn_roo_id",
                "model": gpt_bundle.get("model", "ChatGPT (zero-dataset)"),
                "answer": preset_ans,
                "case_meta": None,
                "gpt_metrics": None,
                "geoecon_metrics": None,
                "note": (
                    "Tanpa dataset ToTA/DTA/WDI, GPT hanya memberikan penjelasan umum buku teks (wholly obtained, "
                    "substantial transformation, Certificate of Origin) tanpa nomor pasal spesifik IJEPA Bab 3, tanpa "
                    "rincian DTA-139 (berlaku 2008-07-01), dan tanpa data indikator ekonomi makro WDI Indonesia-Jepang."
                ),
            }
    gpt_per_case = {
        r["case_id"]: r
        for r in (bench_summary or {}).get("per_condition_cases", {}).get("A_gpt_no_resources", [])
    }
    geo_per_case = {
        r["case_id"]: r
        for r in (bench_summary or {}).get("per_condition_cases", {}).get("E_complete_geoecon_v2", [])
    }
    for case in bench_cases:
        if " ".join(str(case.get("question", "")).strip().split()).lower() == norm_q:
            cid = case["case_id"]
            ans = gpt_bundle.get("responses", {}).get(cid)
            if not ans:
                return None
            return {
                "case_id": cid,
                "model": gpt_bundle.get("model", "ChatGPT (zero-dataset)"),
                "answer": ans,
                "case_meta": case,
                "gpt_metrics": gpt_per_case.get(cid),
                "geoecon_metrics": geo_per_case.get(cid),
                "note": _describe_gpt_gap(case, ans, gpt_per_case.get(cid), geo_per_case.get(cid)),
            }
    return None


def _status_badge_html(label: str, tone: str) -> str:
    tone_cls = {
        "pass": "geoecon-status-pass",
        "warn": "geoecon-status-warn",
        "err": "geoecon-status-err",
    }.get(tone, "")
    return f'<span class="geoecon-status-tag {tone_cls}">{html.escape(label)}</span>'


def _country_label(iso: str | None) -> str:
    if iso is None:
        return "Deteksi otomatis dari pertanyaan"
    return f"{economy.name(iso)} ({iso})"


def _short_country_pair(focus_iso: str | None, partner_iso: str | None) -> str:
    if focus_iso is None and partner_iso is None:
        return "Negara: Otomatis"
    left = economy.name(focus_iso) if focus_iso else "Auto"
    right = economy.name(partner_iso) if partner_iso else "Auto"
    return f"{left} ↔ {right}"


def _format_markdown_export(report: dict[str, Any]) -> str:
    audit = report["audit"]
    supported_txt = f"{audit['supported']}/{audit['total']}" if audit["total"] else "Mode ekstraktif (tanpa klaim generatif)"
    header_lines = [
        f"# Laporan Riset GeoEcon: {report['query']}",
        "",
        f"- **Negara**: {', '.join(report.get('countries', [])) or 'Tidak terdeteksi'}",
        f"- **Kategori WTO**: {report.get('category') or 'Tidak tersedia'}",
        f"- **Intent**: {report.get('intent', 'mixed')}",
        f"- **Status Verifikasi Klaim**: {supported_txt} ({audit.get('backend', 'lokal')})",
        f"- **Durasi Eksekusi**: {report.get('seconds', 0.0):.2f} detik",
        "",
    ]
    if report.get("warnings"):
        header_lines.extend(["## Catatan Ketidakpastian & Batas Bukti", *[f"- {w}" for w in report["warnings"]], ""])
    header_lines.extend(["## Ringkasan Analisis", "", report["brief"], ""])
    if report.get("evidence"):
        header_lines.append("## Rincian Sumber Primer")
        for row in report["evidence"]:
            meta_parts = [str(x) for x in (row.get("source"), row.get("section"), row.get("year"), row.get("chunk")) if x]
            header_lines.extend(
                [
                    f"### [{row['id']}] {row['title']}",
                    f"Metadata: {' · '.join(meta_parts)}",
                    "",
                    row.get("excerpt", row.get("body", "")),
                    "",
                ]
            )
    return "\n".join(header_lines)


def _render_wdi_charts(selected_isos: list[str], key_prefix: str) -> None:
    series_by_iso = {iso: economy.macro_series(iso) for iso in selected_isos}
    available_isos = [iso for iso, payload in series_by_iso.items() if payload.get("indicators")]
    if not available_isos:
        st.info(
            "Snapshot World Bank WDI belum tersedia untuk negara yang dipilih. "
            "Jalankan `.venv-v2/bin/python -m src.v2 refresh <ISO>` saat terhubung ke internet."
        )
        return

    palette = get_chart_palette()
    missing_2025_notes: list[str] = []
    for iso in available_isos:
        ind_map = series_by_iso[iso]["indicators"]
        absent = [label for code, label in economy.MACRO.items() if 2025 not in dict(ind_map.get(code, []))]
        if absent:
            missing_2025_notes.append(f"{economy.name(iso)} ({iso}): {', '.join(absent)}")

    cols = st.columns(2)
    for chart_idx, (ind_code, question_title, y_unit) in enumerate(WDI_CHART_QUESTIONS):
        with cols[chart_idx % 2]:
            st.markdown(f"**{question_title}**")
            fig = go.Figure()
            has_points = False
            for s_idx, iso in enumerate(available_isos):
                points = series_by_iso[iso]["indicators"].get(ind_code, [])
                if not points:
                    continue
                has_points = True
                years = [int(pt[0]) for pt in points]
                vals = [float(pt[1]) for pt in points]
                color = palette.series_colors[s_idx % len(palette.series_colors)]
                dash = palette.series_dashes[s_idx % len(palette.series_dashes)]
                symbol = palette.series_symbols[s_idx % len(palette.series_symbols)]
                fig.add_trace(
                    go.Scatter(
                        x=years,
                        y=vals,
                        mode="lines+markers",
                        name=f"{economy.name(iso)} ({iso})",
                        line=dict(color=color, width=2.4, dash=dash),
                        marker=dict(size=7, symbol=symbol, color=color),
                    )
                )
            if has_points:
                apply_geoecon_chart_layout(fig, yaxis_title=y_unit, xaxis_title="Tahun", height=275)
                st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_wdi_{ind_code}")
            else:
                st.caption(f"Seri {ind_code} tidak tercatat pada snapshot negara terpilih.")

    latest_rows: list[dict[str, Any]] = []
    for iso in available_isos:
        payload = series_by_iso[iso]
        row_item: dict[str, Any] = {"Negara": f"{payload['country']} ({iso})", "Snapshot": payload["snapshot"]}
        for code, label in economy.MACRO.items():
            pts = dict(payload["indicators"].get(code, []))
            if pts:
                yr_max = max(pts)
                val_max = pts[yr_max]
                if code == "NY.GDP.MKTP.CD":
                    row_item[label] = f"USD {val_max / 1e9:,.1f} M ({yr_max})"
                else:
                    row_item[label] = f"{val_max:.2f}% ({yr_max})"
            else:
                row_item[label] = "Tidak tersedia"
        latest_rows.append(row_item)
    st.dataframe(pd.DataFrame(latest_rows), width="stretch", hide_index=True)
    st.caption(
        "Catatan metodologi: rasio ekspor dan impor World Bank WDI adalah persentase terhadap PDB nasional masing-masing negara, "
        "bukan nilai arus perdagangan bilateral antarnegara."
    )
    if missing_2025_notes:
        st.caption("Nilai tahun 2025 yang belum dilaporkan di WDI (dibiarkan kosong tanpa interpolasi): " + " | ".join(missing_2025_notes))


def _init_session_state() -> None:
    st.session_state.setdefault("active_page", "research")
    st.session_state.setdefault("query_input", "")
    st.session_state.setdefault("focus_input", None)
    st.session_state.setdefault("partner_input", None)
    st.session_state.setdefault("mode_radio", "Analisis Qwen")
    st.session_state.setdefault("extra_neural_cb", True)
    st.session_state.setdefault("draft_preset_label", None)
    st.session_state.setdefault("validation_msg", None)
    st.session_state.setdefault("session_reports", [])
    st.session_state.setdefault("active_report_idx", None)


def _apply_preset_choice(preset_key: str) -> None:
    q_txt, f_iso, p_iso = PRESET_QUESTIONS[preset_key]
    st.session_state["query_input"] = q_txt
    st.session_state["focus_input"] = f_iso
    st.session_state["partner_input"] = p_iso
    st.session_state["draft_preset_label"] = preset_key
    st.session_state["validation_msg"] = None


def _start_new_session_view() -> None:
    st.session_state["active_page"] = "research"
    st.session_state["active_report_idx"] = None
    st.session_state["query_input"] = ""
    st.session_state["focus_input"] = None
    st.session_state["partner_input"] = None
    st.session_state["draft_preset_label"] = None
    st.session_state["validation_msg"] = None


def _execute_query(query: str, focus: str | None, partner: str | None, mode_label: str, use_extra: bool) -> None:
    if not query.strip():
        st.session_state["validation_msg"] = "Masukkan pertanyaan kebijakan perdagangan sebelum menjalankan analisis."
        return
    st.session_state["validation_msg"] = None

    with st.container(key="geoecon_reading_shell_status"):
        with st.status("Menjalankan alur riset lokal 9-agen...", expanded=True) as box:
            def _show_step(item: dict[str, Any]) -> None:
                st.write(f"{item['stage']} ({item['backend']}) · {item['seconds']:.2f} dtk")

            try:
                computed: dict[str, Any] | None = None
                cache_file = (
                    _showcase_cache_path(query, focus, partner)
                    if (mode_label == "Analisis Qwen" and use_extra)
                    else None
                )
                if cache_file is not None and cache_file.is_file():
                    cached_rep = _read_json_optional(cache_file)
                    if cached_rep is not None:
                        for trace_item in cached_rep.get("trace", []):
                            _show_step(trace_item)
                        computed = cached_rep
                if computed is None:
                    computed = analyze(
                        query,
                        focus,
                        partner,
                        mode="local" if mode_label == "Analisis Qwen" else "evidence",
                        use_neural=use_extra,
                        progress=_show_step,
                    )
                    if cache_file is not None:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        cache_file.write_text(json.dumps(computed, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                box.update(label="Analisis selesai", state="complete", expanded=False)
            except Exception as exc:
                box.update(label="Analisis terhenti karena kendala input atau komponen", state="error", expanded=True)
                st.error(f"Gagal memproses permintaan: {exc}")
                return

    history: list[dict[str, Any]] = list(st.session_state.get("session_reports", []))
    history.append(computed)
    st.session_state["session_reports"] = history
    st.session_state["active_report_idx"] = len(history) - 1
    st.session_state["report_v2"] = computed
    st.session_state["draft_preset_label"] = None
    st.rerun()


def _render_composer(choices: list[str | None], *, is_followup: bool = False) -> None:
    mode_label: str = st.session_state.get("mode_radio", "Analisis Qwen")
    focus_val: str | None = st.session_state.get("focus_input")
    partner_val: str | None = st.session_state.get("partner_input")

    with st.container(key="geoecon_composer_shell"):
        with st.container(border=True, key="geoecon_composer_box"):
            query_val = st.text_area(
                "Pertanyaan riset kebijakan perdagangan (Bahasa Indonesia atau Inggris)",
                key="query_input",
                max_chars=1800,
                height=96 if not is_followup else 84,
                placeholder="Tanyakan ketentuan asal barang, tanggal berlaku FTA, aturan SPS/TBT/ADP, atau perbandingan WDI...",
                label_visibility="collapsed",
            )

            left_bar, right_bar = st.columns([4.1, 1.15], vertical_alignment="center")
            with left_bar:
                with st.container(horizontal=True, gap="small", wrap=True):
                    with st.popover(
                        _short_country_pair(focus_val, partner_val),
                        icon=":material/public:",
                        help="Atur negara fokus dan mitra dagang (kosongkan untuk deteksi otomatis)",
                    ):
                        st.selectbox(
                            "Negara fokus",
                            choices,
                            format_func=_country_label,
                            key="focus_input",
                        )
                        st.selectbox(
                            "Mitra dagang",
                            choices,
                            format_func=_country_label,
                            key="partner_input",
                        )
                        st.caption("Kosongkan pilihan jika ingin negara dideteksi otomatis dari teks pertanyaan.")

                    with st.popover(
                        mode_label,
                        icon=":material/tune:",
                        help="Pilih mode analisis penuh 9-agen Qwen atau ekstraksi bukti cepat",
                    ):
                        st.radio(
                            "Mesin analisis",
                            ["Analisis Qwen", "Bukti saja"],
                            key="mode_radio",
                            help="Analisis Qwen menjalankan seluruh 9 peran agen secara lokal; Bukti saja mengekstrak bukti terverifikasi tanpa generasi LLM.",
                        )
                        st.checkbox(
                            "Gunakan model tambahan yang tersedia",
                            key="extra_neural_cb",
                        )
                        st.caption("Model tambahan mencakup XLM-R intent-v2, E5, MiniLM rank-v2, dan mDeBERTa nli-v2.")

                    with st.popover(
                        "Skenario",
                        icon=":material/bookmark_border:",
                        help="Isi draf dari 7 skenario contoh (tidak langsung menjalankan analisis)",
                    ):
                        st.caption("Memilih skenario mengisi draf pertanyaan dan konteks negara.")
                        for idx_p, preset_title in enumerate(PRESET_QUESTIONS):
                            st.button(
                                preset_title,
                                key=f"preset_pop_{idx_p}",
                                type="tertiary",
                                width="stretch",
                                on_click=_apply_preset_choice,
                                args=(preset_title,),
                            )

            with right_bar:
                btn_label = "Analisis" if st.session_state.get("mode_radio") == "Analisis Qwen" else "Cari bukti"
                send_clicked = st.button(
                    btn_label,
                    key="geoecon_send_btn",
                    type="primary",
                    icon=":material/arrow_upward:",
                    width="stretch",
                )

        if st.session_state.get("validation_msg"):
            st.warning(str(st.session_state["validation_msg"]))
        elif st.session_state.get("draft_preset_label"):
            st.caption(
                f"Draf diisi dari skenario: {st.session_state['draft_preset_label']}. "
                "Tinjau pertanyaan lalu tekan tombol eksekusi di kanan bawah komposer."
            )

        if send_clicked:
            _execute_query(
                query=query_val,
                focus=st.session_state.get("focus_input"),
                partner=st.session_state.get("partner_input"),
                mode_label=str(st.session_state.get("mode_radio", "Analisis Qwen")),
                use_extra=bool(st.session_state.get("extra_neural_cb", True)),
            )


def _render_active_report(report: dict[str, Any]) -> None:
    audit = report["audit"]
    supported_str = f"{audit['supported']} / {audit['total']}" if audit["total"] else "Mode bukti"

    st.markdown(
        f'<div class="geoecon-report-question">{html.escape(report["query"])}</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="geoecon-kpi-row">
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Kategori awal</div>
            <div class="geoecon-kpi-value">{html.escape(str(report["category"] or "Tidak tersedia"))}</div>
          </div>
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Sumber primer</div>
            <div class="geoecon-kpi-value">{len(report["evidence"])}</div>
          </div>
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Klaim terverifikasi</div>
            <div class="geoecon-kpi-value">{html.escape(supported_str)}</div>
          </div>
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Durasi eksekusi</div>
            <div class="geoecon-kpi-value">{report["seconds"]:.1f} dtk</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if report["mode"] == "evidence":
        badge_html = _status_badge_html("Mode ekstraktif tanpa generasi LLM", "neutral")
    elif audit["passed"]:
        badge_html = _status_badge_html(f"Seluruh klaim model lolos verifikasi ({audit['backend']})", "pass")
    elif audit["supported"] > 0:
        badge_html = _status_badge_html(
            f"Verifikasi parsial: {audit['supported']}/{audit['total']} klaim lolos, sisanya ditahan",
            "warn",
        )
    else:
        badge_html = _status_badge_html("Klaim generatif ditahan oleh pemeriksa fakta; menampilkan bukti primer", "warn")

    intents_meta = (
        f"Intent: {html.escape(str(report.get('intent', 'mixed')))} · "
        f"Negara: {html.escape(', '.join(report.get('countries', [])) or 'Tidak terdeteksi')} · "
        f"Kategori dicari: {html.escape(', '.join(report.get('categories_searched', [report.get('category') or ''])))}"
    )
    st.markdown(f"{badge_html} &nbsp; <small>{intents_meta}</small>", unsafe_allow_html=True)

    if report["warnings"]:
        for warning_msg in report["warnings"]:
            st.warning(warning_msg)

    gpt_match = _lookup_gpt_baseline(report["query"])
    sub_tab_titles = [
        "Ringkasan & Rekomendasi",
        f"Sitasi & Bukti ({len(report['evidence'])})",
        "Indikator Ekonomi (WDI)",
        f"Jejak 9 Agen ({len(report['trace'])})",
    ]
    if gpt_match is not None:
        sub_tab_titles.append("Vs GPT Tanpa Dataset")
    rendered_sub_tabs = st.tabs(sub_tab_titles)
    sub_summary, sub_sources, sub_macro, sub_trace = rendered_sub_tabs[:4]

    with sub_summary:
        st.markdown(report["brief"])
        st.caption(
            "Catatan verifikasi: klaim hasil generasi yang tidak didukung angka, melewatkan klausul pengecualian, "
            "atau memuat rujukan silang antar-pasal otomatis ditahan oleh agen pemeriksa. Rekomendasi kebijakan tetap memerlukan tinjauan analis manusia."
        )
        dl_col1, dl_col2 = st.columns(2)
        dl_col1.download_button(
            "Unduh laporan analisis (.md)",
            data=_format_markdown_export(report),
            file_name="geoecon_policy_report.md",
            mime="text/markdown",
            width="stretch",
        )
        dl_col2.download_button(
            "Unduh paket bukti & jejak (.json)",
            data=json.dumps(report, ensure_ascii=False, indent=2),
            file_name="geoecon_v2_audit_bundle.json",
            mime="application/json",
            width="stretch",
        )

    with sub_sources:
        if not report["evidence"]:
            st.info("Tidak ada sumber yang cocok untuk kueri ini.")
        for row in report["evidence"]:
            meta_line = " · ".join(
                str(x)
                for x in (row.get("source"), row.get("year"), row.get("chunk"), f"skor {row['rank_score']}" if "rank_score" in row else None)
                if x
            )
            with st.expander(f"[{row['id']}] {row['title']} · {row['section']}"):
                st.caption(meta_line)
                if row.get("excerpt") and row.get("excerpt") != row.get("body"):
                    st.markdown("**Cuplikan paling relevan:**")
                    st.text(row["excerpt"])
                    st.markdown("**Teks lengkap unit korpus:**")
                st.text(row["body"])

    with sub_macro:
        _render_wdi_charts(report.get("countries", []), key_prefix="report_macro")

    with sub_trace:
        for step_idx, step in enumerate(report["trace"], start=1):
            with st.expander(f"{step_idx:02d}. {step['stage']} · {step['backend']} · {step['seconds']:.2f} dtk"):
                st.json(step)
        if report["draft_claims"]:
            st.markdown("**Audit per klaim draf (termasuk klaim yang ditahan)**")
            claim_audit_rows = []
            conf_list = audit.get("confidences") or [None] * len(report["draft_claims"])
            for idx_c, ((c_text, c_ref), c_lbl) in enumerate(zip(report["draft_claims"], audit["labels"], strict=False)):
                human_lbl, _ = AUDIT_LABEL_DESCRIPTIONS.get(c_lbl, (c_lbl, "neutral"))
                prob_info = conf_list[idx_c] if idx_c < len(conf_list) else None
                claim_audit_rows.append(
                    {
                        "Rujukan": c_ref,
                        "Klaim Draf": c_text,
                        "Putusan": human_lbl,
                        "Kode Audit": c_lbl,
                        "Probabilitas NLI": json.dumps(prob_info) if prob_info else "Pemeriksaan deterministik / LLM",
                    }
                )
            st.dataframe(pd.DataFrame(claim_audit_rows), width="stretch", hide_index=True)

    if gpt_match is not None and len(rendered_sub_tabs) == 5:
        with rendered_sub_tabs[4]:
            st.markdown("**Perbandingan Langsung pada Pertanyaan Ini: GeoEcon-Agent v2 vs GPT Tanpa Dataset**")
            st.caption(
                f"Respons GPT diambil langsung tanpa penyuntingan dari `{gpt_match['model']}` "
                "tanpa akses pencarian web dan tanpa basis data proyek (Kondisi A)."
            )
            st.info(gpt_match["note"])
            cmp_left, cmp_right = st.columns(2)
            with cmp_left:
                with st.container(border=True):
                    st.markdown("#### GeoEcon-Agent v2 (9 Agen Lokal + Korpus)")
                    geo_m = gpt_match.get("geoecon_metrics")
                    if geo_m:
                        st.markdown(
                            _status_badge_html(
                                f"Faktual {geo_m['factual_correctness'] * 100:.0f}% · Halusinasi {geo_m['hallucination'] * 100:.0f}% · {len(report['evidence'])} Sumber Primer",
                                "pass",
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            _status_badge_html(f"Terverifikasi Korpus · {len(report['evidence'])} Sumber Primer", "pass"),
                            unsafe_allow_html=True,
                        )
                    st.markdown(report["brief"])
            with cmp_right:
                with st.container(border=True):
                    st.markdown("#### GPT Tanpa Dataset (Kondisi A · Zero-Context)")
                    gpt_m = gpt_match.get("gpt_metrics")
                    if gpt_m:
                        tone_val = "err" if gpt_m["hallucination"] else ("warn" if gpt_m["factual_correctness"] < 1.0 else "neutral")
                        st.markdown(
                            _status_badge_html(
                                f"Faktual {gpt_m['factual_correctness'] * 100:.0f}% · Halusinasi {gpt_m['hallucination'] * 100:.0f}% · 0 Sitasi Primer",
                                tone_val,
                            ),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            _status_badge_html("Pengetahuan Umum Prapelatihan · 0 Sitasi Primer", "warn"),
                            unsafe_allow_html=True,
                        )
                    st.caption(f"Kategori prediksi GPT: `{gpt_match['answer'].get('category', 'N/A')}`")
                    st.markdown(_format_gpt_entry(gpt_match["answer"]))


def _render_research_workspace(choices: list[str | None], config_map: dict[str, Any]) -> None:
    mode_label = str(st.session_state.get("mode_radio", "Analisis Qwen"))
    pair_ctx = _short_country_pair(st.session_state.get("focus_input"), st.session_state.get("partner_input"))
    st.markdown(
        f"""
        <div class="geoecon-topbar">
          <div class="geoecon-topbar-left">GeoEcon v2 · {html.escape(mode_label)}</div>
          <div class="geoecon-topbar-right">{html.escape(pair_ctx)} · 84.334 cuplikan FTS5 · {config_map['WDI snapshots']} snapshot WDI</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    history: list[dict[str, Any]] = st.session_state.get("session_reports", [])
    active_idx = st.session_state.get("active_report_idx")
    active_report = (
        history[active_idx]
        if (isinstance(active_idx, int) and 0 <= active_idx < len(history))
        else None
    )

    if active_report is None:
        with st.container(key="geoecon_empty_shell"):
            st.markdown(
                """
                <div class="geoecon-greeting">
                  <h1>Apa yang sedang Anda teliti?</h1>
                  <p>Telusuri perjanjian perdagangan, regulasi WTO, dan indikator makro 20 negara berbasis bukti primer lokal.</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        _render_composer(choices, is_followup=False)

        with st.container(key="geoecon_reading_shell"):
            st.caption("Contoh kasus riset (memilih kasus hanya mengisi draf):")
            card_cols = st.columns(2)
            for idx_s, (card_title, preset_key) in enumerate(STARTER_CARDS):
                with card_cols[idx_s % 2]:
                    st.button(
                        card_title,
                        key=f"starter_{idx_s}",
                        type="secondary",
                        width="stretch",
                        on_click=_apply_preset_choice,
                        args=(preset_key,),
                    )

        st.markdown(
            '<div class="geoecon-disclaimer">Riset berbantuan AI lokal (biaya API USD 0,00). Verifikasi pasal hukum dan sumber data primer sebelum mengambil kesimpulan kebijakan.</div>',
            unsafe_allow_html=True,
        )
    else:
        _render_active_report(active_report)
        st.divider()
        _render_composer(choices, is_followup=True)


def _render_explorer_workspace() -> None:
    st.subheader("Penjelajah Indeks Perjanjian (ToTA), Dokumen WTO & Ekonomi Makro")
    st.caption("Telusuri langsung 84.334 cuplikan FTS5 lokal, catatan DTA/DESTA DuckDB, dan grafik World Bank WDI 20 ekonomi.")
    ex_col1, ex_col2, ex_col3 = st.columns([2, 1, 1])
    search_kw = ex_col1.text_input("Kata kunci pencarian korpus (Inggris)", value="rules of origin certificate")
    source_pick = ex_col2.selectbox(
        "Sumber korpus",
        ["tota", "wto"],
        format_func=lambda s: "ToTA (Pasal Perjanjian)" if s == "tota" else "WTO (Dokumen Resmi)",
    )
    if source_pick == "tota":
        party_filter = ex_col3.multiselect("Filter pihak (ISO-3)", options=sorted(economy.NAMES), default=["IDN", "JPN"], max_selections=2)
        cat_filter: list[str] = []
    else:
        cat_filter = ex_col3.multiselect("Filter kategori WTO", options=CATEGORIES, default=["RTA", "TBT"])
        party_filter = []

    if search_kw.strip():
        try:
            hits = corpus.search(source_pick, search_kw, countries=party_filter, categories=cat_filter, limit=12)
        except ValueError as err:
            hits = []
            st.error(f"Filter pencarian tidak valid: {err}")
        if not hits:
            st.info(
                "Tidak ditemukan cuplikan yang cocok dengan kombinasi kata kunci dan filter saat ini. "
                "Gunakan kata kunci bahasa Inggris (misalnya `customs`, `safeguard`, `phytosanitary`, `subsidies`)."
            )
        else:
            st.caption(f"Menampilkan {len(hits)} cuplikan teratas berdasarkan peringkat BM25 FTS5:")
            for h_row in hits:
                with st.expander(f"{h_row['title']} · {h_row['section']} ({h_row['chunk']})"):
                    st.caption(
                        f"Sumber: {h_row['source'].upper()} | Kategori: {h_row['category']} | "
                        f"Pihak: {h_row['parties'] or '-'} | Tahun: {h_row['year'] or 'Tidak tercatat'} | BM25: {h_row['rank']:.3f}"
                    )
                    st.text(h_row["body"])

    st.divider()
    st.subheader("Perbandingan Indikator Ekonomi Makro & Perjanjian Bilateral")
    ec_a, ec_b = st.columns(2)
    iso_left = ec_a.selectbox("Ekonomi pertama", sorted(economy.NAMES), index=sorted(economy.NAMES).index("IDN"), format_func=_country_label)
    iso_right = ec_b.selectbox("Ekonomi kedua", sorted(economy.NAMES), index=sorted(economy.NAMES).index("JPN"), format_func=_country_label)
    pair_selected = list(dict.fromkeys([iso_left, iso_right]))
    _render_wdi_charts(pair_selected, key_prefix="explorer_macro")
    if len(pair_selected) == 2:
        ag_records = economy.agreements(pair_selected)
        st.markdown("**Catatan Perjanjian di World Bank DTA & DESTA**")
        if ag_records:
            st.dataframe(
                pd.DataFrame([{"ID": r["id"], "Sumber": r["source"], "Perjanjian": r["title"], "Rincian": r["body"]} for r in ag_records]),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info("Tidak ditemukan perjanjian perdagangan preferensial untuk pasangan negara ini pada tabel World Bank DTA atau DESTA.")


def _render_eval_workspace() -> None:
    st.subheader("Dasbor Evaluasi Model, Kualitas Data & Benchmark Terkontrol")
    st.caption("Seluruh angka dibaca langsung dari artefak evaluasi terverifikasi tanpa nilai sintetis atau klaim tanpa pengujian.")

    bench_data = _read_json_optional(ROOT / "evals/results/v2_controlled_benchmark.json")
    improve_data = _read_json_optional(ROOT / "evals/results/v2_model_improvements.json")
    colab_dev = _read_json_optional(ROOT / "evals/results/geoecon-v2-jz_l4xun/metrics.json")
    audit_manifest = _read_json_optional(ROOT / "data/processed/v2/manifests/data_quality_audit.json")

    st.markdown("### 1. Benchmark Terkontrol & Studi Ablasi (Kondisi A-E)")
    if bench_data is None:
        st.info(
            "Hasil benchmark terkontrol penuh (`evals/results/v2_controlled_benchmark.json`) belum dijalankan. "
            "Jalankan `.venv-v2/bin/python -m evals.v2.benchmark` untuk mengeksekusi Kondisi B-E beserta seluruh studi ablasi."
        )
    else:
        conds = bench_data.get("conditions", {})
        cond_a = conds.get("A_gpt_no_resources", {})
        if cond_a.get("status") == "pending_external_gpt":
            st.warning(
                f"Kondisi A (GPT tanpa sumber proyek): Menunggu impor respons GPT eksternal. "
                f"Paket prompt buta tersedia di `{cond_a.get('prompt_pack_dir')}` tanpa pemalsuan skor."
            )
        elif cond_a.get("status") == "completed_external_gpt":
            gen_a = cond_a["generation_and_verification"]
            gen_e = conds["E_complete_geoecon_v2"]["generation_and_verification"]
            ca1, ca2, ca3, ca4 = st.columns(4)
            ca1.metric(
                "Kebenaran Faktual (GeoEcon v2 vs GPT)",
                f"{gen_e['factual_correctness'] * 100:.1f}%",
                delta=f"{(gen_e['factual_correctness'] - gen_a['factual_correctness']) * 100:+.1f} pp vs GPT tanpa dataset",
            )
            ca2.metric(
                "Groundedness (GeoEcon v2 vs GPT)",
                f"{gen_e['groundedness'] * 100:.1f}%",
                delta=f"{(gen_e['groundedness'] - gen_a['groundedness']) * 100:+.1f} pp vs GPT tanpa dataset",
            )
            ca3.metric(
                "Halusinasi GeoEcon v2",
                f"{gen_e['hallucination_rate'] * 100:.1f}%",
                delta=f"{(gen_e['hallucination_rate'] - gen_a['hallucination_rate']) * 100:+.1f} pp (GPT: {gen_a['hallucination_rate'] * 100:.1f}%)",
                delta_color="inverse",
            )
            ca4.metric(
                "Sitasi Sumber Primer Terverifikasi",
                f"{(gen_e['citation_accuracy'] or 0.0) * 100:.1f}%",
                delta="GPT tanpa dataset: 0 sitasi",
            )

            palette_cmp = get_chart_palette()
            chart_conds = [
                ("A_gpt_no_resources", "A: GPT Tanpa Dataset"),
                ("B_single_qwen_no_retrieval", "B: Qwen 7B Tanpa Dataset"),
                ("C_single_qwen_with_retrieval", "C: Qwen 7B + Retrieval"),
                ("D_multi_agent_fixed_evidence", "D: Multi-Agen (Bukti Sama)"),
                ("E_complete_geoecon_v2", "E: GeoEcon v2 Lengkap"),
            ]
            x_labels = [lbl for k, lbl in chart_conds if k in conds and "generation_and_verification" in conds[k]]
            y_factual = [conds[k]["generation_and_verification"]["factual_correctness"] * 100 for k, _ in chart_conds if k in conds and "generation_and_verification" in conds[k]]
            y_ground = [conds[k]["generation_and_verification"]["groundedness"] * 100 for k, _ in chart_conds if k in conds and "generation_and_verification" in conds[k]]
            y_halluc = [conds[k]["generation_and_verification"]["hallucination_rate"] * 100 for k, _ in chart_conds if k in conds and "generation_and_verification" in conds[k]]

            st.markdown("**Bagaimana perbandingan akurasi faktual, groundedness, dan halusinasi GeoEcon v2 dibanding GPT tanpa dataset?**")
            fig_cmp = go.Figure()
            fig_cmp.add_trace(
                go.Bar(
                    name="Kebenaran Faktual (%)",
                    x=x_labels,
                    y=y_factual,
                    marker_color=palette_cmp.series_colors[0],
                    text=[f"{v:.1f}%" for v in y_factual],
                    textposition="outside",
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    name="Groundedness (%)",
                    x=x_labels,
                    y=y_ground,
                    marker_color=palette_cmp.series_colors[1],
                    text=[f"{v:.1f}%" for v in y_ground],
                    textposition="outside",
                )
            )
            fig_cmp.add_trace(
                go.Bar(
                    name="Tingkat Halusinasi (%)",
                    x=x_labels,
                    y=y_halluc,
                    marker_color=palette_cmp.series_colors[2],
                    text=[f"{v:.1f}%" for v in y_halluc],
                    textposition="outside",
                )
            )
            fig_cmp.update_layout(barmode="group", yaxis_range=[0, 114])
            apply_geoecon_chart_layout(fig_cmp, yaxis_title="Persentase (%)", xaxis_title="Kondisi Eksperimen", height=340)
            st.plotly_chart(fig_cmp, width="stretch", key="benchmark_gpt_vs_geoecon_chart")

        table_rows = []
        label_names = {
            "A_gpt_no_resources": "A · GPT tanpa sumber eksternal",
            "B_single_qwen_no_retrieval": "B · Qwen 7B tunggal tanpa retrieval",
            "C_single_qwen_with_retrieval": "C · Qwen 7B tunggal + retrieval bukti sama",
            "D_multi_agent_fixed_evidence": "D · Multi-agen + bukti identik dengan C",
            "E_complete_geoecon_v2": "E · GeoEcon v2 lengkap + spesialis terlatih",
            "E_ablation_no_rerank": "Ablasi · Tanpa neural reranking (BM25 saja)",
            "E_ablation_no_critic": "Ablasi · Tanpa verifikasi Critic",
            "E_ablation_no_finetune": "Ablasi · Tanpa spesialis neural terlatih",
        }
        for c_key, c_title in label_names.items():
            c_obj = conds.get(c_key)
            if not c_obj or "generation_and_verification" not in c_obj:
                continue
            gen = c_obj["generation_and_verification"]
            ret = c_obj["retrieval"]
            wto_m = c_obj["wto_classification"]
            sys_m = c_obj["systems"]
            table_rows.append(
                {
                    "Kondisi": c_title,
                    "n": c_obj["n_cases"],
                    "Kebenaran Faktual": f"{gen['factual_correctness'] * 100:.1f}%",
                    "Groundedness": f"{gen['groundedness'] * 100:.1f}%",
                    "Tingkat Halusinasi": f"{gen['hallucination_rate'] * 100:.1f}%",
                    "Akurasi Sitasi": f"{gen['citation_accuracy'] * 100:.1f}%" if gen["citation_accuracy"] is not None else "N/A",
                    "WTO Macro-F1": f"{wto_m['macro_f1']:.3f}",
                    "nDCG@5": f"{ret['ndcg_at_5']:.3f}",
                    "MRR": f"{ret['mrr']:.3f}",
                    "Latensi Rata-rata": f"{sys_m['mean_latency_seconds']:.2f} dtk",
                }
            )
        if table_rows:
            st.dataframe(pd.DataFrame(table_rows), width="stretch", hide_index=True)

        paired = bench_data.get("paired_comparisons_95ci", {})
        if paired:
            st.markdown("**Selisih Berpasangan & Interval Kepercayaan Bootstrap 95%**")
            ci_rows = []
            for comp_name, metric_dict in paired.items():
                for m_name, ci_vals in metric_dict.items():
                    ci_rows.append(
                        {
                            "Perbandingan": comp_name,
                            "Metrik": m_name,
                            "Selisih Rata-rata": f"{ci_vals['mean_diff']:+.4f}",
                            "CI 95% Bawah": f"{ci_vals['ci95_low']:+.4f}",
                            "CI 95% Atas": f"{ci_vals['ci95_high']:+.4f}",
                        }
                    )
            st.dataframe(pd.DataFrame(ci_rows), width="stretch", hide_index=True)

        h2h_bundle = _read_json_optional(ROOT / "evals/results/v2_head_to_head_cases.json")
        if h2h_bundle and h2h_bundle.get("cases"):
            st.divider()
            st.markdown("### 1B. Perbandingan Jawaban Kasus demi Kasus: GeoEcon v2 vs GPT Tanpa Dataset")
            st.caption(
                f"Membandingkan output terverifikasi GeoEcon v2 (Kondisi E) dengan jawaban asli `{h2h_bundle.get('gpt_model', 'ChatGPT')}` "
                "yang tidak diberi akses korpus ToTA, WTO, DuckDB DTA/DESTA, maupun snapshot World Bank WDI 2024-2025."
            )
            h2h_cases: list[dict[str, Any]] = h2h_bundle["cases"]
            overview_rows = [
                {
                    "Kasus": item["case_id"],
                    "Bhs": item["language"].upper(),
                    "Kategori": item["expected_wto_category"],
                    "Faktual GeoEcon v2": f"{item['geoecon_factual'] * 100:.0f}%",
                    "Faktual GPT Tanpa Dataset": f"{item['gpt_factual'] * 100:.0f}%",
                    "Halusinasi GeoEcon v2": "Ya" if item["geoecon_hallucination"] else "Tidak (0%)",
                    "Halusinasi GPT": "Ya (Klaim Meleset)" if item["gpt_hallucination"] else "Tidak",
                    "Temuan Utama": item["finding_short"],
                }
                for item in h2h_cases
            ]
            st.dataframe(pd.DataFrame(overview_rows), width="stretch", hide_index=True)

            chosen_h2h_idx = st.selectbox(
                "Pilih skenario pertanyaan untuk inspeksi jawaban berdampingan",
                options=list(range(len(h2h_cases))),
                format_func=lambda idx: f"{h2h_cases[idx]['case_id']} ({h2h_cases[idx]['language'].upper()}) · {h2h_cases[idx]['finding_short']}",
                key="h2h_case_selector",
            )
            sel_case = h2h_cases[chosen_h2h_idx]
            st.markdown(f"**Pertanyaan (`{sel_case['case_id']}`):** {sel_case['question']}")
            st.info(sel_case["diagnostic_note"])
            col_geo, col_gpt = st.columns(2)
            with col_geo:
                with st.container(border=True):
                    st.markdown("#### GeoEcon-Agent v2 (Dengan Korpus & Verifikasi 9-Agen)")
                    st.markdown(
                        _status_badge_html(
                            f"Faktual {sel_case['geoecon_factual'] * 100:.0f}% · Halusinasi {sel_case['geoecon_hallucination'] * 100:.0f}% · Kategori: {sel_case['geoecon_category']}",
                            "pass",
                        ),
                        unsafe_allow_html=True,
                    )
                    st.markdown(sel_case["geoecon_brief"])
            with col_gpt:
                with st.container(border=True):
                    st.markdown("#### GPT Tanpa Dataset (ChatGPT Web · Zero-Context)")
                    gpt_tone = "err" if sel_case["gpt_hallucination"] else ("warn" if sel_case["gpt_factual"] < 1.0 else "neutral")
                    st.markdown(
                        _status_badge_html(
                            f"Faktual {sel_case['gpt_factual'] * 100:.0f}% · Halusinasi {sel_case['gpt_hallucination'] * 100:.0f}% · Kategori: {sel_case['gpt_category']}",
                            gpt_tone,
                        ),
                        unsafe_allow_html=True,
                    )
                    st.markdown(_format_gpt_entry(sel_case["gpt_answer"]))
            with st.expander("Lihat fakta referensi terverifikasi (Ground Truth) untuk skenario ini"):
                for rf in sel_case.get("required_facts", []):
                    st.markdown(f"- **`{rf['fact_id']}`**: {rf['description']}")

    st.divider()
    st.markdown("### 2. Perbaikan Model Spesialis (Sebelum vs Sesudah Pelatihan & Kalibrasi)")
    if improve_data is not None:
        imp_rows = [
            {
                "Komponen": comp_id,
                "Split Uji": comp_entry.get("eval_split", ""),
                "Sebelum": json.dumps(comp_entry.get("before", {})),
                "Sesudah": json.dumps(comp_entry.get("after", {})),
                "Catatan": comp_entry.get("summary", ""),
            }
            for comp_id, comp_entry in improve_data.get("components", {}).items()
        ]
        if imp_rows:
            st.dataframe(pd.DataFrame(imp_rows), width="stretch", hide_index=True)
    elif colab_dev is not None:
        st.caption("Metrik pengembangan awal Colab T4 (`geoecon-v2-jz_l4xun`, bukan kesimpulan riset akhir):")
        st.json(colab_dev)

    if audit_manifest is not None:
        st.divider()
        st.markdown("### 3. Ringkasan Audit Kualitas Data & Cakupan Korpus")
        fts_meta = audit_manifest["parquet_vs_fts5_metadata"]["fts5_repaired_index"]
        wdi_cov = audit_manifest["wdi_snapshots_coverage"]
        a1, a2, a3, a4 = st.columns(4)
        a1.metric("Cuplikan FTS5 Terindeks", f"{fts_meta['total_chunks']:,}")
        a2.metric("Tahun Outlier >2026 (FTS5)", str(fts_meta["future_years_gt_2026"]))
        a3.metric("Simbol Terpotong G/A", str(fts_meta["truncated_doc_G_slash_A"]))
        a4.metric("Cakupan Ekonomi WDI", f"{wdi_cov['economies_covered']} / {wdi_cov['economies_total']}")
        with st.expander("Lihat manifes lengkap audit kualitas data (JSON)"):
            st.json(audit_manifest)


def _render_diag_workspace(config_map: dict[str, Any]) -> None:
    st.subheader("Diagnostik Ketersediaan Model, Perangkat Keras & Arsitektur 9 Agen")
    st.caption("Seluruh komponen berikut dijalankan secara luring di mesin lokal tanpa biaya API eksternal.")

    ready_bool_count = sum(1 for v in config_map.values() if isinstance(v, bool) and v)
    total_bool_count = sum(1 for v in config_map.values() if isinstance(v, bool))

    metal_status = "Apple Metal GPU" if should_use_metal() else "Mode CPU"
    st.markdown(
        f"""
        <div class="geoecon-kpi-row" style="grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));">
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Kesiapan Komponen</div>
            <div class="geoecon-kpi-value">{ready_bool_count} / {total_bool_count}</div>
          </div>
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Akselerasi Inferensi</div>
            <div class="geoecon-kpi-value">{metal_status}</div>
          </div>
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Jejak Memori Proses</div>
            <div class="geoecon-kpi-value">{peak_memory_mb():.1f} MB</div>
          </div>
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Snapshot WDI</div>
            <div class="geoecon-kpi-value">{config_map["WDI snapshots"]} ekonomi</div>
          </div>
          <div class="geoecon-kpi-cell">
            <div class="geoecon-kpi-label">Biaya API Lokal</div>
            <div class="geoecon-kpi-value">USD 0.00</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Status Komponen & Model Lokal**")
    comp_rows = [
        {
            "Komponen": comp_key,
            "Status": "Tersedia" if comp_val else "Belum aktif (opsional)",
        }
        for comp_key, comp_val in config_map.items()
        if isinstance(comp_val, bool)
    ]
    st.dataframe(pd.DataFrame(comp_rows), width="stretch", hide_index=True)

    st.markdown("**Peta Arsitektur 9 Peran Agen**")
    role_table = [
        {"Peran": "1. Query Understanding Agent", "Model / Mesin": "XLM-RoBERTa + kosakata dwibahasa & alias ISO-3", "Status": "Aktif (neural)" if neural.available("intent") else "Aktif (fallback leksikal)"},
        {"Peran": "2. WTO Classification Agent", "Model / Mesin": "Qwen2.5-3B WTO QLoRA (GGUF) + TF-IDF LinearSVC", "Status": "Aktif" if config_map["Qwen 3B classifier"] and config_map["SVM"] else "Parsial"},
        {"Peran": "3. Orchestrator Agent", "Model / Mesin": "Qwen2.5-7B-Instruct (perencanaan & rekonsiliasi kategori)", "Status": "Aktif" if config_map["Qwen 7B"] else "Mode aturan"},
        {"Peran": "4. Treaty Retrieval Agent", "Model / Mesin": "ToTA · SQLite FTS5 BM25 (filter pihak ISO presisi)", "Status": "Aktif" if config_map["FTS5 index"] else "Belum dibangun"},
        {"Peran": "5. Economic Analysis Agent", "Model / Mesin": f"DuckDB (DTA + DESTA) + {config_map['WDI snapshots']} snapshot World Bank WDI", "Status": "Aktif"},
        {"Peran": "6. WTO Specialist Agent", "Model / Mesin": "Qwen2.5-3B MLX 4-bit LoRA adapter (ekspansi kueri WTO)", "Status": "Aktif (adapter)" if config_map["Qwen 3B specialist"] else "Fallback FTS5 WTO"},
        {"Peran": "7. Evidence Reranking Agent", "Model / Mesin": "Multilingual E5-small + mMiniLMv2 Cross-Encoder + BM25 RRF", "Status": "Aktif (neural)" if (neural.available("e5") and neural.available("rank")) else "Aktif (BM25 + fitur bab)"},
        {"Peran": "8. Policy Brief Writer Agent", "Model / Mesin": "Qwen2.5-7B-Instruct (klaim atomik bersitasi & pengecualian hukum)", "Status": "Aktif" if config_map["Qwen 7B"] else "Ekstraktif"},
        {"Peran": "9. Critic & Verification Agent", "Model / Mesin": "Validasi angka/rujukan/pengecualian + mDeBERTa NLI terkalibrasi + Qwen 7B", "Status": "Aktif (NLI-v2 terkalibrasi)" if neural.is_calibrated_verifier_ready() else "Aktif (deterministik + Qwen 7B)"},
    ]
    st.dataframe(pd.DataFrame(role_table), width="stretch", hide_index=True)

    with st.expander("Detail checkpoint Transformer lokal (baseline vs kandidat v2)"):
        ckpt_rows = []
        for k_name, hf_id in neural.IDS.items():
            base_ok = (corpus.MODELS / k_name / "READY").is_file()
            v2_ok = (corpus.MODELS / f"{k_name}-v2" / "READY").is_file()
            active_dir = neural.resolve_checkpoint_dir(k_name, variant="v2")
            ckpt_rows.append(
                {
                    "Komponen": k_name,
                    "Model Dasar Hugging Face": hf_id,
                    "Baseline Tersedia": "Ya" if base_ok else "Tidak",
                    "Checkpoint v2 Terpisah": "Ya" if v2_ok else "Tidak",
                    "Direktori Aktif": active_dir.name if (base_ok or v2_ok) else "Belum terpasang",
                }
            )
        st.dataframe(pd.DataFrame(ckpt_rows), width="stretch", hide_index=True)


def _render_sidebar(config_map: dict[str, Any]) -> None:
    with st.sidebar:
        st.markdown(render_brand_header_html("Diplomasi Ekonomi &amp; Hukum WTO"), unsafe_allow_html=True)

        st.button(
            "Penelitian baru",
            key="v2_new_research_btn",
            icon=":material/edit_square:",
            type="secondary",
            width="stretch",
            on_click=_start_new_session_view,
        )

        st.markdown('<div class="geoecon-sidebar-section-label">Ruang kerja</div>', unsafe_allow_html=True)
        active_page = str(st.session_state.get("active_page", "research"))
        for page_id, label, icon in NAV_PAGES:
            is_active = active_page == page_id
            if st.button(
                label,
                key=f"nav_v2_{page_id}",
                icon=icon,
                type="secondary" if is_active else "tertiary",
                width="stretch",
            ):
                if active_page != page_id:
                    st.session_state["active_page"] = page_id
                    st.rerun()

        st.divider()
        st.markdown('<div class="geoecon-sidebar-section-label">Riwayat sesi</div>', unsafe_allow_html=True)
        history: list[dict[str, Any]] = st.session_state.get("session_reports", [])
        if history:
            filter_txt = st.text_input(
                "Cari riwayat sesi",
                key="v2_history_search",
                placeholder="Cari riwayat...",
                label_visibility="collapsed",
            ).strip().lower()
            active_idx = st.session_state.get("active_report_idx")
            matched_any = False
            for idx in range(len(history) - 1, -1, -1):
                rep = history[idx]
                q_str = str(rep.get("query", ""))
                cat_str = str(rep.get("category") or "GEN")
                if filter_txt and filter_txt not in q_str.lower() and filter_txt not in cat_str.lower():
                    continue
                matched_any = True
                is_sel = active_page == "research" and active_idx == idx
                btn_lbl = _truncate_label(f"[{cat_str}] {q_str}", max_len=34)
                if st.button(
                    btn_lbl,
                    key=f"hist_rep_{idx}",
                    icon=":material/chat_bubble:" if is_sel else ":material/chat_bubble_outline:",
                    type="secondary" if is_sel else "tertiary",
                    width="stretch",
                ):
                    st.session_state["active_page"] = "research"
                    st.session_state["active_report_idx"] = idx
                    st.session_state["report_v2"] = rep
                    st.rerun()
            if not matched_any:
                st.caption("Tidak ada riwayat yang cocok.")
        else:
            st.caption("Belum ada sesi riset aktif.")

        st.divider()
        ready_bool = sum(1 for v in config_map.values() if isinstance(v, bool) and v)
        total_bool = sum(1 for v in config_map.values() if isinstance(v, bool))
        metal_txt = "Apple Metal GPU aktif" if should_use_metal() else "Mode CPU"
        with st.expander(f"{ready_bool}/{total_bool} komponen · {config_map['WDI snapshots']} WDI", expanded=False):
            for comp_key, comp_val in config_map.items():
                if isinstance(comp_val, bool):
                    short_name = comp_key.split("/")[-1]
                    marker = "Tersedia" if comp_val else "Belum aktif"
                    st.caption(f"[{'OK' if comp_val else '--'}] {short_name}: {marker}")
            st.caption(f"Akselerasi lokal: {metal_txt}")


def main() -> None:
    _init_session_state()
    inject_global_styles()
    config_map = status()
    choices: list[str | None] = [None, *sorted(economy.NAMES, key=economy.name)]

    _render_sidebar(config_map)

    if not config_map["FTS5 index"]:
        st.error("Indeks FTS5 lokal belum tersedia. Jalankan `.venv-v2/bin/python -m src.v2 prepare` dari direktori proyek.")
        st.stop()

    page = str(st.session_state.get("active_page", "research"))
    if page == "research":
        _render_research_workspace(choices, config_map)
    elif page == "explorer":
        _render_explorer_workspace()
    elif page == "eval":
        _render_eval_workspace()
    else:
        _render_diag_workspace(config_map)


if __name__ == "__main__":
    main()
