from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.ui.state import (
    CLASSIFIER_PRESETS,
    ClassifierRunRecord,
    sanitize_error_message,
)
from app.ui.theme import apply_geoecon_chart_layout, get_chart_palette
from src.classifier.lora_classifier import LoRAPolicyClassifier, PolicyClassification
from src.config import get_settings
from src.mcp_server.tools_impl import COUNTRY_ALIASES
from src.memory.store import AgentMemoryStore

_NON_CLASS_REPORT_KEYS = {"accuracy", "micro avg", "macro avg", "weighted avg"}
_STRATEGY_LABELS: dict[str, str] = {
    "zero_shot": "Zero-Shot",
    "few_shot": "Few-Shot",
    "cot": "Chain-of-Thought (CoT)",
}
_EVAL_SECTIONS: dict[str, str] = {
    "finetuning": "Fine-Tuning QLoRA (n=660)",
    "prompt": "Prompt vs LoRA (n=33)",
    "system": "Evaluasi Sistem (n=5)",
}
_RUBRIC_LABELS: dict[str, str] = {
    "faithfulness_grounding": "Faithfulness & Grounding",
    "legal_data_specificity": "Legal & Data Specificity",
    "completeness": "Completeness",
    "actionability": "Actionability",
}


def _load_json_if_exists(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return dict(json.loads(path.read_text(encoding="utf-8")))


@st.cache_data(ttl=30)
def check_system_status() -> dict[str, str]:
    """Check local infrastructure health honestly without exposing secrets or conflating config with connectivity."""
    settings = get_settings()

    duckdb_status = "Tidak ditemukan"
    if settings.duckdb_path.exists():
        try:
            with duckdb.connect(str(settings.duckdb_path), read_only=True) as con:
                table_count = len(con.execute("SHOW TABLES").fetchall())
            duckdb_status = f"Siap ({table_count} tabel)"
        except duckdb.Error:
            duckdb_status = "Error saat membuka DuckDB"

    ollama_status = "Offline (cloud fallback aktif)"
    try:
        resp = httpx.get(f"{settings.ollama_base_url.rstrip('/')}/api/tags", timeout=2.0)
        if resp.status_code == 200:
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            has_lora = any(settings.ollama_lora_model in m for m in models)
            ollama_status = (
                f"Aktif ({settings.ollama_lora_model})"
                if has_lora
                else "Online (model LoRA belum tersedia; cloud fallback aktif)"
            )
    except (httpx.HTTPError, OSError, ValueError):
        pass

    qdrant_status = (
        "Configured (kredensial terdeteksi; koneksi tidak diuji otomatis)"
        if settings.qdrant_url and settings.qdrant_api_key
        else "Belum dikonfigurasi"
    )
    router_status = f"{settings.primary_gemini_model} -> Groq fallback"

    return {
        "DuckDB": duckdb_status,
        "Qdrant RAG": qdrant_status,
        "Ollama LoRA": ollama_status,
        "LLM Router": router_status,
    }


def _render_classification_card(
    *,
    title: str,
    classification: PolicyClassification | None,
    error_message: str | None,
    expected_category: str | None,
    expect_local_lora: bool,
    card_key: str,
) -> None:
    with st.container(border=True):
        st.markdown(f"#### {title}")

        if error_message:
            st.error(f"Gagal menjalankan klasifikasi ({error_message}).")
            return
        if classification is None:
            st.info("Hasil belum tersedia.")
            return

        if expect_local_lora and classification.backend != "ollama_lora":
            st.warning(
                f"Fallback cloud aktif (`{classification.backend}`): Ollama lokal tidak tersedia, "
                "sehingga hasil ini berasal dari Base LLM fallback, bukan model fine-tuned QLoRA lokal."
            )

        st.markdown(f"### `{classification.policy_category}`")
        st.markdown(f"**{classification.category_name}**")
        st.caption(f"Kelompok instrumen: {classification.instrument_group}")

        if expected_category is not None:
            is_match = classification.policy_category == expected_category
            match_text = "Cocok dengan acuan preset" if is_match else "Berbeda dari acuan preset"
            if is_match:
                st.success(f"Kategori acuan preset: {expected_category} ({match_text})")
            else:
                st.warning(f"Kategori acuan preset: {expected_category} ({match_text})")
        else:
            st.caption("Kategori acuan: tidak tersedia untuk teks bebas.")

        json_label = "Valid" if classification.json_valid else "Tidak valid"
        st.caption(
            f"Backend: `{classification.backend}` | Model: `{classification.model}` | "
            f"Latency: `{classification.latency_ms:.1f} ms` | Skema JSON: `{json_label}`"
        )
        st.caption("Validitas skema JSON tidak sama dengan akurasi prediksi kategori.")

        with st.expander("Raw output JSON", expanded=False, key=f"raw_json_{card_key}"):
            st.code(classification.raw_output or "(kosong)", language="json")


def render_classifier_lab(classifier: LoRAPolicyClassifier) -> None:
    """Render Policy Classifier Lab preserving all existing features with honest fallback labeling."""
    st.markdown("## Policy Classifier Lab")
    st.caption(
        "Bandingkan klasifikasi kategori kebijakan WTO antara model fine-tuned QLoRA (Qwen2.5-3B) "
        "dan Base LLM berbasis prompt."
    )

    preset_keys = list(CLASSIFIER_PRESETS.keys())
    current_preset = st.session_state.get("classifier_preset", preset_keys[0])
    if current_preset not in CLASSIFIER_PRESETS:
        current_preset = preset_keys[0]

    def _on_preset_change() -> None:
        chosen_key = st.session_state["classifier_preset_select"]
        st.session_state["classifier_preset"] = chosen_key
        _, preset_text = CLASSIFIER_PRESETS[chosen_key]
        st.session_state["classifier_excerpt"] = preset_text
        st.session_state["classifier_revision"] = int(st.session_state.get("classifier_revision", 0)) + 1

    st.selectbox(
        "Contoh teks kebijakan (opsional)",
        options=preset_keys,
        index=preset_keys.index(current_preset),
        key="classifier_preset_select",
        on_change=_on_preset_change,
    )

    cls_rev = int(st.session_state.get("classifier_revision", 0))
    excerpt_key = f"classifier_excerpt_rev_{cls_rev}"
    if excerpt_key not in st.session_state:
        st.session_state[excerpt_key] = str(st.session_state.get("classifier_excerpt", ""))

    def _sync_excerpt() -> None:
        st.session_state["classifier_excerpt"] = st.session_state.get(excerpt_key, "")

    excerpt_value = st.text_area(
        "Teks kutipan kebijakan dagang (Bahasa Inggris)",
        key=excerpt_key,
        on_change=_sync_excerpt,
        height=125,
        placeholder="Tempel kutipan regulasi atau kebijakan dagang berbahasa Inggris...",
    )
    st.session_state["classifier_excerpt"] = excerpt_value

    strategy_keys = list(_STRATEGY_LABELS.keys())
    current_strategy = st.session_state.get("classifier_strategy", "zero_shot")
    if current_strategy not in strategy_keys:
        current_strategy = "zero_shot"

    chosen_strategy = st.radio(
        "Strategi prompt untuk Base LLM pembanding",
        options=strategy_keys,
        index=strategy_keys.index(current_strategy),
        format_func=lambda key: _STRATEGY_LABELS[key],
        horizontal=True,
        key="classifier_strategy_radio",
    )
    st.session_state["classifier_strategy"] = chosen_strategy

    compare_clicked = st.button(
        "Bandingkan QLoRA vs Base Prompt",
        key="classifier_run_btn",
        type="primary",
        icon=":material/compare_arrows:",
    )

    if compare_clicked:
        cleaned_excerpt = excerpt_value.strip()
        if not cleaned_excerpt:
            st.warning("Masukkan teks kutipan kebijakan dagang terlebih dahulu.")
        else:
            expected_cat, preset_original_text = CLASSIFIER_PRESETS[current_preset]
            # Only attach preset expected label if the user kept the preset text unchanged
            resolved_expected = (
                expected_cat
                if expected_cat is not None and cleaned_excerpt == preset_original_text.strip()
                else None
            )
            record = ClassifierRunRecord(
                excerpt=cleaned_excerpt,
                preset_label=current_preset,
                expected_category=resolved_expected,
                strategy=chosen_strategy,
            )
            with st.status("Menjalankan klasifikasi...", expanded=False, state="running") as status_box:
                try:
                    record.lora_result = classifier.classify(cleaned_excerpt)
                except Exception as exc:
                    record.lora_error = sanitize_error_message(exc)
                try:
                    record.base_result = classifier.classify_with_base_prompt(
                        cleaned_excerpt,
                        strategy=chosen_strategy,
                    )
                except Exception as exc:
                    record.base_error = sanitize_error_message(exc)
                has_err = bool(record.lora_error or record.base_error)
                status_box.update(
                    label="Klasifikasi selesai dengan error." if has_err else "Klasifikasi selesai.",
                    state="error" if has_err else "complete",
                    expanded=False,
                )
            st.session_state["classifier_last_run"] = record

    last_run: ClassifierRunRecord | None = st.session_state.get("classifier_last_run")
    if last_run is not None:
        st.divider()
        st.caption(
            f"Hasil terakhir tersimpan di sesi · Strategi pembanding: {_STRATEGY_LABELS.get(last_run.strategy, last_run.strategy)}"
        )
        col_lora, col_base = st.columns(2, gap="medium")
        with col_lora:
            _render_classification_card(
                title="Fine-Tuned QLoRA (geoecon-wto-lora 3B)",
                classification=last_run.lora_result,
                error_message=last_run.lora_error,
                expected_category=last_run.expected_category,
                expect_local_lora=True,
                card_key="lora_result",
            )
        with col_base:
            _render_classification_card(
                title=f"Base LLM + Prompt ({_STRATEGY_LABELS.get(last_run.strategy, last_run.strategy)})",
                classification=last_run.base_result,
                error_message=last_run.base_error,
                expected_category=last_run.expected_category,
                expect_local_lora=False,
                card_key="base_result",
            )


def _render_eval_finetuning(project_root: Path) -> None:
    lora_eval = _load_json_if_exists(project_root / "evals" / "results" / "lora_eval_results.json")
    loss_curve_path = project_root / "evals" / "results" / "lora_loss_curve.png"

    if not lora_eval:
        st.info("File `evals/results/lora_eval_results.json` tidak ditemukan.")
        return

    base_m = lora_eval["base_model_zero_shot"]
    lora_m = lora_eval["finetuned_lora"]
    n_samples = int(lora_m.get("num_samples", 660))
    lora_cfg = lora_eval.get("lora_config", {})

    st.markdown(f"### Fine-Tuning QLoRA (Recorded benchmark · n = {n_samples})")
    st.caption(
        f"Model: {lora_eval.get('model_name', 'Qwen2.5-3B')} · "
        f"LoRA r={lora_cfg.get('r', '-')}, alpha={lora_cfg.get('lora_alpha', '-')}, "
        f"{lora_cfg.get('epochs', '-')} epoch · Split uji anti-leakage (60 dokumen per kelas)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Accuracy (QLoRA)",
        f"{lora_m['accuracy'] * 100:.2f}%",
        f"+{(lora_m['accuracy'] - base_m['accuracy']) * 100:.2f} pts vs Base ({base_m['accuracy'] * 100:.2f}%)",
    )
    c2.metric(
        "Macro-F1 (QLoRA)",
        f"{lora_m['macro_f1'] * 100:.2f}%",
        f"+{(lora_m['macro_f1'] - base_m['macro_f1']) * 100:.2f} pts vs Base ({base_m['macro_f1'] * 100:.2f}%)",
    )
    c3.metric(
        "JSON Schema Validity",
        f"{lora_m['json_schema_validity'] * 100:.1f}%",
        f"+{(lora_m['json_schema_validity'] - base_m['json_schema_validity']) * 100:.1f} pts vs Base",
    )
    c4.metric(
        "Avg Latency (Colab T4)",
        f"{lora_m['avg_latency_ms']:.0f} ms",
        f"Base: {base_m['avg_latency_ms']:.0f} ms",
        delta_color="off",
        delta_arrow="off",
    )

    palette = get_chart_palette()
    wto_classes = [
        cls for cls in lora_m["per_class_report"] if cls not in _NON_CLASS_REPORT_KEYS
    ]

    col_chart, col_loss = st.columns([1.3, 1], gap="medium")
    with col_chart:
        st.markdown(f"**Per-Class F1 Score (11 Kategori WTO · n = {n_samples})**")
        fig_f1 = go.Figure()
        fig_f1.add_trace(
            go.Bar(
                name="Base Qwen2.5-3B (Zero-Shot)",
                x=wto_classes,
                y=[base_m["per_class_report"][cls]["f1-score"] for cls in wto_classes],
                marker_color=palette.series_colors[1],
            )
        )
        fig_f1.add_trace(
            go.Bar(
                name="Fine-Tuned QLoRA (r=16)",
                x=wto_classes,
                y=[lora_m["per_class_report"][cls]["f1-score"] for cls in wto_classes],
                marker_color=palette.series_colors[0],
            )
        )
        fig_f1.update_layout(barmode="group", yaxis_range=[0, 1.06])
        apply_geoecon_chart_layout(
            fig_f1,
            yaxis_title="F1-Score",
            xaxis_title="Kategori WTO",
            height=330,
        )
        st.plotly_chart(
            fig_f1,
            width="stretch",
            theme="streamlit",
            key="eval_lora_f1_chart",
            config={"displayModeBar": False},
        )

    with col_loss:
        if loss_curve_path.exists():
            st.image(
                str(loss_curve_path),
                caption="Recorded Training & Validation Loss Curve (QLoRA 2 Epochs)",
                width="stretch",
            )
        else:
            st.caption("Gambar kurva loss (`evals/results/lora_loss_curve.png`) tidak ditemukan.")


def _render_eval_prompt_benchmark(project_root: Path) -> None:
    prompt_bench = _load_json_if_exists(project_root / "evals" / "results" / "prompt_vs_lora_benchmark.json")
    if not prompt_bench:
        st.info("File `evals/results/prompt_vs_lora_benchmark.json` tidak ditemukan.")
        return

    total_samples = int(prompt_bench.get("total_samples", 33))
    per_class = prompt_bench.get("per_class_samples", 3)
    seed_val = prompt_bench.get("seed", "-")

    st.markdown(f"### Prompt Engineering vs Fine-Tuned QLoRA (Recorded benchmark · n = {total_samples})")
    st.caption(
        f"Sampel uji stratified: {per_class} dokumen per kelas (total n = {total_samples}, seed = {seed_val}). "
        "Populasi uji ini terpisah dari evaluasi fine-tuning n = 660."
    )

    approaches = prompt_bench.get("approaches") or []
    df_pb = pd.DataFrame(approaches)[
        ["approach", "model", "num_samples", "accuracy", "macro_f1", "json_schema_validity", "avg_latency_ms"]
    ]
    st.dataframe(
        df_pb.rename(
            columns={
                "approach": "Pendekatan",
                "model": "Model",
                "num_samples": "n",
                "accuracy": "Accuracy",
                "macro_f1": "Macro-F1",
                "json_schema_validity": "JSON Validity",
                "avg_latency_ms": "Avg Latency (ms)",
            }
        ),
        width="stretch",
        hide_index=True,
        key="eval_prompt_table",
    )

    palette = get_chart_palette()
    approach_names = [row["approach"] for row in approaches]
    fig_pb = go.Figure()
    for idx, (metric_key, metric_label) in enumerate(
        (
            ("accuracy", "Accuracy"),
            ("macro_f1", "Macro-F1"),
            ("json_schema_validity", "JSON Schema Validity"),
        )
    ):
        fig_pb.add_trace(
            go.Bar(
                name=metric_label,
                x=approach_names,
                y=[row[metric_key] for row in approaches],
                marker_color=palette.series_colors[idx % len(palette.series_colors)],
            )
        )
    st.markdown(f"**Perbandingan Teknik Prompting vs QLoRA (n = {total_samples})**")
    fig_pb.update_layout(barmode="group", yaxis_range=[0, 1.06])
    apply_geoecon_chart_layout(
        fig_pb,
        yaxis_title="Skor (0-1)",
        xaxis_title="Pendekatan",
        height=320,
    )
    st.plotly_chart(
        fig_pb,
        width="stretch",
        theme="streamlit",
        key="eval_prompt_chart",
        config={"displayModeBar": False},
    )

    st.caption(
        "Catatan latency: perbandingan latency pada tabel ini hanya berlaku untuk tugas klasifikasi "
        "terisolasi (n = 33), bukan klaim percepatan pipeline end-to-end."
    )

    if prompt_bench.get("qualitative_cases"):
        with st.expander("Contoh kasus kualitatif tersimpan (Base Prompt salah vs QLoRA benar)", expanded=False):
            st.dataframe(
                pd.DataFrame(prompt_bench["qualitative_cases"]),
                width="stretch",
                hide_index=True,
                key="eval_prompt_qual_table",
            )


def _render_eval_system(project_root: Path) -> None:
    agent_eval = _load_json_if_exists(project_root / "evals" / "results" / "agent_eval_results.json")
    if not agent_eval:
        st.info("File `evals/results/agent_eval_results.json` tidak ditemukan.")
        return

    n_scenarios = int(agent_eval.get("total_scenarios", len(agent_eval.get("scenarios", []))))
    js = agent_eval["judge_summary"]
    cs = agent_eval["component_summary"]
    scenarios = agent_eval.get("scenarios") or []

    matched_categories = sum(
        1
        for sc in scenarios
        if sc.get("expected_wto_category") == sc.get("component_metrics", {}).get("lora_category_predicted")
    )

    st.markdown(f"### Evaluasi Sistem End-to-End (Recorded benchmark · n = {n_scenarios})")
    st.warning(
        "Keterbatasan evaluasi: n=5; baseline tanpa tools; Judge dan Writer menerima evidence yang "
        "tidak setara; belum membuktikan kontribusi multi-agent secara terisolasi. "
        "Skor internal Critic 1.00 tidak menghapus kesalahan klasifikasi maupun kekalahan di Judge. "
        "Latency Single-Agent tercatat (0.38 ms) merupakan artefak cache dan belum comparable untuk klaim speedup."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Judge Win Rate",
        f"{js['multi_agent_win_rate'] * 100:.1f}%",
        f"{js['multi_agent_wins']}W / {js['ties']}T / {js['single_agent_wins']}L (n={n_scenarios})",
        delta_color="off",
        delta_arrow="off",
    )
    m2.metric(
        "Category Agreement",
        f"{matched_categories}/{n_scenarios}",
        f"{(matched_categories / max(n_scenarios, 1)) * 100:.0f}% cocok skenario",
        delta_color="off",
        delta_arrow="off",
    )
    m3.metric(
        "Skor Critic Internal",
        f"{cs['avg_critic_faithfulness']:.2f}",
        "Terpisah dari Judge",
        delta_color="off",
        delta_arrow="off",
    )
    m4.metric(
        "Sitasi RAG (Rata-rata)",
        f"{cs['avg_citations']:.1f}",
        "Maks. 6 ke Writer",
        delta_color="off",
        delta_arrow="off",
    )

    palette = get_chart_palette()
    rubric_keys = list(js["avg_multi_scores"].keys())
    rubric_names = [_RUBRIC_LABELS.get(k, k) for k in rubric_keys]

    st.markdown(f"**Rata-rata Skor Rubrik LLM-as-a-Judge (A/B position randomized · n = {n_scenarios})**")
    fig_judge = go.Figure()
    fig_judge.add_trace(
        go.Bar(
            name="Multi-Agent + Tools",
            x=rubric_names,
            y=[js["avg_multi_scores"][k] for k in rubric_keys],
            marker_color=palette.series_colors[0],
        )
    )
    fig_judge.add_trace(
        go.Bar(
            name="Single-Agent Baseline (tanpa tools)",
            x=rubric_names,
            y=[js["avg_single_scores"][k] for k in rubric_keys],
            marker_color=palette.series_colors[1],
        )
    )
    fig_judge.update_layout(barmode="group", yaxis_range=[0, 5.25])
    apply_geoecon_chart_layout(
        fig_judge,
        yaxis_title="Skor (1-5)",
        xaxis_title="Kriteria Rubrik",
        height=330,
    )
    st.plotly_chart(
        fig_judge,
        width="stretch",
        theme="streamlit",
        key="eval_judge_rubric_chart",
        config={"displayModeBar": False},
    )

    st.markdown("#### Ringkasan seluruh skenario tercatat")
    summary_rows: list[dict[str, Any]] = []
    for sc in scenarios:
        comp = sc.get("component_metrics", {})
        judge = sc.get("judge", {})
        expected = sc.get("expected_wto_category", "-")
        predicted = comp.get("lora_category_predicted", "-")
        cat_status = "Cocok" if expected == predicted else "Mismatch"
        winner_label = (
            "Multi-Agent"
            if judge.get("winner") == "multi_agent"
            else "Single-Agent"
            if judge.get("winner") == "single_agent"
            else str(judge.get("winner", "-"))
        )
        summary_rows.append(
            {
                "Skenario": sc.get("title", sc.get("scenario_id", "-")),
                "Expected": expected,
                "Predicted": predicted,
                "Kategori": cat_status,
                "Critic (Internal)": f"{float(comp.get('critic_faithfulness_score', 0.0)):.2f}",
                "Judge Winner": winner_label,
                "Slot Multi-Agent": judge.get("multi_assigned_slot", "-"),
            }
        )
    st.dataframe(
        pd.DataFrame(summary_rows),
        width="stretch",
        hide_index=True,
        key="eval_scenarios_summary_table",
    )

    st.markdown("#### Detail per skenario (Recorded results)")
    st.caption(
        "Menampilkan seluruh 5 skenario tercatat, termasuk keberhasilan (Korea Selatan-AS), "
        "kekalahan (AS-China), dan mismatch klasifikasi (Indonesia-EU & Indonesia-Jepang). "
        "Jawaban mentah A/B dan snapshot bukti tidak tersimpan di JSON sehingga tidak direkonstruksi."
    )

    for sc in scenarios:
        comp = sc.get("component_metrics", {})
        judge = sc.get("judge", {})
        expected = sc.get("expected_wto_category", "-")
        predicted = comp.get("lora_category_predicted", "-")
        winner_label = "Multi-Agent" if judge.get("winner") == "multi_agent" else "Single-Agent"
        mismatch_note = " · Category Mismatch" if expected != predicted else ""
        header = (
            f"{sc.get('title', sc.get('scenario_id'))} | "
            f"Expected/Predicted: {expected}/{predicted}{mismatch_note} | "
            f"Judge: {winner_label}"
        )
        with st.expander(header, expanded=False, key=f"eval_scn_{sc.get('scenario_id')}"):
            st.caption(
                f"Slot Multi-Agent: `{judge.get('multi_assigned_slot', '-')}` | "
                f"Raw verdict: `{judge.get('raw_verdict', '-')}` | "
                f"Critic internal: `{comp.get('critic_faithfulness_score', '-')}` "
                f"(passed=`{comp.get('critic_passed', '-')}`) | "
                f"Retrieval RAG: `{comp.get('citation_count', '-')}` | "
                f"Multi latency: `{comp.get('multi_latency_ms', 0.0) / 1000:.1f} dtk`"
            )
            multi_scores = judge.get("multi_scores", {})
            single_scores = judge.get("single_scores", {})
            score_table = [
                {
                    "Kriteria": _RUBRIC_LABELS.get(k, k),
                    "Multi-Agent": multi_scores.get(k),
                    "Single-Agent": single_scores.get(k),
                }
                for k in multi_scores
            ]
            if score_table:
                st.dataframe(
                    pd.DataFrame(score_table),
                    width="stretch",
                    hide_index=True,
                    key=f"eval_scn_tbl_{sc.get('scenario_id')}",
                )
            st.markdown("**Penjelasan LLM-as-a-Judge (tercatat)**")
            st.write(str(judge.get("explanation") or "-"))

    # Offline fallback documentation reference (UX-23)
    walkthrough_path = project_root / "docs" / "LIVE_DEMO_WALKTHROUGH.md"
    loss_curve = project_root / "evals" / "results" / "lora_loss_curve.png"
    charts_dir = project_root / "docs" / "charts"
    available_svgs = sorted(charts_dir.glob("*.svg")) if charts_dir.exists() else []
    with st.expander("Referensi fallback demo offline (artefak lokal terekam)", expanded=False):
        st.caption(
            "Seluruh grafik di Evaluation Lab berjalan 100% offline dari file JSON dan gambar lokal. "
            "Artefak ini adalah hasil evaluasi terekam, bukan run live."
        )
        if walkthrough_path.exists():
            st.caption(f"Dokumentasi walkthrough tersedia: `{walkthrough_path.name}`")
        else:
            st.caption(
                "Catatan: `docs/LIVE_DEMO_WALKTHROUGH.md` dan screenshot historis tidak ditemukan pada "
                "direktori lokal ini."
            )
        if loss_curve.exists():
            st.caption("Gambar kurva training asli tersedia: `evals/results/lora_loss_curve.png`.")
        if available_svgs:
            svg_names = ", ".join(p.name for p in available_svgs)
            st.caption(f"Grafik presentasi statis tersedia di `docs/charts/`: {svg_names}.")


def render_evaluation_lab(project_root: Path) -> None:
    """Render Evaluation Lab reading strictly from immutable historical benchmark artifacts."""
    st.markdown("## Evaluation & Benchmark Lab")
    st.caption(
        "Recorded benchmark: seluruh metrik dan grafik di bawah berasal dari file evaluasi historis "
        "di `evals/results/`, bukan hasil inferensi live."
    )

    section_keys = list(_EVAL_SECTIONS.keys())
    current_section = st.session_state.get("eval_section", "finetuning")
    if current_section not in section_keys:
        current_section = "finetuning"

    chosen_section = st.segmented_control(
        "Bagian evaluasi",
        options=section_keys,
        default=current_section,
        required=True,
        format_func=lambda key: _EVAL_SECTIONS[key],
        label_visibility="collapsed",
        key="eval_section_control",
    )
    if chosen_section:
        st.session_state["eval_section"] = chosen_section

    st.space("small")
    active = st.session_state.get("eval_section", "finetuning")
    if active == "finetuning":
        _render_eval_finetuning(project_root)
    elif active == "prompt":
        _render_eval_prompt_benchmark(project_root)
    else:
        _render_eval_system(project_root)


def render_settings_page(memory_store: AgentMemoryStore, core_memory: dict[str, str]) -> dict[str, str]:
    """Render Core Memory preferences and collapsible infrastructure diagnostics."""
    with st.container(key="geoecon_reading_shell"):
        st.markdown("## Pengaturan & Sistem")
        st.caption(
            "Atur preferensi riset default (Core Memory) dan lihat status layanan infrastruktur secara jujur."
        )

        st.markdown("### Core Memory (Preferensi Riset)")
        country_options = sorted({profile.display_name for profile in COUNTRY_ALIASES.values()})
        focus_default = core_memory.get("focus_country", "Indonesia")
        partner_default = core_memory.get("partner_country", "European Union")
        lang_default = core_memory.get("analysis_language", "Indonesian")

        focus_idx = country_options.index(focus_default) if focus_default in country_options else 0
        partner_idx = country_options.index(partner_default) if partner_default in country_options else 0
        lang_options = ["Indonesian", "English"]
        lang_idx = lang_options.index(lang_default) if lang_default in lang_options else 0

        with st.container(border=True):
            c1, c2 = st.columns(2)
            new_focus = c1.selectbox(
                "Negara fokus default",
                country_options,
                index=focus_idx,
                key="settings_focus_country",
            )
            new_partner = c2.selectbox(
                "Mitra dagang default",
                country_options,
                index=partner_idx,
                key="settings_partner_country",
            )
            new_lang = st.selectbox(
                "Bahasa output brief",
                lang_options,
                index=lang_idx,
                key="settings_output_language",
            )

            if st.button(
                "Simpan Core Memory",
                key="settings_save_memory_btn",
                type="primary",
                icon=":material/save:",
            ):
                try:
                    memory_store.set_core_memory("focus_country", new_focus)
                    memory_store.set_core_memory("partner_country", new_partner)
                    memory_store.set_core_memory("analysis_language", new_lang)
                    core_memory = memory_store.get_core_memory()
                    # Sync draft defaults only when user has not typed an unsent draft
                    if not str(st.session_state.get("draft_text", "")).strip():
                        st.session_state["draft_focus"] = new_focus
                        st.session_state["draft_partner"] = new_partner
                        st.session_state["composer_revision"] = (
                            int(st.session_state.get("composer_revision", 0)) + 1
                        )
                    st.success("Core Memory berhasil disimpan ke SQLite.")
                except Exception as exc:
                    st.error(f"Gagal menyimpan Core Memory ({sanitize_error_message(exc)}).")

            st.caption(
                "Penyimpanan SQLite bersifat lokal untuk mode demo single-user "
                "(tidak menyediakan autentikasi atau isolasi multi-akun)."
            )

        st.space("small")
        with st.expander("Detail infrastruktur sistem", expanded=False, key="settings_infra_expander"):
            st.caption(
                "Status layanan eksternal ditampilkan apa adanya. Jika Ollama offline, klasifikasi "
                "beralih ke cloud LLM fallback (bukan pemrosesan lokal privat)."
            )
            status_map = check_system_status()
            for service_name, status_text in status_map.items():
                st.markdown(f"**{service_name}:** `{status_text}`")

            if st.button(
                "Segarkan status",
                key="settings_refresh_status_btn",
                type="secondary",
                icon=":material/refresh:",
            ):
                check_system_status.clear()
                st.rerun()

    return core_memory
