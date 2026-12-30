from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

import streamlit as st

from src.agents.schemas import PolicyBriefReport
from src.classifier.lora_classifier import PolicyClassification

PageId = Literal["research", "classifier", "evaluation", "settings"]
AnalysisMode = Literal["multi", "single", "compare"]
RequestStatus = Literal["submitted", "running", "completed", "failed"]

AUTO_DETECT_LABEL = "Auto-detect"

MODE_LABELS: dict[AnalysisMode, str] = {
    "multi": "Multi-Agent",
    "single": "Single-Agent Baseline",
    "compare": "Compare",
}

MODE_DESCRIPTIONS: dict[AnalysisMode, str] = {
    "multi": "Riset dengan RAG, data ekonomi, klasifikasi LoRA, dan audit Critic",
    "single": "LLM saja tanpa retrieval, tools data, klasifikasi, atau audit",
    "compare": "Jalankan kedua konfigurasi eksisting secara berdampingan",
}

CLASSIFIER_PRESETS: dict[str, tuple[str | None, str]] = {
    "EU Carbon Battery Regulation (TBT)": (
        "TBT",
        (
            "The European Union notifies a new technical regulation establishing mandatory carbon footprint "
            "declarations, durability thresholds, and conformity assessment procedures for imported industrial "
            "batteries and electric vehicle components."
        ),
    ),
    "Clean-Energy Export Subsidies (SCM)": (
        "SCM",
        (
            "The government provides preferential state-owned bank loans, corporate tax exemptions, and "
            "below-market land grants conditioned on domestic content and export performance for solar panel manufacturers."
        ),
    ),
    "Poultry Quarantine & Residue Limits (SPS)": (
        "SPS",
        (
            "The Ministry of Agriculture introduces revised maximum residue limits for veterinary drugs and "
            "mandatory cold-chain phytosanitary border inspections on imported frozen poultry products to prevent avian disease."
        ),
    ),
    "Hot-Rolled Steel Anti-Dumping Margin (ADP)": (
        "ADP",
        (
            "Following a dumping petition by domestic steel producers, the investigating authority calculates "
            "a 34.8% dumping margin comparing export prices with normal value in the exporting country and imposes provisional duties."
        ),
    ),
    "Teks bebas (Custom)": (None, ""),
}

_SECRET_PATTERN = re.compile(
    r"(AIza[0-9A-Za-z_\-]{20,}|gsk_[0-9A-Za-z_\-]{20,}|Bearer\s+\S+|api[_-]?key\s*[=:]\s*\S+)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ContextSnapshot:
    """Country and language context captured at submission time."""

    focus_country: str | None
    partner_country: str | None
    language: str

    def format_summary(self) -> str:
        focus_label = self.focus_country or AUTO_DETECT_LABEL
        partner_label = self.partner_country or AUTO_DETECT_LABEL
        return f"{focus_label} ↔ {partner_label} · {self.language}"


@dataclass
class ResearchEntry:
    """Single research submission and its recorded backend output inside a session thread."""

    request_id: str
    prompt: str
    mode: AnalysisMode
    context: ContextSnapshot
    status: RequestStatus
    created_at: str
    multi_report: PolicyBriefReport | None = None
    single_report: PolicyBriefReport | None = None
    error_message: str | None = None


@dataclass
class ResearchThread:
    """Append-only session thread grouping user research requests in the UI."""

    thread_id: str
    title: str
    created_at: str
    entries: list[ResearchEntry] = field(default_factory=list)


@dataclass
class ClassifierRunRecord:
    """Persisted Classifier Lab comparison output surviving Streamlit reruns."""

    excerpt: str
    preset_label: str
    expected_category: str | None
    strategy: str
    lora_result: PolicyClassification | None = None
    base_result: PolicyClassification | None = None
    lora_error: str | None = None
    base_error: str | None = None


def make_thread_title(prompt: str, max_len: int = 42) -> str:
    """Create a concise thread title via deterministic local truncation (no LLM call)."""
    normalized = " ".join(prompt.split())
    if len(normalized) <= max_len:
        return normalized or "Penelitian baru"
    return f"{normalized[: max_len - 1].rstrip()}…"


def sanitize_error_message(exc: Exception) -> str:
    """Format an error safely for UI display without exposing credentials or local secret paths."""
    raw_msg = str(exc).strip() or exc.__class__.__name__
    redacted = _SECRET_PATTERN.sub("[REDACTED]", raw_msg)
    redacted = re.sub(r"/Users/[^\s'\"]+", "[local-path]", redacted)
    if len(redacted) > 260:
        redacted = f"{redacted[:257]}..."
    return f"{exc.__class__.__name__}: {redacted}"


def init_session_state(core_memory: dict[str, str]) -> None:
    """Initialize all UI session keys once before rendering widgets."""
    default_focus = core_memory.get("focus_country", "Indonesia")
    default_partner = core_memory.get("partner_country", "European Union")
    default_preset_key = next(iter(CLASSIFIER_PRESETS))
    _, default_preset_excerpt = CLASSIFIER_PRESETS[default_preset_key]

    defaults: dict[str, Any] = {
        "active_page": "research",
        "threads": {},
        "active_thread_id": None,
        "draft_text": "",
        "draft_mode": "multi",
        "draft_focus": default_focus,
        "draft_partner": default_partner,
        "draft_preset_title": None,
        "composer_revision": 0,
        "validation_error": None,
        "running_request_id": None,
        "pending_execution": None,
        "selected_archive_brief": None,
        "inspector_target": None,
        "confirm_new_research": False,
        "history_search_query": "",
        "classifier_last_run": None,
        "classifier_preset": default_preset_key,
        "classifier_excerpt": default_preset_excerpt,
        "classifier_strategy": "zero_shot",
        "classifier_revision": 0,
        "eval_section": "finetuning",
    }
    for state_key, default_val in defaults.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = default_val


def get_active_thread() -> ResearchThread | None:
    """Return the active session thread if one is selected."""
    thread_id = st.session_state.get("active_thread_id")
    if not thread_id:
        return None
    threads: dict[str, ResearchThread] = st.session_state.get("threads", {})
    return threads.get(thread_id)


def find_entry(request_id: str) -> tuple[ResearchThread | None, ResearchEntry | None]:
    """Locate a research entry across all session threads by request_id."""
    threads: dict[str, ResearchThread] = st.session_state.get("threads", {})
    for thread in threads.values():
        for entry in thread.entries:
            if entry.request_id == request_id:
                return thread, entry
    return None, None


def start_new_research(core_memory: dict[str, str], *, force: bool = False) -> bool:
    """Reset active workspace to a fresh draft without touching saved threads, SQLite, or settings."""
    has_unsent_draft = bool(str(st.session_state.get("draft_text", "")).strip())
    is_running = st.session_state.get("running_request_id") is not None
    if not force and (has_unsent_draft or is_running):
        st.session_state["confirm_new_research"] = True
        return False

    st.session_state["active_page"] = "research"
    st.session_state["active_thread_id"] = None
    st.session_state["selected_archive_brief"] = None
    st.session_state["inspector_target"] = None
    st.session_state["draft_text"] = ""
    st.session_state["draft_preset_title"] = None
    st.session_state["draft_focus"] = core_memory.get("focus_country", "Indonesia")
    st.session_state["draft_partner"] = core_memory.get("partner_country", "European Union")
    st.session_state["validation_error"] = None
    st.session_state["confirm_new_research"] = False
    st.session_state["composer_revision"] = int(st.session_state.get("composer_revision", 0)) + 1
    return True


def apply_scenario_preset(scenario: dict[str, Any]) -> None:
    """Fill draft query and country context from a real scenario without running any pipeline."""
    st.session_state["draft_text"] = str(scenario.get("query", "")).strip()
    if scenario.get("focus_country"):
        st.session_state["draft_focus"] = str(scenario["focus_country"])
    if scenario.get("partner_country"):
        st.session_state["draft_partner"] = str(scenario["partner_country"])
    st.session_state["draft_preset_title"] = str(scenario.get("title", "")) or None
    st.session_state["validation_error"] = None
    st.session_state["selected_archive_brief"] = None
    st.session_state["confirm_new_research"] = False
    st.session_state["composer_revision"] = int(st.session_state.get("composer_revision", 0)) + 1


def load_archive_as_draft(brief: dict[str, Any]) -> None:
    """Copy an archived query and country pair into the composer draft without running inference."""
    st.session_state["active_page"] = "research"
    st.session_state["active_thread_id"] = None
    st.session_state["selected_archive_brief"] = None
    st.session_state["draft_text"] = str(brief.get("query", "")).strip()
    st.session_state["draft_focus"] = str(brief.get("focus_country") or AUTO_DETECT_LABEL)
    st.session_state["draft_partner"] = str(brief.get("partner_country") or AUTO_DETECT_LABEL)
    st.session_state["draft_preset_title"] = None
    st.session_state["validation_error"] = None
    st.session_state["composer_revision"] = int(st.session_state.get("composer_revision", 0)) + 1


def queue_research_request(
    prompt: str,
    mode: AnalysisMode,
    focus_label: str,
    partner_label: str,
    language: str,
) -> ResearchEntry | None:
    """Validate prompt and enqueue a single execution request in session state."""
    cleaned_prompt = prompt.strip()
    if not cleaned_prompt:
        st.session_state["validation_error"] = (
            "Masukkan pertanyaan atau kasus kebijakan perdagangan sebelum mengirim."
        )
        return None

    if st.session_state.get("running_request_id") is not None:
        return None

    st.session_state["validation_error"] = None
    st.session_state["selected_archive_brief"] = None
    st.session_state["confirm_new_research"] = False

    focus_arg = None if focus_label == AUTO_DETECT_LABEL else focus_label
    partner_arg = None if partner_label == AUTO_DETECT_LABEL else partner_label
    context = ContextSnapshot(
        focus_country=focus_arg,
        partner_country=partner_arg,
        language=language,
    )

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    request_id = f"req_{uuid.uuid4().hex[:10]}"
    entry = ResearchEntry(
        request_id=request_id,
        prompt=cleaned_prompt,
        mode=mode,
        context=context,
        status="submitted",
        created_at=now_iso,
    )

    threads: dict[str, ResearchThread] = st.session_state["threads"]
    active_thread_id: str | None = st.session_state.get("active_thread_id")
    if not active_thread_id or active_thread_id not in threads:
        thread_id = f"thr_{uuid.uuid4().hex[:10]}"
        threads[thread_id] = ResearchThread(
            thread_id=thread_id,
            title=make_thread_title(cleaned_prompt),
            created_at=now_iso,
            entries=[entry],
        )
        st.session_state["active_thread_id"] = thread_id
    else:
        threads[active_thread_id].entries.append(entry)

    st.session_state["pending_execution"] = {
        "thread_id": st.session_state["active_thread_id"],
        "request_id": request_id,
    }
    return entry


def queue_retry_request(thread_id: str, request_id: str) -> bool:
    """Explicitly re-queue a failed request without altering other history entries."""
    if st.session_state.get("running_request_id") is not None:
        return False
    threads: dict[str, ResearchThread] = st.session_state.get("threads", {})
    thread = threads.get(thread_id)
    if thread is None:
        return False
    for entry in thread.entries:
        if entry.request_id == request_id:
            entry.status = "submitted"
            entry.error_message = None
            entry.multi_report = None
            entry.single_report = None
            st.session_state["pending_execution"] = {
                "thread_id": thread_id,
                "request_id": request_id,
            }
            return True
    return False
