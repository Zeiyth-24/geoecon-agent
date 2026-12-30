"""Durable step-by-step progress logger writing both JSON and Markdown checkpoints after every step."""
from __future__ import annotations

import json
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import corpus

CHECKPOINT_JSON = corpus.HOME / "manifests" / "progress_checkpoint.json"
PROGRESS_MD = corpus.ROOT / "PROGRESS_LOG.md"


def load_checkpoint() -> dict[str, Any]:
    if CHECKPOINT_JSON.is_file():
        try:
            return dict(json.loads(CHECKPOINT_JSON.read_text(encoding="utf-8")))
        except ValueError:
            pass
    return {
        "project": "GeoEcon v2",
        "workspace": str(corpus.ROOT),
        "updated_at_utc": "",
        "current_stage": "",
        "next_resume_command": "",
        "steps": [],
    }


def record_step(
    step_id: str,
    title: str,
    status_value: str,
    *,
    summary: str,
    artifacts: list[str] | None = None,
    metrics: dict[str, Any] | None = None,
    next_resume_command: str = "",
) -> dict[str, Any]:
    state = load_checkpoint()
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = {
        "step_id": step_id,
        "title": title,
        "status": status_value,
        "timestamp_utc": now_utc,
        "summary": summary,
        "artifacts": artifacts or [],
        "metrics": metrics or {},
    }
    steps: list[dict[str, Any]] = state.get("steps", [])
    replaced = False
    for idx, existing in enumerate(steps):
        if existing.get("step_id") == step_id:
            steps[idx] = entry
            replaced = True
            break
    if not replaced:
        steps.append(entry)

    state["updated_at_utc"] = now_utc
    state["current_stage"] = f"{step_id}: {title} ({status_value})"
    if next_resume_command:
        state["next_resume_command"] = next_resume_command
    state["steps"] = steps

    CHECKPOINT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=CHECKPOINT_JSON.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(state, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
    Path(tmp.name).replace(CHECKPOINT_JSON)

    md_lines = [
        "# GeoEcon v2 · Catatan Progres Langkah demi Langkah",
        "",
        f"- **Pembaruan Terakhir (UTC)**: `{now_utc}`",
        f"- **Tahap Aktif**: `{state['current_stage']}`",
        f"- **File JSON Checkpoint**: `data/processed/v2/manifests/progress_checkpoint.json`",
        "",
        "## Perintah Lanjut Cepat (Jika Terputus Sewaktu-waktu)",
        "",
        "```zsh",
        f"cd {corpus.ROOT}",
        state.get("next_resume_command") or ".venv-v2/bin/python -m src.v2 status",
        "```",
        "",
        "## Riwayat Langkah Terverifikasi",
        "",
        "| ID Langkah | Tahap | Status | Waktu (UTC) | Ringkasan & Artefak |",
        "|---|---|---|---|---|",
    ]
    for item in steps:
        art_str = ", ".join(f"`{a}`" for a in item.get("artifacts", [])[:3])
        detail = item["summary"] + (f" ({art_str})" if art_str else "")
        md_lines.append(
            f"| `{item['step_id']}` | {item['title']} | **{item['status']}** | `{item['timestamp_utc']}` | {detail} |"
        )
    md_lines.append("")

    with tempfile.NamedTemporaryFile(mode="w", dir=PROGRESS_MD.parent, delete=False, encoding="utf-8") as tmp_md:
        tmp_md.write("\n".join(md_lines))
    Path(tmp_md.name).replace(PROGRESS_MD)
    return state
