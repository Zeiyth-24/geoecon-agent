"""Optional local Transformer checkpoints with sequential loading, MPS support, and separate v2 candidates."""
from __future__ import annotations

import gc
import json
from importlib.util import find_spec
from pathlib import Path
from typing import Any

from .corpus import MODELS

IDS = {
    "intent": "FacebookAI/xlm-roberta-base",
    "e5": "intfloat/multilingual-e5-small",
    "rank": "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
    "nli": "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
}


def resolve_checkpoint_dir(key: str, variant: str = "v2") -> Path:
    if variant == "v2":
        upgraded = MODELS / f"{key}-v2"
        if (upgraded / "config.json").is_file() and (upgraded / "READY").is_file():
            return upgraded
    return MODELS / key


def checkpoint_meta(key: str, variant: str = "v2") -> dict[str, Any]:
    path = resolve_checkpoint_dir(key, variant=variant)
    ready_file = path / "READY"
    if not ready_file.is_file():
        return {}
    try:
        return dict(json.loads(ready_file.read_text(encoding="utf-8")))
    except ValueError:
        return {}


def available(key: str, variant: str = "v2") -> bool:
    path = resolve_checkpoint_dir(key, variant=variant)
    return (
        find_spec("torch") is not None
        and find_spec("transformers") is not None
        and (path / "config.json").is_file()
        and (path / "READY").is_file()
    )


def is_calibrated_verifier_ready(variant: str = "v2") -> bool:
    """Return True only when an improved NLI checkpoint has passed neutral-class recall verification."""
    if not available("nli", variant=variant):
        return False
    meta = checkpoint_meta("nli", variant=variant)
    return bool(meta.get("verified_for_gating", False))


def run(
    key: str,
    texts: list[str],
    paired: list[str] | None = None,
    *,
    variant: str = "v2",
    return_probs: bool = False,
) -> list[Any]:
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    path = resolve_checkpoint_dir(key, variant=variant)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cls = AutoModel if key == "e5" else AutoModelForSequenceClassification
    model = cls.from_pretrained(path, local_files_only=True).to(device).eval()
    label_map = {int(i): str(lbl).lower() for i, lbl in getattr(model.config, "id2label", {}).items()}
    outputs = []
    try:
        with torch.inference_mode():
            for i in range(0, len(texts), 8):
                batch = tokenizer(
                    texts[i : i + 8],
                    paired[i : i + 8] if paired else None,
                    padding=True,
                    truncation=True,
                    max_length=512,
                    return_tensors="pt",
                ).to(device)
                result = model(**batch)
                if key == "e5":
                    mask = batch["attention_mask"].unsqueeze(-1)
                    mean = (result.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
                    outputs.append(torch.nn.functional.normalize(mean, dim=1).cpu())
                else:
                    outputs.append(result.logits.cpu())
        scores = torch.cat(outputs)
        if key == "e5":
            return (scores[1:] @ scores[0]).tolist()
        if key == "rank":
            if scores.shape[1] != 1:
                raise ValueError("Reranker must output one relevance score per pair")
            return scores[:, 0].tolist()
        if return_probs:
            probs = torch.softmax(scores, dim=1).tolist()
            return [{label_map[idx]: float(val) for idx, val in enumerate(row)} for row in probs]
        return [label_map[i] for i in scores.argmax(1).tolist()]
    finally:
        # Release Transformer weights immediately so unified memory stays free for Qwen 7B GGUF.
        del model, tokenizer, outputs
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
