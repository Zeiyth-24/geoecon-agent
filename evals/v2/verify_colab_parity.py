"""Verify local Transformer checkpoints and 20-tensor XLM-R reconstruction against Colab metrics."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.v2 import corpus, setup_models

COLAB_METRICS_PATH = corpus.ROOT / "evals/results/geoecon-v2-jz_l4xun/metrics.json"
PARITY_OUT_PATH = corpus.ROOT / "evals/results/v2_colab_recovery_verification.json"


def load_orig_val(task: str) -> list[dict[str, Any]]:
    path = corpus.HOME / "training" / task / "val.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def evaluate_component(key: str, model_dir: Path) -> dict[str, Any]:
    import torch
    from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

    rows = load_orig_val("rank" if key == "e5" else key)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    cls = AutoModel if key == "e5" else AutoModelForSequenceClassification
    model = cls.from_pretrained(model_dir, local_files_only=True).to(device).eval()

    def encode_e5(texts: list[str]):
        batch = tok(texts, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
        mask = batch["attention_mask"].unsqueeze(-1)
        mean = (model(**batch).last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
        return torch.nn.functional.normalize(mean, dim=1)

    scores: list[Any] = []
    with torch.inference_mode():
        for start in range(0, len(rows), 8):
            batch = rows[start : start + 8]
            a_list = [r["a"] for r in batch]
            b_list = [r["b"] for r in batch] if key != "intent" else None
            if key == "e5":
                q_vec = encode_e5(["query: " + v for v in a_list])
                p_vec = encode_e5(["passage: " + v for v in (b_list or [])])
                scores.extend((q_vec * p_vec).sum(1).cpu().tolist())
            else:
                inputs = tok(a_list, b_list, padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
                logits = model(**inputs).logits.cpu()
                if key == "rank":
                    scores.extend(logits[:, 0].tolist())
                else:
                    id2label = {int(i): str(lbl).lower() for i, lbl in model.config.id2label.items()}
                    scores.extend(id2label[j] for j in logits.argmax(1).tolist())

    gold = [r["label"] for r in rows]
    if key in ("e5", "rank"):
        return {"n": len(rows), "roc_auc": round(float(roc_auc_score(gold, scores)), 6)}
    return {
        "n": len(rows),
        "correct": sum(a == b for a, b in zip(gold, scores, strict=True)),
        "accuracy": round(float(accuracy_score(gold, scores)), 6),
        "macro_f1": round(float(f1_score(gold, scores, average="macro", zero_division=0)), 6),
        "predictions": scores,
    }


def verify_available() -> dict[str, Any]:
    colab_ref = json.loads(COLAB_METRICS_PATH.read_text(encoding="utf-8"))
    report: dict[str, Any] = {
        "colab_archive_status": "expired_ephemeral_runtime_reproduced_locally_from_pinned_revision",
        "colab_reference_sha256": colab_ref.get("portable_sha256"),
        "snapshots_verified": {},
        "components": {},
    }

    expected_snaps = {
        "IDN-20261229T140246837369Z.json": "76d307340aba9d720458bca9e7872434b7e9b5d3cee6bf8e005ee49771e3efe9",
        "JPN-20261229T140246838340Z.json": "80bfa3199d80e327925508ab3d2d0ff63c7a399ccaae0c6839f51dcbc12290b4",
    }
    import hashlib

    for fname, exp_hash in expected_snaps.items():
        fpath = corpus.HOME / "snapshots" / fname
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest() if fpath.is_file() else None
        report["snapshots_verified"][fname] = {
            "expected_sha256": exp_hash,
            "actual_sha256": actual_hash,
            "exact_match": actual_hash == exp_hash,
        }

    for key in ("e5", "rank", "nli", "intent"):
        mdir = corpus.MODELS / key
        if not (mdir / "READY").is_file():
            report["components"][key] = {"installed": False}
            continue
        measured = evaluate_component(key, mdir)
        ref_metrics = colab_ref[key]
        if key in ("e5", "rank"):
            diff = abs(measured["roc_auc"] - float(ref_metrics["roc_auc"]))
            parity = diff < 1e-4
        else:
            diff = abs(measured["accuracy"] - float(ref_metrics.get("accuracy", 1.0)))
            parity = diff < 1e-4
        entry: dict[str, Any] = {
            "installed": True,
            "colab_expected": {k: v for k, v in ref_metrics.items() if k != "confusion_rows_actual_cols_predicted"},
            "local_measured": {k: v for k, v in measured.items() if k != "predictions"},
            "parity_verified": parity,
        }
        if key == "intent" and (corpus.MODELS / "intent-portable/intent-trainable.safetensors").is_file():
            with tempfile.TemporaryDirectory(dir=corpus.MODELS) as tmp:
                recon_dir = Path(tmp) / "intent-reconstructed"
                setup_models.reconstruct_intent(
                    corpus.MODELS / "intent-portable/intent-trainable.safetensors",
                    target_dir=recon_dir,
                )
                recon_eval = evaluate_component("intent", recon_dir)
                entry["portable_20_tensor_reconstruction"] = {
                    "exact_prediction_match": recon_eval["predictions"] == measured["predictions"],
                    "reconstructed_accuracy": recon_eval["accuracy"],
                    "reconstructed_macro_f1": recon_eval["macro_f1"],
                }
        report["components"][key] = entry

    PARITY_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PARITY_OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(verify_available(), indent=2, ensure_ascii=False))
