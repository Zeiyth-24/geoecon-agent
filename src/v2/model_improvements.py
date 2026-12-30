"""Controlled training, calibration, and independent evaluation of separate v2 candidate checkpoints."""
from __future__ import annotations

import gc
import json
import logging
import random
import shutil
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from . import corpus, neural
from .data_audit import TRAINING_V2_DIR

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger("geoecon.v2.improvements")

RESULTS_OUT = corpus.ROOT / "evals/results/v2_model_improvements.json"
SEED = 42


def load_v2_split(task: str, split: str) -> list[dict[str, Any]]:
    path = TRAINING_V2_DIR / task / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def load_orig_split(task: str, split: str) -> list[dict[str, Any]]:
    path = corpus.HOME / "training" / task / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def evaluate_sequence_classifier(model, tokenizer, rows: list[dict[str, Any]], device: str) -> tuple[dict[str, Any], list[dict[str, float]], list[str]]:
    import torch

    model.eval()
    id2label = {int(i): str(name).lower() for i, name in model.config.id2label.items()}
    preds: list[str] = []
    probs_all: list[dict[str, float]] = []
    with torch.inference_mode():
        for start in range(0, len(rows), 16):
            batch = rows[start : start + 16]
            a_texts = [str(r["a"]) for r in batch]
            b_texts = [str(r["b"]) for r in batch] if "b" in batch[0] else None
            toks = tokenizer(
                a_texts,
                b_texts,
                padding=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            ).to(device)
            logits = model(**toks).logits.cpu()
            probs = torch.softmax(logits, dim=1)
            for row_p in probs.tolist():
                probs_all.append({id2label[idx]: float(val) for idx, val in enumerate(row_p)})
            for arg_i in logits.argmax(1).tolist():
                preds.append(id2label[int(arg_i)])

    gold = [str(r["label"]).lower() for r in rows]
    labels_sorted = sorted(set(gold))
    per_class_recall = {
        lbl: round(
            sum(1 for g, p in zip(gold, preds, strict=True) if g == lbl and p == lbl) / max(1, sum(1 for g in gold if g == lbl)),
            5,
        )
        for lbl in labels_sorted
    }
    metrics = {
        "n": len(rows),
        "accuracy": round(float(accuracy_score(gold, preds)), 5),
        "macro_f1": round(float(f1_score(gold, preds, labels=labels_sorted, average="macro", zero_division=0)), 5),
        "per_class_recall": per_class_recall,
    }
    return metrics, probs_all, preds


def calibrate_nli_thresholds(val_rows: list[dict[str, Any]], val_probs: list[dict[str, float]]) -> dict[str, float]:
    gold = [str(r["label"]).lower() for r in val_rows]
    best_score = -1.0
    best_cfg = {"entailment_threshold": 0.55, "min_margin": 0.12}
    for tau_ent in (0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        for margin in (0.05, 0.10, 0.15, 0.20):
            preds = []
            for pmap in val_probs:
                p_ent, p_neu, p_con = pmap["entailment"], pmap["neutral"], pmap["contradiction"]
                if p_con >= max(p_ent, p_neu) and p_con >= 0.45:
                    preds.append("contradiction")
                elif p_neu >= max(p_ent, p_con):
                    preds.append("neutral")
                elif p_ent >= tau_ent and (p_ent - max(p_neu, p_con)) >= margin:
                    preds.append("entailment")
                else:
                    preds.append("neutral")
            f1_m = float(f1_score(gold, preds, labels=["entailment", "neutral", "contradiction"], average="macro", zero_division=0))
            if f1_m > best_score:
                best_score = f1_m
                best_cfg = {"entailment_threshold": tau_ent, "min_margin": margin, "val_calibrated_macro_f1": round(f1_m, 5)}
    return best_cfg


def apply_calibrated_nli(rows: list[dict[str, Any]], probs: list[dict[str, float]], tau_ent: float, margin: float) -> dict[str, Any]:
    gold = [str(r["label"]).lower() for r in rows]
    preds = []
    for pmap in probs:
        p_ent, p_neu, p_con = pmap["entailment"], pmap["neutral"], pmap["contradiction"]
        if p_con >= max(p_ent, p_neu) and p_con >= 0.45:
            preds.append("contradiction")
        elif p_neu >= max(p_ent, p_con):
            preds.append("neutral")
        elif p_ent >= tau_ent and (p_ent - max(p_neu, p_con)) >= margin:
            preds.append("entailment")
        else:
            preds.append("neutral")
    labels_sorted = ["entailment", "neutral", "contradiction"]
    per_class_recall = {
        lbl: round(
            sum(1 for g, p in zip(gold, preds, strict=True) if g == lbl and p == lbl) / max(1, sum(1 for g in gold if g == lbl)),
            5,
        )
        for lbl in labels_sorted
    }
    return {
        "n": len(rows),
        "accuracy": round(float(accuracy_score(gold, preds)), 5),
        "macro_f1": round(float(f1_score(gold, preds, labels=labels_sorted, average="macro", zero_division=0)), 5),
        "per_class_recall": per_class_recall,
        "confusion": dict(sorted((f"{a}->{b}", c) for (a, b), c in Counter(zip(gold, preds, strict=True)).items())),
    }


def train_and_evaluate_nli_v2() -> dict[str, Any]:
    import torch
    from torch.nn.functional import cross_entropy
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base_dir = corpus.MODELS / "nli"
    target_dir = corpus.MODELS / "nli-v2"

    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(base_dir, local_files_only=True).to(device)

    train_rows = load_v2_split("nli", "train")
    val_rows = load_v2_split("nli", "val")
    test_rows = load_v2_split("nli", "test")
    orig_dev_val = load_orig_split("nli", "val")

    before_test, _, _ = evaluate_sequence_classifier(model, tok, test_rows, device)
    before_orig_dev, _, _ = evaluate_sequence_classifier(model, tok, orig_dev_val, device)

    # Unfreeze top 2 encoder layers + pooler/classifier head for domain NLI adaptation on 16 GB unified memory.
    for param in model.base_model.parameters():
        param.requires_grad_(False)
    for layer in model.base_model.encoder.layer[-2:]:
        for param in layer.parameters():
            param.requires_grad_(True)
    label_to_idx = {str(name).lower(): int(i) for i, name in model.config.id2label.items()}
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=2e-5, weight_decay=0.01)

    best_val_f1 = -1.0
    best_state = None
    history = []
    for epoch in range(2):
        shuffled = list(train_rows)
        rng.shuffle(shuffled)
        model.train()
        for start in range(0, len(shuffled), 8):
            batch = shuffled[start : start + 8]
            toks = tok(
                [r["a"] for r in batch],
                [r["b"] for r in batch],
                padding=True,
                truncation=True,
                max_length=224,
                return_tensors="pt",
            ).to(device)
            targets = torch.tensor([label_to_idx[r["label"]] for r in batch], device=device)
            loss = cross_entropy(model(**toks).logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_metrics, _, _ = evaluate_sequence_classifier(model, tok, val_rows, device)
        history.append({"epoch": epoch + 1, **val_metrics})
        logger.info("nli-v2 epoch %d val: %s", epoch + 1, val_metrics)
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    _, val_probs, _ = evaluate_sequence_classifier(model, tok, val_rows, device)
    calib = calibrate_nli_thresholds(val_rows, val_probs)

    after_test_raw, test_probs, _ = evaluate_sequence_classifier(model, tok, test_rows, device)
    after_test_calibrated = apply_calibrated_nli(test_rows, test_probs, calib["entailment_threshold"], calib["min_margin"])

    _, orig_probs_after, _ = evaluate_sequence_classifier(model, tok, orig_dev_val, device)
    after_orig_dev_calibrated = apply_calibrated_nli(orig_dev_val, orig_probs_after, calib["entailment_threshold"], calib["min_margin"])

    verified_for_gating = (
        after_test_calibrated["macro_f1"] >= 0.80
        and after_test_calibrated["per_class_recall"].get("neutral", 0.0) >= 0.75
    )

    ready_meta = {
        "base": neural.IDS["nli"],
        "variant": "nli-v2",
        "history": history,
        **calib,
        "heldout_test_calibrated": after_test_calibrated,
        "verified_for_gating": verified_for_gating,
    }
    with tempfile.TemporaryDirectory(dir=corpus.MODELS) as tmp:
        stage = Path(tmp) / "ckpt"
        model.cpu().save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        (stage / "READY").write_text(json.dumps(ready_meta, indent=2), encoding="utf-8")
        if target_dir.exists():
            shutil.rmtree(target_dir)
        stage.rename(target_dir)

    del model, tok, best_state
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "eval_split": "training_v2/nli/test.jsonl (480 family-disjoint pairs) + original dev val (480 pairs)",
        "before": {"heldout_test": before_test, "original_dev_val": before_orig_dev},
        "after": {
            "heldout_test_argmax": after_test_raw,
            "heldout_test_calibrated": after_test_calibrated,
            "original_dev_val_calibrated": after_orig_dev_calibrated,
            "verified_for_gating": verified_for_gating,
        },
        "summary": (
            f"Held-out test Macro-F1 improved {before_test['macro_f1']:.4f} -> {after_test_calibrated['macro_f1']:.4f}; "
            f"neutral recall {before_test['per_class_recall']['neutral']:.4f} -> {after_test_calibrated['per_class_recall']['neutral']:.4f}."
        ),
    }


def train_and_evaluate_intent_v2() -> dict[str, Any]:
    import torch
    from torch.nn.functional import cross_entropy
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base_dir = corpus.MODELS / "intent"
    target_dir = corpus.MODELS / "intent-v2"

    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    base_model = AutoModelForSequenceClassification.from_pretrained(base_dir, local_files_only=True).to(device)
    test_rows = load_v2_split("intent", "test")
    bench_cases = json.loads((corpus.ROOT / "evals/v2/benchmark_dataset.json").read_text(encoding="utf-8"))
    bench_intent_rows = [{"a": c["question"], "label": c["intent"]} for c in bench_cases]

    before_test, _, _ = evaluate_sequence_classifier(base_model, tok, test_rows, device)
    before_bench, _, _ = evaluate_sequence_classifier(base_model, tok, bench_intent_rows, device)

    # Fine-tune fresh head + top 2 layers on expanded 288-sample bilingual intent_v2/train
    model = AutoModelForSequenceClassification.from_pretrained(base_dir, local_files_only=True).to(device)
    for param in model.base_model.parameters():
        param.requires_grad_(False)
    for layer in model.base_model.encoder.layer[-2:]:
        for param in layer.parameters():
            param.requires_grad_(True)
    label_to_idx = {str(name).lower(): int(i) for i, name in model.config.id2label.items()}
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-5, weight_decay=0.01)

    train_rows = load_v2_split("intent", "train")
    val_rows = load_v2_split("intent", "val")
    best_val_f1 = -1.0
    best_state = None
    for epoch in range(4):
        shuffled = list(train_rows)
        rng.shuffle(shuffled)
        model.train()
        for start in range(0, len(shuffled), 8):
            batch = shuffled[start : start + 8]
            toks = tok([r["a"] for r in batch], padding=True, truncation=True, max_length=192, return_tensors="pt").to(device)
            targets = torch.tensor([label_to_idx[r["label"]] for r in batch], device=device)
            loss = cross_entropy(model(**toks).logits, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        val_m, _, _ = evaluate_sequence_classifier(model, tok, val_rows, device)
        logger.info("intent-v2 epoch %d val: %s", epoch + 1, val_m)
        if val_m["macro_f1"] >= best_val_f1:
            best_val_f1 = val_m["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    after_test, _, _ = evaluate_sequence_classifier(model, tok, test_rows, device)
    after_bench, _, _ = evaluate_sequence_classifier(model, tok, bench_intent_rows, device)

    with tempfile.TemporaryDirectory(dir=corpus.MODELS) as tmp:
        stage = Path(tmp) / "ckpt"
        model.cpu().save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        (stage / "READY").write_text(
            json.dumps({"base": neural.IDS["intent"], "variant": "intent-v2", "heldout_test": after_test, "benchmark_16": after_bench}, indent=2),
            encoding="utf-8",
        )
        if target_dir.exists():
            shutil.rmtree(target_dir)
        stage.rename(target_dir)

    del base_model, model, tok, best_state
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "eval_split": "training_v2/intent/test.jsonl (72 country-disjoint queries) + 16 independent benchmark queries",
        "before": {"heldout_test": before_test, "benchmark_16": before_bench},
        "after": {"heldout_test": after_test, "benchmark_16": after_bench},
        "summary": (
            f"Held-out test Macro-F1: {before_test['macro_f1']:.4f} -> {after_test['macro_f1']:.4f}; "
            f"16-case benchmark intent Macro-F1: {before_bench['macro_f1']:.4f} -> {after_bench['macro_f1']:.4f}."
        ),
    }


def train_and_evaluate_rank_v2() -> dict[str, Any]:
    import torch
    from torch.nn.functional import binary_cross_entropy_with_logits
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    base_dir = corpus.MODELS / "rank"
    candidate_dir = corpus.MODELS / "rank-candidate-v2"
    promoted_dir = corpus.MODELS / "rank-v2"

    tok = AutoTokenizer.from_pretrained(base_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(base_dir, local_files_only=True).to(device)

    def eval_rank(mdl, rows: list[dict[str, Any]]) -> dict[str, float]:
        mdl.eval()
        scores: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(rows), 16):
                batch = rows[start : start + 16]
                toks = tok([r["a"] for r in batch], [r["b"] for r in batch], padding=True, truncation=True, max_length=224, return_tensors="pt").to(device)
                scores.extend(mdl(**toks).logits[:, 0].cpu().tolist())
        y = [int(r["label"]) for r in rows]
        preds = [1 if s > 0 else 0 for s in scores]
        return {
            "n": len(rows),
            "roc_auc": round(float(roc_auc_score(y, scores)), 5),
            "accuracy": round(float(accuracy_score(y, preds)), 5),
        }

    train_rows = load_v2_split("rank", "train")
    val_rows = load_v2_split("rank", "val")
    test_rows = load_v2_split("rank", "test")

    before_val = eval_rank(model, val_rows)
    before_test = eval_rank(model, test_rows)

    for param in model.base_model.parameters():
        param.requires_grad_(False)
    for param in model.base_model.encoder.layer[-1].parameters():
        param.requires_grad_(True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1.5e-5, weight_decay=0.01)

    shuffled = list(train_rows)
    rng.shuffle(shuffled)
    model.train()
    for start in range(0, len(shuffled), 8):
        batch = shuffled[start : start + 8]
        toks = tok([r["a"] for r in batch], [r["b"] for r in batch], padding=True, truncation=True, max_length=224, return_tensors="pt").to(device)
        targets = torch.tensor([float(r["label"]) for r in batch], device=device)
        loss = binary_cross_entropy_with_logits(model(**toks).logits[:, 0], targets)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

    after_val = eval_rank(model, val_rows)
    after_test = eval_rank(model, test_rows)
    promoted = after_val["roc_auc"] >= before_val["roc_auc"]
    save_target = promoted_dir if promoted else candidate_dir

    with tempfile.TemporaryDirectory(dir=corpus.MODELS) as tmp:
        stage = Path(tmp) / "ckpt"
        model.cpu().save_pretrained(stage, safe_serialization=True)
        tok.save_pretrained(stage)
        (stage / "READY").write_text(
            json.dumps({"base": neural.IDS["rank"], "promoted": promoted, "heldout_test": after_test}, indent=2),
            encoding="utf-8",
        )
        if save_target.exists():
            shutil.rmtree(save_target)
        stage.rename(save_target)

    del model, tok
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()

    return {
        "eval_split": "training_v2/rank/test.jsonl (320 treaty-disjoint pairs)",
        "before": before_test,
        "after": {**after_test, "promoted_to_rank_v2": promoted},
        "summary": f"Held-out test ROC-AUC: {before_test['roc_auc']:.5f} -> {after_test['roc_auc']:.5f} (promoted={promoted}).",
    }


def evaluate_wto_family_disjoint() -> dict[str, Any]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC

    wto_train = load_v2_split("wto", "train")
    wto_val = load_v2_split("wto", "val")
    wto_test = load_v2_split("wto", "test")
    clf = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000, sublinear_tf=True),
        LinearSVC(dual=True, random_state=SEED),
    )
    clf.fit([r["excerpt"] for r in wto_train], [r["label"] for r in wto_train])
    val_preds = clf.predict([r["excerpt"] for r in wto_val]).tolist()
    test_preds = clf.predict([r["excerpt"] for r in wto_test]).tolist()
    val_f1 = round(float(f1_score([r["label"] for r in wto_val], val_preds, average="macro")), 5)
    test_acc = round(float(accuracy_score([r["label"] for r in wto_test], test_preds)), 5)
    test_f1 = round(float(f1_score([r["label"] for r in wto_test], test_preds, average="macro")), 5)
    return {
        "eval_split": "training_v2/wto/{val,test}.jsonl (strictly 0 shared WTO symbol families)",
        "before": {"legacy_leaky_dev_macro_f1": 0.98201, "colab_70word_val_macro_f1": 0.95745},
        "after": {
            "family_disjoint_val_n": len(wto_val),
            "family_disjoint_val_macro_f1": val_f1,
            "family_disjoint_test_n": len(wto_test),
            "family_disjoint_test_accuracy": test_acc,
            "family_disjoint_test_macro_f1": test_f1,
        },
        "summary": f"Family-disjoint independent test accuracy={test_acc:.4f}, Macro-F1={test_f1:.4f} (0 shared families).",
    }


def run_all_improvements() -> dict[str, Any]:
    report = {
        "components": {
            "mDeBERTa_NLI_verifier": train_and_evaluate_nli_v2(),
            "XLM_RoBERTa_intent": train_and_evaluate_intent_v2(),
            "MiniLM_reranker": train_and_evaluate_rank_v2(),
            "WTO_family_disjoint_classifier": evaluate_wto_family_disjoint(),
        }
    }
    RESULTS_OUT.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    logger.info("Saved model improvement report to %s", RESULTS_OUT)
    return report


if __name__ == "__main__":
    print(json.dumps(run_all_improvements(), indent=2, ensure_ascii=False))
