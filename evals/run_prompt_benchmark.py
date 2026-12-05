from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier.lora_classifier import WTO_TAXONOMY, LoRAPolicyClassifier
from src.config import get_settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("prompt_benchmark")

VALID_LABELS = list(WTO_TAXONOMY.keys())


def _load_stratified_test_samples(
    test_path: Path,
    per_class: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    by_class: dict[str, list[dict[str, Any]]] = {label: [] for label in VALID_LABELS}
    with test_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            label = str(item.get("label", ""))
            if label in by_class:
                by_class[label].append(item)

    rng = random.Random(seed)
    sampled: list[dict[str, Any]] = []
    for label in VALID_LABELS:
        pool = list(by_class[label])
        rng.shuffle(pool)
        sampled.extend(pool[:per_class])
    return sampled


def _extract_excerpt(user_message: str) -> str:
    marker = "Excerpt:\n"
    if marker in user_message:
        return user_message.split(marker, 1)[1].strip()
    return user_message.strip()


def run_benchmark(per_class: int = 3, seed: int = 42) -> dict[str, Any]:
    settings = get_settings()
    test_path = settings.project_root / "data" / "processed" / "lora" / "test.jsonl"
    samples = _load_stratified_test_samples(test_path, per_class=per_class, seed=seed)
    logger.info("Loaded %d stratified test samples (%d per class)", len(samples), per_class)

    classifier = LoRAPolicyClassifier(settings=settings)
    approaches = ("base_zero_shot", "base_few_shot", "base_cot", "finetuned_lora")

    predictions_by_approach: dict[str, list[dict[str, Any]]] = {name: [] for name in approaches}

    for idx, sample in enumerate(samples, start=1):
        gold_label = str(sample["label"])
        excerpt = _extract_excerpt(str(sample["messages"][1]["content"]))

        zero_res = classifier.classify_with_base_prompt(excerpt, strategy="zero_shot")
        few_res = classifier.classify_with_base_prompt(excerpt, strategy="few_shot")
        cot_res = classifier.classify_with_base_prompt(excerpt, strategy="cot")
        lora_res = classifier.classify(excerpt)

        for name, outcome in (
            ("base_zero_shot", zero_res),
            ("base_few_shot", few_res),
            ("base_cot", cot_res),
            ("finetuned_lora", lora_res),
        ):
            predictions_by_approach[name].append(
                {
                    "file_id": sample["file_id"],
                    "gold": gold_label,
                    "pred": outcome.policy_category,
                    "json_valid": outcome.json_valid,
                    "latency_ms": outcome.latency_ms,
                    "backend": outcome.backend,
                    "model": outcome.model,
                    "excerpt_preview": excerpt[:220],
                }
            )

        if idx % 11 == 0 or idx == len(samples):
            logger.info("Evaluated %d/%d samples across all 4 approaches", idx, len(samples))

    summary_rows: list[dict[str, Any]] = []
    for name in approaches:
        records = predictions_by_approach[name]
        golds = [r["gold"] for r in records]
        preds = [r["pred"] for r in records]
        acc = accuracy_score(golds, preds)
        macro_f1 = f1_score(golds, preds, labels=VALID_LABELS, average="macro", zero_division=0)
        json_validity = sum(1 for r in records if r["json_valid"]) / max(1, len(records))
        avg_latency = sum(r["latency_ms"] for r in records) / max(1, len(records))

        per_class_f1_vals = f1_score(
            golds, preds, labels=VALID_LABELS, average=None, zero_division=0
        )
        per_class_f1 = {
            lbl: round(float(score), 4) for lbl, score in zip(VALID_LABELS, per_class_f1_vals)
        }

        summary_rows.append(
            {
                "approach": name,
                "model": records[0]["model"] if records else "",
                "num_samples": len(records),
                "accuracy": round(float(acc), 4),
                "macro_f1": round(float(macro_f1), 4),
                "json_schema_validity": round(float(json_validity), 4),
                "avg_latency_ms": round(float(avg_latency), 2),
                "per_class_f1": per_class_f1,
            }
        )

    qualitative_cases: list[dict[str, Any]] = []
    for i, sample in enumerate(samples):
        zero_rec = predictions_by_approach["base_zero_shot"][i]
        cot_rec = predictions_by_approach["base_cot"][i]
        lora_rec = predictions_by_approach["finetuned_lora"][i]
        if lora_rec["pred"] == lora_rec["gold"] and zero_rec["pred"] != zero_rec["gold"]:
            qualitative_cases.append(
                {
                    "file_id": sample["file_id"],
                    "gold": lora_rec["gold"],
                    "base_zero_shot_pred": zero_rec["pred"],
                    "base_cot_pred": cot_rec["pred"],
                    "finetuned_lora_pred": lora_rec["pred"],
                    "excerpt_preview": lora_rec["excerpt_preview"],
                }
            )
        if len(qualitative_cases) >= 5:
            break

    output_payload = {
        "per_class_samples": per_class,
        "total_samples": len(samples),
        "seed": seed,
        "approaches": summary_rows,
        "qualitative_cases": qualitative_cases,
    }
    output_path = settings.project_root / "evals" / "results" / "prompt_vs_lora_benchmark.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved prompt vs LoRA benchmark to %s", output_path)
    return output_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Base Prompts vs Fine-Tuned LoRA")
    parser.add_argument("--per-class", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    payload = run_benchmark(per_class=args.per_class, seed=args.seed)
    for row in payload["approaches"]:
        logger.info(
            "%-16s | acc=%.4f | macro_f1=%.4f | json=%.4f | latency=%.1f ms",
            row["approach"],
            row["accuracy"],
            row["macro_f1"],
            row["json_schema_validity"],
            row["avg_latency_ms"],
        )


if __name__ == "__main__":
    main()
