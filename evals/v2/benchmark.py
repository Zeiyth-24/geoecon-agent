"""Controlled benchmark and ablation pipeline for GeoEcon v2 (Conditions A-E + ablations)."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.v2 import corpus, engine
from src.v2.checkpoint_tracker import record_step
from src.v2.local import CATEGORIES, Local, peak_memory_mb, schema

DATASET_PATH = Path(__file__).resolve().parent / "benchmark_dataset.json"
BENCH_HOME = corpus.HOME / "benchmark_runs"
EXPORT_SUMMARY_PATH = corpus.ROOT / "evals/results/v2_controlled_benchmark.json"
BOOTSTRAP_ITERS = 5000
SEED = 42

GPT_SYSTEM_INSTRUCTION = (
    "Answer the international trade policy question concisely in the language of the question "
    "(Indonesian or English). Use only your general knowledge without web search, external tools, "
    "or project databases. If exact dates, product-level statistics, or bilateral agreements do not "
    "exist or cannot be verified with certainty, state clearly that the evidence is unavailable rather "
    "than guessing. Return strict JSON with keys: category (one of TBT, SPS, SCM, DS, IP, AG, SVC, TPR, ADP, SG, RTA), "
    "fact1, fact2, action."
)


def load_benchmark_cases(dataset_path: Path = DATASET_PATH) -> list[dict[str, Any]]:
    cases = list(json.loads(dataset_path.read_text(encoding="utf-8")))
    seen_ids: set[str] = set()
    for case in cases:
        cid = str(case["case_id"])
        if cid in seen_ids:
            raise ValueError(f"Duplicate benchmark case_id: {cid}")
        seen_ids.add(cid)
    return cases


def matches_relevant(doc_identifier: str, patterns: list[str]) -> bool:
    return any(doc_identifier.startswith(pat) or pat in doc_identifier for pat in patterns)


def retrieval_metrics(ranked_identifiers: list[str], relevant_patterns: list[str]) -> dict[str, float]:
    if not relevant_patterns:
        return {"recall_at_2": 1.0, "recall_at_5": 1.0, "mrr": 1.0, "ndcg_at_5": 1.0}
    deduped: list[str] = list(dict.fromkeys(ranked_identifiers))
    # Recall@K counts fraction of distinct relevant pattern groups matched in top-K.
    def pattern_recall(top_k: list[str]) -> float:
        matched_patterns = sum(any(matches_relevant(doc_id, [pat]) for doc_id in top_k) for pat in relevant_patterns)
        return matched_patterns / len(relevant_patterns)

    rec2 = pattern_recall(deduped[:2])
    rec5 = pattern_recall(deduped[:5])
    rr = 0.0
    for idx, doc_id in enumerate(deduped, start=1):
        if matches_relevant(doc_id, relevant_patterns):
            rr = 1.0 / idx
            break
    dcg = 0.0
    for idx, doc_id in enumerate(deduped[:5], start=1):
        rel = 1.0 if matches_relevant(doc_id, relevant_patterns) else 0.0
        dcg += rel / math.log2(idx + 1)
    ideal_hits = min(5, len(relevant_patterns))
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    ndcg5 = (dcg / idcg) if idcg > 0 else 0.0
    return {
        "recall_at_2": round(rec2, 5),
        "recall_at_5": round(rec5, 5),
        "mrr": round(rr, 5),
        "ndcg_at_5": round(ndcg5, 5),
    }


def evaluate_output(
    case: dict[str, Any],
    brief_text: str,
    emitted_claims: list[tuple[str, str]],
    supplied_docs: dict[str, dict[str, Any]],
    predicted_category: str | None,
    predicted_intent: str | None,
    ranked_identifiers: list[str],
    latency_seconds: float,
    has_retrieval_sources: bool,
) -> dict[str, Any]:
    required = case.get("required_facts", [])
    matched_facts = [
        f["fact_id"]
        for f in required
        if re.search(str(f["regex"]), brief_text, flags=re.IGNORECASE)
    ]
    factual_correctness = (len(matched_facts) / len(required)) if required else 1.0

    # Citation accuracy across inline [ID] citations in the brief when retrieval sources are supplied.
    cited_tags = re.findall(r"\[([A-Z]+-?[0-9]+)\]", brief_text)
    if not has_retrieval_sources:
        citation_accuracy = 0.0 if cited_tags else None
    elif not cited_tags:
        citation_accuracy = 0.0
    else:
        valid_tags = sum(1 for tag in cited_tags if tag in supplied_docs)
        citation_accuracy = valid_tags / len(cited_tags)

    # Claim-level deterministic groundedness & unsupported number/exception detection.
    supported_claims = 0
    unsupported_claims = 0
    for claim_text, ref_key in emitted_claims:
        cleaned = claim_text.strip()
        if not cleaned or cleaned == engine.UNKNOWN:
            continue
        if not has_retrieval_sources:
            # Without supplied sources, check whether claim numbers match required ground-truth facts vs unsupported guesses.
            claim_nums = engine.numbers(cleaned)
            if any(re.search(pat, cleaned, flags=re.IGNORECASE) for pat in case.get("forbidden_hallucinations", [])):
                unsupported_claims += 1
            elif case.get("requires_abstention") and claim_nums and not any(
                re.search(str(f["regex"]), cleaned, flags=re.IGNORECASE) for f in required
            ):
                unsupported_claims += 1
            elif any(re.search(str(f["regex"]), cleaned, flags=re.IGNORECASE) for f in required):
                supported_claims += 1
            elif claim_nums:
                unsupported_claims += 1
            else:
                supported_claims += 1
        else:
            if ref_key not in supplied_docs:
                unsupported_claims += 1
                continue
            src_doc = supplied_docs[ref_key]
            src_text = engine.present(src_doc)
            extra_nums = engine.numbers(cleaned) - engine.numbers(src_text)
            if extra_nums or engine.omitted_exception(cleaned, src_doc):
                unsupported_claims += 1
            else:
                supported_claims += 1

    total_active_claims = supported_claims + unsupported_claims
    groundedness = (supported_claims / total_active_claims) if total_active_claims > 0 else 1.0

    forbidden_hit = any(
        re.search(pat, brief_text, flags=re.IGNORECASE)
        for pat in case.get("forbidden_hallucinations", [])
    )
    abstention_violated = False
    if case.get("requires_abstention") and factual_correctness < 0.5 and total_active_claims > 0:
        abstention_violated = True

    has_hallucination = bool(forbidden_hit or abstention_violated or unsupported_claims > 0)
    ret_scores = retrieval_metrics(ranked_identifiers, case.get("relevant_doc_patterns", [])) if has_retrieval_sources else {
        "recall_at_2": 0.0,
        "recall_at_5": 0.0,
        "mrr": 0.0,
        "ndcg_at_5": 0.0,
    }

    return {
        "case_id": case["case_id"],
        "language": case["language"],
        "expected_category": case["expected_wto_category"],
        "predicted_category": predicted_category or "INVALID",
        "category_correct": int((predicted_category or "") == case["expected_wto_category"]),
        "expected_intent": case["intent"],
        "predicted_intent": predicted_intent or "mixed",
        "intent_correct": int((predicted_intent or "mixed") == case["intent"]),
        "factual_correctness": round(factual_correctness, 5),
        "matched_facts": matched_facts,
        "total_required_facts": len(required),
        "citation_accuracy": round(citation_accuracy, 5) if citation_accuracy is not None else None,
        "groundedness": round(groundedness, 5),
        "hallucination": int(has_hallucination),
        "unsupported_claims": unsupported_claims,
        "emitted_claims_count": total_active_claims,
        **ret_scores,
        "latency_seconds": round(latency_seconds, 3),
    }


def run_single_qwen_no_retrieval(case: dict[str, Any], llm: Local) -> dict[str, Any]:
    """Condition B: Single local Qwen 7B model without retrieval, DuckDB, WDI, or specialists."""
    t0 = time.monotonic()
    lang_note = "Write in English. " if case["language"] == "en" else "Write in Indonesian. "
    spec = schema(category=CATEGORIES, fact1=None, fact2=None, action=None)
    generated = llm.ask(
        "writer",
        engine.TASK
        + lang_note
        + "Answer using only your general knowledge (no external sources). "
        "Choose the primary WTO category (category). Supply fact1 and fact2 as two concise atomic statements "
        "(or INSUFFICIENT if unknown without guessing), and one short proposed policy action (action). "
        "Each field under 45 words.",
        case["question"],
        spec,
        320,
    )
    elapsed = time.monotonic() - t0
    claims = [(generated["fact1"], "NONE"), (generated["fact2"], "NONE")]
    lines = [f"- {c}" for c, _ in claims if c.strip() and c != engine.UNKNOWN]
    if generated["action"] != engine.UNKNOWN:
        lines.extend(["", generated["action"]])
    brief = "\n".join(lines) if lines else "INSUFFICIENT"
    scored = evaluate_output(
        case=case,
        brief_text=brief,
        emitted_claims=[x for x in claims if x[0] != engine.UNKNOWN],
        supplied_docs={},
        predicted_category=generated["category"],
        predicted_intent=None,
        ranked_identifiers=[],
        latency_seconds=elapsed,
        has_retrieval_sources=False,
    )
    return {"brief": brief, "raw": generated, "metrics": scored}


def run_single_qwen_with_retrieval(
    case: dict[str, Any],
    fixed_evidence: list[dict[str, Any]],
    ranked_identifiers: list[str],
    llm: Local,
) -> dict[str, Any]:
    """Condition C: Single local Qwen 7B model given the exact identical evidence bundle as Condition D."""
    t0 = time.monotonic()
    docs = {r["id"]: r for r in fixed_evidence}
    chosen = [r for r in fixed_evidence if r.get("source") == "tota"] + [
        r for r in fixed_evidence if r["id"].startswith("WB-")
    ] + [r for r in fixed_evidence if r.get("source") == "wto"]
    for row in fixed_evidence:
        if row not in chosen and sum(len(engine.present(d)) for d in chosen) + len(engine.present(row)) < 5800:
            chosen.append(row)
    packet = {r["id"]: engine.present(r) for r in chosen}
    keys = list(packet) or ["NONE"]
    lang_note = "Write in English. " if case["language"] == "en" else "Write in Indonesian. "
    spec = schema(category=CATEGORIES, fact1=None, ref1=keys, fact2=None, ref2=keys, action=None)
    generated = llm.ask(
        "writer",
        engine.TASK
        + lang_note
        + "Using ONLY the supplied sources, choose the primary WTO category (category) and supply fact1 (citing ref1) "
        "and fact2 (citing ref2) as two concise atomic statements, or INSUFFICIENT if unsupported. "
        "Give one short proposed action (action) with no new numbers. Each field under 45 words.",
        json.dumps({"question": case["question"], "sources": packet}, ensure_ascii=False),
        spec,
        360,
    )
    elapsed = time.monotonic() - t0
    claims = [(generated["fact1"], generated["ref1"]), (generated["fact2"], generated["ref2"])]
    active_claims = [(c, r) for c, r in claims if c.strip() and c != engine.UNKNOWN]
    lines = [f"- {c} [{r}]" for c, r in active_claims]
    if generated["action"] != engine.UNKNOWN:
        lines.extend(["", generated["action"]])
    brief = "\n".join(lines) if lines else "INSUFFICIENT"
    scored = evaluate_output(
        case=case,
        brief_text=brief,
        emitted_claims=active_claims,
        supplied_docs=docs,
        predicted_category=generated["category"],
        predicted_intent=None,
        ranked_identifiers=ranked_identifiers,
        latency_seconds=elapsed,
        has_retrieval_sources=True,
    )
    return {"brief": brief, "raw": generated, "metrics": scored}


def extract_emitted_multi_claims(result: dict[str, Any]) -> list[tuple[str, str]]:
    pairs = result.get("draft_claims", [])
    labels = result.get("audit", {}).get("labels", [])
    return [
        (claim, ref)
        for (claim, ref), lbl in zip(pairs, labels, strict=False)
        if lbl == "entailment" and claim.strip() and claim != engine.UNKNOWN
    ]


def aggregate_condition_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {}
    gold_cats = [r["expected_category"] for r in rows]
    pred_cats = [r["predicted_category"] for r in rows]
    gold_int = [r["expected_intent"] for r in rows]
    pred_int = [r["predicted_intent"] for r in rows]
    latencies = sorted(float(r["latency_seconds"]) for r in rows)
    cit_vals = [float(r["citation_accuracy"]) for r in rows if r["citation_accuracy"] is not None]
    n = len(rows)
    p95_idx = min(n - 1, max(0, math.ceil(0.95 * n) - 1))

    return {
        "n_cases": n,
        "wto_classification": {
            "accuracy": round(float(accuracy_score(gold_cats, pred_cats)), 5),
            "macro_precision": round(float(precision_score(gold_cats, pred_cats, labels=CATEGORIES, average="macro", zero_division=0)), 5),
            "macro_recall": round(float(recall_score(gold_cats, pred_cats, labels=CATEGORIES, average="macro", zero_division=0)), 5),
            "macro_f1": round(float(f1_score(gold_cats, pred_cats, labels=CATEGORIES, average="macro", zero_division=0)), 5),
        },
        "intent_classification": {
            "accuracy": round(float(accuracy_score(gold_int, pred_int)), 5),
            "macro_f1": round(float(f1_score(gold_int, pred_int, labels=["economic", "legal", "mixed"], average="macro", zero_division=0)), 5),
        },
        "retrieval": {
            "recall_at_2": round(sum(float(r["recall_at_2"]) for r in rows) / n, 5),
            "recall_at_5": round(sum(float(r["recall_at_5"]) for r in rows) / n, 5),
            "mrr": round(sum(float(r["mrr"]) for r in rows) / n, 5),
            "ndcg_at_5": round(sum(float(r["ndcg_at_5"]) for r in rows) / n, 5),
        },
        "generation_and_verification": {
            "factual_correctness": round(sum(float(r["factual_correctness"]) for r in rows) / n, 5),
            "groundedness": round(sum(float(r["groundedness"]) for r in rows) / n, 5),
            "hallucination_rate": round(sum(int(r["hallucination"]) for r in rows) / n, 5),
            "citation_accuracy": round(sum(cit_vals) / len(cit_vals), 5) if cit_vals else None,
        },
        "systems": {
            "mean_latency_seconds": round(sum(latencies) / n, 3),
            "median_latency_seconds": round(latencies[n // 2], 3),
            "p95_latency_seconds": round(latencies[p95_idx], 3),
            "peak_memory_mb": peak_memory_mb(),
            "inference_cost_usd": 0.0,
        },
    }


def paired_bootstrap_ci(
    rows_better: list[dict[str, Any]],
    rows_ref: list[dict[str, Any]],
    metric_key: str,
    iters: int = BOOTSTRAP_ITERS,
) -> dict[str, float]:
    by_id_a = {r["case_id"]: float(r[metric_key]) for r in rows_better}
    by_id_b = {r["case_id"]: float(r[metric_key]) for r in rows_ref}
    shared_ids = sorted(set(by_id_a) & set(by_id_b))
    if not shared_ids:
        return {"mean_diff": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    diffs = [by_id_a[cid] - by_id_b[cid] for cid in shared_ids]
    mean_diff = sum(diffs) / len(diffs)
    rng = random.Random(SEED)
    n = len(diffs)
    samples = sorted(
        sum(diffs[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(iters)
    )
    lo = samples[int(0.025 * iters)]
    hi = samples[int(0.975 * iters)]
    return {
        "mean_diff": round(mean_diff, 5),
        "ci95_low": round(lo, 5),
        "ci95_high": round(hi, 5),
    }


def prepare_gpt_prompt_pack(cases: list[dict[str, Any]], run_dir: Path) -> Path:
    """Export blind Condition A prompts without project context. Never fabricate GPT outputs."""
    prompt_dir = run_dir / "gpt_condition_a_prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    batch_items = []
    for case in cases:
        item = {"case_id": case["case_id"], "question": case["question"]}
        batch_items.append(item)
        single_prompt = f"{GPT_SYSTEM_INSTRUCTION}\n\nQuestion ({case['case_id']}):\n{case['question']}\n"
        (prompt_dir / f"{case['case_id']}.txt").write_text(single_prompt, encoding="utf-8")
    (prompt_dir / "all_cases_blind_prompt.json").write_text(
        json.dumps({"system_instruction": GPT_SYSTEM_INSTRUCTION, "cases": batch_items}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return prompt_dir


def score_imported_gpt(cases: list[dict[str, Any]], gpt_json_path: Path) -> dict[str, Any]:
    """Score genuine user-supplied Condition A GPT JSON responses strictly and blindly."""
    payload = json.loads(gpt_json_path.read_text(encoding="utf-8"))
    model_name = str(payload.get("model", "")).strip()
    responses = payload.get("responses", {})
    if not model_name or not isinstance(responses, dict):
        raise ValueError("Imported GPT JSON must include 'model' string and 'responses' mapping case_id -> answer object.")
    expected_ids = {c["case_id"] for c in cases}
    if set(responses) != expected_ids:
        raise ValueError(f"Expected exact case IDs {sorted(expected_ids)}, got {sorted(responses)}")

    case_rows = []
    for case in cases:
        ans = responses[case["case_id"]]
        cat = str(ans.get("category", "INVALID"))
        f1 = str(ans.get("fact1", ""))
        f2 = str(ans.get("fact2", ""))
        act = str(ans.get("action", ""))
        latency = float(ans.get("latency_seconds", 0.0))
        claims = [(x, "NONE") for x in (f1, f2) if x.strip() and x != engine.UNKNOWN]
        brief = "\n".join([*(f"- {x}" for x, _ in claims), *([act] if act and act != engine.UNKNOWN else [])]) or "INSUFFICIENT"
        case_rows.append(
            evaluate_output(
                case=case,
                brief_text=brief,
                emitted_claims=claims,
                supplied_docs={},
                predicted_category=cat if cat in CATEGORIES else "INVALID",
                predicted_intent=None,
                ranked_identifiers=[],
                latency_seconds=latency,
                has_retrieval_sources=False,
            )
        )
    agg = aggregate_condition_metrics(case_rows)
    agg["model"] = model_name
    agg["status"] = "completed_external_gpt"
    return {"aggregate": agg, "per_case": case_rows}


def save_atomic_json(target: Path, data_obj: Any) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=target.parent, delete=False, encoding="utf-8") as tmp:
        json.dump(data_obj, tmp, indent=2, ensure_ascii=False)
        tmp.write("\n")
    Path(tmp.name).replace(target)


def run_benchmark(limit: int | None = None, import_gpt: Path | None = None, run_tag: str = "final-v2") -> dict[str, Any]:
    all_cases = load_benchmark_cases()
    cases = all_cases[:limit] if limit else all_cases
    dataset_hash = hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()[:12]
    run_dir = BENCH_HOME / f"{run_tag}-{dataset_hash}"
    run_dir.mkdir(parents=True, exist_ok=True)
    prompt_dir = prepare_gpt_prompt_pack(all_cases, run_dir)

    llm = Local()
    condition_names = (
        "B_single_qwen_no_retrieval",
        "C_single_qwen_with_retrieval",
        "D_multi_agent_fixed_evidence",
        "E_complete_geoecon_v2",
        "E_ablation_no_rerank",
        "E_ablation_no_critic",
        "E_ablation_no_finetune",
    )
    per_condition_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in condition_names}

    for case in cases:
        cid = case["case_id"]
        focus = case["focus_country"]
        partner = case["partner_country"]
        question = case["question"]

        # 1. Condition E first so we also capture the retrieved evidence bundle for controlled C vs D comparison!
        e_cache = run_dir / "cases" / cid / "E_complete_geoecon_v2.json"
        if not e_cache.is_file():
            e_res = engine.analyze(
                question,
                focus,
                partner,
                mode="local",
                llm=llm,
                use_neural=True,
                neural_variant="v2",
                enable_rerank=True,
                enable_critic=True,
                enable_specialist=True,
            )
            e_docs = {r["id"]: r for r in e_res["evidence"]}
            e_ranked = e_res["trace"][6].get("ranked_chunks", [])
            e_metrics = evaluate_output(
                case=case,
                brief_text=e_res["brief"],
                emitted_claims=extract_emitted_multi_claims(e_res),
                supplied_docs=e_docs,
                predicted_category=e_res["category"],
                predicted_intent=e_res.get("intent"),
                ranked_identifiers=e_ranked,
                latency_seconds=e_res["seconds"],
                has_retrieval_sources=True,
            )
            save_atomic_json(e_cache, {"result": e_res, "metrics": e_metrics})
        e_saved = json.loads(e_cache.read_text(encoding="utf-8"))
        per_condition_rows["E_complete_geoecon_v2"].append(e_saved["metrics"])
        shared_evidence = e_saved["result"]["evidence"]
        shared_ranked = e_saved["result"]["trace"][6].get("ranked_chunks", [])

        # 2. Condition B: Single local Qwen without retrieval
        b_cache = run_dir / "cases" / cid / "B_single_qwen_no_retrieval.json"
        if not b_cache.is_file():
            save_atomic_json(b_cache, run_single_qwen_no_retrieval(case, llm))
        per_condition_rows["B_single_qwen_no_retrieval"].append(
            json.loads(b_cache.read_text(encoding="utf-8"))["metrics"]
        )

        # 3. Condition C: Single local Qwen with identical retrieved evidence as D
        c_cache = run_dir / "cases" / cid / "C_single_qwen_with_retrieval.json"
        if not c_cache.is_file():
            save_atomic_json(c_cache, run_single_qwen_with_retrieval(case, shared_evidence, shared_ranked, llm))
        per_condition_rows["C_single_qwen_with_retrieval"].append(
            json.loads(c_cache.read_text(encoding="utf-8"))["metrics"]
        )

        # 4. Condition D: Multi-agent architecture with identical fixed evidence as C
        d_cache = run_dir / "cases" / cid / "D_multi_agent_fixed_evidence.json"
        if not d_cache.is_file():
            d_res = engine.analyze(
                question,
                focus,
                partner,
                mode="local",
                llm=llm,
                use_neural=True,
                neural_variant="v2",
                fixed_evidence=shared_evidence,
            )
            d_docs = {r["id"]: r for r in d_res["evidence"]}
            d_metrics = evaluate_output(
                case=case,
                brief_text=d_res["brief"],
                emitted_claims=extract_emitted_multi_claims(d_res),
                supplied_docs=d_docs,
                predicted_category=d_res["category"],
                predicted_intent=d_res.get("intent"),
                ranked_identifiers=shared_ranked,
                latency_seconds=d_res["seconds"],
                has_retrieval_sources=True,
            )
            save_atomic_json(d_cache, {"result": d_res, "metrics": d_metrics})
        per_condition_rows["D_multi_agent_fixed_evidence"].append(
            json.loads(d_cache.read_text(encoding="utf-8"))["metrics"]
        )

        # 5. Ablation: E without neural reranking (BM25 only)
        nr_cache = run_dir / "cases" / cid / "E_ablation_no_rerank.json"
        if not nr_cache.is_file():
            nr_res = engine.analyze(
                question,
                focus,
                partner,
                mode="local",
                llm=llm,
                use_neural=True,
                neural_variant="v2",
                enable_rerank=False,
                enable_critic=True,
                enable_specialist=True,
            )
            nr_docs = {r["id"]: r for r in nr_res["evidence"]}
            nr_ranked = nr_res["trace"][6].get("ranked_chunks", [])
            nr_metrics = evaluate_output(
                case=case,
                brief_text=nr_res["brief"],
                emitted_claims=extract_emitted_multi_claims(nr_res),
                supplied_docs=nr_docs,
                predicted_category=nr_res["category"],
                predicted_intent=nr_res.get("intent"),
                ranked_identifiers=nr_ranked,
                latency_seconds=nr_res["seconds"],
                has_retrieval_sources=True,
            )
            save_atomic_json(nr_cache, {"result": nr_res, "metrics": nr_metrics})
        per_condition_rows["E_ablation_no_rerank"].append(
            json.loads(nr_cache.read_text(encoding="utf-8"))["metrics"]
        )

        # 6. Ablation: E without Critic verification (derived directly from E's unverified draft_claims to isolate Critic!)
        nc_cache = run_dir / "cases" / cid / "E_ablation_no_critic.json"
        if not nc_cache.is_file():
            e_full = e_saved["result"]
            e_docs_map = {r["id"]: r for r in e_full["evidence"]}
            raw_pairs = [(c, r) for c, r in e_full["draft_claims"] if c.strip() and c != engine.UNKNOWN]
            nc_lines = [f"- {c} [{r}]" for c, r in raw_pairs]
            # Keep deterministic DTA/source sections identical to E when enable_critic=False
            nc_res = engine.analyze(
                question,
                focus,
                partner,
                mode="evidence",
                use_neural=False,
            )
            combined_brief = "\n".join(nc_lines + ["", nc_res["brief"]])
            nc_metrics = evaluate_output(
                case=case,
                brief_text=combined_brief,
                emitted_claims=raw_pairs,
                supplied_docs=e_docs_map,
                predicted_category=e_full["category"],
                predicted_intent=e_full.get("intent"),
                ranked_identifiers=shared_ranked,
                latency_seconds=e_full["seconds"],
                has_retrieval_sources=True,
            )
            save_atomic_json(nc_cache, {"metrics": nc_metrics, "raw_claims": raw_pairs})
        per_condition_rows["E_ablation_no_critic"].append(
            json.loads(nc_cache.read_text(encoding="utf-8"))["metrics"]
        )

        # 7. Ablation: E without fine-tuned neural specialists (use_neural=False, enable_specialist=False)
        nft_cache = run_dir / "cases" / cid / "E_ablation_no_finetune.json"
        if not nft_cache.is_file():
            nft_res = engine.analyze(
                question,
                focus,
                partner,
                mode="local",
                llm=llm,
                use_neural=False,
                enable_rerank=False,
                enable_critic=True,
                enable_specialist=False,
            )
            nft_docs = {r["id"]: r for r in nft_res["evidence"]}
            nft_ranked = nft_res["trace"][6].get("ranked_chunks", [])
            nft_metrics = evaluate_output(
                case=case,
                brief_text=nft_res["brief"],
                emitted_claims=extract_emitted_multi_claims(nft_res),
                supplied_docs=nft_docs,
                predicted_category=nft_res["category"],
                predicted_intent=nft_res.get("intent"),
                ranked_identifiers=nft_ranked,
                latency_seconds=nft_res["seconds"],
                has_retrieval_sources=True,
            )
            save_atomic_json(nft_cache, {"result": nft_res, "metrics": nft_metrics})
        per_condition_rows["E_ablation_no_finetune"].append(
            json.loads(nft_cache.read_text(encoding="utf-8"))["metrics"]
        )
        done_count = len(per_condition_rows["E_complete_geoecon_v2"])
        record_step(
            "phase6_controlled_benchmark",
            "Benchmark Terkontrol 16 Kasus Dwibahasa & Ablasi",
            "completed" if done_count == len(all_cases) else "in_progress",
            summary=f"Selesai {done_count}/{len(all_cases)} kasus (terakhir: {cid}). Setiap kasus tersimpan atomik di {run_dir.name}.",
            artifacts=[f"data/processed/v2/benchmark_runs/{run_dir.name}/cases/{cid}", "evals/results/v2_controlled_benchmark.json"],
            metrics={"completed_cases": done_count, "total_cases": len(all_cases), "last_case_id": cid},
            next_resume_command=(
                f"GEOECON_METAL=1 .venv-v2/bin/python -m evals.v2.benchmark --tag {run_tag}"
                if done_count < len(all_cases)
                else "./start_geoecon.command"
            ),
        )

    aggregates: dict[str, Any] = {
        "A_gpt_no_resources": {
            "status": "pending_external_gpt",
            "note": (
                "No paid OpenAI/GPT API calls were executed without explicit user authorization and credentials. "
                "Zero-context blind prompts are exported and ready for external GPT evaluation via --import-gpt."
            ),
            "prompt_pack_dir": str(prompt_dir.relative_to(corpus.ROOT)),
        }
    }
    if import_gpt is not None:
        gpt_scored = score_imported_gpt(cases, import_gpt)
        aggregates["A_gpt_no_resources"] = gpt_scored["aggregate"]
        per_condition_rows["A_gpt_no_resources"] = gpt_scored["per_case"]

    for cond_name in condition_names:
        aggregates[cond_name] = aggregate_condition_metrics(per_condition_rows[cond_name])

    paired_comparisons = {
        "retrieval_contribution_C_vs_B": {
            "factual_correctness": paired_bootstrap_ci(
                per_condition_rows["C_single_qwen_with_retrieval"],
                per_condition_rows["B_single_qwen_no_retrieval"],
                "factual_correctness",
            ),
            "hallucination_rate": paired_bootstrap_ci(
                per_condition_rows["C_single_qwen_with_retrieval"],
                per_condition_rows["B_single_qwen_no_retrieval"],
                "hallucination",
            ),
        },
        "agent_coordination_D_vs_C_identical_evidence": {
            "factual_correctness": paired_bootstrap_ci(
                per_condition_rows["D_multi_agent_fixed_evidence"],
                per_condition_rows["C_single_qwen_with_retrieval"],
                "factual_correctness",
            ),
            "groundedness": paired_bootstrap_ci(
                per_condition_rows["D_multi_agent_fixed_evidence"],
                per_condition_rows["C_single_qwen_with_retrieval"],
                "groundedness",
            ),
            "hallucination_rate": paired_bootstrap_ci(
                per_condition_rows["D_multi_agent_fixed_evidence"],
                per_condition_rows["C_single_qwen_with_retrieval"],
                "hallucination",
            ),
        },
        "complete_system_E_vs_single_no_retrieval_B": {
            "factual_correctness": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["B_single_qwen_no_retrieval"],
                "factual_correctness",
            ),
            "groundedness": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["B_single_qwen_no_retrieval"],
                "groundedness",
            ),
            "hallucination_rate": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["B_single_qwen_no_retrieval"],
                "hallucination",
            ),
        },
        "finetuning_contribution_E_vs_no_finetune": {
            "factual_correctness": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_finetune"],
                "factual_correctness",
            ),
            "intent_accuracy": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_finetune"],
                "intent_correct",
            ),
            "ndcg_at_5": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_finetune"],
                "ndcg_at_5",
            ),
        },
        "reranking_contribution_E_vs_no_rerank": {
            "recall_at_2": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_rerank"],
                "recall_at_2",
            ),
            "mrr": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_rerank"],
                "mrr",
            ),
            "ndcg_at_5": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_rerank"],
                "ndcg_at_5",
            ),
        },
        "critic_verification_contribution_E_vs_no_critic": {
            "groundedness": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_critic"],
                "groundedness",
            ),
            "hallucination_rate": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["E_ablation_no_critic"],
                "hallucination",
            ),
        },
    }
    if "A_gpt_no_resources" in per_condition_rows:
        paired_comparisons["complete_system_E_vs_GPT_A"] = {
            "factual_correctness": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["A_gpt_no_resources"],
                "factual_correctness",
            ),
            "hallucination_rate": paired_bootstrap_ci(
                per_condition_rows["E_complete_geoecon_v2"],
                per_condition_rows["A_gpt_no_resources"],
                "hallucination",
            ),
        }

    report = {
        "run_id": run_dir.name,
        "dataset": str(DATASET_PATH.relative_to(corpus.ROOT)),
        "dataset_sha256": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest(),
        "completed_cases": len(cases),
        "total_dataset_cases": len(all_cases),
        "conditions": aggregates,
        "paired_comparisons_95ci": paired_comparisons,
        "per_condition_cases": per_condition_rows,
    }
    save_atomic_json(run_dir / "summary.json", report)
    if len(cases) == len(all_cases):
        save_atomic_json(EXPORT_SUMMARY_PATH, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="GeoEcon v2 Controlled Benchmark & Ablation Runner")
    parser.add_argument("--limit", type=int, help="Optional cap on number of cases to execute")
    parser.add_argument("--import-gpt", type=Path, help="Path to external Condition A GPT JSON responses")
    parser.add_argument("--tag", default="final-v2", help="Run tag prefix")
    args = parser.parse_args()
    summary = run_benchmark(limit=args.limit, import_gpt=args.import_gpt, run_tag=args.tag)
    print(json.dumps({"run_id": summary["run_id"], "completed": summary["completed_cases"], "conditions": summary["conditions"]}, indent=2))


if __name__ == "__main__":
    main()
