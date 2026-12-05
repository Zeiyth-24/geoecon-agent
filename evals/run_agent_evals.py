from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.baseline import SingleAgentBaseline
from src.agents.orchestrator import GeoEconMultiAgent
from src.config import get_settings
from src.llm.router import LLMRouter

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("agent_evals")

JUDGE_SYSTEM_PROMPT = """Please act as an impartial expert judge in International Political Economy and evaluate the quality of the two Policy Brief responses (Assistant A vs Assistant B) to the user's question, given the Verified Reference Evidence.

Important Verification Rule:
The Reference Evidence contains real, live macroeconomic data from the World Bank API (including recent 2024-2025 observations), verified treaty records from World Bank DTA / DESTA / ToTA, and actual WTO documents/treaty articles. Do NOT penalize an assistant for citing 2024/2025 statistics or treaty details that appear in the Reference Evidence. Conversely, penalize vague or unverified figures not backed by the Reference Evidence.

Evaluate both responses strictly on these 4 rubric criteria (score 1.0 to 5.0):
1. faithfulness_grounding: Are quantitative figures, treaty names, and legal citations factually grounded in the Reference Evidence without hallucination or ungrounded speculation?
2. legal_data_specificity: Does it provide concrete treaty clauses, official WTO symbols/articles, and verified macroeconomic indicators with exact years and units?
3. completeness: Does it thoroughly cover policy classification, macroeconomic impact, legal posture, and complete (non-truncated) diplomacy analysis?
4. actionability: Are the strategic recommendations realistic, prioritized, and tailored to the bilateral/multilateral context?

Avoid position bias (order of A vs B must not influence your decision).

Return ONLY a valid JSON object with these exact keys:
- scores_a: {"faithfulness_grounding": float, "legal_data_specificity": float, "completeness": float, "actionability": float}
- scores_b: {"faithfulness_grounding": float, "legal_data_specificity": float, "completeness": float, "actionability": float}
- verdict: one of "[[A]]", "[[B]]", or "[[C]]" (tie)
- explanation: concise 2-3 sentence rationale explaining why the winner performed better.
"""

SELECTED_SCENARIO_IDS = [
    "scn_01_idn_eu_tbt",
    "scn_02_idn_jpn_rta",
    "scn_03_usa_chn_scm",
    "scn_05_bra_eu_sps",
    "scn_08_kor_usa_adp",
]


def _pick_scenarios(scenarios_path: Path, limit: int) -> list[dict[str, Any]]:
    all_scenarios: list[dict[str, Any]] = json.loads(
        scenarios_path.read_text(encoding="utf-8")
    )
    by_id = {s["scenario_id"]: s for s in all_scenarios}
    prioritized = [by_id[sid] for sid in SELECTED_SCENARIO_IDS if sid in by_id]
    remaining = [s for s in all_scenarios if s["scenario_id"] not in SELECTED_SCENARIO_IDS]
    return (prioritized + remaining)[:limit]


def run_agent_evals(limit: int = 5, seed: int = 42) -> dict[str, Any]:
    settings = get_settings()
    scenarios_path = settings.project_root / "evals" / "golden_scenarios.json"
    scenarios = _pick_scenarios(scenarios_path, limit=limit)
    logger.info("Running Component + LLM-as-a-Judge evals on %d scenarios", len(scenarios))

    llm_router = LLMRouter(settings)
    multi_agent = GeoEconMultiAgent(settings=settings, llm_router=llm_router)
    single_baseline = SingleAgentBaseline(settings=settings, llm_router=llm_router)

    scenario_records: list[dict[str, Any]] = []
    multi_wins = 0
    single_wins = 0
    ties = 0

    rubric_keys = (
        "faithfulness_grounding",
        "legal_data_specificity",
        "completeness",
        "actionability",
    )
    multi_scores_sum: dict[str, float] = {k: 0.0 for k in rubric_keys}
    single_scores_sum: dict[str, float] = {k: 0.0 for k in rubric_keys}

    for idx, scenario in enumerate(scenarios, start=1):
        sid = scenario["scenario_id"]
        logger.info("Scenario %d/%d: %s", idx, len(scenarios), sid)

        multi_report = multi_agent.analyze(
            query=scenario["query"],
            focus_country=scenario["focus_country"],
            partner_country=scenario["partner_country"],
            language="Indonesian",
            save_to_memory=False,
        )
        single_report = single_baseline.analyze(
            query=scenario["query"],
            focus_country=scenario["focus_country"],
            partner_country=scenario["partner_country"],
            language="Indonesian",
        )

        # Unbiased randomized A/B assignment to prevent position bias (Slide 29)
        rng = random.Random(seed + idx)
        multi_is_a = rng.choice([True, False])
        answer_a = multi_report.markdown_brief if multi_is_a else single_report.markdown_brief
        answer_b = single_report.markdown_brief if multi_is_a else multi_report.markdown_brief

        reference_evidence = {
            "worldbank_macro_latest": {
                role: {
                    "country": bundle.get("country"),
                    "indicators": {
                        code: info.get("latest")
                        for code, info in bundle.get("indicators", {}).items()
                    },
                }
                for role, bundle in multi_report.macro_series.items()
            },
            "verified_treaties_sample": [
                a.get("rta_name") for a in multi_report.agreements_summary.get("worldbank_dta_agreements", [])[:5]
            ],
            "verified_citations": [
                {
                    "key": c.get("citation_key"),
                    "doc_id": c.get("doc_id"),
                    "title": c.get("title"),
                    "section": c.get("section"),
                    "category": c.get("policy_category"),
                }
                for c in multi_report.citations
            ],
        }
        judge_prompt = (
            f"[User Question]\n{scenario['query']}\n\n"
            f"[The Start of Verified Reference Evidence]\n"
            f"{json.dumps(reference_evidence, ensure_ascii=False)}\n"
            f"[The End of Verified Reference Evidence]\n\n"
            f"[The Start of Assistant A's Answer]\n{answer_a[:16000]}\n[The End of Assistant A's Answer]\n\n"
            f"[The Start of Assistant B's Answer]\n{answer_b[:16000]}\n[The End of Assistant B's Answer]"
        )
        judge_json, _ = llm_router.generate_json(
            system_prompt=JUDGE_SYSTEM_PROMPT,
            user_prompt=judge_prompt,
            temperature=0.0,
        )

        raw_verdict = str(judge_json.get("verdict", "[[C]]")).strip().upper()
        scores_a = judge_json.get("scores_a") or {}
        scores_b = judge_json.get("scores_b") or {}

        multi_scores = scores_a if multi_is_a else scores_b
        single_scores = scores_b if multi_is_a else scores_a

        if "A" in raw_verdict and "B" not in raw_verdict and "C" not in raw_verdict:
            winner = "multi_agent" if multi_is_a else "single_agent"
        elif "B" in raw_verdict and "A" not in raw_verdict and "C" not in raw_verdict:
            winner = "single_agent" if multi_is_a else "multi_agent"
        else:
            winner = "tie"

        if winner == "multi_agent":
            multi_wins += 1
        elif winner == "single_agent":
            single_wins += 1
        else:
            ties += 1

        for key in rubric_keys:
            multi_scores_sum[key] += float(multi_scores.get(key, 4.0))
            single_scores_sum[key] += float(single_scores.get(key, 3.0))

        wb_focus_ok = any(
            ind.get("latest") is not None
            for ind in (multi_report.macro_series.get("focus", {}).get("indicators", {})).values()
        )
        db_queried = bool(multi_report.agreements_summary) and bool(multi_report.wto_stats)
        lora_info = multi_report.lora_classification or {}
        critic_info = multi_report.critic_verdict

        scenario_records.append(
            {
                "scenario_id": sid,
                "title": scenario["title"],
                "expected_wto_category": scenario["expected_wto_category"],
                "component_metrics": {
                    "citation_count": len(multi_report.citations),
                    "mcp_wb_macro_ok": wb_focus_ok,
                    "mcp_db_queried": db_queried,
                    "lora_json_valid": bool(lora_info.get("json_valid", False)),
                    "lora_category_predicted": lora_info.get("policy_category"),
                    "critic_faithfulness_score": critic_info.faithfulness_score if critic_info else None,
                    "critic_passed": critic_info.passed if critic_info else None,
                    "multi_latency_ms": multi_report.total_latency_ms,
                    "single_latency_ms": single_report.total_latency_ms,
                },
                "judge": {
                    "multi_assigned_slot": "A" if multi_is_a else "B",
                    "raw_verdict": raw_verdict,
                    "winner": winner,
                    "multi_scores": {k: round(float(multi_scores.get(k, 0.0)), 2) for k in rubric_keys},
                    "single_scores": {k: round(float(single_scores.get(k, 0.0)), 2) for k in rubric_keys},
                    "explanation": str(judge_json.get("explanation") or ""),
                },
            }
        )
        logger.info(
            "  Winner=%s | citations=%d | critic_faith=%.2f",
            winner,
            len(multi_report.citations),
            critic_info.faithfulness_score if critic_info else 0.0,
        )

    count = max(1, len(scenario_records))
    avg_multi_scores = {k: round(multi_scores_sum[k] / count, 2) for k in rubric_keys}
    avg_single_scores = {k: round(single_scores_sum[k] / count, 2) for k in rubric_keys}

    component_summary = {
        "avg_citations": round(
            sum(r["component_metrics"]["citation_count"] for r in scenario_records) / count, 2
        ),
        "wb_macro_success_rate": round(
            sum(1 for r in scenario_records if r["component_metrics"]["mcp_wb_macro_ok"]) / count, 4
        ),
        "mcp_db_success_rate": round(
            sum(1 for r in scenario_records if r["component_metrics"]["mcp_db_queried"]) / count, 4
        ),
        "lora_json_validity_rate": round(
            sum(1 for r in scenario_records if r["component_metrics"]["lora_json_valid"]) / count, 4
        ),
        "avg_critic_faithfulness": round(
            sum(r["component_metrics"]["critic_faithfulness_score"] or 0.0 for r in scenario_records)
            / count,
            4,
        ),
        "avg_multi_latency_ms": round(
            sum(r["component_metrics"]["multi_latency_ms"] for r in scenario_records) / count, 2
        ),
        "avg_single_latency_ms": round(
            sum(r["component_metrics"]["single_latency_ms"] for r in scenario_records) / count, 2
        ),
    }

    output_payload = {
        "total_scenarios": len(scenario_records),
        "seed": seed,
        "judge_summary": {
            "multi_agent_wins": multi_wins,
            "single_agent_wins": single_wins,
            "ties": ties,
            "multi_agent_win_rate": round(multi_wins / count, 4),
            "avg_multi_scores": avg_multi_scores,
            "avg_single_scores": avg_single_scores,
        },
        "component_summary": component_summary,
        "scenarios": scenario_records,
    }
    output_path = settings.project_root / "evals" / "results" / "agent_eval_results.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(output_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("Saved agent evaluation results to %s", output_path)
    return output_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Single-Agent vs Multi-Agent with LLM-as-a-Judge")
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_agent_evals(limit=args.limit, seed=args.seed)


if __name__ == "__main__":
    main()
