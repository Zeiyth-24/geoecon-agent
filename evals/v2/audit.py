"""Read-only diagnostics for the original GeoEcon implementation. No model or API calls."""
import json
import sqlite3
from collections import Counter
from unittest.mock import Mock

import duckdb

from src.agents.baseline import BASELINE_SYSTEM_PROMPT
from src.agents.orchestrator import GeoEconMultiAgent
from src.llm.router import LLMRouter
from src.mcp_server.tools_impl import GeoEconToolset, resolve_country
from .pilot import DATA, ROOT


def historical():
    records = json.loads((ROOT / "evals/results/agent_eval_results.json").read_text())["scenarios"]
    questions = {r["scenario_id"]: r for r in json.loads((ROOT / "evals/golden_scenarios.json").read_text())}
    report = {"n": len(records), "correct_categories": 0, "valid_json": 0,
              "wins": Counter(), "matching_baseline_cache": Counter(), "matching_judge_text": Counter()}
    cache = DATA / "llm_cache.sqlite"
    db = sqlite3.connect(cache.as_uri() + "?mode=ro", uri=True) if cache.is_file() else None
    try:
        for r in records:
            q = questions[r["scenario_id"]]
            metrics = r["component_metrics"]
            report["correct_categories"] += metrics["lora_category_predicted"] == r["expected_wto_category"]
            report["valid_json"] += metrics["lora_json_valid"]
            report["wins"][r["judge"]["winner"]] += 1
            if db is None:
                continue
            prompt = (f"Language: Indonesian\nFocus Country: {q['focus_country']}\n"
                      f"Partner Country: {q['partner_country']}\nQuery: {q['query']}")
            router = LLMRouter.__new__(LLMRouter)
            key = router._build_cache_key(BASELINE_SYSTEM_PROMPT, prompt, 0.3, False, None)
            base = db.execute("SELECT model FROM llm_cache WHERE cache_key=?", (key,)).fetchone()
            if base:
                report["matching_baseline_cache"][base[0]] += 1
            explanation = r["judge"]["explanation"]
            if explanation:
                models = db.execute("SELECT DISTINCT model FROM llm_cache WHERE instr(response_text, ?) > 0",
                                    (explanation,)).fetchall()
                if len(models) == 1:
                    report["matching_judge_text"][models[0][0]] += 1
    finally:
        if db:
            db.close()
    return report


def critic_probes():
    agent = GeoEconMultiAgent.__new__(GeoEconMultiAgent)
    agent._llm = Mock()
    result = {}
    for payload in [{}, {"passed": "false", "faithfulness_score": 0.12},
                    {"passed": True, "verified_claims": 0, "total_claims": 4, "unverified_claims": ["X"]}]:
        agent._llm.generate_json.return_value = (payload, None)
        try:
            result[json.dumps(payload)] = agent._run_critic("test", "{}")[0].model_dump()
        except ValueError:
            result[json.dumps(payload)] = "rejected"
    return result


def evidence():
    toolset = GeoEconToolset()
    results = {}
    for a, b in [("South Korea", "United States"), ("Indonesia", "Japan"), ("Indonesia", "China")]:
        d = toolset.query_trade_agreements(a, b, limit=8)
        rows = d["worldbank_dta_agreements"]
        results[f"{a}/{b}"] = {
            "dta_wbids": [r["wbid"] for r in rows], "entry_year": [r["entry_year"] for r in rows],
            "desta": [r["name"] for r in d["desta_depth_records"]],
        }
    with duckdb.connect(str(DATA / "geoecon.duckdb"), read_only=True) as db:
        results["dates_wb211"] = db.execute("""
            SELECT date_of_entry_into_force_g, date_of_entry_into_force_s
            FROM wb_dta_agreements WHERE wb_id = 211
        """).fetchall()
        results["scm_count"] = db.execute("""
            SELECT count(*) FROM wto_documents_meta WHERE policy_category = 'SCM'
        """).fetchone()[0]
        results["year_outliers"] = db.execute("""
            SELECT doc_id, year, left(text, 85) FROM read_parquet(?)
            WHERE source='wto' AND year>2026 AND ends_with(chunk_id,'_p1') ORDER BY year
        """, [str(DATA / "rag_chunks.parquet")]).fetchall()
        results["adp_scm_review_candidates"] = db.execute("""
            SELECT count(*) FROM wto_documents_meta WHERE
            (starts_with(wto_symbol,'G/ADP/') AND policy_category<>'ADP') OR
            (starts_with(wto_symbol,'G/SCM/') AND policy_category<>'SCM')
        """).fetchone()[0]
    results["country_aliases"] = {s: resolve_country(s).wb_iso3 for s in
                                  ["Jepang", "Amerika Serikat", "Tiongkok", "Japan", "China"]}
    return results


if __name__ == "__main__":
    print(json.dumps({"historical": historical(), "probes": critic_probes(), "data": evidence()},
                     default=str, indent=2, ensure_ascii=False))
