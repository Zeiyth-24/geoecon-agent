from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from src.agents.schemas import (
    AgentTraceStep,
    CriticVerdict,
    OrchestratorPlan,
    PolicyBriefReport,
)
from src.classifier.lora_classifier import WTO_TAXONOMY, LoRAPolicyClassifier
from src.config import AppSettings, get_settings
from src.llm.router import LLMRouter
from src.mcp_server.client import GeoEconMCPClient
from src.mcp_server.tools_impl import resolve_country
from src.memory.store import AgentMemoryStore

logger = logging.getLogger(__name__)

ORCHESTRATOR_SYSTEM_PROMPT = """You are the Orchestrator Agent of GeoEcon-Agent, an International Political Economy & Trade Diplomacy intelligence system.
Decompose the user's question into a concrete execution plan for specialist agents (RAG legal search, DuckDB/World Bank MCP data tools, and a WTO LoRA policy classifier).

Return ONLY a valid JSON object with these keys:
- focus_country (string, e.g. "Indonesia")
- focus_iso3 (3-letter ISO3 string, e.g. "IDN")
- partner_country (string or null, e.g. "European Union")
- partner_iso3 (3-letter ISO3 string or null; use "EUU" for European Union)
- rag_queries (list of 2 concise English search queries targeting WTO rules/disputes and trade treaty articles)
- wto_category_hint (one of ["TBT","SPS","SCM","DS","IP","AG","SVC","TPR","ADP","SG","RTA"] or null)
- policy_excerpt (concise 1-3 sentence English description of the trade policy measure or scenario for the classifier)
- subtasks (list of 3-4 short imperative subtask strings)
"""

WRITER_SYSTEM_PROMPT = """You are the Senior Economic Diplomacy Writer Agent.
Synthesize a thorough, executive-grade Economic Diplomacy Brief grounded STRICTLY in the provided Evidence Bundle.

Rules:
1. Never invent statistics, years, treaty names, or WTO article numbers that do not appear in the Evidence Bundle.
2. Never mention internal system/pipeline identifiers, code keys, or model names (such as `ollama_lora`, `lora_policy_classification`, `duckdb`, `qdrant`, or JSON field names) in the prose. Write natural diplomatic & economic analysis.
3. Cite verified sources inline cleanly using:
   - `[CIT-1]`, `[CIT-2]`, etc. for treaty clauses and WTO documents retrieved from the corpus.
   - `[DTA-DB]` for World Bank DTA / DESTA / ToTA treaty depth & clause records.
   - `[WTO-DB]` for WTO document statistics.
   - `[WB-API]` for World Bank macroeconomic indicators.
4. Structure the complete brief concisely (around 800-1,200 words total so all 4 sections are thorough yet crisp, never rambling or truncated) with these 4 sections:
   - `## 1. Ringkasan Eksekutif & Klasifikasi Instrumen` (summarize risk level, policy instrument category, and key takeaways)
   - `## 2. Fakta Ekonomi Makro & Struktur Perjanjian Dagang` (compare Focus vs Partner macro numbers with exact years/units from `[WB-API]` and analyze FTA depth/clauses from `[DTA-DB]`)
   - `## 3. Landasan Hukum & Preseden Kebijakan WTO` (analyze concrete legal provisions and WTO precedents citing `[CIT-k]` and `[WTO-DB]`)
   - `## 4. Opsi Strategi Diplomasi Ekonomi` (provide concrete, prioritized bilateral, multilateral WTO, and market-diversification action steps)
5. Match the requested output language."""

CRITIC_SYSTEM_PROMPT = """You are the Critic & Fact-Verification Agent.
Audit the Draft Policy Brief strictly against the provided Evidence Bundle.
Check whether numerical figures, treaty names, WTO symbols/articles, and country facts in the draft are supported by the Evidence Bundle.

Return ONLY a valid JSON object with keys:
- verified_claims (integer count of factual claims checked and supported by the evidence)
- total_claims (integer total factual claims checked)
- faithfulness_score (float between 0.0 and 1.0)
- unverified_claims (list of strings describing any unsupported claims or missing citations; empty list if none)
- revision_notes (concise string with exact fixes if unverified_claims is non-empty, else "All factual claims and citations verified.")
- passed (boolean: true if faithfulness_score >= 0.85 and len(unverified_claims) == 0, else false)
"""


class GeoEconMultiAgent:
    """Centralized Multi-Agent Orchestrator with parallel workers, Critic loop, and Memory."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        llm_router: LLMRouter | None = None,
        mcp_client: GeoEconMCPClient | None = None,
        lora_classifier: LoRAPolicyClassifier | None = None,
        memory_store: AgentMemoryStore | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm = llm_router or LLMRouter(self._settings)
        self._mcp = mcp_client or GeoEconMCPClient()
        self._classifier = lora_classifier or LoRAPolicyClassifier(self._settings, self._llm)
        self._memory = memory_store or AgentMemoryStore(self._settings)

    def _run_orchestrator(
        self,
        query: str,
        core_memory: dict[str, str],
        archival_hits: list[dict[str, Any]],
        focus_override: str | None,
        partner_override: str | None,
    ) -> tuple[OrchestratorPlan, float]:
        t0 = time.perf_counter()
        archival_context = (
            json.dumps(archival_hits, ensure_ascii=False) if archival_hits else "None"
        )
        user_prompt = (
            f"User Query: {query}\n"
            f"Core Memory Preferences: {json.dumps(core_memory, ensure_ascii=False)}\n"
            f"Focus Country Override: {focus_override or 'None'}\n"
            f"Partner Country Override: {partner_override or 'None'}\n"
            f"Recent Related Archival Briefs: {archival_context}"
        )
        plan_dict, _ = self._llm.generate_json(
            system_prompt=ORCHESTRATOR_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.1,
        )
        focus_name = focus_override or str(plan_dict.get("focus_country") or core_memory.get("focus_country", "Indonesia"))
        focus_profile = resolve_country(focus_name)
        partner_raw = partner_override if partner_override else plan_dict.get("partner_country")
        partner_profile = resolve_country(str(partner_raw)) if partner_raw else None

        hint = plan_dict.get("wto_category_hint")
        valid_hint = str(hint).upper() if hint and str(hint).upper() in WTO_TAXONOMY else None
        rag_queries = [str(q) for q in (plan_dict.get("rag_queries") or []) if str(q).strip()]
        if not rag_queries:
            rag_queries = [
                f"{focus_profile.display_name} {partner_profile.display_name if partner_profile else ''} trade agreement WTO rules",
                query,
            ]

        plan = OrchestratorPlan(
            focus_country=focus_profile.display_name,
            focus_iso3=focus_profile.wb_iso3,
            partner_country=partner_profile.display_name if partner_profile else None,
            partner_iso3=partner_profile.wb_iso3 if partner_profile else None,
            rag_queries=rag_queries[:2],
            wto_category_hint=valid_hint,
            policy_excerpt=str(plan_dict.get("policy_excerpt") or query),
            subtasks=[str(s) for s in (plan_dict.get("subtasks") or [])][:5],
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return plan, latency_ms

    def _run_rag_worker(self, plan: OrchestratorPlan) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        merged_by_chunk_id: dict[str, dict[str, Any]] = {}

        # Run treaty-focused and WTO-focused queries for balanced evidence
        query_specs: list[tuple[str, str | None, str | None, int]] = [
            (plan.rag_queries[0], None, None, 4),
        ]
        if len(plan.rag_queries) > 1:
            query_specs.append((plan.rag_queries[1], "wto", plan.wto_category_hint, 4))
        query_specs.append((f"{plan.focus_country} {plan.partner_country or ''} trade agreement", "tota", None, 3))

        for q_text, src_filter, cat_filter, limit in query_specs:
            res = self._mcp.call_tool(
                "search_treaty_and_wto",
                {
                    "query": q_text,
                    "source": src_filter,
                    "policy_category": cat_filter,
                    "limit": limit,
                },
            )
            for item in res.get("citations", []):
                cid = str(item["chunk_id"])
                if cid not in merged_by_chunk_id:
                    merged_by_chunk_id[cid] = item

        citations = sorted(
            merged_by_chunk_id.values(),
            key=lambda item: float(item.get("score", 0.0)),
            reverse=True,
        )[:8]
        for idx, item in enumerate(citations, start=1):
            item["citation_key"] = f"CIT-{idx}"

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return citations, latency_ms

    def _run_mcp_data_worker(
        self, plan: OrchestratorPlan
    ) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], float]:
        t0 = time.perf_counter()
        agreements = self._mcp.call_tool(
            "query_trade_agreements",
            {
                "country_a": plan.focus_country,
                "country_b": plan.partner_country,
                "limit": 8,
            },
        )
        wto_stats = self._mcp.call_tool(
            "query_wto_policy_stats",
            {
                "policy_category": plan.wto_category_hint,
                "limit": 6,
            },
        )
        macro_data: dict[str, Any] = {
            "focus": self._mcp.call_tool(
                "fetch_worldbank_macro",
                {"country_iso3": plan.focus_iso3, "years": 10},
            )
        }
        if plan.partner_iso3 and plan.partner_iso3 != plan.focus_iso3:
            macro_data["partner"] = self._mcp.call_tool(
                "fetch_worldbank_macro",
                {"country_iso3": plan.partner_iso3, "years": 10},
            )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return agreements, wto_stats, macro_data, latency_ms

    def _run_lora_worker(self, plan: OrchestratorPlan) -> tuple[dict[str, Any], float]:
        t0 = time.perf_counter()
        classification = self._classifier.classify(plan.policy_excerpt)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return classification.to_dict(), latency_ms

    def _build_evidence_bundle(
        self,
        plan: OrchestratorPlan,
        lora_dict: dict[str, Any],
        citations: list[dict[str, Any]],
        agreements: dict[str, Any],
        wto_stats: dict[str, Any],
        macro_data: dict[str, Any],
    ) -> str:
        compact_citations = [
            {
                "citation_key": c["citation_key"],
                "source": c["source"],
                "doc_id": c["doc_id"],
                "title": c["title"],
                "section": c["section"],
                "policy_category": c["policy_category"],
                "year": c["year"],
                "excerpt": c["text"][:500],
            }
            for c in citations[:6]
        ]
        compact_agreements = {
            "country_a": agreements.get("country_a"),
            "country_b": agreements.get("country_b"),
            "worldbank_dta_agreements": agreements.get("worldbank_dta_agreements", [])[:5],
            "desta_depth_records": agreements.get("desta_depth_records", [])[:5],
            "tota_fulltext_treaties": agreements.get("tota_fulltext_treaties", [])[:5],
        }
        compact_wto_stats = {
            "category_breakdown": wto_stats.get("category_breakdown", [])[:6],
            "matching_documents": wto_stats.get("matching_documents", [])[:4],
        }
        compact_macro: dict[str, Any] = {}
        for role_key, country_macro in macro_data.items():
            compact_macro[role_key] = {
                "country": country_macro.get("country"),
                "iso3": country_macro.get("iso3"),
                "latest_indicators": {
                    code: {
                        "label": info.get("label"),
                        "unit": info.get("unit"),
                        "latest": info.get("latest"),
                    }
                    for code, info in country_macro.get("indicators", {}).items()
                },
            }

        bundle = {
            "focus_country": plan.focus_country,
            "partner_country": plan.partner_country,
            "policy_instrument_classification": {
                k: lora_dict.get(k)
                for k in ("policy_category", "category_name", "instrument_group")
            },
            "trade_agreements_db": compact_agreements,
            "wto_policy_stats_db": compact_wto_stats,
            "worldbank_macro_live": compact_macro,
            "rag_citations": compact_citations,
        }
        return json.dumps(bundle, ensure_ascii=False, indent=2)

    def _run_critic(self, draft_markdown: str, evidence_json: str) -> tuple[CriticVerdict, float]:
        t0 = time.perf_counter()
        critic_prompt = (
            f"### Evidence Bundle\n{evidence_json}\n\n"
            f"### Draft Policy Brief\n{draft_markdown}"
        )
        verdict_dict, _ = self._llm.generate_json(
            system_prompt=CRITIC_SYSTEM_PROMPT,
            user_prompt=critic_prompt,
            temperature=0.0,
        )
        score = float(verdict_dict.get("faithfulness_score", 0.9))
        unverified = [str(c) for c in (verdict_dict.get("unverified_claims") or []) if str(c).strip()]
        verdict = CriticVerdict(
            faithfulness_score=max(0.0, min(1.0, round(score, 3))),
            verified_claims=int(verdict_dict.get("verified_claims", 0)),
            total_claims=int(verdict_dict.get("total_claims", 0)),
            unverified_claims=unverified,
            revision_notes=str(verdict_dict.get("revision_notes") or ""),
            passed=bool(verdict_dict.get("passed", score >= 0.85 and not unverified)),
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return verdict, latency_ms

    def analyze(
        self,
        query: str,
        focus_country: str | None = None,
        partner_country: str | None = None,
        language: str | None = None,
        save_to_memory: bool = True,
    ) -> PolicyBriefReport:
        """Execute the full Multi-Agent workflow and return a verified PolicyBriefReport."""
        overall_start = time.perf_counter()
        trace: list[AgentTraceStep] = []

        core_memory = self._memory.get_core_memory()
        output_language = language or core_memory.get("analysis_language", "Indonesian")
        archival_hits = self._memory.search_archival_briefs(query, limit=2)

        # Step 1: Orchestrator
        plan, orch_ms = self._run_orchestrator(
            query=query,
            core_memory=core_memory,
            archival_hits=archival_hits,
            focus_override=focus_country,
            partner_override=partner_country,
        )
        trace.append(
            AgentTraceStep(
                step_number=1,
                agent_name="Orchestrator Agent",
                status="completed",
                latency_ms=orch_ms,
                summary=(
                    f"Decomposed task for {plan.focus_country}"
                    f"{f' ↔ {plan.partner_country}' if plan.partner_country else ''} "
                    f"into {len(plan.subtasks)} subtasks"
                ),
                details=plan.model_dump(),
            )
        )

        # Step 2: Parallel Specialist Workers
        with ThreadPoolExecutor(max_workers=3) as executor:
            rag_future = executor.submit(self._run_rag_worker, plan)
            mcp_future = executor.submit(self._run_mcp_data_worker, plan)
            lora_future = executor.submit(self._run_lora_worker, plan)

            citations, rag_ms = rag_future.result()
            agreements, wto_stats, macro_data, mcp_ms = mcp_future.result()
            lora_dict, lora_ms = lora_future.result()

        trace.append(
            AgentTraceStep(
                step_number=2,
                agent_name="Treaty & WTO RAG Agent",
                status="completed",
                latency_ms=rag_ms,
                summary=f"Retrieved {len(citations)} grounded treaty/WTO passages from Qdrant Hybrid Search",
                details={
                    "queries": plan.rag_queries,
                    "citation_keys": [c["citation_key"] for c in citations],
                },
            )
        )
        trace.append(
            AgentTraceStep(
                step_number=3,
                agent_name="Economic & Treaty MCP Agent",
                status="completed",
                latency_ms=mcp_ms,
                summary=(
                    f"Queried DuckDB ({len(agreements.get('worldbank_dta_agreements', []))} WB-DTA, "
                    f"{len(agreements.get('desta_depth_records', []))} DESTA, "
                    f"{len(agreements.get('tota_fulltext_treaties', []))} ToTA) + World Bank Live API"
                ),
                details={
                    "wb_dta_count": len(agreements.get("worldbank_dta_agreements", [])),
                    "desta_count": len(agreements.get("desta_depth_records", [])),
                    "tota_count": len(agreements.get("tota_fulltext_treaties", [])),
                    "macro_countries": [v.get("iso3") for v in macro_data.values()],
                },
            )
        )
        trace.append(
            AgentTraceStep(
                step_number=4,
                agent_name="Policy Classifier Agent (LoRA)",
                status="completed",
                latency_ms=lora_ms,
                summary=(
                    f"Classified as {lora_dict['policy_category']} "
                    f"({lora_dict['category_name']}) via {lora_dict['backend']}"
                ),
                details=lora_dict,
            )
        )

        # Step 3: Writer Agent (Chained Synthesis)
        evidence_json = self._build_evidence_bundle(
            plan=plan,
            lora_dict=lora_dict,
            citations=citations,
            agreements=agreements,
            wto_stats=wto_stats,
            macro_data=macro_data,
        )
        writer_prompt = (
            f"Requested Output Language: {output_language}\n"
            f"User Query: {query}\n\n"
            f"### Evidence Bundle\n{evidence_json}"
        )
        draft_completion = self._llm.generate_text(
            system_prompt=WRITER_SYSTEM_PROMPT,
            user_prompt=writer_prompt,
            temperature=0.2,
        )
        draft_markdown = draft_completion.text
        trace.append(
            AgentTraceStep(
                step_number=5,
                agent_name="Policy Brief Writer Agent",
                status="completed",
                latency_ms=draft_completion.latency_ms,
                summary=f"Synthesized grounded Policy Brief ({draft_completion.provider}/{draft_completion.model})",
                details={
                    "provider": draft_completion.provider,
                    "model": draft_completion.model,
                    "cached": draft_completion.cached,
                },
            )
        )

        # Step 4: Critic / Fact-Verification Loop
        verdict, critic_ms = self._run_critic(draft_markdown, evidence_json)
        final_markdown = draft_markdown
        critic_summary = (
            f"Faithfulness={verdict.faithfulness_score:.2f} "
            f"({verdict.verified_claims}/{verdict.total_claims} claims verified, passed={verdict.passed})"
        )

        if not verdict.passed:
            revision_prompt = (
                f"Requested Output Language: {output_language}\n"
                f"User Query: {query}\n\n"
                f"### Critic Audit Findings\n"
                f"Unverified claims: {json.dumps(verdict.unverified_claims, ensure_ascii=False)}\n"
                f"Revision instructions: {verdict.revision_notes}\n\n"
                f"### Original Draft\n{draft_markdown}\n\n"
                f"### Evidence Bundle\n{evidence_json}\n\n"
                "Revise the Policy Brief so every claim and number strictly matches the Evidence Bundle."
            )
            revised_completion = self._llm.generate_text(
                system_prompt=WRITER_SYSTEM_PROMPT,
                user_prompt=revision_prompt,
                temperature=0.1,
            )
            final_markdown = revised_completion.text
            verdict, critic_recheck_ms = self._run_critic(final_markdown, evidence_json)
            critic_ms = round(critic_ms + revised_completion.latency_ms + critic_recheck_ms, 2)
            critic_summary = (
                f"Triggered 1 revision pass -> final Faithfulness={verdict.faithfulness_score:.2f} "
                f"(passed={verdict.passed})"
            )

        trace.append(
            AgentTraceStep(
                step_number=6,
                agent_name="Critic & Verifier Agent",
                status="completed",
                latency_ms=critic_ms,
                summary=critic_summary,
                details=verdict.model_dump(),
            )
        )

        # Step 5: Memory Integration
        brief_id: str | None = None
        if save_to_memory:
            exec_summary = " ".join(final_markdown.splitlines()[:6])[:300]
            brief_id = self._memory.save_brief(
                query=query,
                focus_country=plan.focus_country,
                partner_country=plan.partner_country,
                policy_category=str(lora_dict.get("policy_category") or ""),
                executive_summary=exec_summary,
                full_markdown=final_markdown,
                faithfulness_score=verdict.faithfulness_score,
            )

        total_latency_ms = round((time.perf_counter() - overall_start) * 1000.0, 2)
        return PolicyBriefReport(
            mode="multi_agent",
            query=query,
            markdown_brief=final_markdown,
            plan=plan,
            lora_classification=lora_dict,
            citations=citations,
            agreements_summary=agreements,
            wto_stats=wto_stats,
            macro_series=macro_data,
            critic_verdict=verdict,
            trace=trace,
            total_latency_ms=total_latency_ms,
            brief_id=brief_id,
        )
