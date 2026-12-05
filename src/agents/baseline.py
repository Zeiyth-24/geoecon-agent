from __future__ import annotations

import time

from src.agents.schemas import AgentTraceStep, PolicyBriefReport
from src.config import AppSettings, get_settings
from src.llm.router import LLMRouter

BASELINE_SYSTEM_PROMPT = """You are an international trade and economic diplomacy expert.
Answer the user's request with a structured Economic Policy Brief covering executive summary,
macroeconomic context, relevant international trade agreements/WTO rules, and strategic recommendations.
Match the requested output language."""


class SingleAgentBaseline:
    """Standalone single-LLM baseline (memory-only, no RAG/MCP/LoRA/Critic) for comparison."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        llm_router: LLMRouter | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm = llm_router or LLMRouter(self._settings)

    def analyze(
        self,
        query: str,
        focus_country: str | None = None,
        partner_country: str | None = None,
        language: str = "Indonesian",
    ) -> PolicyBriefReport:
        """Generate a standalone single-prompt response without external tools."""
        t0 = time.perf_counter()
        context_prefix = ""
        if focus_country or partner_country:
            context_prefix = (
                f"Focus Country: {focus_country or 'N/A'}\n"
                f"Partner Country: {partner_country or 'N/A'}\n"
            )
        user_prompt = f"Language: {language}\n{context_prefix}Query: {query}"
        completion = self._llm.generate_text(
            system_prompt=BASELINE_SYSTEM_PROMPT,
            user_prompt=user_prompt,
            temperature=0.3,
        )
        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        trace = [
            AgentTraceStep(
                step_number=1,
                agent_name="Single-Agent Baseline (LLM Only)",
                status="completed",
                latency_ms=completion.latency_ms,
                summary=f"Direct completion via {completion.provider}/{completion.model} (no RAG, MCP, LoRA, or Critic)",
                details={"provider": completion.provider, "model": completion.model, "cached": completion.cached},
            )
        ]
        return PolicyBriefReport(
            mode="single_agent",
            query=query,
            markdown_brief=completion.text,
            trace=trace,
            total_latency_ms=total_ms,
        )
