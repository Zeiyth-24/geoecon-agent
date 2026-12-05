from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class OrchestratorPlan(BaseModel):
    """Structured task decomposition produced by the Orchestrator Agent."""

    focus_country: str = "Indonesia"
    focus_iso3: str = "IDN"
    partner_country: str | None = None
    partner_iso3: str | None = None
    rag_queries: list[str] = Field(default_factory=list)
    wto_category_hint: str | None = None
    policy_excerpt: str = ""
    subtasks: list[str] = Field(default_factory=list)


class AgentTraceStep(BaseModel):
    """Execution trace entry for transparent multi-agent observability."""

    step_number: int
    agent_name: str
    status: str
    latency_ms: float
    summary: str
    details: dict[str, Any] = Field(default_factory=dict)


class CriticVerdict(BaseModel):
    """Fact-checking audit returned by the Critic / Verifier Agent."""

    faithfulness_score: float = 1.0
    verified_claims: int = 0
    total_claims: int = 0
    unverified_claims: list[str] = Field(default_factory=list)
    revision_notes: str = ""
    passed: bool = True


class PolicyBriefReport(BaseModel):
    """Complete output package returned by both Multi-Agent and Single-Agent pipelines."""

    mode: str
    query: str
    markdown_brief: str
    plan: OrchestratorPlan | None = None
    lora_classification: dict[str, Any] | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    agreements_summary: dict[str, Any] = Field(default_factory=dict)
    wto_stats: dict[str, Any] = Field(default_factory=dict)
    macro_series: dict[str, Any] = Field(default_factory=dict)
    critic_verdict: CriticVerdict | None = None
    trace: list[AgentTraceStep] = Field(default_factory=list)
    total_latency_ms: float = 0.0
    brief_id: str | None = None
