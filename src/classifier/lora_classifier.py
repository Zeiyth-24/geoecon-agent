from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from typing import Any

import httpx

from src.config import AppSettings, get_settings
from src.llm.router import LLMRouter

logger = logging.getLogger(__name__)

WTO_TAXONOMY: dict[str, dict[str, str]] = {
    "TBT": {
        "policy_category": "TBT",
        "category_name": "Technical Barriers to Trade",
        "instrument_group": "Non-Tariff Regulatory Barrier",
    },
    "SPS": {
        "policy_category": "SPS",
        "category_name": "Sanitary and Phytosanitary Measures",
        "instrument_group": "Non-Tariff Regulatory Barrier",
    },
    "SCM": {
        "policy_category": "SCM",
        "category_name": "Subsidies and Countervailing Measures",
        "instrument_group": "Trade Remedy",
    },
    "ADP": {
        "policy_category": "ADP",
        "category_name": "Anti-Dumping Measures",
        "instrument_group": "Trade Remedy",
    },
    "SG": {
        "policy_category": "SG",
        "category_name": "Safeguard Measures",
        "instrument_group": "Trade Remedy",
    },
    "DS": {
        "policy_category": "DS",
        "category_name": "Dispute Settlement",
        "instrument_group": "Dispute Resolution",
    },
    "RTA": {
        "policy_category": "RTA",
        "category_name": "Regional Trade Agreements",
        "instrument_group": "Market Access & Integration",
    },
    "TPR": {
        "policy_category": "TPR",
        "category_name": "Trade Policy Review",
        "instrument_group": "Trade Governance & Review",
    },
    "AG": {
        "policy_category": "AG",
        "category_name": "Agriculture Trade Policy",
        "instrument_group": "Sectoral Rulemaking",
    },
    "IP": {
        "policy_category": "IP",
        "category_name": "Trade-Related Intellectual Property (TRIPS)",
        "instrument_group": "Sectoral Rulemaking",
    },
    "SVC": {
        "policy_category": "SVC",
        "category_name": "Trade in Services (GATS)",
        "instrument_group": "Sectoral Rulemaking",
    },
}

LORA_SYSTEM_PROMPT = (
    "You are an expert international trade policy classifier. "
    "Classify the trade policy document excerpt into exactly one WTO policy category "
    "from: TBT, SPS, SCM, DS, IP, AG, SVC, TPR, ADP, SG, RTA. "
    "Return strict compact JSON only with keys: "
    "policy_category, category_name, instrument_group."
)


@dataclass
class PolicyClassification:
    """Structured output of WTO policy instrument classification."""

    policy_category: str
    category_name: str
    instrument_group: str
    backend: str
    model: str
    latency_ms: float
    json_valid: bool
    raw_output: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_category": self.policy_category,
            "category_name": self.category_name,
            "instrument_group": self.instrument_group,
            "backend": self.backend,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 2),
            "json_valid": self.json_valid,
            "raw_output": self.raw_output,
        }


class LoRAPolicyClassifier:
    """Classifier using fine-tuned Ollama LoRA with base-prompt comparison support."""

    def __init__(
        self,
        settings: AppSettings | None = None,
        llm_router: LLMRouter | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._llm_router = llm_router or LLMRouter(self._settings)

    def _parse_classification_response(
        self,
        raw_output: str,
        backend: str,
        model_name: str,
        latency_ms: float,
    ) -> PolicyClassification:
        required_keys = {"policy_category", "category_name", "instrument_group"}
        try:
            payload = LLMRouter.parse_json_payload(raw_output)
            candidate_code = str(payload.get("policy_category", "")).strip().upper()
            if required_keys.issubset(payload.keys()) and candidate_code in WTO_TAXONOMY:
                canonical = WTO_TAXONOMY[candidate_code]
                return PolicyClassification(
                    policy_category=canonical["policy_category"],
                    category_name=str(payload.get("category_name") or canonical["category_name"]),
                    instrument_group=str(
                        payload.get("instrument_group") or canonical["instrument_group"]
                    ),
                    backend=backend,
                    model=model_name,
                    latency_ms=latency_ms,
                    json_valid=True,
                    raw_output=raw_output,
                )
        except (ValueError, json.JSONDecodeError, TypeError):
            pass

        return PolicyClassification(
            policy_category="INVALID",
            category_name="Unparsed / Invalid Schema",
            instrument_group="Unknown",
            backend=backend,
            model=model_name,
            latency_ms=latency_ms,
            json_valid=False,
            raw_output=raw_output,
        )

    def classify(self, excerpt: str) -> PolicyClassification:
        """Classify excerpt using local fine-tuned LoRA model in Ollama, falling back to API."""
        trimmed_excerpt = " ".join(excerpt.split()[:320])
        user_prompt = (
            "Classify the following international trade policy document excerpt "
            "into the WTO policy taxonomy and return strict JSON only.\n\n"
            f"Excerpt:\n{trimmed_excerpt}"
        )
        ollama_url = f"{self._settings.ollama_base_url.rstrip('/')}/api/chat"

        start_time = time.perf_counter()
        try:
            with httpx.Client(timeout=45.0) as client:
                response = client.post(
                    ollama_url,
                    json={
                        "model": self._settings.ollama_lora_model,
                        "messages": [
                            {"role": "system", "content": LORA_SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                        ],
                        "stream": False,
                        "options": {"temperature": 0.0},
                    },
                )
                response.raise_for_status()
            latency_ms = (time.perf_counter() - start_time) * 1000.0
            raw_output = str(response.json()["message"]["content"]).strip()
            return self._parse_classification_response(
                raw_output=raw_output,
                backend="ollama_lora",
                model_name=self._settings.ollama_lora_model,
                latency_ms=latency_ms,
            )
        except (httpx.HTTPError, KeyError, ValueError, OSError) as exc:
            logger.warning("Ollama LoRA unavailable (%s); falling back to LLMRouter", exc)
            return self.classify_with_base_prompt(
                excerpt=trimmed_excerpt,
                strategy="few_shot",
                backend_override="llm_fallback",
            )

    def classify_with_base_prompt(
        self,
        excerpt: str,
        strategy: str = "zero_shot",
        backend_override: str | None = None,
        use_cache: bool = True,
    ) -> PolicyClassification:
        """Classify excerpt via general LLM prompt strategy for baseline comparison."""
        trimmed_excerpt = " ".join(excerpt.split()[:320])
        taxonomy_lines = "\n".join(
            f"- {code}: {info['category_name']} ({info['instrument_group']})"
            for code, info in WTO_TAXONOMY.items()
        )
        base_system = (
            "You are an international trade policy classifier.\n"
            f"Valid WTO categories:\n{taxonomy_lines}\n"
            "Return strict JSON only with keys: policy_category, category_name, instrument_group."
        )

        if strategy == "few_shot":
            examples = (
                "Examples:\n"
                '1) Excerpt: "Mandatory carbon footprint labeling and conformity testing for imported batteries." '
                '-> {"policy_category":"TBT","category_name":"Technical Barriers to Trade","instrument_group":"Non-Tariff Regulatory Barrier"}\n'
                '2) Excerpt: "Maximum pesticide residue limits and quarantine inspection for imported poultry." '
                '-> {"policy_category":"SPS","category_name":"Sanitary and Phytosanitary Measures","instrument_group":"Non-Tariff Regulatory Barrier"}\n'
                '3) Excerpt: "Government low-interest loans and tax exemptions to domestic EV exporters challenged as prohibited subsidies." '
                '-> {"policy_category":"SCM","category_name":"Subsidies and Countervailing Measures","instrument_group":"Trade Remedy"}\n\n'
            )
            user_prompt = f"{examples}Now classify:\n{trimmed_excerpt}"
        elif strategy == "cot":
            base_system = (
                f"{base_system} First reason briefly in a 'reasoning' field if helpful, "
                "but ensure policy_category, category_name, and instrument_group are top-level JSON keys."
            )
            user_prompt = (
                "Analyze step by step what trade policy instrument is described, "
                "then output the final JSON object.\n\n"
                f"Excerpt:\n{trimmed_excerpt}"
            )
        else:
            user_prompt = f"Classify this excerpt into the WTO taxonomy:\n\n{trimmed_excerpt}"

        completion = self._llm_router.generate_text(
            system_prompt=base_system,
            user_prompt=user_prompt,
            temperature=0.0,
            json_mode=True,
            use_cache=use_cache,
        )
        return self._parse_classification_response(
            raw_output=completion.text,
            backend=backend_override or f"base_{strategy}",
            model_name=f"{completion.provider}/{completion.model}",
            latency_ms=completion.latency_ms,
        )
