from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from groq import APIError as GroqAPIError
from groq import Groq

from src.config import AppSettings, get_settings

logger = logging.getLogger(__name__)


@dataclass
class LLMCompletion:
    """Structured response metadata from an LLM completion call."""

    text: str
    provider: str
    model: str
    latency_ms: float
    cached: bool
    input_tokens: int
    output_tokens: int


class LLMRouter:
    """Multi-provider LLM router with Gemini primary, Groq fallback, and SQLite cache."""

    def __init__(self, settings: AppSettings | None = None) -> None:
        self._settings = settings or get_settings()
        self._cache_lock = threading.Lock()
        self._init_cache_db(self._settings.llm_cache_path)
        self._gemini_client = (
            genai.Client(api_key=self._settings.gemini_api_key)
            if self._settings.gemini_api_key
            else None
        )
        self._groq_client = (
            Groq(api_key=self._settings.groq_api_key)
            if self._settings.groq_api_key
            else None
        )

    def _init_cache_db(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    cache_key TEXT PRIMARY KEY,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    response_text TEXT NOT NULL,
                    input_tokens INTEGER NOT NULL,
                    output_tokens INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def _build_cache_key(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
        preferred_provider: str | None,
    ) -> str:
        payload = json.dumps(
            {
                "system": system_prompt,
                "user": user_prompt,
                "temperature": round(temperature, 3),
                "json_mode": json_mode,
                "preferred_provider": preferred_provider or "auto",
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def _lookup_cache(self, cache_key: str) -> LLMCompletion | None:
        with self._cache_lock, sqlite3.connect(self._settings.llm_cache_path) as conn:
            row = conn.execute(
                """
                SELECT provider, model, response_text, input_tokens, output_tokens
                FROM llm_cache
                WHERE cache_key = ?
                """,
                (cache_key,),
            ).fetchone()
        if row is None:
            return None
        return LLMCompletion(
            text=str(row[2]),
            provider=str(row[0]),
            model=str(row[1]),
            latency_ms=0.0,
            cached=True,
            input_tokens=int(row[3]),
            output_tokens=int(row[4]),
        )

    def _store_cache(self, cache_key: str, completion: LLMCompletion) -> None:
        created_at = datetime.now(timezone.utc).isoformat()
        with self._cache_lock, sqlite3.connect(self._settings.llm_cache_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache (
                    cache_key, provider, model, response_text, input_tokens, output_tokens, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    cache_key,
                    completion.provider,
                    completion.model,
                    completion.text,
                    completion.input_tokens,
                    completion.output_tokens,
                    created_at,
                ),
            )
            conn.commit()

    def _call_gemini(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> LLMCompletion:
        if self._gemini_client is None:
            raise RuntimeError("GEMINI_API_KEY is not configured")

        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "temperature": temperature,
            "max_output_tokens": 16384,
        }
        if json_mode:
            config_kwargs["response_mime_type"] = "application/json"

        start_time = time.perf_counter()
        response = self._gemini_client.models.generate_content(
            model=model_name,
            contents=user_prompt,
            config=genai_types.GenerateContentConfig(**config_kwargs),
        )
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        text = (response.text or "").strip()
        if not text:
            raise ValueError(f"Empty response returned by Gemini model {model_name}")

        usage = getattr(response, "usage_metadata", None)
        input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
        return LLMCompletion(
            text=text,
            provider="gemini",
            model=model_name,
            latency_ms=latency_ms,
            cached=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def _call_groq(
        self,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        json_mode: bool,
    ) -> LLMCompletion:
        if self._groq_client is None:
            raise RuntimeError("GROQ_API_KEY is not configured")

        request_kwargs: dict[str, Any] = {
            "model": model_name,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
        }
        if json_mode:
            request_kwargs["response_format"] = {"type": "json_object"}

        start_time = time.perf_counter()
        try:
            response = self._groq_client.chat.completions.create(**request_kwargs)
        except GroqAPIError as exc:
            if json_mode and "json_validate_failed" in str(exc):
                request_kwargs.pop("response_format", None)
                response = self._groq_client.chat.completions.create(**request_kwargs)
            else:
                raise
        latency_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise ValueError(f"Empty response returned by Groq model {model_name}")

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return LLMCompletion(
            text=text,
            provider="groq",
            model=model_name,
            latency_ms=latency_ms,
            cached=False,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.2,
        json_mode: bool = False,
        use_cache: bool = True,
        preferred_provider: str | None = None,
    ) -> LLMCompletion:
        """Generate completion using Gemini primary with automatic Groq fallback."""
        cache_key = self._build_cache_key(
            system_prompt, user_prompt, temperature, json_mode, preferred_provider
        )
        if use_cache:
            cached_hit = self._lookup_cache(cache_key)
            if cached_hit is not None:
                return cached_hit

        gemini_candidates = [
            ("gemini", self._settings.primary_gemini_model),
            ("gemini", self._settings.fallback_gemini_model),
        ]
        groq_candidates = [
            ("groq", self._settings.primary_groq_model),
            ("groq", self._settings.fallback_groq_model),
        ]

        if preferred_provider == "groq":
            provider_chain = groq_candidates + gemini_candidates
        else:
            provider_chain = gemini_candidates + groq_candidates

        errors_seen: list[str] = []
        for provider, model_name in provider_chain:
            try:
                if provider == "gemini":
                    if self._gemini_client is None:
                        continue
                    completion = self._call_gemini(
                        model_name, system_prompt, user_prompt, temperature, json_mode
                    )
                else:
                    if self._groq_client is None:
                        continue
                    completion = self._call_groq(
                        model_name, system_prompt, user_prompt, temperature, json_mode
                    )
                if use_cache:
                    self._store_cache(cache_key, completion)
                return completion
            except (genai_errors.APIError, GroqAPIError, RuntimeError, ValueError, OSError) as exc:
                logger.warning("Provider %s (%s) failed: %s", provider, model_name, exc)
                errors_seen.append(f"{provider}/{model_name}: {exc}")

        raise RuntimeError(f"All LLM providers failed: {' | '.join(errors_seen)}")

    @staticmethod
    def parse_json_payload(raw_text: str) -> dict[str, Any]:
        """Extract and parse a JSON object from raw LLM output."""
        cleaned = raw_text.strip()
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            parsed = json.loads(cleaned)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            pass

        first_brace = cleaned.find("{")
        last_brace = cleaned.rfind("}")
        if first_brace != -1 and last_brace > first_brace:
            parsed = json.loads(cleaned[first_brace : last_brace + 1])
            if isinstance(parsed, dict):
                return parsed
        raise ValueError("LLM output did not contain a valid JSON object")

    def generate_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        use_cache: bool = True,
        preferred_provider: str | None = None,
    ) -> tuple[dict[str, Any], LLMCompletion]:
        """Generate and parse a strict JSON object from the LLM."""
        completion = self.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            temperature=temperature,
            json_mode=True,
            use_cache=use_cache,
            preferred_provider=preferred_provider,
        )
        try:
            return self.parse_json_payload(completion.text), completion
        except ValueError:
            # Retry once without cache in case a non-JSON string was returned
            retry_completion = self.generate_text(
                system_prompt=f"{system_prompt}\nReturn ONLY a single valid JSON object.",
                user_prompt=user_prompt,
                temperature=0.0,
                json_mode=True,
                use_cache=False,
                preferred_provider=preferred_provider,
            )
            return self.parse_json_payload(retry_completion.text), retry_completion
