"""OpenAI-compatible LLM client (defaults to local Ollama with >32k context window)."""

from __future__ import annotations

from typing import Any

import httpx
from openai import OpenAI

from enterprise_rag.config import Settings, get_settings


class LLMClient:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
        )

    def _is_ollama(self) -> bool:
        return "11434" in self.settings.llm_base_url or self.settings.llm_api_key == "ollama"

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> str:
        temp = self.settings.llm_temperature if temperature is None else temperature
        max_tok = self.settings.llm_max_tokens if max_tokens is None else max_tokens

        # Use Ollama native /api/chat so num_ctx (>32k) and num_gpu (driver fallback) are guaranteed
        if self._is_ollama():
            base = self.settings.llm_base_url.rstrip("/")
            if base.endswith("/v1"):
                base = base[:-3]
            options: dict[str, Any] = {
                "num_ctx": self.settings.llm_context_window,
                "temperature": temp,
                "num_predict": max_tok,
            }
            if self.settings.llm_num_gpu is not None:
                options["num_gpu"] = self.settings.llm_num_gpu
            with httpx.Client(trust_env=False, timeout=300.0) as client:
                resp = client.post(
                    f"{base}/api/chat",
                    json={
                        "model": self.settings.llm_model,
                        "messages": messages,
                        "stream": False,
                        "options": options,
                    },
                )
            resp.raise_for_status()
            return str(resp.json().get("message", {}).get("content", "")).strip()

        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=messages,
            temperature=temp,
            max_tokens=max_tok,
        )
        return (response.choices[0].message.content or "").strip()
