from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

_DOTENV_LOADED = False


@dataclass
class LLMCallResult:
    content: str
    model: str | None
    agent: str
    step: str
    duration_seconds: float
    usage: dict[str, int] = field(default_factory=dict)
    estimated: bool = False
    available: bool = True
    success: bool = True
    summary: str = ""
    error: str | None = None
    timeout_seconds: int | float | tuple[int | float, int | float] | None = None
    streaming_used: bool = False


class LLMClient:
    def __init__(
        self,
        *,
        provider: str = "doubao",
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.2,
    ):
        self.provider = _normalize_provider(provider)
        self.api_key = api_key or _env_value(self.provider, "API_KEY")
        self.base_url = (base_url or _env_value(self.provider, "BASE_URL") or _default_base_url(self.provider)).rstrip("/")
        self.model = _resolve_model(self.provider, model)
        self.temperature = temperature
        self.last_call: LLMCallResult | None = None
        self.call_results: list[LLMCallResult] = []

    def available(self) -> bool:
        return bool(self.api_key and self.base_url and self.model)

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        return self.complete_with_usage(system_prompt, user_prompt).content

    def complete_with_usage(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        agent: str = "unknown",
        step: str = "complete",
        timeout: int | float | tuple[int | float, int | float] | None = None,
        stream: bool = False,
        max_tokens: int | None = None,
    ) -> LLMCallResult:
        started = time.perf_counter()
        request_timeout = timeout if timeout is not None else 120
        if not self.available():
            result = LLMCallResult(
                content="",
                model=self.model,
                agent=agent,
                step=step,
                duration_seconds=time.perf_counter() - started,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                estimated=False,
                available=False,
                success=False,
                summary=f"LLM unavailable for provider={self.provider}; ComboScope will fail fast for this LLM-led step.",
                timeout_seconds=request_timeout,
                streaming_used=False,
            )
            self.last_call = result
            self.call_results.append(result)
            return result
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload: dict[str, Any] = {"model": self.model, "messages": messages}
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if stream:
            payload["stream"] = True
        if _deepseek_thinking_enabled(self.provider, self.model):
            payload["thinking"] = {"type": _env_value(self.provider, "THINKING") or "enabled"}
            payload["reasoning_effort"] = _env_value(self.provider, "REASONING_EFFORT") or "high"
        else:
            payload["temperature"] = self.temperature
        try:
            request_kwargs: dict[str, Any] = {
                "headers": {"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                "json": payload,
                "timeout": request_timeout,
            }
            if stream:
                request_kwargs["stream"] = True
            response = requests.post(f"{self.base_url}/chat/completions", **request_kwargs)
            response.raise_for_status()
            if stream:
                content, data = _content_from_stream_response(response)
            else:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
            usage, estimated = _usage_from_response(data, system_prompt, user_prompt, content)
            result = LLMCallResult(
                content=content,
                model=self.model,
                agent=agent,
                step=step,
                duration_seconds=time.perf_counter() - started,
                usage=usage,
                estimated=estimated,
                available=True,
                success=True,
                summary=_summarize_call(system_prompt, user_prompt, content),
                timeout_seconds=request_timeout,
                streaming_used=stream,
            )
        except Exception as exc:  # noqa: BLE001 - callers decide whether to fail fast after recording evidence.
            result = LLMCallResult(
                content="",
                model=self.model,
                agent=agent,
                step=step,
                duration_seconds=time.perf_counter() - started,
                usage={"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                estimated=False,
                available=True,
                success=False,
                summary=_summarize_call(system_prompt, user_prompt, ""),
                error=str(exc),
                timeout_seconds=request_timeout,
                streaming_used=stream,
            )
        self.last_call = result
        self.call_results.append(result)
        return result

    def skylark(self, prompt: str) -> str:
        return self.complete("", prompt)


class DoubaoClient(LLMClient):
    def __init__(self, model: str | None = None):
        super().__init__(provider="doubao", model=model)


def create_llm_client(provider: str | None = None, model: str | None = None) -> LLMClient:
    _load_dotenv_once()
    resolved_provider = provider or os.environ.get("COMBOSCOPE_LLM_PROVIDER") or _provider_from_model(model) or "doubao"
    return LLMClient(provider=resolved_provider, model=None if model == resolved_provider else model)


def _normalize_provider(provider: str) -> str:
    value = provider.strip().lower().replace("_", "-")
    if value in {"openai", "generic", "llm"}:
        return "openai-compatible"
    return value


def _provider_from_model(model: str | None) -> str | None:
    if not model:
        return None
    normalized = model.strip().lower()
    if normalized in {"doubao", "deepseek", "openai-compatible"}:
        return normalized
    if normalized.startswith("deepseek-"):
        return "deepseek"
    return None


def _resolve_model(provider: str, model: str | None) -> str | None:
    if model and model != provider:
        return model
    return _env_value(provider, "MODEL") or _default_model(provider)


def _env_value(provider: str, suffix: str) -> str | None:
    prefix = _env_prefix(provider)
    value = os.environ.get(f"{prefix}_{suffix}")
    if value:
        return value
    if provider == "openai-compatible":
        return os.environ.get(f"LLM_{suffix}")
    return None


def _env_prefix(provider: str) -> str:
    if provider == "openai-compatible":
        return "LLM"
    return provider.upper().replace("-", "_")


def _default_base_url(provider: str) -> str:
    if provider == "deepseek":
        return "https://api.deepseek.com"
    return ""


def _default_model(provider: str) -> str | None:
    if provider == "deepseek":
        return "deepseek-v4-pro"
    return None


def _deepseek_thinking_enabled(provider: str, model: str | None) -> bool:
    if provider != "deepseek" or not model:
        return False
    setting = (_env_value(provider, "THINKING") or "enabled").strip().lower()
    return model.lower() == "deepseek-v4-pro" and setting != "disabled"


def _usage_from_response(data: dict[str, Any], system_prompt: str, user_prompt: str, content: str) -> tuple[dict[str, int], bool]:
    usage = data.get("usage")
    if isinstance(usage, dict):
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or prompt_tokens + completion_tokens)
        return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": total_tokens}, False
    prompt_tokens = _estimate_tokens(system_prompt + "\n" + user_prompt)
    completion_tokens = _estimate_tokens(content)
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens, "total_tokens": prompt_tokens + completion_tokens}, True


def _content_from_stream_response(response: Any) -> tuple[str, dict[str, Any]]:
    chunks: list[str] = []
    final_data: dict[str, Any] = {}
    for raw_line in response.iter_lines(decode_unicode=True):
        if not raw_line:
            continue
        line = str(raw_line).strip()
        if line.startswith("data:"):
            line = line[len("data:") :].strip()
        if line == "[DONE]":
            break
        try:
            data = json_loads(line)
        except Exception:
            continue
        final_data = data
        choices = data.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        message = choices[0].get("message") or {}
        text = delta.get("content") if isinstance(delta, dict) else None
        if text is None and isinstance(message, dict):
            text = message.get("content")
        if text:
            chunks.append(str(text))
    content = "".join(chunks)
    if not final_data:
        final_data = {"choices": [{"message": {"content": content}}]}
    return content, final_data


def json_loads(text: str) -> dict[str, Any]:
    import json

    value = json.loads(text)
    return value if isinstance(value, dict) else {}


def _load_dotenv_once() -> None:
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value


def _estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _summarize_call(system_prompt: str, user_prompt: str, content: str) -> str:
    return (
        f"system_chars={len(system_prompt)}, "
        f"user_chars={len(user_prompt)}, "
        f"output_chars={len(content)}"
    )
