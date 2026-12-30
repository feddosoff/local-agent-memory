from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Protocol, Sequence

import httpx

from lam.config import LLMConfig


class ContextOverflowError(httpx.HTTPStatusError):
    """Raised when llama-server rejects a request with HTTP 400 due to context window overflow."""


_CONTEXT_OVERFLOW_MARKERS: tuple[str, ...] = (
    "exceeds the available context",
    "context size",
    "n_ctx",
    "prompt is too long",
    "context length",
    "maximum context",
    "too many tokens",
)


def _is_context_overflow_400(text: str) -> bool:
    low = (text or "").lower()
    if any(m in low for m in _CONTEXT_OVERFLOW_MARKERS):
        return True
    try:
        parsed = json.loads(text)
        err_type = str(((parsed.get("error") or {}).get("type")) or "").lower()
        return err_type == "exceed_context_size_error"
    except Exception:
        return False


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    raw_arguments: str = ""


@dataclass(frozen=True)
class LLMUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    prompt_ms: float = 0.0
    predicted_ms: float = 0.0
    elapsed_ms: float = 0.0

    @property
    def cache_hit_ratio(self) -> float:
        total = self.prompt_tokens
        if total <= 0:
            return 0.0
        return min(1.0, max(0.0, self.cached_tokens / total))


@dataclass(frozen=True)
class LLMMessage:
    role: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    tool_call_id: str | None = None
    name: str | None = None
    reasoning_content: str | None = None

    def to_openai_dict(self, *, keep_reasoning: bool = True) -> dict[str, Any]:
        payload: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_call_id is not None:
            payload["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            payload["name"] = self.name
        if self.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.name,
                        "arguments": tc.raw_arguments
                        if tc.raw_arguments
                        else json.dumps(tc.arguments, ensure_ascii=False, sort_keys=True),
                    },
                }
                for tc in self.tool_calls
            ]
        if keep_reasoning and self.reasoning_content:
            payload["reasoning_content"] = self.reasoning_content
        return payload


@dataclass(frozen=True)
class LLMResponse:
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    reasoning_content: str | None = None
    finish_reason: str = "stop"
    usage: LLMUsage = field(default_factory=LLMUsage)
    raw: dict[str, Any] = field(default_factory=dict)


class LLMBackend(Protocol):
    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
        cache_prompt: bool = True,
    ) -> LLMResponse: ...


class LLMClient:
    """HTTP client for llama-server (OpenAI-compatible /v1/chat/completions + slot/cache telemetry)."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=config.timeout_s)
        self._resolved_model: str | None = None

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def health(self) -> bool:
        try:
            r = self._client.get(f"{self.config.server_url}/health", timeout=5.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    @property
    def active_model_name(self) -> str:
        return self._resolved_model or self.config.model

    def resolve_model(self) -> str:
        """Auto-resolve active model ID between router mode (profile name) and single mode (local)."""
        if self._resolved_model:
            return self._resolved_model
        try:
            r = self._client.get(f"{self.config.base_url}/models", timeout=5.0)
            if r.status_code == 200:
                ids = [m.get("id", "") for m in r.json().get("data", []) if isinstance(m, dict)]
                if self.config.model in ids:
                    self._resolved_model = self.config.model
                    return self._resolved_model
                if self.config.fallback_model in ids:
                    self._resolved_model = self.config.fallback_model
                    return self._resolved_model
                if ids:
                    self._resolved_model = ids[0]
                    return self._resolved_model
        except httpx.HTTPError:
            pass
        return self.config.model

    def chat(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        tools: Sequence[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_schema: dict[str, Any] | None = None,
        cache_prompt: bool = True,
    ) -> LLMResponse:
        model_id = self.resolve_model()
        body: dict[str, Any] = {
            "model": model_id,
            "messages": list(messages),
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_output_tokens if max_tokens is None else max_tokens,
            "cache_prompt": cache_prompt,
        }
        if self.config.extra_body:
            for k, v in self.config.extra_body.items():
                body.setdefault(k, v)
        if tools:
            # Deterministic ordering is mandatory so Zone 0 KV prefix never drifts
            body["tools"] = sorted(
                tools,
                key=lambda t: t.get("function", {}).get("name", ""),
            )
        if json_schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "structured_output",
                    "strict": True,
                    "schema": json_schema,
                },
            }

        t0 = time.perf_counter()
        headers = {"Authorization": f"Bearer {self.config.api_key}"}
        resp: httpx.Response | None = None
        for attempt in range(2):
            resp = self._client.post(
                f"{self.config.base_url}/chat/completions",
                json=body,
                headers=headers,
            )
            if resp.status_code in (502, 503, 504) and attempt == 0:
                time.sleep(1.5)
                continue
            break
        assert resp is not None
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code == 500:
            err_text = resp.text or ""
            low_err = err_text.lower()
            if "failed to parse tool call arguments" in low_err or ("tool call" in low_err and "parse_error" in low_err):
                # llama-server returns HTTP 500 when max_tokens truncates a JSON tool-call argument mid-string.
                return LLMResponse(
                    content="",
                    tool_calls=(),
                    finish_reason="length",
                    usage=LLMUsage(elapsed_ms=elapsed_ms),
                    raw={"error": err_text[:500]},
                )
        if resp.status_code == 400:
            full_text = resp.text or ""
            detail = " ".join(full_text.split())[:400]
            msg = (
                f"HTTP 400 from {self.config.base_url}/chat/completions: {detail}"
                if detail
                else f"HTTP 400 from {self.config.base_url}/chat/completions"
            )
            if _is_context_overflow_400(full_text):
                raise ContextOverflowError(msg, request=resp.request, response=resp)
            raise httpx.HTTPStatusError(msg, request=resp.request, response=resp)
        resp.raise_for_status()
        data = resp.json()
        return _parse_chat_response(data, elapsed_ms)

    def save_slot(self, filename: str, slot_id: int = 0) -> bool:
        """Persist warmed Zone 0 KV prefix to --slot-save-path on disk."""
        r = self._client.post(
            f"{self.config.server_url}/slots/{slot_id}",
            params={"action": "save"},
            json={"filename": filename},
            timeout=60.0,
        )
        return r.status_code == 200

    def restore_slot(self, filename: str, slot_id: int = 0) -> bool:
        """Restore warmed Zone 0 KV prefix from --slot-save-path."""
        r = self._client.post(
            f"{self.config.server_url}/slots/{slot_id}",
            params={"action": "restore"},
            json={"filename": filename},
            timeout=60.0,
        )
        return r.status_code == 200


def _parse_chat_response(data: dict[str, Any], elapsed_ms: float) -> LLMResponse:
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    content = msg.get("content") or ""
    reasoning = msg.get("reasoning_content")
    finish_reason = choice.get("finish_reason") or "stop"

    parsed_calls: list[ToolCall] = []
    for tc in msg.get("tool_calls") or []:
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments") or "{}"
        try:
            loaded = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            if not isinstance(loaded, dict):
                raise json.JSONDecodeError("expected JSON object for tool arguments", str(raw_args), 0)
            args_dict = loaded
            stored_raw = raw_args if isinstance(raw_args, str) else json.dumps(args_dict)
        except (json.JSONDecodeError, TypeError, ValueError):
            args_dict = {"_raw": raw_args[:300] if isinstance(raw_args, str) else str(raw_args)[:300]}
            # Never store huge truncated/malformed JSON in turn history (bloats context & busts KV cache)
            stored_raw = "{}"
        parsed_calls.append(
            ToolCall(
                id=str(tc.get("id") or f"call_{len(parsed_calls)}"),
                name=str(fn.get("name") or ""),
                arguments=args_dict,
                raw_arguments=stored_raw,
            )
        )

    usage_raw = data.get("usage") or {}
    timings = data.get("timings") or {}
    prompt_tokens = int(usage_raw.get("prompt_tokens") or 0)
    completion_tokens = int(usage_raw.get("completion_tokens") or 0)

    # llama-server reports cached tokens either in timings.cache_n or usage.prompt_tokens_details.cached_tokens
    details = usage_raw.get("prompt_tokens_details") or {}
    cached_tokens = int(details.get("cached_tokens") or timings.get("cache_n") or 0)
    if prompt_tokens == 0 and timings:
        prompt_tokens = int(timings.get("cache_n") or 0) + int(timings.get("prompt_n") or 0)

    usage = LLMUsage(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cached_tokens=cached_tokens,
        prompt_ms=float(timings.get("prompt_ms") or 0.0),
        predicted_ms=float(timings.get("predicted_ms") or 0.0),
        elapsed_ms=elapsed_ms,
    )
    return LLMResponse(
        content=content,
        tool_calls=tuple(parsed_calls),
        reasoning_content=reasoning,
        finish_reason=finish_reason,
        usage=usage,
        raw=data,
    )
