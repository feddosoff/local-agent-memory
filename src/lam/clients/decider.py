from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
import time
from typing import Any, Mapping, Protocol

import httpx

from lam.config import DeciderConfig


class QuestionType(str, Enum):
    """Native llama.cpp /v1/systemone question types (0 generated output tokens)."""

    NOUL = "noul"      # Calibrated binary probability in [0.0, 1.0]
    CHOICE = "choice"  # Categorical selection over explicit criteria keys
    SCORE = "score"    # Probability-weighted ordinal score


@dataclass(frozen=True)
class DeciderQuestion:
    type: QuestionType
    instructions: str
    criteria: dict[str, str] | None = None

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "type": self.type.value,
            "instructions": self.instructions,
        }
        if self.criteria:
            payload["criteria"] = dict(self.criteria)
        return payload


@dataclass(frozen=True)
class DeciderAnswer:
    question_id: str
    type: QuestionType
    noul: float | None = None
    choice: str | None = None
    score: float | None = None
    probabilities: dict[str, float] = field(default_factory=dict)

    @property
    def confidence(self) -> float:
        """Unified [0.0, 1.0] confidence scalar for thresholds and ranking."""
        if self.noul is not None:
            return float(self.noul)
        if self.choice is not None and self.probabilities:
            return float(self.probabilities.get(self.choice, 0.0))
        if self.score is not None:
            return float(self.score)
        return 0.0


@dataclass(frozen=True)
class DeciderBatchResult:
    answers: dict[str, DeciderAnswer]
    elapsed_ms: float
    raw: dict[str, Any] = field(default_factory=dict)


class DeciderBackend(Protocol):
    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DeciderQuestion],
    ) -> DeciderBatchResult: ...


class SystemOneDeciderClient:
    """Model-agnostic client for llama-server /v1/systemone (Laya / Julia-1 / Kev-4B / Lev / OpenJev / Clef)."""

    def __init__(
        self,
        config: DeciderConfig,
        *,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.config = config
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(timeout=config.timeout_s)

    @property
    def active_model_name(self) -> str:
        raw = self.config.model_path or self.config.model_filename or "systemone"
        return Path(raw.replace("\\", "/")).stem or "systemone"

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def health(self) -> bool:
        try:
            r = self._client.get(f"{self.config.base_url}/health", timeout=3.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DeciderQuestion],
    ) -> DeciderBatchResult:
        if not questions:
            return DeciderBatchResult(answers={}, elapsed_ms=0.0, raw={})

        safe_state = _clip_state_for_ctx(state, max_chars=self.config.state_max_chars)
        payload = {
            "state": safe_state,
            "questions": {qid: q.to_payload() for qid, q in questions.items()},
        }
        url = f"{self.config.base_url.rstrip('/')}/{self.config.endpoint.lstrip('/')}"
        t0 = time.perf_counter()
        resp = self._client.post(url, json=payload)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if resp.status_code >= 500:
            # Never crash an entire benchmark trial because the auxiliary CPU decider hit a batch/context limit
            return DeciderBatchResult(
                answers={},
                elapsed_ms=elapsed_ms,
                raw={"error": (resp.text or "")[:400], "status_code": resp.status_code},
            )
        resp.raise_for_status()
        data = resp.json()

        raw_answers = data.get("answers") or {}
        parsed: dict[str, DeciderAnswer] = {}
        for qid, q in questions.items():
            ans = raw_answers.get(qid)
            if ans is None:
                continue
            parsed[qid] = _parse_single_answer(qid, q.type, ans)

        return DeciderBatchResult(answers=parsed, elapsed_ms=elapsed_ms, raw=data)


def _clip_state_for_ctx(state: str | dict[str, Any] | list[Any], *, max_chars: int = 4500) -> str | dict[str, Any] | list[Any]:
    """Keep serialized decider state safely inside the decider's physical batch limit."""
    try:
        raw = json.dumps(state, ensure_ascii=False)
    except (TypeError, ValueError):
        raw = str(state)
    if len(raw) <= max_chars:
        return state
    if isinstance(state, str):
        return state[:max_chars]
    # Recursively cap string fields first so JSON structure stays readable for ModernBERT
    def _trim(obj: Any, lim: int = 300) -> Any:
        if isinstance(obj, str):
            return obj[:lim] + ("..." if len(obj) > lim else "")
        if isinstance(obj, dict):
            return {str(k): _trim(v, lim) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_trim(x, lim) for x in obj[:12]]
        return obj

    trimmed = _trim(state, 300)
    raw2 = json.dumps(trimmed, ensure_ascii=False)
    if len(raw2) <= max_chars:
        return trimmed
    return raw2[:max_chars]


def _parse_single_answer(qid: str, qtype: QuestionType, ans: Any) -> DeciderAnswer:
    # Handle both dict form {"noul": 0.87} and scalar shorthand if a server revision emits one
    if isinstance(ans, (int, float)):
        if qtype == QuestionType.NOUL:
            return DeciderAnswer(question_id=qid, type=qtype, noul=float(ans))
        return DeciderAnswer(question_id=qid, type=qtype, score=float(ans))
    if isinstance(ans, str):
        return DeciderAnswer(question_id=qid, type=qtype, choice=ans)
    if not isinstance(ans, dict):
        return DeciderAnswer(question_id=qid, type=qtype)

    probs_raw = ans.get("probabilities") or ans.get("probs") or {}
    probs = {str(k): float(v) for k, v in probs_raw.items()} if isinstance(probs_raw, dict) else {}

    noul_val = ans.get("noul")
    if noul_val is None and qtype == QuestionType.NOUL and "value" in ans:
        noul_val = ans["value"]
    if noul_val is None and qtype == QuestionType.NOUL and "probability" in ans:
        noul_val = ans["probability"]

    choice_val = ans.get("choice")
    if choice_val is None and qtype == QuestionType.CHOICE and "value" in ans:
        choice_val = ans["value"]

    score_val = ans.get("score")
    if score_val is None and qtype == QuestionType.SCORE and "value" in ans:
        score_val = ans["value"]

    return DeciderAnswer(
        question_id=qid,
        type=qtype,
        noul=float(noul_val) if noul_val is not None else None,
        choice=str(choice_val) if choice_val is not None else None,
        score=float(score_val) if score_val is not None else None,
        probabilities=probs,
    )
