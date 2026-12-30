import json
from pathlib import Path
from typing import Any, Mapping

import httpx

from lam.clients.decider import (
    DeciderAnswer,
    DeciderBatchResult,
    DeciderQuestion,
    QuestionType,
    SystemOneDeciderClient,
)
from lam.config import DeciderConfig
from lam.memory.fts_index import MemoryFTSIndex
from lam.memory.models import MemoryNode, NodeKind, NodeStatus
from lam.memory.router import MemoryRouter
from lam.memory.store import GitMemoryStore


class StubDecider:
    def __init__(self, scores_by_qid: dict[str, float]) -> None:
        self.scores = scores_by_qid
        self.calls = 0

    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DeciderQuestion],
    ) -> DeciderBatchResult:
        self.calls += 1
        answers = {}
        for qid, q in questions.items():
            val = self.scores.get(qid, 0.05)
            answers[qid] = DeciderAnswer(question_id=qid, type=q.type, noul=val)
        return DeciderBatchResult(answers=answers, elapsed_ms=12.5)


def test_systemone_http_contract_noul_choice_score() -> None:
    captured: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/systemone"
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        return httpx.Response(
            200,
            json={
                "answers": {
                    "is_relevant": {"noul": 0.88},
                    "route": {
                        "choice": "technical",
                        "probabilities": {"billing": 0.05, "technical": 0.91, "other": 0.04},
                    },
                    "severity": {"score": 0.75},
                }
            },
        )

    client = SystemOneDeciderClient(
        DeciderConfig(base_url="http://127.0.0.1:8082"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    res = client.decide(
        state={"msg": "timeout in worker"},
        questions={
            "is_relevant": DeciderQuestion(QuestionType.NOUL, "Relevant to worker timeouts?"),
            "route": DeciderQuestion(
                QuestionType.CHOICE,
                "Pick team",
                criteria={"billing": "payments", "technical": "bugs", "other": "misc"},
            ),
            "severity": DeciderQuestion(QuestionType.SCORE, "Severity 0..1"),
        },
    )
    assert captured[0]["questions"]["is_relevant"]["type"] == "noul"
    assert res.answers["is_relevant"].noul == 0.88
    assert res.answers["route"].choice == "technical"
    assert res.answers["route"].confidence == 0.91
    assert res.answers["severity"].score == 0.75


def test_router_multilabel_tentative_penalty_and_zero_abstention(tmp_path: Path) -> None:
    store = GitMemoryStore(tmp_path / "mem")
    store.add_node(
        MemoryNode(
            id="mem_c1",
            slug="db-pool-limit",
            trigger="connection pool exhausted",
            kind=NodeKind.CONSTRAINT,
            domain="db",
            body="Max pool size is 8 in SQLite WAL mode.",
            status=NodeStatus.CONFIRMED,
            pinned=True,
        )
    )
    store.add_node(
        MemoryNode(
            id="mem_t1",
            slug="tentative-cache-hint",
            trigger="cache hint",
            kind=NodeKind.FACT,
            domain="db",
            body="Maybe set cache_size=-64000.",
            status=NodeStatus.TENTATIVE,
            pinned=True,
        )
    )
    idx = MemoryFTSIndex(store)

    # mem_t1 gets raw 0.70, minus 0.10 tentative penalty -> 0.60 < 0.65 threshold => filtered out!
    decider = StubDecider({"mem_mem_c1": 0.84, "mem_mem_t1": 0.70})
    cfg = DeciderConfig(route_threshold=0.65, tentative_penalty=0.10, max_injected_nodes=4)
    router = MemoryRouter(idx, cfg, decider=decider)

    decision = router.route(query="db pool timeout", goal="fix db", run_id="r1", step_idx=1)
    assert [r.node.id for r in decision.selected] == ["mem_c1"]
    assert decider.calls == 1
    assert idx.run_injected_node_ids("r1") == ["mem_c1"]

    # When nothing passes threshold -> abstains cleanly with 0 nodes
    cold_decider = StubDecider({"mem_mem_c1": 0.20, "mem_mem_t1": 0.15})
    cold_router = MemoryRouter(idx, cfg, decider=cold_decider)
    empty = cold_router.route(query="unrelated css color", goal="change button color")
    assert empty.selected == ()


def test_systemone_clips_oversized_state_and_survives_500() -> None:
    captured_sizes: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_sizes.append(len(json.dumps(body["state"], ensure_ascii=False)))
        return httpx.Response(500, json={"error": {"message": "input (9858 tokens) is too large to process"}})

    client = SystemOneDeciderClient(
        DeciderConfig(base_url="http://127.0.0.1:8082"),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    huge_state = {
        "task_goal": "g" * 5000,
        "recent_steps": [{"step": i, "action": "x" * 20000} for i in range(4)],
    }
    res = client.decide(
        state=huge_state,
        questions={"q1": DeciderQuestion(QuestionType.CHOICE, "pick", criteria={"a": "a", "b": "b"})},
    )
    assert captured_sizes[0] <= 4600
    assert res.answers == {}
    assert res.raw.get("status_code") == 500


def test_model_agnostic_env_overrides_and_extra_body() -> None:
    from dataclasses import replace
    from lam.clients.llm import LLMClient
    from lam.config import AblationLevel, apply_env_overrides, load_config

    cfg = load_config(None, ablation=AblationLevel.A3_DECIDER_FULL, use_env=False)
    over = apply_env_overrides(
        cfg,
        env={
            "LAM_LLM_URL": "http://127.0.0.1:9000/v1",
            "LAM_LLM_MODEL": "qwen38-27b-q3",
            "LAM_LLM_CTX_SIZE": "65536",
            "LAM_LLM_MAX_OUTPUT_TOKENS": "4096",
            "LAM_LLM_TEMPERATURE": "0.2",
            "LAM_DECIDER_MODEL_PATH": r"models\kev\Kev-4B-Q8_0.gguf",
            "LAM_DECIDER_THRESHOLD": "0.40",
            "LAM_DECIDER_STATE_MAX_CHARS": "8000",
            "LAM_DECIDER_QUESTION_TEMPLATE": "Does the query relate to '{trigger}' ({slug})?",
        },
    )
    assert over.llm.base_url == "http://127.0.0.1:9000/v1"
    assert over.llm.server_url == "http://127.0.0.1:9000"
    assert over.llm.model == "qwen38-27b-q3"
    assert over.llm.ctx_size == 65536
    assert over.llm.max_output_tokens == 4096
    assert over.llm.temperature == 0.2
    assert over.decider.route_threshold == 0.40
    assert over.decider.state_max_chars == 8000
    assert SystemOneDeciderClient(over.decider).active_model_name == "Kev-4B-Q8_0"

    disabled = apply_env_overrides(over, env={"LAM_DECIDER_ENABLED": "false"})
    assert disabled.decider_enabled is False

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "custom-model"}]})
        captured.update(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}]},
        )

    llm = LLMClient(
        replace(over.llm, extra_body={"chat_template_kwargs": {"enable_thinking": False}, "model": "should_not_override"}),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    llm.chat([{"role": "user", "content": "hi"}])
    assert captured["model"] == "custom-model"
    assert captured["chat_template_kwargs"] == {"enable_thinking": False}


def test_router_uses_configurable_question_template(tmp_path: Path) -> None:
    seen_instr: list[str] = []

    class CaptureDecider:
        def decide(
            self,
            state: str | dict[str, Any] | list[Any],
            questions: Mapping[str, DeciderQuestion],
        ) -> DeciderBatchResult:
            seen_instr.extend(q.instructions for q in questions.values())
            return DeciderBatchResult(
                answers={qid: DeciderAnswer(qid, q.type, noul=0.80) for qid, q in questions.items()},
                elapsed_ms=1.0,
            )

    store = GitMemoryStore(tmp_path / "mem_tmpl")
    store.add_node(
        MemoryNode(
            id="mem_tmpl_1",
            slug="jwt-ttl",
            trigger="JWT access token TTL",
            kind=NodeKind.CONSTRAINT,
            domain="auth",
            body="Access TTL is 15m.",
            tags=("jwt", "ttl"),
            status=NodeStatus.CONFIRMED,
        )
    )
    idx = MemoryFTSIndex(store)
    cfg = DeciderConfig(question_prompt_template="Check [{kind}/{slug}]: {trigger}", route_threshold=0.5)
    router = MemoryRouter(idx, cfg, decider=CaptureDecider())
    router.route(query="JWT access token TTL", goal="auth")
    assert seen_instr == ["Check [constraint/jwt-ttl]: JWT access token TTL"]
