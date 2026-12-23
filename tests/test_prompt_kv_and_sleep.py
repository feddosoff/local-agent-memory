import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from lam.clients.decider import DeciderAnswer, DeciderBatchResult, DeciderQuestion, QuestionType
from lam.clients.llm import LLMMessage, LLMResponse
from lam.config import DeciderConfig, MemoryConfig
from lam.memory.fts_index import MemoryFTSIndex
from lam.memory.models import FailureCard, MemoryNode, NodeKind, NodeStatus, SessionOverlayFact, TaskWorkingState
from lam.memory.router import MemoryRouter
from lam.memory.sleep import ExtractedCandidate, GoldenRoutingCase, SleepConsolidator, VerifiedArtifact
from lam.memory.store import GitMemoryStore
from lam.runtime.prompt_builder import ThreeZonePromptBuilder


class StubExtractorLLM:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload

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
        assert json_schema is not None
        assert cache_prompt is False
        return LLMResponse(content=json.dumps(self.payload, ensure_ascii=False))


class ScriptedSleepDecider:
    def __init__(self, rel_choice: str = "supersedes", pm_choice: str = "misleading", route_score: float = 0.85) -> None:
        self.rel_choice = rel_choice
        self.pm_choice = pm_choice
        self.route_score = route_score

    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DeciderQuestion],
    ) -> DeciderBatchResult:
        answers = {}
        for qid, q in questions.items():
            if qid.startswith("rel_"):
                answers[qid] = DeciderAnswer(
                    question_id=qid,
                    type=q.type,
                    choice=self.rel_choice,
                    probabilities={self.rel_choice: 0.90},
                )
            elif qid.startswith("pm_"):
                answers[qid] = DeciderAnswer(
                    question_id=qid,
                    type=q.type,
                    choice=self.pm_choice,
                    probabilities={self.pm_choice: 0.88},
                )
            else:
                answers[qid] = DeciderAnswer(question_id=qid, type=q.type, noul=self.route_score)
        return DeciderBatchResult(answers=answers, elapsed_ms=7.0)


def test_zone0_prefix_is_byte_immutable_across_steps_and_epoch_rebase() -> None:
    tools = [
        {"type": "function", "function": {"name": "z_tool", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "a_tool", "parameters": {"type": "object"}}},
    ]
    builder = ThreeZonePromptBuilder(
        system_instructions="Static agent instructions.",
        frozen_head_sha="abcdef1234567890",
        frozen_index_md="- `rule-1` — always check exit code -> `nodes/mem_1.md`",
        tools=tools,
        thinking_policy="keep_within_epoch",
    )
    # Tool schema order must be deterministic (sorted alphabetically)
    assert [t["function"]["name"] for t in builder.tools] == ["a_tool", "z_tool"]

    ws = TaskWorkingState(goal="Fix parser")
    node = MemoryNode(
        id="mem_1",
        slug="rule-1",
        trigger="exit code",
        kind=NodeKind.CONSTRAINT,
        domain="cli",
        body="Always verify exit_code == 0.",
        status=NodeStatus.CONFIRMED,
    )

    p1 = builder.build(
        working_state=ws,
        epoch_idx=0,
        epoch_messages=[LLMMessage(role="assistant", content="Checking", reasoning_content="step 1 thought")],
        routed_nodes_this_step=[node],
        step_hint="[step 1/30]",
    )
    # Thinking content preserved inside current epoch (prevents mid-history KV invalidation)
    assert p1.messages[2]["reasoning_content"] == "step 1 thought"
    # Dynamically routed node is strictly in tail, never in Zone 0
    assert "Retrieved Memory Nodes" in p1.messages[-1]["content"]
    assert "Retrieved Memory Nodes" not in p1.messages[0]["content"]

    # After Epoch Rebase with SessionOverlay + FailureCard: Zone 0 bytes and digest MUST NOT change!
    ws.add_overlay_fact(SessionOverlayFact("db-port", NodeKind.FACT, "Postgres runs on 5433", "r1#step_2"))
    ws.add_failure_card(FailureCard(0, "psql -p 5432", "rc2:connrefused", "wrong port", "do not use 5432"))

    p2 = builder.build(working_state=ws, epoch_idx=1, epoch_messages=[], routed_nodes_this_step=[])
    assert p2.zone0_digest == p1.zone0_digest
    assert p2.messages[0] == p1.messages[0]
    assert "Postgres runs on 5433" in p2.messages[1]["content"]
    assert "DO NOT REPEAT" in p2.messages[1]["content"]


def test_zone1_stays_frozen_within_epoch_and_updates_on_rebase() -> None:
    builder = ThreeZonePromptBuilder(
        system_instructions="Static instructions.",
        frozen_head_sha="1111222233334444",
        frozen_index_md="",
    )
    ws = TaskWorkingState(goal="Fix git regression", workspace_snapshot="clean git working tree")

    p1 = builder.build(working_state=ws, epoch_idx=0, epoch_messages=[])
    assert "clean git working tree" in p1.messages[1]["content"]
    assert p1.zone1_digest != ""

    # Mutate workspace snapshot and overlay inside the SAME epoch 0
    ws.workspace_snapshot = "M pricing.py"
    ws.add_overlay_fact(SessionOverlayFact("discount-bug", NodeKind.FACT, "sign flipped in apply_discount", "r1#step_2"))

    p2 = builder.build(
        working_state=ws,
        epoch_idx=0,
        epoch_messages=[LLMMessage(role="assistant", content="Edited pricing.py")],
    )
    assert p2.zone1_digest == p1.zone1_digest
    assert p2.messages[1] == p1.messages[1]
    assert "M pricing.py" not in p2.messages[1]["content"]

    # After Epoch Rebase (epoch_idx=1), Zone 1 refreshes with the latest snapshot and overlay facts
    p3 = builder.build(working_state=ws, epoch_idx=1, epoch_messages=[])
    assert p3.zone1_digest != p1.zone1_digest
    assert "M pricing.py" in p3.messages[1]["content"]
    assert "sign flipped in apply_discount" in p3.messages[1]["content"]


def test_sleep_nli_supersede_and_golden_regression_revert(tmp_path: Path) -> None:
    store = GitMemoryStore(tmp_path / "mem")
    old = MemoryNode(
        id="mem_port_old",
        slug="db-port",
        trigger="database connection port",
        kind=NodeKind.CONSTRAINT,
        domain="db",
        body="Use port 5432.",
        status=NodeStatus.CONFIRMED,
        pinned=True,
    )
    store.add_node(old)
    idx = MemoryFTSIndex(store)
    decider = ScriptedSleepDecider(rel_choice="supersedes", route_score=0.88)
    router = MemoryRouter(idx, DeciderConfig(route_threshold=0.65), decider=decider)

    extractor = StubExtractorLLM(
        {
            "invariants": [
                {
                    "slug": "db-port",
                    "trigger": "database connection port",
                    "kind": "constraint",
                    "domain": "db",
                    "body": "Use port 5433 in staging container.",
                    "evidence_ref": "run_9#step_4",
                    "tags": ["db", "port"],
                    "paths": ["docker-compose.yml"],
                },
                {
                    # Missing evidence_ref -> MUST be dropped!
                    "slug": "unverified-guess",
                    "trigger": "guess",
                    "kind": "fact",
                    "domain": "db",
                    "body": "Unverified claim.",
                    "evidence_ref": "",
                },
            ]
        }
    )
    sleep = SleepConsolidator(store, idx, router, MemoryConfig(), llm=extractor, decider=decider)
    report = sleep.consolidate(
        run_id="run_9",
        task_goal="Connect to staging DB",
        task_succeeded=True,
        artifacts=[VerifiedArtifact(step_idx=4, action="psql -p 5433", exit_code=0, excerpt="connected")],
    )
    assert len(report.superseded_pairs) == 1
    assert store.get_node("mem_port_old").status == NodeStatus.SUPERSEDED  # type: ignore[union-attr]
    new_id = report.superseded_pairs[0][1]
    assert store.get_node(new_id).replaces == "mem_port_old"  # type: ignore[union-attr]

    # Now test Golden Routing Regression Gate: expect a node that disappears -> automatic git revert!
    failing_router = MemoryRouter(idx, DeciderConfig(route_threshold=0.95), decider=decider)
    sleep_gated = SleepConsolidator(store, idx, failing_router, MemoryConfig(), llm=None, decider=decider)
    bad_cand = ExtractedCandidate(
        slug="poison-rule",
        trigger="poison",
        kind=NodeKind.FACT,
        domain="db",
        body="Poisoned fact.",
        evidence_ref="run_10#step_1",
    )
    gated_report = sleep_gated.consolidate(
        run_id="run_10",
        task_goal="Test gate",
        task_succeeded=True,
        artifacts=[],
        candidates_override=[bad_cand],
        golden_cases=[
            GoldenRoutingCase(
                name="must_route_existing_node",
                query="database connection port",
                goal="connect db",
                expected_node_ids=(new_id,),
            )
        ],
    )
    assert gated_report.golden_gate_passed is False
    assert len(gated_report.quarantined_commits) == 1
    # Poisoned candidate was cleanly reverted from HEAD
    assert all(n.slug != "poison-rule" for n in store.list_nodes(active_only=True))
