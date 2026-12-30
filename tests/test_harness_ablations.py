from pathlib import Path
from typing import Any, Mapping, Sequence

from lam.clients.decider import DeciderAnswer, DeciderBatchResult, DeciderQuestion, QuestionType
from lam.clients.llm import LLMResponse, LLMUsage, ToolCall
from lam.config import AblationLevel, EpochConfig, HarnessConfig, StuckConfig, TriageConfig
from lam.eval.ablations import AblationRunner, AblationTaskSpec
from lam.memory.models import MemoryNode, NodeKind, NodeStatus
from lam.memory.store import GitMemoryStore
from lam.runtime.harness import ToolExecutionResult


class ScriptedAblationLLM:
    """Simulates a realistic 35B/14B local model:
    - Without Failure Card or retrieved memory node, keeps retrying broken command `run_v1` in a loop.
    - When Failure Card OR retrieved memory node `use-flag-v2` appears in prompt, switches to `run_v2` and succeeds!
    """

    def __init__(self) -> None:
        self.calls = 0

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
        self.calls += 1
        full_text = "\n".join(str(m.get("content") or "") for m in messages)
        prompt_toks = max(50, len(full_text) // 4)
        # Simulate realistic KV prefix cache hits on step >= 2
        cached = int(prompt_toks * 0.78) if (cache_prompt and self.calls > 1) else 0
        usage = LLMUsage(prompt_tokens=prompt_toks, completion_tokens=40, cached_tokens=cached)

        if "PASSED_V2" in full_text:
            return LLMResponse(content="Fixed using v2 flag.", usage=usage)

        if "DO NOT REPEAT" in full_text or "Always pass --v2" in full_text:
            return LLMResponse(
                content="Switching approach based on memory / failure card.",
                tool_calls=(ToolCall(id=f"c_{self.calls}", name="shell", arguments={"cmd": "run_v2"}),),
                usage=usage,
            )

        return LLMResponse(
            content="Trying default command.",
            tool_calls=(ToolCall(id=f"c_{self.calls}", name="shell", arguments={"cmd": "run_v1"}),),
            usage=usage,
        )


class ScriptedSandbox:
    def __init__(self) -> None:
        self.solved = False

    def execute(self, call: ToolCall) -> ToolExecutionResult:
        cmd = call.arguments.get("cmd", "")
        if cmd == "run_v2":
            self.solved = True
            return ToolExecutionResult(stdout="PASSED_V2 all tests green\n", exit_code=0, diff_hash="fixed")

        noise = "\n".join(f"verbose build line {i} ..." for i in range(160))
        return ToolExecutionResult(
            stdout=noise + "\nAssertionError: legacy v1 protocol rejected\n",
            exit_code=1,
            diff_hash="unchanged",
        )


class SmartDecider:
    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DeciderQuestion],
    ) -> DeciderBatchResult:
        answers = {}
        for qid, q in questions.items():
            if q.type == QuestionType.NOUL:
                if "mem_v2_rule" in qid or qid.startswith("err_"):
                    answers[qid] = DeciderAnswer(question_id=qid, type=q.type, noul=0.91)
                else:
                    answers[qid] = DeciderAnswer(question_id=qid, type=q.type, noul=0.10)
            elif q.type == QuestionType.CHOICE:
                answers[qid] = DeciderAnswer(
                    question_id=qid,
                    type=q.type,
                    choice="spinning",
                    probabilities={"progressing": 0.1, "spinning": 0.85, "wrong_hypothesis": 0.05},
                )
        return DeciderBatchResult(answers=answers, elapsed_ms=14.0)


def test_ablation_ladder_a0_to_a3_end_to_end(tmp_path: Path) -> None:
    base_cfg = HarnessConfig(
        triage=TriageConfig(passthrough_max_tokens=120, triaged_max_tokens=200),
        epoch=EpochConfig(max_steps_per_epoch=5, max_steps_total=6),
        stuck=StuckConfig(repeat_error_threshold=2, max_rebases_before_stop=2),
    )

    def make_store(level: AblationLevel) -> GitMemoryStore:
        st = GitMemoryStore(tmp_path / f"mem_{level.value}")
        st.add_node(
            MemoryNode(
                id="mem_v2_rule",
                slug="use-flag-v2",
                trigger="legacy v1 protocol rejected",
                kind=NodeKind.CONSTRAINT,
                domain="cli",
                body="Always pass --v2 when running the verifier.",
                tags=("protocol", "v2", "verifier"),
                status=NodeStatus.CONFIRMED,
            )
        )
        return st

    sandboxes: list[ScriptedSandbox] = []

    def make_exec() -> ScriptedSandbox:
        sb = ScriptedSandbox()
        sandboxes.append(sb)
        return sb

    def make_verifier():
        sb = sandboxes[-1]
        return lambda: sb.solved

    runner = AblationRunner(
        base_config=base_cfg,
        make_llm=lambda _lvl, _tid: ScriptedAblationLLM(),
        make_store=make_store,
        logs_root=tmp_path / "logs",
        decider=SmartDecider(),
    )

    summary = runner.run(
        tasks=[
            AblationTaskSpec(
                task_id="t_protocol",
                goal="Run verifier and pass all checks",
                make_executor=make_exec,
                make_verifier=make_verifier,
            )
        ]
    )

    by_level = {r["ablation"]: r for r in summary.rows}
    # A0 and A1 get stuck repeating run_v1; A1 still slashes prompt tokens vs A0
    assert by_level["A0"]["resolved"] == 0
    assert by_level["A1"]["resolved"] == 0
    a0_run = next(r for r in summary.per_run if r.ablation == "A0")
    a1_run = next(r for r in summary.per_run if r.ablation == "A1")
    assert a1_run.prompt_tokens < a0_run.prompt_tokens

    # A2 (Epoch Rebase + Failure Card / BM25) and A3 (Full Decider) both solve the task!
    assert by_level["A2"]["resolved"] == 1
    assert by_level["A3"]["resolved"] == 1
    assert by_level["A3"]["decider_avg_ms"] > 0

    md_path, json_path = summary.save(tmp_path / "report")
    assert md_path.exists() and json_path.exists()
    md = md_path.read_text(encoding="utf-8")
    assert "| `A3` |" in md


def test_harness_recovers_from_truncated_empty_reply(tmp_path: Path) -> None:
    from lam.runtime.harness import CompoundAgentHarness

    class TruncatingThenWorkingLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            usage = LLMUsage(prompt_tokens=100, completion_tokens=50, cached_tokens=80)
            if self.calls == 1:
                # Simulates hitting max_output_tokens during thinking (no content, no tool calls)
                return LLMResponse(content="", tool_calls=(), finish_reason="length", usage=usage)
            if self.calls == 2:
                assert any("truncated or empty" in str(m.get("content", "")) for m in messages)
                return LLMResponse(
                    content="Calling tool now",
                    tool_calls=(ToolCall("t1", "shell", {"cmd": "run_v2"}),),
                    usage=usage,
                )
            return LLMResponse(content="All done.", usage=usage)

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_trunc")
    cfg = HarnessConfig(epoch=EpochConfig(max_steps_per_epoch=24, max_steps_total=6))
    harness = CompoundAgentHarness(config=cfg, llm=TruncatingThenWorkingLLM(), store=st, logs_root=tmp_path / "logs")
    res = harness.run_task(task_id="t_trunc", run_id="r1", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is True
    assert res.metrics.steps == 3


def test_llm_client_converts_truncated_tool_json_500_to_length() -> None:
    import httpx
    from lam.clients.llm import LLMClient
    from lam.config import LLMConfig

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "local"}]})
        return httpx.Response(
            500,
            json={
                "error": {
                    "code": 500,
                    "message": "Failed to parse tool call arguments as JSON: [json.exception.parse_error.101]",
                }
            },
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    llm = LLMClient(LLMConfig(), http_client=client)
    resp = llm.chat([{"role": "user", "content": "write big file"}])
    assert resp.finish_reason == "length"
    assert resp.tool_calls == ()
    assert resp.content == ""


def test_epoch_rebase_preserves_handoff_notes(tmp_path: Path) -> None:
    from lam.runtime.harness import CompoundAgentHarness

    seen_epoch1_text: list[str] = []

    class TwoStepRebaseLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            usage = LLMUsage(prompt_tokens=100, completion_tokens=20, cached_tokens=70)
            if self.calls == 1:
                return LLMResponse(
                    content="step1",
                    tool_calls=(ToolCall("t1", "shell", {"cmd": "run_v1"}),),
                    usage=usage,
                )
            if self.calls == 2:
                return LLMResponse(
                    content="step2",
                    tool_calls=(ToolCall("t2", "shell", {"cmd": "run_v1"}),),
                    usage=usage,
                )
            if self.calls == 3:
                seen_epoch1_text.append("\n".join(str(m.get("content", "")) for m in messages))
                return LLMResponse(
                    content="fixed",
                    tool_calls=(ToolCall("t3", "shell", {"cmd": "run_v2"}),),
                    usage=usage,
                )
            return LLMResponse(content="Done.", usage=usage)

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_handoff")
    cfg = HarnessConfig(
        epoch=EpochConfig(max_steps_per_epoch=2, max_steps_total=6),
        stuck=StuckConfig(repeat_error_threshold=5),
    )
    harness = CompoundAgentHarness(config=cfg, llm=TwoStepRebaseLLM(), store=st, logs_root=tmp_path / "logs")
    res = harness.run_task(task_id="t_handoff", run_id="r1", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is True
    assert res.metrics.rebases >= 1
    assert seen_epoch1_text
    assert "Prior Epoch Summary (Handoff):" in seen_epoch1_text[0]
    assert "run_v1" in seen_epoch1_text[0]


def test_malformed_raw_tool_call_returns_clean_error_without_executor_crash(tmp_path: Path) -> None:
    from lam.clients.llm import _parse_chat_response
    from lam.runtime.harness import CompoundAgentHarness

    huge_broken = '{"path":"/app/comp.py","content":"' + ("# comment\n" * 600)
    parsed = _parse_chat_response(
        {
            "choices": [
                {
                    "finish_reason": "length",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "function": {"name": "write_file", "arguments": huge_broken}}],
                    },
                }
            ]
        },
        elapsed_ms=10.0,
    )
    assert parsed.tool_calls[0].raw_arguments == "{}"
    assert "_raw" in parsed.tool_calls[0].arguments
    assert len(parsed.tool_calls[0].arguments["_raw"]) <= 300

    class BrokenThenGoodLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            usage = LLMUsage(prompt_tokens=80, completion_tokens=20, cached_tokens=50)
            if self.calls == 1:
                return parsed
            if self.calls == 2:
                assert any("Malformed or truncated JSON" in str(m.get("content", "")) for m in messages)
                return LLMResponse(content="ok", tool_calls=(ToolCall("t2", "shell", {"cmd": "run_v2"}),), usage=usage)
            return LLMResponse(content="Done.", usage=usage)

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_raw")
    harness = CompoundAgentHarness(
        config=HarnessConfig(epoch=EpochConfig(max_steps_per_epoch=24, max_steps_total=6)),
        llm=BrokenThenGoodLLM(),
        store=st,
        logs_root=tmp_path / "logs",
    )
    res = harness.run_task(task_id="t_raw", run_id="r1", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is True


def test_llm_client_surfaces_400_detail_and_context_overflow() -> None:
    import httpx
    import pytest
    from lam.clients.llm import ContextOverflowError, LLMClient
    from lam.config import LLMConfig

    def overflow_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "local"}]})
        return httpx.Response(
            400,
            json={"error": {"message": "request (34120 tokens) exceeds the available context size (32768 tokens)"}},
        )

    llm_ov = LLMClient(LLMConfig(), http_client=httpx.Client(transport=httpx.MockTransport(overflow_handler)))
    with pytest.raises(ContextOverflowError, match="exceeds the available context size"):
        llm_ov.chat([{"role": "user", "content": "huge"}])

    def bad_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "local"}]})
        return httpx.Response(400, json={"error": {"message": "invalid schema parameter foo"}})

    llm_bad = LLMClient(LLMConfig(), http_client=httpx.Client(transport=httpx.MockTransport(bad_handler)))
    with pytest.raises(httpx.HTTPStatusError, match="invalid schema parameter foo"):
        llm_bad.chat([{"role": "user", "content": "bad"}])


def test_harness_recovers_from_context_overflow_via_epoch_rebase(tmp_path: Path) -> None:
    import httpx
    from lam.clients.llm import ContextOverflowError
    from lam.runtime.harness import CompoundAgentHarness

    class OverflowOnceLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 2:
                req = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
                resp = httpx.Response(400, text="exceeds the available context size", request=req)
                raise ContextOverflowError("exceeds the available context size", request=req, response=resp)
            usage = LLMUsage(prompt_tokens=100, completion_tokens=20, cached_tokens=70)
            if self.calls == 1:
                return LLMResponse(content="try", tool_calls=(ToolCall("t1", "shell", {"cmd": "run_v1"}),), usage=usage)
            if self.calls == 3:
                return LLMResponse(content="retry", tool_calls=(ToolCall("t2", "shell", {"cmd": "run_v2"}),), usage=usage)
            return LLMResponse(content="Done.", usage=usage)

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_ov")
    harness = CompoundAgentHarness(
        config=HarnessConfig(epoch=EpochConfig(max_steps_per_epoch=24, max_steps_total=6)),
        llm=OverflowOnceLLM(),
        store=st,
        logs_root=tmp_path / "logs",
    )
    res = harness.run_task(task_id="t_ov", run_id="r1", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is True
    assert res.metrics.context_overflow_recoveries == 1
    assert res.metrics.rebases >= 1
    assert res.metrics.stop_reason == "completed"


def test_harness_rebases_on_real_server_prompt_tokens_not_only_estimate(tmp_path: Path) -> None:
    from lam.config import LLMConfig
    from lam.runtime.harness import CompoundAgentHarness

    class HighRealTokensLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            if self.calls == 1:
                # Server reports 22k real tokens (> 0.65 * 32768 = 21299) despite tiny text estimate
                return LLMResponse(
                    content="step1",
                    tool_calls=(ToolCall("t1", "shell", {"cmd": "run_v1"}),),
                    usage=LLMUsage(prompt_tokens=22000, completion_tokens=20, cached_tokens=10000),
                )
            if self.calls == 2:
                return LLMResponse(
                    content="step2",
                    tool_calls=(ToolCall("t2", "shell", {"cmd": "run_v2"}),),
                    usage=LLMUsage(prompt_tokens=500, completion_tokens=20, cached_tokens=300),
                )
            return LLMResponse(content="Done.", usage=LLMUsage(prompt_tokens=600, completion_tokens=10, cached_tokens=500))

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_real_tok")
    cfg = HarnessConfig(
        llm=LLMConfig(ctx_size=32768),
        epoch=EpochConfig(rebase_context_ratio=0.65, max_steps_per_epoch=24, max_steps_total=6),
        stuck=StuckConfig(repeat_error_threshold=5),
    )
    harness = CompoundAgentHarness(config=cfg, llm=HighRealTokensLLM(), store=st, logs_root=tmp_path / "logs")
    res = harness.run_task(task_id="t_realtok", run_id="r1", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is True
    assert res.metrics.rebases == 1


def test_context_overflow_retry_failure_stops_cleanly_and_no_double_shift(tmp_path: Path) -> None:
    import httpx
    from lam.clients.llm import ContextOverflowError
    from lam.runtime.harness import CompoundAgentHarness

    class AlwaysOverflowLLM:
        def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            req = httpx.Request("POST", "http://127.0.0.1:8080/v1/chat/completions")
            resp = httpx.Response(400, text="exceeds the available context size", request=req)
            raise ContextOverflowError("exceeds the available context size", request=req, response=resp)

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_ov_fail")
    harness = CompoundAgentHarness(
        config=HarnessConfig(epoch=EpochConfig(max_steps_per_epoch=24, max_steps_total=6)),
        llm=AlwaysOverflowLLM(),
        store=st,
        logs_root=tmp_path / "logs",
    )
    res = harness.run_task(task_id="t_ov_fail", run_id="r1", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is False
    assert res.metrics.stop_reason == "context_overflow"
    assert res.metrics.context_shifts == 1


def test_non_dict_tool_json_and_dynamic_max_tokens_bump(tmp_path: Path) -> None:
    from lam.clients.llm import _parse_chat_response
    from lam.config import LLMConfig
    from lam.runtime.harness import CompoundAgentHarness

    parsed_null = _parse_chat_response(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "function": {"name": "read_file", "arguments": "null"}}],
                    },
                }
            ]
        },
        elapsed_ms=5.0,
    )
    assert "_raw" in parsed_null.tool_calls[0].arguments

    seen_max_tokens: list[int | None] = []

    class TruncThenBumpLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: Sequence[dict[str, Any]], *, max_tokens: int | None = None, **kwargs: Any) -> LLMResponse:
            self.calls += 1
            seen_max_tokens.append(max_tokens)
            usage = LLMUsage(prompt_tokens=80, completion_tokens=20, cached_tokens=50)
            if self.calls == 1:
                return LLMResponse(content="", tool_calls=(), finish_reason="length", reasoning_content="long dead think", usage=usage)
            if self.calls == 2:
                # Dead reasoning_content must not linger in retry prompt
                assert all(not m.get("reasoning_content") for m in messages)
                return LLMResponse(content="ok", tool_calls=(ToolCall("t2", "shell", {"cmd": "run_v2"}),), usage=usage)
            return LLMResponse(content="Done.", usage=usage)

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_bump")
    cfg = HarnessConfig(
        llm=LLMConfig(max_output_tokens=2560),
        epoch=EpochConfig(max_steps_per_epoch=24, max_steps_total=6),
    )
    harness = CompoundAgentHarness(config=cfg, llm=TruncThenBumpLLM(), store=st, logs_root=tmp_path / "logs")
    res = harness.run_task(task_id="t_bump", run_id="r1", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is True
    assert seen_max_tokens[0] is None
    assert seen_max_tokens[1] == 4096
    assert seen_max_tokens[2] is None


def test_parallel_tool_calls_keep_separate_logs(tmp_path: Path) -> None:
    from lam.runtime.harness import CompoundAgentHarness

    class ParallelLLM:
        def __init__(self) -> None:
            self.calls = 0

        def chat(self, messages: Sequence[dict[str, Any]], **kwargs: Any) -> LLMResponse:
            self.calls += 1
            usage = LLMUsage(prompt_tokens=80, completion_tokens=20, cached_tokens=50)
            if self.calls == 1:
                return LLMResponse(
                    content="run both",
                    tool_calls=(
                        ToolCall("c1", "shell", {"cmd": "run_v1"}),
                        ToolCall("c2", "shell", {"cmd": "run_v2"}),
                    ),
                    usage=usage,
                )
            return LLMResponse(content="Done.", usage=usage)

    sb = ScriptedSandbox()
    st = GitMemoryStore(tmp_path / "mem_par")
    harness = CompoundAgentHarness(
        config=HarnessConfig(epoch=EpochConfig(max_steps_per_epoch=24, max_steps_total=6)),
        llm=ParallelLLM(),
        store=st,
        logs_root=tmp_path / "logs",
    )
    res = harness.run_task(task_id="t_par", run_id="r_par", goal="Fix it", executor=sb, verifier=lambda: sb.solved)
    assert res.resolved is True
    assert (tmp_path / "logs" / "r_par" / "step_001_01.log").exists()
    assert (tmp_path / "logs" / "r_par" / "step_001_02.log").exists()
