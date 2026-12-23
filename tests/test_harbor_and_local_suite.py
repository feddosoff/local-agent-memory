from pathlib import Path
import subprocess
import sys
from typing import Any, Sequence

from lam.clients.llm import LLMResponse, LLMUsage, ToolCall
from lam.config import AblationLevel, EpochConfig, HarnessConfig
from lam.eval.harbor_adapter import HarborAgentAdapter
from lam.eval.local_tbench_suite import materialize_local_tbench_suite, seed_suite_memory
from lam.memory.store import GitMemoryStore


class PortFixScriptedLLM:
    """Deterministic LLM that reads service.py, edits DEFAULT_PORT -> 5433 using retrieved memory, and verifies."""

    def __init__(self) -> None:
        self.step = 0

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
        self.step += 1
        usage = LLMUsage(prompt_tokens=400, completion_tokens=30, cached_tokens=320 if self.step > 1 else 0)
        if self.step == 1:
            return LLMResponse(
                content="Reading service.py",
                tool_calls=(ToolCall("t1", "read_file", {"path": "service.py"}),),
                usage=usage,
            )
        if self.step == 2:
            return LLMResponse(
                content="Updating port to 5433",
                tool_calls=(
                    ToolCall(
                        "t2",
                        "edit_file",
                        {"path": "service.py", "target": "DEFAULT_PORT = 5432", "replacement": "DEFAULT_PORT = 5433"},
                    ),
                ),
                usage=usage,
            )
        if self.step == 3:
            return LLMResponse(
                content="Verifying env_check.py",
                tool_calls=(ToolCall("t3", "run_shell", {"command": "python env_check.py"}),),
                usage=usage,
            )
        return LLMResponse(content="Port updated to 5433 and env_check.py passed.", usage=usage)


def test_all_5_local_tbench_tasks_start_failing_ground_truth(tmp_path: Path) -> None:
    specs = materialize_local_tbench_suite(tmp_path / "suite")
    assert len(specs) == 5
    for spec in specs:
        assert spec.instruction
        assert spec.verifier_test_path.exists()
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", "-q", str(spec.verifier_test_path)],
            cwd=str(spec.workspace_src),
            capture_output=True,
            text=True,
            check=False,
        )
        # Every benchmark task must start broken so a passing run genuinely proves a fix
        assert proc.returncode != 0, f"{spec.task_id} unexpectedly passed before any edits!"


def test_harbor_adapter_solves_local_task_and_verifies(tmp_path: Path) -> None:
    specs = materialize_local_tbench_suite(tmp_path / "suite")
    port_spec = next(s for s in specs if s.task_id == "tb_03_port_migration_trap")

    store = GitMemoryStore(tmp_path / "mem")
    seed_suite_memory(store)

    cfg = HarnessConfig(
        ablation=AblationLevel.A2_STATE_BM25,
        epoch=EpochConfig(max_steps_total=8),
    )
    adapter = HarborAgentAdapter(
        config=cfg,
        llm=PortFixScriptedLLM(),
        store=store,
        logs_root=tmp_path / "logs",
        python_exe=sys.executable,
    )
    ev = adapter.run_local_task(port_spec, work_root=tmp_path / "runs")
    assert ev.passed is True
    assert ev.metrics.steps == 4
    assert len(set(ev.run_result.zone0_digests)) == 1
    assert ev.metrics.kv_cache_hit_ratio > 0.5
