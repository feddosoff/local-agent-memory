import asyncio
import importlib
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any, Sequence

import pytest

pytest.importorskip("harbor")

from harbor.agents.base import BaseAgent
from harbor.environments.base import ExecResult
from harbor.models.agent.context import AgentContext

from lam.clients.llm import LLMResponse, LLMUsage, ToolCall
from lam.eval.harbor_plugin import HarborEnvironmentExecutor, LamHarborAgent


class FakeAsyncEnvironment:
    """Async stand-in for Harbor's BaseEnvironment executing commands inside a temp dir."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self.commands: list[str] = []

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        self.commands.append(command)
        # Lightweight emulation on Windows without requiring bash/docker
        if "git status" in command:
            return ExecResult(stdout="M app.py\n---DIFF---\n+VAL=42\n", stderr="", return_code=0)
        if command.startswith("ls -1a"):
            names = sorted(p.name for p in self.root.iterdir())
            return ExecResult(stdout="\n".join(names) + "\n", stderr="", return_code=0)
        if "base64 -d >" in command:
            import base64
            import re
            mp = re.search(r"p='([^']+)'", command)
            mb = re.search(r"printf '%s' '([^']+)' \| base64 -d", command)
            assert mp and mb
            target = self.root / mp.group(1)
            target.parent.mkdir(parents=True, exist_ok=True)
            data = base64.b64decode(mb.group(1))
            target.write_bytes(data)
            return ExecResult(stdout=f"wrote {len(data)} bytes to {mp.group(1)}\n", stderr="", return_code=0)
        if "awk -v s=" in command:
            import re
            mp = re.search(r"p='([^']+)'", command)
            ms = re.search(r"; s=(\d+); e=(\d+);", command)
            assert mp and ms
            target = self.root / mp.group(1)
            if not target.is_file():
                return ExecResult(stdout="", stderr=f"File not found: {mp.group(1)}\n", return_code=1)
            lines = target.read_text(encoding="utf-8").splitlines()
            s, e = int(ms.group(1)), min(len(lines), int(ms.group(2)))
            out = [f"# {mp.group(1)} (lines {s}-{e} of {len(lines)})"]
            out.extend(f"{i}: {lines[i-1]}" for i in range(s, e + 1))
            return ExecResult(stdout="\n".join(out) + "\n", stderr="", return_code=0)
        if "sys.stdin.read()" in command and "$PY" in command:
            import re
            m_b64 = re.search(r"printf '%s' '([^']+)' \| \"\$PY\" -c \"([^\"]+)\"", command)
            assert m_b64
            b64_payload, code = m_b64.group(1), m_b64.group(2)
            proc = subprocess.run(
                [sys.executable, "-c", code],
                input=b64_payload,
                cwd=str(self.root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            return ExecResult(stdout=proc.stdout, stderr=proc.stderr, return_code=proc.returncode)
        if "uname -sm" in command:
            return ExecResult(stdout="cwd=/app\nuname=Linux x86_64\npython=/opt/conda/bin/python\n", stderr="", return_code=0)
        if "grep -rnEI" in command:
            import re
            m = re.search(r"-- '([^']+)' '([^']+)'", command)
            assert m
            pat = m.group(1)
            matches = []
            for p in sorted(self.root.glob("*.py")):
                for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
                    if pat in ln:
                        matches.append(f"{p.name}:{i}: {ln}")
            return ExecResult(stdout="\n".join(matches), stderr="", return_code=0 if matches else 1)
        if command == "echo ok":
            return ExecResult(stdout="ok\n", stderr="", return_code=0)
        return ExecResult(stdout="", stderr=f"unhandled fake cmd: {command}", return_code=1)


def test_dynamic_import_matches_harbor_spec() -> None:
    mod_name, cls_name = "lam.eval.harbor_plugin:LamHarborAgent".split(":")
    cls = getattr(importlib.import_module(mod_name), cls_name)
    assert issubclass(cls, BaseAgent)
    assert cls.name() == "lam-compound-agent"


def test_harbor_environment_executor_base64_cyrillic_and_tools(tmp_path: Path) -> None:
    env = FakeAsyncEnvironment(tmp_path / "container_app")

    async def _exercise() -> dict[str, Any]:
        loop = asyncio.get_running_loop()
        ex = HarborEnvironmentExecutor(env, loop, workdir="/app")  # type: ignore[arg-type]

        def _run_tools() -> dict[str, Any]:
            content = "MSG = \"Привет, 'мир'!\"\nVAL = 1\n"
            w = ex.execute(ToolCall("1", "write_file", {"path": "sub/app.py", "content": content}))
            e = ex.execute(
                ToolCall(
                    "2",
                    "edit_file",
                    {"path": "sub/app.py", "target": "VAL = 1", "replacement": "VAL = 42"},
                )
            )
            r = ex.execute(ToolCall("3", "read_file", {"path": "sub/app.py", "start_line": 1, "end_line": 5}))
            lf = ex.execute(ToolCall("4", "list_files", {"path": "."}))
            sh = ex.execute(ToolCall("5", "run_shell", {"command": "echo ok"}))
            return {"w": w, "e": e, "r": r, "lf": lf, "sh": sh}

        return await asyncio.to_thread(_run_tools)

    res = asyncio.run(_exercise())
    assert res["w"].exit_code == 0
    assert res["e"].exit_code == 0
    assert "Привет, 'мир'!" in res["r"].stdout
    assert "VAL = 42" in res["r"].stdout
    assert "sub" in res["lf"].stdout
    assert res["sh"].stdout.strip() == "ok"


def test_harbor_environment_probe_populates_zone1_fact(tmp_path: Path) -> None:
    env = FakeAsyncEnvironment(tmp_path / "container_app")

    async def _probe():
        loop = asyncio.get_running_loop()
        ex = HarborEnvironmentExecutor(env, loop, workdir="/app")  # type: ignore[arg-type]
        return await asyncio.to_thread(ex.probe_environment)

    fact = asyncio.run(_probe())
    assert fact is not None
    assert fact.key == "env_probe"
    assert "python=/opt/conda/bin/python" in fact.summary


def test_lam_harbor_agent_run_populates_context(tmp_path: Path, monkeypatch: Any) -> None:
    class MockLLM:
        def __init__(self, _cfg: Any) -> None:
            self.step = 0

        def close(self) -> None:
            pass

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
            usage = LLMUsage(prompt_tokens=300, completion_tokens=25, cached_tokens=240 if self.step > 1 else 0)
            if self.step == 1:
                return LLMResponse(
                    content="Checking workspace",
                    tool_calls=(ToolCall("t1", "run_shell", {"command": "echo ok"}),),
                    usage=usage,
                )
            return LLMResponse(content="Done.", usage=usage)

    class MockDecider:
        def __init__(self, _cfg: Any) -> None:
            pass

        def health(self) -> bool:
            return False  # Exercise graceful fallback cleanly in unit test

        def close(self) -> None:
            pass

    monkeypatch.setattr("lam.eval.harbor_plugin.LLMClient", MockLLM)
    monkeypatch.setattr("lam.eval.harbor_plugin.SystemOneDeciderClient", MockDecider)

    env = FakeAsyncEnvironment(tmp_path / "container_app")
    logs_dir = tmp_path / "harbor_logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    agent = LamHarborAgent(logs_dir=logs_dir, ablation="A3", max_steps=5)
    agent.session_id = "unit_trial_01"
    ctx = AgentContext()

    asyncio.run(agent.setup(env))  # type: ignore[arg-type]
    asyncio.run(agent.run("Check environment", env, ctx))  # type: ignore[arg-type]

    assert ctx.n_input_tokens == 600
    assert ctx.n_cache_tokens == 240
    assert ctx.n_output_tokens == 50
    assert ctx.cost_usd == 0.0
    assert ctx.metadata is not None
    assert ctx.metadata["ablation"] == "A3"
    assert ctx.metadata["steps"] == 2
    assert ctx.metadata["zone0_immutable"] is True
    assert ctx.metadata["stop_reason"] == "completed"
    assert ctx.metadata["budget_max_steps"] == 5
    assert ctx.metadata["entropy_gated_lines"] == 0


def test_lam_harbor_agent_handles_empty_env_max_steps(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.setenv("LAM_MAX_STEPS", "")
    logs_dir = tmp_path / "harbor_logs2"
    logs_dir.mkdir(parents=True, exist_ok=True)
    agent = LamHarborAgent(logs_dir=logs_dir, ablation="A3")
    assert agent._max_steps is None  # falls back cleanly to config.toml
