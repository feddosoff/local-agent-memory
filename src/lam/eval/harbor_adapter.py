from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tomllib
from typing import Any

from lam.clients.decider import DeciderBackend
from lam.clients.llm import LLMBackend, ToolCall
from lam.config import HarnessConfig
from lam.eval.metrics import RunMetrics
from lam.memory.store import GitMemoryStore
from lam.runtime.harness import CompoundAgentHarness, RunResult, ToolExecutionResult
from lam.runtime.local_tools import LOCAL_TOOLS_SCHEMA, LocalWorkspaceExecutor


@dataclass(frozen=True)
class HarborTaskSpec:
    """Standardized Harbor / Terminal-Bench task layout (task.toml + instruction.md + tests/)."""

    task_id: str
    task_dir: Path
    instruction: str
    workspace_src: Path
    verifier_test_path: Path
    timeout_s: float = 300.0
    max_steps: int = 20
    tags: tuple[str, ...] = ()

    @classmethod
    def from_dir(cls, task_dir: Path | str) -> HarborTaskSpec:
        root = Path(task_dir).resolve()
        toml_path = root / "task.toml"
        meta: dict[str, Any] = {}
        if toml_path.exists():
            with toml_path.open("rb") as f:
                meta = tomllib.load(f)

        instr_path = root / "instruction.md"
        if not instr_path.exists():
            raise FileNotFoundError(f"Harbor task missing instruction.md: {root}")
        instruction = instr_path.read_text(encoding="utf-8").strip()

        task_id = str(meta.get("task", {}).get("id") or root.name)
        timeout_s = float(meta.get("verifier", {}).get("timeout_sec") or meta.get("timeout_s") or 300.0)
        max_steps = int(meta.get("agent", {}).get("max_steps") or 20)
        tags = tuple(str(t) for t in (meta.get("task", {}).get("tags") or []))

        ws_src = root / "workspace"
        if not ws_src.exists():
            ws_src = root / "environment"
        verifier_test = root / "tests" / "test_outputs.py"
        return cls(
            task_id=task_id,
            task_dir=root,
            instruction=instruction,
            workspace_src=ws_src,
            verifier_test_path=verifier_test,
            timeout_s=timeout_s,
            max_steps=max_steps,
            tags=tags,
        )


class DockerSandboxExecutor:
    """Harbor / Terminal-Bench Docker container executor (`docker exec <container_id> ...`).

    Drop-in backend when running full Terminal-Bench containers via Harbor.
    """

    def __init__(self, container_id: str, workdir: str = "/app", default_timeout_s: int = 30) -> None:
        self.container_id = container_id
        self.workdir = workdir
        self.default_timeout_s = default_timeout_s

    def _docker_exec(self, bash_cmd: str, timeout_s: int | None = None) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["docker", "exec", "-w", self.workdir, self.container_id, "bash", "-lc", bash_cmd],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s or self.default_timeout_s,
            check=False,
        )

    def _diff_fingerprint(self) -> tuple[str, str]:
        st = self._docker_exec("git status --porcelain 2>/dev/null || ls -la | sha1sum", timeout_s=10)
        digest = hashlib.sha1(st.stdout.encode("utf-8", errors="replace")).hexdigest()[:12]
        lines = [ln.strip() for ln in st.stdout.splitlines() if ln.strip()]
        return digest, ", ".join(lines[:8]) if lines else "container workspace"

    def execute(self, call: ToolCall) -> ToolExecutionResult:
        name = call.name
        args = call.arguments
        if name == "run_shell":
            cmd = str(args.get("command") or "")
            proc = self._docker_exec(cmd, timeout_s=int(args.get("timeout_s", self.default_timeout_s)))
            dh, summary = self._diff_fingerprint()
            return ToolExecutionResult(
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                diff_hash=dh,
                workspace_summary=summary,
            )
        if name == "read_file":
            rel = str(args["path"])
            s = int(args.get("start_line", 1))
            e = int(args.get("end_line", 200))
            proc = self._docker_exec(f"nl -ba -- {json.dumps(rel)} | sed -n '{s},{e}p'")
            dh, summary = self._diff_fingerprint()
            return ToolExecutionResult(
                stdout=proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                touched_paths=(rel,),
                diff_hash=dh,
                workspace_summary=summary,
            )
        if name == "write_file":
            rel = str(args["path"])
            content = str(args["content"])
            py = (
                "import pathlib, sys; p = pathlib.Path(sys.argv[1]); "
                "p.parent.mkdir(parents=True, exist_ok=True); "
                "p.write_text(sys.stdin.read(), encoding='utf-8')"
            )
            proc = subprocess.run(
                ["docker", "exec", "-i", "-w", self.workdir, self.container_id, "python3", "-c", py, rel],
                input=content,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.default_timeout_s,
                check=False,
            )
            dh, summary = self._diff_fingerprint()
            return ToolExecutionResult(
                stdout=f"wrote {rel}" if proc.returncode == 0 else proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                touched_paths=(rel,),
                diff_hash=dh,
                workspace_summary=summary,
            )
        if name == "edit_file":
            rel = str(args["path"])
            target = str(args["target"])
            replacement = str(args["replacement"])
            py = (
                "import json, pathlib, sys; data = json.loads(sys.stdin.read()); "
                "p = pathlib.Path(data['path']); txt = p.read_text(encoding='utf-8'); "
                "c = txt.count(data['target']); "
                "assert c == 1, f'expected 1 match, got {c}'; "
                "p.write_text(txt.replace(data['target'], data['replacement'], 1), encoding='utf-8')"
            )
            proc = subprocess.run(
                ["docker", "exec", "-i", "-w", self.workdir, self.container_id, "python3", "-c", py],
                input=json.dumps({"path": rel, "target": target, "replacement": replacement}),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=self.default_timeout_s,
                check=False,
            )
            dh, summary = self._diff_fingerprint()
            return ToolExecutionResult(
                stdout=f"edited {rel}" if proc.returncode == 0 else proc.stdout,
                stderr=proc.stderr,
                exit_code=proc.returncode,
                touched_paths=(rel,),
                diff_hash=dh,
                workspace_summary=summary,
            )
        if name == "list_files":
            rel = str(args.get("path", "."))
            proc = self._docker_exec(f"ls -1a -- {json.dumps(rel)}")
            dh, summary = self._diff_fingerprint()
            return ToolExecutionResult(stdout=proc.stdout, stderr=proc.stderr, exit_code=proc.returncode, diff_hash=dh, workspace_summary=summary)
        if name == "search_files":
            pat = str(args["pattern"])
            rel = str(args.get("path", "."))
            proc = self._docker_exec(f"grep -rnE -- {json.dumps(pat)} {json.dumps(rel)} | head -n 80")
            dh, summary = self._diff_fingerprint()
            return ToolExecutionResult(stdout=proc.stdout, stderr=proc.stderr, exit_code=0 if proc.returncode in (0, 1) else proc.returncode, diff_hash=dh, workspace_summary=summary)
        return ToolExecutionResult(stdout="", stderr=f"Unsupported tool: {name}", exit_code=1)


@dataclass(frozen=True)
class HarborEvalResult:
    task_id: str
    ablation: str
    passed: bool
    verifier_output: str
    metrics: RunMetrics
    run_result: RunResult


class HarborAgentAdapter:
    """Runs Harbor/Terminal-Bench tasks through CompoundAgentHarness (local sandbox OR Docker container)."""

    def __init__(
        self,
        *,
        config: HarnessConfig,
        llm: LLMBackend,
        store: GitMemoryStore,
        logs_root: Path | str,
        decider: DeciderBackend | None = None,
        python_exe: str | None = None,
    ) -> None:
        self.config = config
        self.llm = llm
        self.store = store
        self.logs_root = Path(logs_root)
        self.decider = decider
        self.python_exe = python_exe or sys.executable

    def run_local_task(
        self,
        spec: HarborTaskSpec,
        *,
        work_root: Path | str,
        run_id: str | None = None,
    ) -> HarborEvalResult:
        """Execute a Harbor-formatted task locally in an isolated copy (zero Docker required)."""
        rid = run_id or f"{self.config.ablation.value}_{spec.task_id}"
        sandbox_dir = Path(work_root) / rid / "workspace"
        if sandbox_dir.exists():
            shutil.rmtree(sandbox_dir, onexc=lambda fn, p, _e: (os.chmod(p, stat.S_IWRITE), fn(p)))
        shutil.copytree(spec.workspace_src, sandbox_dir)

        executor = LocalWorkspaceExecutor(workspace=sandbox_dir, python_exe=self.python_exe)
        verifier_log: list[str] = []

        def verify() -> bool:
            if not spec.verifier_test_path.exists():
                return True
            proc = subprocess.run(
                [self.python_exe, "-m", "pytest", "-q", str(spec.verifier_test_path)],
                cwd=str(sandbox_dir),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
            )
            verifier_log.append((proc.stdout + "\n" + proc.stderr).strip())
            return proc.returncode == 0

        harness = CompoundAgentHarness(
            config=self.config,
            llm=self.llm,
            store=self.store,
            logs_root=self.logs_root,
            decider=self.decider if self.config.decider_enabled else None,
            tools_schema=LOCAL_TOOLS_SCHEMA,
        )
        run_res = harness.run_task(
            task_id=spec.task_id,
            run_id=rid,
            goal=spec.instruction,
            executor=executor,
            verifier=verify,
        )
        return HarborEvalResult(
            task_id=spec.task_id,
            ablation=self.config.ablation.value,
            passed=run_res.resolved,
            verifier_output=verifier_log[-1] if verifier_log else "",
            metrics=run_res.metrics,
            run_result=run_res,
        )

    def run_docker_task(
        self,
        spec: HarborTaskSpec,
        *,
        container_id: str,
        verify_cmd: str = "pytest -q /tests/test_outputs.py",
        run_id: str | None = None,
    ) -> HarborEvalResult:
        """Execute a Harbor/Terminal-Bench task inside a running Docker container."""
        rid = run_id or f"{self.config.ablation.value}_{spec.task_id}"
        executor = DockerSandboxExecutor(container_id=container_id)
        verifier_log: list[str] = []

        def verify() -> bool:
            proc = executor._docker_exec(verify_cmd, timeout_s=90)
            verifier_log.append((proc.stdout + "\n" + proc.stderr).strip())
            return proc.returncode == 0

        harness = CompoundAgentHarness(
            config=self.config,
            llm=self.llm,
            store=self.store,
            logs_root=self.logs_root,
            decider=self.decider if self.config.decider_enabled else None,
            tools_schema=LOCAL_TOOLS_SCHEMA,
        )
        run_res = harness.run_task(
            task_id=spec.task_id,
            run_id=rid,
            goal=spec.instruction,
            executor=executor,
            verifier=verify,
        )
        return HarborEvalResult(
            task_id=spec.task_id,
            ablation=self.config.ablation.value,
            passed=run_res.resolved,
            verifier_output=verifier_log[-1] if verifier_log else "",
            metrics=run_res.metrics,
            run_result=run_res,
        )
