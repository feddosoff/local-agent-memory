from __future__ import annotations

import asyncio
import base64
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
from typing import Any

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment, ExecResult
from harbor.models.agent.context import AgentContext

from lam.clients.decider import SystemOneDeciderClient
from lam.clients.llm import LLMClient, ToolCall
from lam.config import AblationLevel, load_config
from lam.memory.store import GitMemoryStore
from lam.runtime.harness import CompoundAgentHarness, ToolExecutionResult
from lam.runtime.local_tools import LOCAL_TOOLS_SCHEMA


def _rmtree_force(path: Path) -> None:
    def _on_exc(func: Any, p: str, _exc: Any) -> None:
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_on_exc)


def _sh_quote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


class HarborEnvironmentExecutor:
    """ToolExecutor backed by Harbor's async BaseEnvironment.exec().

    Runs inside a worker thread (via asyncio.to_thread) and dispatches environment.exec()
    calls back onto the Harbor event loop using asyncio.run_coroutine_threadsafe().
    """

    def __init__(
        self,
        environment: BaseEnvironment,
        loop: asyncio.AbstractEventLoop,
        *,
        workdir: str = "/app",
        default_timeout_s: int = 60,
    ) -> None:
        self.environment = environment
        self.loop = loop
        self.workdir = workdir
        self.default_timeout_s = default_timeout_s

    def _exec(self, command: str, *, timeout_s: int | None = None) -> ExecResult:
        t = max(1, min(300, int(timeout_s or self.default_timeout_s)))
        coro = self.environment.exec(command=command, cwd=self.workdir, timeout_sec=t)
        fut = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return fut.result(timeout=t + 30)

    def _diff_fingerprint(self) -> tuple[str, str]:
        try:
            res = self._exec(
                "git status --porcelain 2>/dev/null || ls -la 2>/dev/null",
                timeout_s=15,
            )
            out = res.stdout or ""
            digest = hashlib.sha1(out.encode("utf-8", errors="replace")).hexdigest()[:12]
            lines = [ln.strip() for ln in out.splitlines() if ln.strip()]
            summary = ", ".join(lines[:8]) if lines else "container workspace"
            return digest, summary
        except Exception:
            return "unknown", "container workspace"

    def execute(self, call: ToolCall) -> ToolExecutionResult:
        try:
            name = call.name
            args = call.arguments
            if name == "run_shell":
                cmd = str(args.get("command") or "")
                res = self._exec(cmd, timeout_s=int(args.get("timeout_s", self.default_timeout_s)))
                dh, summary = self._diff_fingerprint()
                return ToolExecutionResult(
                    stdout=res.stdout or "",
                    stderr=res.stderr or "",
                    exit_code=int(res.return_code),
                    diff_hash=dh,
                    workspace_summary=summary,
                )
            if name == "read_file":
                rel = str(args["path"])
                s = max(1, int(args.get("start_line", 1)))
                e = max(s, int(args.get("end_line", 200)))
                cmd = (
                    "p=" + _sh_quote(rel) + "; s=" + str(s) + "; e=" + str(e) + "; "
                    "if [ ! -f \"$p\" ]; then echo \"File not found: $p\" >&2; exit 1; fi; "
                    "total=$(awk 'END {print NR}' \"$p\"); "
                    "if [ \"$e\" -gt \"$total\" ]; then e=\"$total\"; fi; "
                    "printf '# %s (lines %s-%s of %s)\\n' \"$p\" \"$s\" \"$e\" \"$total\"; "
                    "if [ \"$total\" -gt 0 ] && [ \"$s\" -le \"$e\" ]; then "
                    "awk -v s=\"$s\" -v e=\"$e\" 'NR>=s && NR<=e {print NR \": \" $0}' \"$p\"; fi"
                )
                res = self._exec(cmd)
                dh, summary = self._diff_fingerprint()
                return ToolExecutionResult(
                    stdout=res.stdout or "",
                    stderr=res.stderr or "",
                    exit_code=int(res.return_code),
                    touched_paths=(rel,),
                    diff_hash=dh,
                    workspace_summary=summary,
                )
            if name == "write_file":
                rel = str(args["path"])
                content = str(args["content"])
                b64 = base64.b64encode(content.encode("utf-8")).decode("ascii")
                nbytes = len(content.encode("utf-8"))
                cmd = (
                    "p=" + _sh_quote(rel) + "; "
                    "mkdir -p \"$(dirname \"$p\")\" && "
                    "printf '%s' " + _sh_quote(b64) + " | base64 -d > \"$p\" && "
                    "printf 'wrote %s bytes to %s\\n' " + str(nbytes) + " \"$p\""
                )
                res = self._exec(cmd)
                dh, summary = self._diff_fingerprint()
                return ToolExecutionResult(
                    stdout=res.stdout or "",
                    stderr=res.stderr or "",
                    exit_code=int(res.return_code),
                    touched_paths=(rel,),
                    diff_hash=dh,
                    workspace_summary=summary,
                )
            if name == "edit_file":
                rel = str(args["path"])
                payload = json.dumps(
                    {
                        "path": rel,
                        "target": str(args["target"]),
                        "replacement": str(args["replacement"]),
                    },
                    ensure_ascii=False,
                )
                b64 = base64.b64encode(payload.encode("utf-8")).decode("ascii")
                cmd = (
                    "if command -v python3 >/dev/null 2>&1; then "
                    "python3 -c \"import base64, json, pathlib, sys; "
                    "d = json.loads(base64.b64decode(sys.argv[1]).decode('utf-8')); "
                    "p = pathlib.Path(d['path']); "
                    "txt = p.read_text(encoding='utf-8'); "
                    "c = txt.count(d['target']); "
                    "assert c == 1, f'expected 1 match, got {c} in {p}'; "
                    "p.write_text(txt.replace(d['target'], d['replacement'], 1), encoding='utf-8'); "
                    "print(f'edited {p} (1 replacement)')\" "
                    f"{_sh_quote(b64)}; "
                    "else echo 'edit_file requires python3 in this container; use run_shell (sed/awk/perl)' >&2; exit 127; fi"
                )
                res = self._exec(cmd)
                dh, summary = self._diff_fingerprint()
                return ToolExecutionResult(
                    stdout=res.stdout or "",
                    stderr=res.stderr or "",
                    exit_code=int(res.return_code),
                    touched_paths=(rel,),
                    diff_hash=dh,
                    workspace_summary=summary,
                )
            if name == "list_files":
                rel = str(args.get("path", "."))
                res = self._exec(f"ls -1a -- {_sh_quote(rel)}")
                dh, summary = self._diff_fingerprint()
                return ToolExecutionResult(
                    stdout=res.stdout or "",
                    stderr=res.stderr or "",
                    exit_code=int(res.return_code),
                    diff_hash=dh,
                    workspace_summary=summary,
                )
            if name == "search_files":
                pat = str(args["pattern"])
                rel = str(args.get("path", "."))
                res = self._exec(f"grep -rnE -- {_sh_quote(pat)} {_sh_quote(rel)} | head -n 80")
                dh, summary = self._diff_fingerprint()
                rc = 0 if res.return_code in (0, 1) else int(res.return_code)
                return ToolExecutionResult(
                    stdout=(res.stdout or "") if res.stdout else "(no matches)",
                    stderr=res.stderr or "",
                    exit_code=rc,
                    diff_hash=dh,
                    workspace_summary=summary,
                )
            return ToolExecutionResult(stdout="", stderr=f"Unknown tool: {name}", exit_code=1)
        except Exception as exc:
            dh, summary = self._diff_fingerprint()
            return ToolExecutionResult(
                stdout="",
                stderr=f"{type(exc).__name__}: {exc}",
                exit_code=1,
                diff_hash=dh,
                workspace_summary=summary,
            )


class LamHarborAgent(BaseAgent):
    """Official Harbor 0.30+ BaseAgent plugin wrapping CompoundAgentHarness.

    Usage:
        harbor run -d terminal-bench@2.0 -e docker -a lam.eval.harbor_plugin:LamHarborAgent -n 1
    """

    def __init__(
        self,
        logs_dir: Path,
        model_name: str | None = None,
        logger: Any = None,
        **kwargs: Any,
    ) -> None:
        self._ablation = str(kwargs.pop("ablation", None) or os.environ.get("LAM_ABLATION") or "A3")
        raw_max_steps = kwargs.pop("max_steps", None) or os.environ.get("LAM_MAX_STEPS")
        self._max_steps = int(raw_max_steps) if raw_max_steps is not None else 25
        default_cfg = Path(__file__).resolve().parents[3] / "config.toml"
        self._config_path = Path(
            kwargs.pop("config_path", None) or os.environ.get("LAM_CONFIG") or default_cfg
        )
        mem_env = kwargs.pop("memory_dir", None) or os.environ.get("LAM_MEMORY_DIR")
        self._memory_dir = Path(mem_env) if mem_env else None
        self._workdir = str(kwargs.pop("workdir", None) or os.environ.get("LAM_WORKDIR") or "/app")
        super().__init__(logs_dir=logs_dir, model_name=model_name, logger=logger, **kwargs)

    @staticmethod
    def name() -> str:
        return "lam-compound-agent"

    def version(self) -> str | None:
        return "0.1.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        # Agent runs on the host Python process next to local Qwen4 (:8080) & Laya (:8082).
        # No extra packages need to be installed inside the task container.
        return None

    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        level = AblationLevel(self._ablation)
        cfg = load_config(self._config_path, ablation=level)
        cfg = replace(cfg, epoch=replace(cfg.epoch, max_steps_total=self._max_steps))

        loop = asyncio.get_running_loop()
        executor = HarborEnvironmentExecutor(
            environment=environment,
            loop=loop,
            workdir=self._workdir,
        )

        # Isolate GitMemoryStore per task unless caller explicitly supplies a shared memory_dir
        temp_mem_dir: Path | None = None
        if self._memory_dir is not None:
            mem_root = self._memory_dir
        else:
            temp_mem_dir = Path(tempfile.mkdtemp(prefix="lam_harbor_mem_"))
            mem_root = temp_mem_dir

        logs_root = Path(self.logs_dir) / "lam_tool_logs"
        logs_root.mkdir(parents=True, exist_ok=True)

        llm = LLMClient(cfg.llm)
        dec = SystemOneDeciderClient(cfg.decider) if cfg.decider_enabled else None

        try:
            if dec is not None and not dec.health():
                self.logger.warning(
                    "Laya decider offline at %s; falling back to BM25/deterministic mode",
                    cfg.decider.base_url,
                )
                dec.close()
                dec = None

            store = GitMemoryStore(mem_root, config=cfg.memory)
            harness = CompoundAgentHarness(
                config=cfg,
                llm=llm,
                store=store,
                logs_root=logs_root,
                decider=dec,
                tools_schema=LOCAL_TOOLS_SCHEMA,
            )

            task_id = self.session_id or Path(self.logs_dir).name or "harbor_task"
            res = await asyncio.to_thread(
                harness.run_task,
                task_id=task_id,
                run_id=task_id,
                goal=instruction,
                executor=executor,
            )

            zone0_stable = len(set(res.zone0_digests)) <= 1
            context.n_input_tokens = res.metrics.prompt_tokens
            context.n_cache_tokens = res.metrics.cached_tokens
            context.n_output_tokens = res.metrics.completion_tokens
            context.cost_usd = 0.0
            context.metadata = {
                "ablation": res.metrics.ablation,
                "steps": res.metrics.steps,
                "epochs": res.metrics.epochs,
                "rebases": res.metrics.rebases,
                "stuck_events": res.metrics.stuck_events,
                "context_shifts": res.metrics.context_shifts,
                "kv_cache_hit_ratio": res.metrics.kv_cache_hit_ratio,
                "decider_avg_ms": res.metrics.decider_ms_per_call,
                "decider_calls": res.metrics.decider_calls,
                "wall_clock_s": res.metrics.wall_clock_s,
                "zone0_immutable": zone0_stable,
                "final_answer_preview": (res.final_answer or "")[:400],
            }
        finally:
            llm.close()
            if dec is not None:
                dec.close()
            if temp_mem_dir is not None and temp_mem_dir.exists():
                _rmtree_force(temp_mem_dir)
