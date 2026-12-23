from __future__ import annotations

from dataclasses import dataclass, replace
import json
from pathlib import Path
from typing import Any, Callable, Sequence

from lam.clients.decider import DeciderBackend
from lam.clients.llm import LLMBackend
from lam.config import AblationLevel, HarnessConfig
from lam.eval.metrics import RunMetrics, aggregate_metrics
from lam.memory.store import GitMemoryStore
from lam.runtime.harness import CompoundAgentHarness, ToolExecutor


@dataclass(frozen=True)
class AblationTaskSpec:
    task_id: str
    goal: str
    make_executor: Callable[[], ToolExecutor]
    make_verifier: Callable[[], Callable[[], bool]]
    constraints: tuple[str, ...] = ()


@dataclass(frozen=True)
class AblationSummary:
    rows: list[dict[str, Any]]
    per_run: list[RunMetrics]

    def to_markdown(self) -> str:
        header = (
            "| Ablation | Resolved | KV Hit | Median s | p95 s | Stuck % | Recovery % | Ctx Shifts | Tok/Resolved | Decider ms |\n"
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        lines = [header]
        for r in self.rows:
            lines.append(
                f"| `{r['ablation']}` | {r['resolved']}/{r['tasks']} ({r['resolved_pct']}%) | "
                f"{r['kv_cache_hit_ratio']:.2%} | {r['median_wall_s']} | {r['p95_wall_s']} | "
                f"{r['stuck_rate_pct']}% | {r['recovery_rate_pct']}% | {r['context_shifts']} | "
                f"{r['tokens_per_resolved']} | {r['decider_avg_ms']} |"
            )
        return "\n".join(lines)

    def save(self, out_dir: Path | str) -> tuple[Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        md_path = out / "ablation_report.md"
        json_path = out / "ablation_report.json"
        md_path.write_text(self.to_markdown() + "\n", encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {"summary": self.rows, "runs": [r.to_dict() for r in self.per_run]},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return md_path, json_path


class AblationRunner:
    """Runs identical tasks across A0..A3 under fixed hardware, ctx, step limit, and wall-clock timeout."""

    def __init__(
        self,
        *,
        base_config: HarnessConfig,
        make_llm: Callable[[AblationLevel, str], LLMBackend],
        make_store: Callable[[AblationLevel], GitMemoryStore],
        logs_root: Path | str,
        decider: DeciderBackend | None = None,
        tools_schema: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.base_config = base_config
        self.make_llm = make_llm
        self.make_store = make_store
        self.logs_root = Path(logs_root)
        self.decider = decider
        self.tools_schema = tuple(tools_schema)

    def run(
        self,
        tasks: Sequence[AblationTaskSpec],
        levels: Sequence[AblationLevel] = (
            AblationLevel.A0_BASELINE,
            AblationLevel.A1_TRIAGE,
            AblationLevel.A2_STATE_BM25,
            AblationLevel.A3_DECIDER_FULL,
        ),
    ) -> AblationSummary:
        rows: list[dict[str, Any]] = []
        all_runs: list[RunMetrics] = []

        for level in levels:
            cfg = replace(self.base_config, ablation=level)
            store = self.make_store(level)
            level_runs: list[RunMetrics] = []

            for spec in tasks:
                llm = self.make_llm(level, spec.task_id)
                harness = CompoundAgentHarness(
                    config=cfg,
                    llm=llm,
                    store=store,
                    logs_root=self.logs_root / level.value,
                    decider=self.decider if cfg.decider_enabled else None,
                    tools_schema=self.tools_schema,
                )
                executor = spec.make_executor()
                verifier = spec.make_verifier()
                res = harness.run_task(
                    task_id=spec.task_id,
                    run_id=f"{level.value}_{spec.task_id}",
                    goal=spec.goal,
                    constraints=spec.constraints,
                    executor=executor,
                    verifier=verifier,
                )
                level_runs.append(res.metrics)
                all_runs.append(res.metrics)

            rows.append(aggregate_metrics(level.value, level_runs))

        return AblationSummary(rows=rows, per_run=all_runs)
