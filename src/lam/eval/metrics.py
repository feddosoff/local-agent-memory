from __future__ import annotations

from dataclasses import asdict, dataclass
import statistics
from typing import Any, Sequence


@dataclass(frozen=True)
class RunMetrics:
    ablation: str
    task_id: str
    resolved: bool
    steps: int
    epochs: int
    rebases: int
    stuck_events: int
    recovered_from_stuck: bool
    context_shifts: int
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    wall_clock_s: float
    decider_total_ms: float
    decider_calls: int
    stop_reason: str = "unknown"
    entropy_gated_lines: int = 0
    context_overflow_recoveries: int = 0

    @property
    def kv_cache_hit_ratio(self) -> float:
        if self.prompt_tokens <= 0:
            return 0.0
        return round(min(1.0, self.cached_tokens / self.prompt_tokens), 4)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def decider_ms_per_call(self) -> float:
        if self.decider_calls <= 0:
            return 0.0
        return round(self.decider_total_ms / self.decider_calls, 2)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["kv_cache_hit_ratio"] = self.kv_cache_hit_ratio
        d["total_tokens"] = self.total_tokens
        d["decider_ms_per_call"] = self.decider_ms_per_call
        return d


def aggregate_metrics(ablation: str, runs: Sequence[RunMetrics]) -> dict[str, Any]:
    if not runs:
        return {"ablation": ablation, "tasks": 0, "resolved_pct": 0.0}

    n = len(runs)
    resolved_count = sum(1 for r in runs if r.resolved)
    stuck_runs = [r for r in runs if r.stuck_events > 0]
    recovered_count = sum(1 for r in stuck_runs if r.recovered_from_stuck)
    total_prompt = sum(r.prompt_tokens for r in runs)
    total_cached = sum(r.cached_tokens for r in runs)
    total_all_tokens = sum(r.total_tokens for r in runs)
    times = sorted(r.wall_clock_s for r in runs)
    p95_idx = min(n - 1, int(round(0.95 * (n - 1))))

    total_decider_ms = sum(r.decider_total_ms for r in runs)
    total_decider_calls = sum(r.decider_calls for r in runs)

    return {
        "ablation": ablation,
        "tasks": n,
        "resolved": resolved_count,
        "resolved_pct": round(100.0 * resolved_count / n, 1),
        "kv_cache_hit_ratio": round(total_cached / total_prompt, 4) if total_prompt > 0 else 0.0,
        "median_wall_s": round(statistics.median(times), 3),
        "p95_wall_s": round(times[p95_idx], 3),
        "stuck_rate_pct": round(100.0 * len(stuck_runs) / n, 1),
        "recovery_rate_pct": round(100.0 * recovered_count / len(stuck_runs), 1) if stuck_runs else 0.0,
        "context_shifts": sum(r.context_shifts for r in runs),
        "tokens_per_resolved": int(total_all_tokens / resolved_count) if resolved_count > 0 else 0,
        "decider_avg_ms": round(total_decider_ms / total_decider_calls, 2) if total_decider_calls > 0 else 0.0,
        "entropy_gated_lines": sum(r.entropy_gated_lines for r in runs),
        "context_overflow_recoveries": sum(r.context_overflow_recoveries for r in runs),
    }
