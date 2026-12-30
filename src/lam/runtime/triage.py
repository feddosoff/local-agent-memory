from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re

from lam.clients.decider import DeciderBackend, DeciderQuestion, QuestionType
from lam.config import TriageConfig, estimate_tokens
from lam.runtime.entropy_gate import filter_high_entropy_text, strip_ansi


_ERROR_LINE_RE = re.compile(
    r"(Traceback|Error:|Exception:|FAILED|AssertionError|SyntaxError|ModuleNotFoundError|"
    r"TypeError|ValueError|KeyError|FileNotFoundError|PermissionError|fatal:|error\[E\d+\]|"
    r"Segmentation fault|Exit code|command not found)",
    re.IGNORECASE,
)
_ARTIFACT_RE = re.compile(
    r"(?:saved|wrote|created|built|output|artifact|written to|->)\s+([^\s,;]+)",
    re.IGNORECASE,
)
_VOLATILE_RE = re.compile(
    r"(0x[0-9a-fA-F]+|\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?Z?\b|"
    r"\b\d+\.\d+s\b|line \d+|tmp[\\/_-][A-Za-z0-9_-]+)"
)


def normalize_error_signature(stderr_or_stdout: str, exit_code: int) -> str:
    """Stable hashable signature for error-repeat detection (strips ANSI/line numbers/timestamps/hex)."""
    if exit_code == 0:
        return "ok:0"
    cleaned = strip_ansi(stderr_or_stdout)
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    err_lines = [ln for ln in lines if _ERROR_LINE_RE.search(ln)]
    core = err_lines[-3:] if err_lines else lines[-3:]
    normalized = " | ".join(_VOLATILE_RE.sub("<X>", ln) for ln in core)
    normalized = re.sub(r"\s+", " ", normalized).strip()[:200]
    digest = hashlib.sha1(f"{exit_code}:{normalized}".encode("utf-8")).hexdigest()[:10]
    return f"rc{exit_code}:{digest}:{normalized[:90]}"


@dataclass(frozen=True)
class LogChunk:
    chunk_id: str
    kind: str
    line_start: int
    line_end: int
    text: str


@dataclass(frozen=True)
class TriagedOutput:
    text_for_llm: str
    archive_path: Path
    error_signature: str
    raw_tokens: int
    triaged_tokens: int
    was_truncated: bool
    decider_elapsed_ms: float = 0.0
    entropy_gated_lines: int = 0


class OutputTriager:
    """2-step stdout/stderr triage:
    1. Always writes full raw output to cold disk archive (logs/<run_id>/step_<n>.log).
    2. Deterministic structural chunking + optional /v1/systemone Decider chunk scoring
       so ONLY root errors and artifact paths enter L1 context (0 generated tokens by Decider).
    """

    def __init__(
        self,
        logs_root: Path | str,
        config: TriageConfig | None = None,
        *,
        decider: DeciderBackend | None = None,
    ) -> None:
        self.logs_root = Path(logs_root)
        self.config = config or TriageConfig()
        self.decider = decider

    def triage(
        self,
        *,
        run_id: str,
        step_idx: int,
        command: str,
        stdout: str,
        stderr: str,
        exit_code: int,
        task_goal: str = "",
        enabled: bool = True,
        use_decider: bool = True,
        call_idx: int | None = None,
    ) -> TriagedOutput:
        run_dir = self.logs_root / run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        if call_idx is not None:
            archive_path = run_dir / f"step_{step_idx:03d}_{call_idx:02d}.log"
        else:
            archive_path = run_dir / f"step_{step_idx:03d}.log"

        combined = self._combine(command, stdout, stderr, exit_code)
        archive_path.write_text(combined, encoding="utf-8")

        sig_source = f"{stderr}\n{stdout}" if (stderr and stdout) else (stderr or stdout)
        err_sig = normalize_error_signature(sig_source, exit_code)
        raw_tokens = estimate_tokens(combined)

        # A0 baseline: dump full raw text directly into context
        if not enabled:
            return TriagedOutput(
                text_for_llm=combined,
                archive_path=archive_path,
                error_signature=err_sig,
                raw_tokens=raw_tokens,
                triaged_tokens=raw_tokens,
                was_truncated=False,
            )

        gated_lines = 0
        eff_stdout = stdout
        eff_stderr = stderr
        if self.config.entropy_gate_enabled:
            g_out = filter_high_entropy_text(
                stdout,
                minified_min_chars=self.config.minified_min_chars,
                blob_entropy_threshold=self.config.blob_entropy_threshold,
                hex_entropy_threshold=self.config.hex_entropy_threshold,
            )
            g_err = filter_high_entropy_text(
                stderr,
                minified_min_chars=self.config.minified_min_chars,
                blob_entropy_threshold=self.config.blob_entropy_threshold,
                hex_entropy_threshold=self.config.hex_entropy_threshold,
            )
            eff_stdout = g_out.text
            eff_stderr = g_err.text
            gated_lines = g_out.omitted_lines + g_err.omitted_lines

        gated_combined = self._combine(command, eff_stdout, eff_stderr, exit_code)
        gated_tokens = estimate_tokens(gated_combined)
        gate_note = f" | entropy_gated_lines={gated_lines}" if gated_lines > 0 else ""

        if gated_tokens <= self.config.passthrough_max_tokens:
            text = f"{gated_combined.rstrip()}\n[full log: {archive_path}{gate_note}]"
            return TriagedOutput(
                text_for_llm=text,
                archive_path=archive_path,
                error_signature=err_sig,
                raw_tokens=raw_tokens,
                triaged_tokens=estimate_tokens(text),
                was_truncated=gated_lines > 0,
                entropy_gated_lines=gated_lines,
            )

        chunks = _extract_structural_chunks(eff_stdout, eff_stderr)
        decider_ms = 0.0

        if use_decider and self.decider is not None and len(chunks) > 1:
            selected_chunks, decider_ms = self._score_chunks_with_decider(
                chunks=chunks,
                command=command,
                exit_code=exit_code,
                task_goal=task_goal,
            )
        else:
            selected_chunks = _select_chunks_deterministic(chunks)

        budget = self.config.triaged_max_tokens
        header = (
            f"$ {command}\nexit_code={exit_code} | error_sig={err_sig} | "
            f"raw_tokens={raw_tokens}{gate_note} (triaged; full log: {archive_path})"
        )
        parts = [header]
        used = estimate_tokens(header)
        for ch in selected_chunks:
            block = f"\n--- [{ch.kind} L{ch.line_start}-L{ch.line_end}] ---\n{ch.text.strip()}"
            cost = estimate_tokens(block)
            if used + cost > budget:
                remaining_chars = max(120, int((budget - used) * 3.0))
                if remaining_chars > 140 and len(parts) == 1:
                    parts.append(block[:remaining_chars] + "\n...[truncated]")
                break
            parts.append(block)
            used += cost

        final_text = "\n".join(parts)
        return TriagedOutput(
            text_for_llm=final_text,
            archive_path=archive_path,
            error_signature=err_sig,
            raw_tokens=raw_tokens,
            triaged_tokens=estimate_tokens(final_text),
            was_truncated=True,
            decider_elapsed_ms=decider_ms,
            entropy_gated_lines=gated_lines,
        )

    def _combine(self, command: str, stdout: str, stderr: str, exit_code: int) -> str:
        sections = [f"$ {command}", f"exit_code={exit_code}"]
        if stdout:
            sections.append("=== STDOUT ===\n" + stdout.rstrip())
        if stderr:
            sections.append("=== STDERR ===\n" + stderr.rstrip())
        return "\n".join(sections) + "\n"

    def _score_chunks_with_decider(
        self,
        *,
        chunks: list[LogChunk],
        command: str,
        exit_code: int,
        task_goal: str,
    ) -> tuple[list[LogChunk], float]:
        # Keep state compact (< 400 tokens) and put each chunk preview inside its own noul question
        state = {
            "task_goal": task_goal[:300],
            "command": command[:200],
            "exit_code": exit_code,
        }
        questions = {
            c.chunk_id: DeciderQuestion(
                type=QuestionType.NOUL,
                instructions=(
                    f"Does this {c.kind} excerpt contain the root error or key artifact needed to fix the failure?\n"
                    f"{c.text[:450]}"
                ),
            )
            for c in chunks
        }
        try:
            batch = self.decider.decide(state, questions)  # type: ignore[union-attr]
        except Exception:
            return _select_chunks_deterministic(chunks), 0.0
        scored: list[tuple[float, LogChunk]] = []
        for c in chunks:
            ans = batch.answers.get(c.chunk_id)
            sc = ans.confidence if ans is not None else 0.0
            scored.append((sc, c))
        scored.sort(key=lambda pair: (-pair[0], pair[1].line_start))

        picked = [c for sc, c in scored if sc >= self.config.chunk_score_threshold]
        if not picked and scored:
            picked = [scored[0][1]]
        return picked, batch.elapsed_ms


def _extract_structural_chunks(stdout: str, stderr: str) -> list[LogChunk]:
    raw = (stderr + "\n" + stdout) if stderr else stdout
    lines = raw.splitlines()
    if not lines:
        return [LogChunk("tail", "tail", 1, 1, "(empty output)")]

    chunks: list[LogChunk] = []

    # 1. Traceback / error windows
    error_indices = [i for i, ln in enumerate(lines) if _ERROR_LINE_RE.search(ln)]
    if error_indices:
        merged_ranges: list[tuple[int, int]] = []
        for idx in error_indices:
            s = max(0, idx - 3)
            e = min(len(lines), idx + 6)
            if merged_ranges and s <= merged_ranges[-1][1] + 2:
                merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], e))
            else:
                merged_ranges.append((s, e))
        for j, (s, e) in enumerate(merged_ranges[-4:]):
            chunks.append(
                LogChunk(
                    chunk_id=f"err_{j}",
                    kind="error_block",
                    line_start=s + 1,
                    line_end=e,
                    text="\n".join(lines[s:e]),
                )
            )

    # 2. Artifact paths
    art_lines = [(i + 1, ln) for i, ln in enumerate(lines) if _ARTIFACT_RE.search(ln)]
    if art_lines:
        chunks.append(
            LogChunk(
                chunk_id="artifacts",
                kind="artifacts",
                line_start=art_lines[0][0],
                line_end=art_lines[-1][0],
                text="\n".join(ln for _, ln in art_lines[-8:]),
            )
        )

    # 3. Tail (last 18 lines)
    tail_start = max(0, len(lines) - 18)
    chunks.append(
        LogChunk(
            chunk_id="tail",
            kind="tail",
            line_start=tail_start + 1,
            line_end=len(lines),
            text="\n".join(lines[tail_start:]),
        )
    )

    # 4. Head (first 10 lines) if long
    if len(lines) > 30:
        chunks.append(
            LogChunk(
                chunk_id="head",
                kind="head",
                line_start=1,
                line_end=10,
                text="\n".join(lines[:10]),
            )
        )

    return chunks


def _select_chunks_deterministic(chunks: list[LogChunk]) -> list[LogChunk]:
    priority = {"error_block": 0, "artifacts": 1, "tail": 2, "head": 3}
    return sorted(chunks, key=lambda c: (priority.get(c.kind, 9), c.line_start))
