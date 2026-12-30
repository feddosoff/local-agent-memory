from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Protocol, Sequence

from lam.clients.decider import DeciderBackend
from lam.clients.llm import ContextOverflowError, LLMBackend, LLMMessage, ToolCall
from lam.config import HarnessConfig, estimate_tokens
from lam.eval.metrics import RunMetrics
from lam.memory.fts_index import MemoryFTSIndex
from lam.memory.models import FailureCard, MemoryNode, NodeKind, SessionOverlayFact, TaskWorkingState
from lam.memory.router import MemoryRouter
from lam.memory.sleep import GoldenRoutingCase, SleepConsolidator, SleepReport, VerifiedArtifact
from lam.memory.store import GitMemoryStore
from lam.runtime.prompt_builder import ThreeZonePromptBuilder
from lam.runtime.stuck import StepObservation, StuckDetector
from lam.runtime.triage import OutputTriager


DEFAULT_SYSTEM_PROMPT = """You are a precise local engineering agent operating inside a constrained context window.
Follow these strict rules:
1. Rely on verified tool outputs and Level-2 memory nodes retrieved into the tail of the conversation.
2. Never repeat an action listed under Failure Cards without changing files or hypothesis first.
3. Keep tool calls focused and minimal; finish once the verification check succeeds.
4. Keep reasoning concise and action-oriented (do not write long essays inside thinking); run one focused verification check before declaring completion.
"""


@dataclass(frozen=True)
class ToolExecutionResult:
    stdout: str
    stderr: str = ""
    exit_code: int = 0
    touched_paths: tuple[str, ...] = ()
    diff_hash: str = "clean"
    workspace_summary: str = ""
    discovered_fact: SessionOverlayFact | None = None


class ToolExecutor(Protocol):
    def execute(self, call: ToolCall) -> ToolExecutionResult: ...


@dataclass
class RunResult:
    run_id: str
    task_id: str
    final_answer: str
    resolved: bool
    metrics: RunMetrics
    working_state: TaskWorkingState
    artifacts: list[VerifiedArtifact] = field(default_factory=list)
    zone0_digests: list[str] = field(default_factory=list)
    sleep_report: SleepReport | None = None


class CompoundAgentHarness:
    """Main Compound AI loop orchestrating any OpenAI-compatible LLM + any /v1/systemone decider + Git Memory."""

    def __init__(
        self,
        *,
        config: HarnessConfig,
        llm: LLMBackend,
        store: GitMemoryStore,
        logs_root: Path | str,
        decider: DeciderBackend | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        tools_schema: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.config = config
        self.llm = llm
        self.store = store
        self.decider = decider
        self.system_prompt = system_prompt
        self.tools_schema = tuple(tools_schema)

        self.index = MemoryFTSIndex(store)
        self.router = MemoryRouter(self.index, config.decider, decider=decider)
        self.triager = OutputTriager(logs_root, config.triage, decider=decider)
        self.stuck_detector = StuckDetector(config.stuck, decider=decider)
        self.sleep = SleepConsolidator(
            store=store,
            index=self.index,
            router=self.router,
            config=config.memory,
            llm=llm,
            decider=decider,
        )

    def run_task(
        self,
        *,
        task_id: str,
        run_id: str,
        goal: str,
        executor: ToolExecutor,
        constraints: Sequence[str] = (),
        initial_overlay_facts: Sequence[SessionOverlayFact] = (),
        verifier: Callable[[], bool] | None = None,
        golden_cases: Sequence[GoldenRoutingCase] = (),
    ) -> RunResult:
        t_start = time.perf_counter()

        # Freeze Zone 0 HEAD snapshot ONCE for the entire session (100% KV prefix stability)
        if self.config.memory_and_epoch_enabled:
            frozen_sha, frozen_index_md = self.store.get_frozen_head_snapshot()
        else:
            frozen_sha, frozen_index_md = "baseline", ""

        prompt_builder = ThreeZonePromptBuilder(
            system_instructions=self.system_prompt,
            frozen_head_sha=frozen_sha,
            frozen_index_md=frozen_index_md,
            tools=self.tools_schema,
            thinking_policy=self.config.llm.thinking_policy,
        )

        working_state = TaskWorkingState(goal=goal, constraints=list(constraints))
        for fact in initial_overlay_facts:
            working_state.add_overlay_fact(fact)
        epoch_idx = 0
        epoch_messages: list[LLMMessage] = []
        epoch_observations: list[StepObservation] = []
        already_in_epoch: set[str] = set()
        artifacts: list[VerifiedArtifact] = []
        zone0_digests: list[str] = []

        total_prompt_tokens = 0
        total_cached_tokens = 0
        total_completion_tokens = 0
        decider_total_ms = 0.0
        decider_calls = 0
        rebases = 0
        stuck_events = 0
        context_shifts = 0
        entropy_gated_lines = 0
        context_overflow_recoveries = 0
        last_prompt_tokens = 0
        stop_reason = "max_steps"
        steps_executed = 0
        final_answer = ""
        last_query = goal
        empty_reply_streak = 0
        prev_diff_hash = "clean"
        next_max_tokens: int | None = None

        for step_idx in range(1, self.config.epoch.max_steps_total + 1):
            if (time.perf_counter() - t_start) >= self.config.epoch.wall_clock_timeout_s:
                stop_reason = "wall_clock_timeout"
                break

            steps_executed = step_idx

            # Stage 1 + Stage 2 Read Path (memory routing)
            routed_nodes: list[MemoryNode] = []
            if self.config.memory_and_epoch_enabled:
                route_res = self.router.route(
                    query=last_query,
                    goal=goal,
                    touched_paths=working_state.touched_paths,
                    already_in_epoch=already_in_epoch,
                    run_id=run_id,
                    step_idx=step_idx,
                    use_decider=self.config.decider_enabled,
                )
                if route_res.decider_elapsed_ms > 0:
                    decider_total_ms += route_res.decider_elapsed_ms
                    decider_calls += 1
                for item in route_res.selected:
                    routed_nodes.append(item.node)
                    already_in_epoch.add(item.node.id)

            # Persist dynamically routed Level-2 memory nodes permanently into Zone 2 (append-only
            # within the current epoch so next turn NEVER invalidates KV prefix cache!).
            if routed_nodes:
                node_blocks = ["## Retrieved Memory Nodes (Level 2)"]
                for node in routed_nodes:
                    node_blocks.append(
                        f"### `{node.slug}` ({node.id}, {node.kind.value}, status={node.status.value})\n"
                        f"{node.body.strip()}"
                    )
                epoch_messages.append(LLMMessage(role="user", content="\n\n".join(node_blocks)))

            packet = prompt_builder.build(
                working_state=working_state,
                epoch_idx=epoch_idx,
                epoch_messages=epoch_messages,
                routed_nodes_this_step=(),
                step_hint="",
                use_three_zones=self.config.memory_and_epoch_enabled,
            )
            zone0_digests.append(packet.zone0_digest)

            counted_shift = False
            if packet.total_tokens > self.config.llm.ctx_size:
                context_shifts += 1
                counted_shift = True

            req_max_tokens = next_max_tokens
            next_max_tokens = None

            try:
                resp = self.llm.chat(
                    packet.messages,
                    tools=self.tools_schema if self.tools_schema else None,
                    max_tokens=req_max_tokens,
                    cache_prompt=True,
                )
            except ContextOverflowError:
                if not counted_shift:
                    context_shifts += 1
                if context_overflow_recoveries >= 2 or not self.config.memory_and_epoch_enabled:
                    stop_reason = "context_overflow"
                    break
                context_overflow_recoveries += 1
                for prev_obs in epoch_observations[-8:]:
                    working_state.add_handoff_note(
                        f"step {prev_obs.step_idx} exit={prev_obs.exit_code} "
                        f"err={prev_obs.error_signature}: {prev_obs.action_signature[:90]}"
                    )
                working_state.add_handoff_note(
                    "Context overflow occurred; continuing from compact epoch handoff state."
                )
                rebases += 1
                epoch_idx += 1
                epoch_messages.clear()
                epoch_observations.clear()
                already_in_epoch.clear()
                last_prompt_tokens = 0
                packet = prompt_builder.build(
                    working_state=working_state,
                    epoch_idx=epoch_idx,
                    epoch_messages=epoch_messages,
                    routed_nodes_this_step=(),
                    step_hint="",
                    use_three_zones=self.config.memory_and_epoch_enabled,
                )
                try:
                    resp = self.llm.chat(
                        packet.messages,
                        tools=self.tools_schema if self.tools_schema else None,
                        max_tokens=req_max_tokens,
                        cache_prompt=True,
                    )
                except ContextOverflowError:
                    stop_reason = "context_overflow"
                    break
            last_prompt_tokens = resp.usage.prompt_tokens or packet.total_tokens
            total_prompt_tokens += last_prompt_tokens
            total_cached_tokens += resp.usage.cached_tokens
            total_completion_tokens += resp.usage.completion_tokens

            # No tool calls -> either genuine completion OR truncated/empty output recovery
            if not resp.tool_calls:
                is_truncated_or_empty = resp.finish_reason == "length" or not resp.content.strip()
                if is_truncated_or_empty:
                    # Drop unfinished dead reasoning_content on empty/truncated retry turns
                    epoch_messages.append(
                        LLMMessage(
                            role="assistant",
                            content=resp.content,
                            tool_calls=(),
                            reasoning_content=None,
                        )
                    )
                    if empty_reply_streak < 3 and step_idx < self.config.epoch.max_steps_total:
                        empty_reply_streak += 1
                        if resp.finish_reason == "length":
                            next_max_tokens = min(4096, self.config.llm.max_output_tokens * 2)
                        epoch_messages.append(
                            LLMMessage(
                                role="user",
                                content=(
                                    "Your previous reply was truncated or empty (no tool call produced). "
                                    "Keep reasoning concise and emit one focused tool call now; "
                                    "write large files in smaller chunks via run_shell heredoc if needed."
                                ),
                            )
                        )
                        continue
                    final_answer = resp.content
                    stop_reason = "truncated_empty"
                    break
                epoch_messages.append(
                    LLMMessage(
                        role="assistant",
                        content=resp.content,
                        tool_calls=(),
                        reasoning_content=resp.reasoning_content,
                    )
                )
                final_answer = resp.content
                stop_reason = "completed"
                if self.config.memory_and_epoch_enabled:
                    self.index.update_step_outcome(run_id=run_id, step_idx=step_idx, step_outcome="done")
                break

            # Record assistant turn (preserving reasoning within epoch for KV cache discipline)
            epoch_messages.append(
                LLMMessage(
                    role="assistant",
                    content=resp.content,
                    tool_calls=resp.tool_calls,
                    reasoning_content=resp.reasoning_content,
                )
            )
            empty_reply_streak = 0

            # Execute tool calls + triage outputs
            step_failed = False
            action_sigs: list[str] = []
            first_fail_err_sig: str | None = None
            first_fail_exit_code = 0
            last_err_sig = "ok:0"
            last_exit_code = 0
            last_diff_hash = prev_diff_hash
            step_summary_parts: list[str] = []
            step_tool_texts: list[str] = []
            had_raw_truncation = False
            multi_call = len(resp.tool_calls) > 1

            for call_i, call in enumerate(resp.tool_calls, start=1):
                cmd_desc = f"{call.name}({json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)})"
                action_sigs.append(cmd_desc)
                if "_raw" in call.arguments and len(call.arguments) == 1:
                    had_raw_truncation = True
                    exec_res = ToolExecutionResult(
                        stdout="",
                        stderr=(
                            "Malformed or truncated JSON tool-call arguments (likely hit max_output_tokens). "
                            "Keep reasoning/comments concise and retry with a shorter tool call "
                            "(or write large files via run_shell heredoc)."
                        ),
                        exit_code=1,
                        diff_hash=prev_diff_hash,
                        workspace_summary=working_state.workspace_snapshot,
                    )
                else:
                    exec_res = executor.execute(call)
                for p in exec_res.touched_paths:
                    working_state.mark_touched(p)
                if exec_res.workspace_summary:
                    working_state.workspace_snapshot = exec_res.workspace_summary
                if exec_res.discovered_fact is not None:
                    working_state.add_overlay_fact(exec_res.discovered_fact)

                triaged = self.triager.triage(
                    run_id=run_id,
                    step_idx=step_idx,
                    command=cmd_desc,
                    stdout=exec_res.stdout,
                    stderr=exec_res.stderr,
                    exit_code=exec_res.exit_code,
                    task_goal=goal,
                    enabled=self.config.triage_enabled,
                    use_decider=self.config.decider_enabled,
                    call_idx=call_i if multi_call else None,
                )
                if triaged.decider_elapsed_ms > 0:
                    decider_total_ms += triaged.decider_elapsed_ms
                    decider_calls += 1
                entropy_gated_lines += triaged.entropy_gated_lines

                epoch_messages.append(
                    LLMMessage(
                        role="tool",
                        content=triaged.text_for_llm,
                        tool_call_id=call.id,
                        name=call.name,
                    )
                )
                step_tool_texts.append(triaged.text_for_llm)

                last_exit_code = exec_res.exit_code
                last_err_sig = triaged.error_signature
                last_diff_hash = exec_res.diff_hash
                prev_diff_hash = exec_res.diff_hash
                if exec_res.exit_code != 0:
                    step_failed = True
                    if first_fail_err_sig is None:
                        first_fail_err_sig = triaged.error_signature
                        first_fail_exit_code = exec_res.exit_code
                step_summary_parts.append(triaged.text_for_llm[:300])

                artifacts.append(
                    VerifiedArtifact(
                        step_idx=step_idx,
                        action=cmd_desc,
                        exit_code=exec_res.exit_code,
                        error_signature=triaged.error_signature,
                        diff_summary=exec_res.workspace_summary,
                        excerpt=triaged.text_for_llm[:600],
                        paths=exec_res.touched_paths,
                    )
                )

            if had_raw_truncation:
                next_max_tokens = min(4096, self.config.llm.max_output_tokens * 2)

            last_query = f"{goal}\n" + "\n".join(step_summary_parts)
            if self.config.memory_and_epoch_enabled:
                self.index.update_step_outcome(
                    run_id=run_id,
                    step_idx=step_idx,
                    step_outcome="error" if step_failed else "ok",
                )

            obs = StepObservation(
                step_idx=step_idx,
                epoch_idx=epoch_idx,
                action_signature=" ; ".join(action_sigs),
                exit_code=first_fail_exit_code if step_failed else last_exit_code,
                error_signature=first_fail_err_sig if (step_failed and first_fail_err_sig) else last_err_sig,
                diff_hash=last_diff_hash,
                summary=" ".join(step_summary_parts)[:240],
            )
            epoch_observations.append(obs)

            # Stuck detection + Epoch Rebasing (only in A2/A3/A4)
            if self.config.memory_and_epoch_enabled:
                assessment = self.stuck_detector.evaluate(
                    goal=goal,
                    epoch_history=epoch_observations,
                    workspace_summary=working_state.workspace_snapshot,
                    use_decider=self.config.decider_enabled,
                )
                if assessment.decider_elapsed_ms > 0:
                    decider_total_ms += assessment.decider_elapsed_ms
                    decider_calls += 1

                step_added_tokens = resp.usage.completion_tokens + sum(
                    estimate_tokens(t) for t in step_tool_texts
                )
                observed_ctx_tokens = max(packet.total_tokens, last_prompt_tokens) + step_added_tokens
                need_ctx_rebase = (
                    observed_ctx_tokens >= int(self.config.llm.ctx_size * self.config.epoch.rebase_context_ratio)
                    or len(epoch_observations) >= self.config.epoch.max_steps_per_epoch
                )

                if assessment.is_stuck or need_ctx_rebase:
                    if assessment.is_stuck:
                        stuck_events += 1
                        if assessment.failure_card is not None:
                            working_state.add_failure_card(assessment.failure_card)
                    for prev_obs in epoch_observations[-8:]:
                        working_state.add_handoff_note(
                            f"step {prev_obs.step_idx} exit={prev_obs.exit_code} "
                            f"err={prev_obs.error_signature}: {prev_obs.action_signature[:90]}"
                        )
                    rebases += 1
                    epoch_idx += 1
                    epoch_messages.clear()
                    epoch_observations.clear()
                    already_in_epoch.clear()
                    last_prompt_tokens = 0
                    if rebases > self.config.stuck.max_rebases_before_stop and assessment.is_stuck:
                        stop_reason = "max_rebases_stuck"
                        break

        wall_clock_s = time.perf_counter() - t_start
        resolved = bool(verifier()) if verifier is not None else bool(final_answer)

        sleep_report: SleepReport | None = None
        if self.config.sleep_enabled:
            sleep_report = self.sleep.consolidate(
                run_id=run_id,
                task_goal=goal,
                task_succeeded=resolved,
                artifacts=artifacts,
                failure_cards=working_state.failure_cards,
                golden_cases=golden_cases,
            )
            decider_total_ms += sleep_report.decider_elapsed_ms

        metrics = RunMetrics(
            ablation=self.config.ablation.value,
            task_id=task_id,
            resolved=resolved,
            steps=steps_executed,
            epochs=epoch_idx + 1,
            rebases=rebases,
            stuck_events=stuck_events,
            recovered_from_stuck=bool(stuck_events > 0 and resolved),
            context_shifts=context_shifts,
            prompt_tokens=total_prompt_tokens,
            cached_tokens=total_cached_tokens,
            completion_tokens=total_completion_tokens,
            wall_clock_s=round(wall_clock_s, 4),
            decider_total_ms=round(decider_total_ms, 2),
            decider_calls=decider_calls,
            stop_reason=stop_reason,
            entropy_gated_lines=entropy_gated_lines,
            context_overflow_recoveries=context_overflow_recoveries,
        )

        return RunResult(
            run_id=run_id,
            task_id=task_id,
            final_answer=final_answer,
            resolved=resolved,
            metrics=metrics,
            working_state=working_state,
            artifacts=artifacts,
            zone0_digests=zone0_digests,
            sleep_report=sleep_report,
        )
