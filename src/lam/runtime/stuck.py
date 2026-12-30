from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from lam.clients.decider import DeciderBackend, DeciderQuestion, QuestionType
from lam.config import StuckConfig
from lam.memory.models import FailureCard


@dataclass(frozen=True)
class StepObservation:
    step_idx: int
    epoch_idx: int
    action_signature: str
    exit_code: int
    error_signature: str
    diff_hash: str
    summary: str = ""


@dataclass(frozen=True)
class StuckAssessment:
    is_stuck: bool
    trigger: str  # "none" | "repeat_error" | "no_diff_streak" | "action_cycle" | "decider_spinning" | "decider_wrong_hypothesis"
    reason: str
    failure_card: FailureCard | None = None
    decider_elapsed_ms: float = 0.0


class StuckDetector:
    """Two-contour hybrid stuck detector:
    - Contour 1 (Deterministic, 0 ms): repeated error signature, zero-diff streak, A->B->A cycle.
    - Contour 2 (Decider /v1/systemone 'choice'): semantic progress check on yellow flags or every K steps.
    Always produces a FailureCard so Epoch Rebasing never causes a Groundhog-Day repeat.
    """

    def __init__(
        self,
        config: StuckConfig | None = None,
        *,
        decider: DeciderBackend | None = None,
    ) -> None:
        self.config = config or StuckConfig()
        self.decider = decider

    def evaluate(
        self,
        *,
        goal: str,
        epoch_history: Sequence[StepObservation],
        workspace_summary: str = "",
        use_decider: bool = True,
    ) -> StuckAssessment:
        if len(epoch_history) < 2:
            return StuckAssessment(is_stuck=False, trigger="none", reason="insufficient steps")

        last = epoch_history[-1]

        # 1. Deterministic check: identical failing error signature repeated N times consecutively
        if last.exit_code != 0:
            streak = 0
            for obs in reversed(epoch_history):
                if obs.exit_code != 0 and obs.error_signature == last.error_signature:
                    streak += 1
                else:
                    break
            if streak >= self.config.repeat_error_threshold:
                return self._stuck(
                    trigger="repeat_error",
                    reason=f"Same error repeated {streak}x in a row: {last.error_signature}",
                    obs=last,
                    workspace_summary=workspace_summary,
                )

        # 2. Deterministic check: action cycle A -> B -> A with failure, or A -> A -> A with zero diff
        if len(epoch_history) >= 3:
            a, b, c = epoch_history[-3], epoch_history[-2], epoch_history[-1]
            same_diff_3 = a.diff_hash == b.diff_hash == c.diff_hash
            if a.action_signature == b.action_signature == c.action_signature and same_diff_3:
                return self._stuck(
                    trigger="action_cycle",
                    reason=f"Exact action repeated 3x with no workspace change: {c.action_signature}",
                    obs=last,
                    workspace_summary=workspace_summary,
                )
            if a.action_signature == c.action_signature and c.exit_code != 0 and a.diff_hash == c.diff_hash:
                return self._stuck(
                    trigger="action_cycle",
                    reason=f"Cycle detected ({a.action_signature} -> {b.action_signature} -> {c.action_signature}) with no progress",
                    obs=last,
                    workspace_summary=workspace_summary,
                )

        # 3. Deterministic check: zero-diff streak on failing steps (only when latest step is still failing)
        yellow_flag = False
        if len(epoch_history) >= self.config.no_diff_steps_threshold:
            tail = epoch_history[-self.config.no_diff_steps_threshold :]
            same_diff = len({o.diff_hash for o in tail}) == 1
            fail_count = sum(1 for o in tail if o.exit_code != 0)
            if same_diff and last.exit_code != 0 and fail_count >= 2:
                if not (use_decider and self.decider is not None):
                    return self._stuck(
                        trigger="no_diff_streak",
                        reason=f"{len(tail)} consecutive steps produced 0 workspace diff while failing",
                        obs=last,
                        workspace_summary=workspace_summary,
                    )
                yellow_flag = True

        # 3b. Longer zero-diff read-only spin check (3x threshold, min 10 steps — avoids penalizing normal exploration)
        read_spin_n = max(10, self.config.no_diff_steps_threshold * 3)
        if not yellow_flag and len(epoch_history) >= read_spin_n:
            tail_long = epoch_history[-read_spin_n:]
            if len({o.diff_hash for o in tail_long}) == 1:
                if not (use_decider and self.decider is not None):
                    return self._stuck(
                        trigger="no_diff_streak",
                        reason=f"{len(tail_long)} consecutive steps produced 0 workspace diff",
                        obs=last,
                        workspace_summary=workspace_summary,
                    )
                yellow_flag = True

        # 4. Semantic check via Decider (on yellow flag or every K steps)
        should_call_decider = (
            use_decider
            and self.decider is not None
            and (yellow_flag or (len(epoch_history) % self.config.decider_check_every_steps == 0))
        )
        if should_call_decider:
            return self._evaluate_with_decider(
                goal=goal,
                recent=epoch_history[-4:],
                workspace_summary=workspace_summary,
                conf_threshold=0.55 if yellow_flag else 0.60,
                yellow_flag=yellow_flag,
            )

        return StuckAssessment(is_stuck=False, trigger="none", reason="progressing")

    def _evaluate_with_decider(
        self,
        *,
        goal: str,
        recent: Sequence[StepObservation],
        workspace_summary: str,
        conf_threshold: float = 0.60,
        yellow_flag: bool = False,
    ) -> StuckAssessment:
        state = {
            "task_goal": goal[:600],
            "recent_steps": [
                {
                    "step": o.step_idx,
                    "action": o.action_signature[:240],
                    "exit_code": o.exit_code,
                    "error_signature": o.error_signature[:120],
                    "diff_hash": o.diff_hash[:40],
                    "summary": o.summary[:240],
                }
                for o in recent
            ],
        }
        questions = {
            "progress_state": DeciderQuestion(
                type=QuestionType.CHOICE,
                instructions=(
                    "Inspect the last 3-4 agent steps. Distinguish normal iterative debugging "
                    "(edit -> new error -> fix) from spinning in circles or pursuing a dead-end hypothesis."
                ),
                criteria={
                    "progressing": "Each step yields new information, workspace edits, or moves closer to goal",
                    "spinning": "Repeating ineffective commands or failing without changing approach",
                    "wrong_hypothesis": "Consistently hitting errors that disprove the current assumption",
                },
            )
        }
        last = recent[-1]
        try:
            batch = self.decider.decide(state, questions)  # type: ignore[union-attr]
        except Exception as exc:
            if yellow_flag:
                return self._stuck(
                    trigger="no_diff_streak",
                    reason=f"Zero workspace diff streak (decider unavailable: {type(exc).__name__})",
                    obs=last,
                    workspace_summary=workspace_summary,
                )
            return StuckAssessment(
                is_stuck=False,
                trigger="none",
                reason=f"decider_error={type(exc).__name__}",
            )

        ans = batch.answers.get("progress_state")
        if ans is None or not ans.choice:
            if yellow_flag:
                return self._stuck(
                    trigger="no_diff_streak",
                    reason="Zero workspace diff streak (decider returned empty answer)",
                    obs=last,
                    workspace_summary=workspace_summary,
                    decider_elapsed_ms=batch.elapsed_ms,
                )
            return StuckAssessment(
                is_stuck=False,
                trigger="none",
                reason="decider=empty",
                decider_elapsed_ms=batch.elapsed_ms,
            )

        choice = ans.choice
        conf = ans.confidence

        if choice in {"spinning", "wrong_hypothesis"} and conf >= conf_threshold:
            return self._stuck(
                trigger=f"decider_{choice}",
                reason=f"Decider classified trajectory as '{choice}' (p={conf:.2f})",
                obs=last,
                workspace_summary=workspace_summary,
                decider_elapsed_ms=batch.elapsed_ms,
            )

        return StuckAssessment(
            is_stuck=False,
            trigger="none",
            reason=f"decider={choice} (p={conf:.2f})",
            decider_elapsed_ms=batch.elapsed_ms,
        )

    def _stuck(
        self,
        *,
        trigger: str,
        reason: str,
        obs: StepObservation,
        workspace_summary: str,
        decider_elapsed_ms: float = 0.0,
    ) -> StuckAssessment:
        card = FailureCard(
            epoch_idx=obs.epoch_idx,
            attempted_action=obs.action_signature,
            error_signature=obs.error_signature,
            reason=reason,
            forbidden_repeat=f"Do not retry `{obs.action_signature}` without changing hypothesis/files first",
            workspace_summary=workspace_summary,
        )
        return StuckAssessment(
            is_stuck=True,
            trigger=trigger,
            reason=reason,
            failure_card=card,
            decider_elapsed_ms=decider_elapsed_ms,
        )
