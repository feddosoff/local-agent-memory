from pathlib import Path
from typing import Any, Mapping

from lam.clients.decider import DeciderAnswer, DeciderBatchResult, DeciderQuestion, QuestionType
from lam.config import StuckConfig, TriageConfig
from lam.runtime.stuck import StepObservation, StuckDetector
from lam.runtime.triage import OutputTriager, normalize_error_signature


class ChunkScoringDecider:
    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DeciderQuestion],
    ) -> DeciderBatchResult:
        answers = {}
        for qid, q in questions.items():
            if q.type == QuestionType.NOUL:
                # Prefer error_block and artifacts, drop verbose head/tail noise
                score = 0.92 if (qid.startswith("err_") or qid == "artifacts") else 0.15
                answers[qid] = DeciderAnswer(question_id=qid, type=q.type, noul=score)
            elif q.type == QuestionType.CHOICE:
                answers[qid] = DeciderAnswer(
                    question_id=qid,
                    type=q.type,
                    choice="spinning",
                    probabilities={"progressing": 0.08, "spinning": 0.85, "wrong_hypothesis": 0.07},
                )
        return DeciderBatchResult(answers=answers, elapsed_ms=9.0)


def test_error_signature_normalization_strips_volatiles() -> None:
    err1 = "\x1b[31m2026-12-21T15:00:01Z AssertionError at 0x7ff123 line 42 in tmp_abc12\x1b[0m"
    err2 = "2026-12-21T15:04:55Z AssertionError at 0x7ff999 line 87 in tmp_xyz99"
    assert normalize_error_signature(err1, 1) == normalize_error_signature(err2, 1)


def test_triage_dumps_full_log_and_compresses_noise(tmp_path: Path) -> None:
    noisy_stdout = "\n".join(
        [f"INFO [2026-12-21] downloading dependency chunk {i} ok..." for i in range(180)]
        + [
            "Traceback (most recent call last):",
            '  File "app.py", line 19, in run',
            "KeyError: 'refresh_token'",
            "Artifact written to build/report.json",
        ]
        + [f"DEBUG cleanup line {i}" for i in range(40)]
    )
    triager = OutputTriager(
        tmp_path / "logs",
        TriageConfig(passthrough_max_tokens=150, triaged_max_tokens=260),
        decider=ChunkScoringDecider(),
    )
    res = triager.triage(
        run_id="run_t1",
        step_idx=3,
        command="pytest tests/test_app.py",
        stdout=noisy_stdout,
        stderr="",
        exit_code=1,
        task_goal="Fix KeyError",
        enabled=True,
        use_decider=True,
    )
    assert res.archive_path.exists()
    assert "downloading dependency chunk 170" in res.archive_path.read_text(encoding="utf-8")
    assert res.was_truncated is True
    assert res.triaged_tokens < res.raw_tokens
    assert "KeyError: 'refresh_token'" in res.text_for_llm
    assert "build/report.json" in res.text_for_llm
    assert str(res.archive_path) in res.text_for_llm


def test_hybrid_stuck_detector_distinguishes_progress_from_loop() -> None:
    detector = StuckDetector(StuckConfig(repeat_error_threshold=2, no_diff_steps_threshold=3))

    # Normal iterative debugging: different error after code edit -> NOT stuck
    normal = [
        StepObservation(1, 0, "pytest", 1, "rc1:aaa:ImportError", "diff_1"),
        StepObservation(2, 0, "pytest", 1, "rc1:bbb:AssertionError", "diff_2"),
    ]
    assert detector.evaluate(goal="fix", epoch_history=normal, use_decider=False).is_stuck is False

    # Same error twice in a row -> STUCK + FailureCard emitted
    repeated = [
        StepObservation(1, 0, "pytest", 1, "rc1:aaa:ImportError", "diff_1"),
        StepObservation(2, 0, "pytest", 1, "rc1:aaa:ImportError", "diff_1"),
    ]
    res = detector.evaluate(goal="fix", epoch_history=repeated, workspace_summary="M app.py", use_decider=False)
    assert res.is_stuck is True
    assert res.trigger == "repeat_error"
    assert res.failure_card is not None
    assert "DO NOT REPEAT" in res.failure_card.render()

    # Decider catches semantic spinning on step 3
    hybrid = StuckDetector(
        StuckConfig(repeat_error_threshold=3, decider_check_every_steps=3),
        decider=ChunkScoringDecider(),
    )
    spinning_steps = [
        StepObservation(1, 0, "ls -la", 0, "ok:0", "diff_0"),
        StepObservation(2, 0, "cat a.py", 0, "ok:0", "diff_0"),
        StepObservation(3, 0, "grep foo", 0, "ok:0", "diff_0"),
    ]
    sem = hybrid.evaluate(goal="fix bug", epoch_history=spinning_steps, use_decider=True)
    assert sem.is_stuck is True
    assert sem.trigger == "decider_spinning"
    assert sem.failure_card is not None

    # Exact same action 3x in a row with exit_code=0 and no diff -> action_cycle
    repeat_ok = [
        StepObservation(1, 0, "ls -la", 0, "ok:0", "diff_0"),
        StepObservation(2, 0, "ls -la", 0, "ok:0", "diff_0"),
        StepObservation(3, 0, "ls -la", 0, "ok:0", "diff_0"),
    ]
    cyc = detector.evaluate(goal="fix", epoch_history=repeat_ok, use_decider=False)
    assert cyc.is_stuck is True
    assert cyc.trigger == "action_cycle"

    # 6 distinct read-only commands must NOT false-fire no_diff_streak; 10 must
    spin6 = [
        StepObservation(i, 0, f"cat f{i}.py", 0, "ok:0", "diff_0")
        for i in range(1, 7)
    ]
    assert detector.evaluate(goal="fix", epoch_history=spin6, use_decider=False).is_stuck is False

    spin10 = [
        StepObservation(i, 0, f"cat f{i}.py", 0, "ok:0", "diff_0")
        for i in range(1, 11)
    ]
    sp = detector.evaluate(goal="fix", epoch_history=spin10, use_decider=False)
    assert sp.is_stuck is True
    assert sp.trigger == "no_diff_streak"

    # Decider crash or empty answer on yellow_flag falls back cleanly to deterministic no_diff_streak
    class FailingDecider:
        def decide(self, state: Any, questions: Any) -> DeciderBatchResult:
            raise RuntimeError("laya timeout")

    class EmptyDecider:
        def decide(self, state: Any, questions: Any) -> DeciderBatchResult:
            return DeciderBatchResult(answers={}, elapsed_ms=1.0)

    failing_hist = [
        StepObservation(1, 0, "pytest", 1, "rc1:a:ErrA", "d0"),
        StepObservation(2, 0, "pytest2", 1, "rc1:b:ErrB", "d0"),
        StepObservation(3, 0, "pytest3", 1, "rc1:c:ErrC", "d0"),
    ]
    for bad_dec in (FailingDecider(), EmptyDecider()):
        fb = StuckDetector(StuckConfig(repeat_error_threshold=5, no_diff_steps_threshold=3), decider=bad_dec)
        res_fb = fb.evaluate(goal="fix", epoch_history=failing_hist, use_decider=True)
        assert res_fb.is_stuck is True
        assert res_fb.trigger == "no_diff_streak"
