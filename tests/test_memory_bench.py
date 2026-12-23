import json
from pathlib import Path
from typing import Any, Mapping

from lam.clients.decider import DeciderAnswer, DeciderBatchResult, DeciderQuestion, QuestionType
from lam.config import DeciderConfig
from lam.eval.memory_bench import (
    build_builtin_memory_benchmark,
    load_locomo_json,
    load_longmemeval_json,
    run_memory_benchmark,
)


class SemanticOracleDecider:
    """Deterministic decider for offline CI testing of LongMemEval/LoCoMo pipeline."""

    def decide(
        self,
        state: str | dict[str, Any] | list[Any],
        questions: Mapping[str, DeciderQuestion],
    ) -> DeciderBatchResult:
        answers = {}
        state_obj = state if isinstance(state, dict) else {}
        for qid, q in questions.items():
            if q.type == QuestionType.NOUL and qid.startswith("topic_"):
                ex_s = str(state_obj.get("existing_note") or "")
                nw_s = str(state_obj.get("new_note") or "")
                same = ex_s.split("]")[0] == nw_s.split("]")[0]
                answers[qid] = DeciderAnswer(question_id=qid, type=q.type, noul=0.95 if same else 0.05)
            elif q.type == QuestionType.CHOICE and qid.startswith("rel_"):
                ex_s = str(state_obj.get("existing_note") or "")
                nw_s = str(state_obj.get("new_note") or "")
                choice = "supersedes" if ex_s.split("]")[0] == nw_s.split("]")[0] else "independent"
                answers[qid] = DeciderAnswer(
                    question_id=qid,
                    type=q.type,
                    choice=choice,
                    probabilities={choice: 0.92},
                )
            elif q.type == QuestionType.NOUL and qid.startswith("mem_"):
                step_ctx = str(state_obj.get("query") or state_obj.get("step_context") or "").lower()
                instr = q.instructions.lower()
                words = {w.strip("?.,;:'\"()[]") for w in instr.split()}
                stop = {"is", "this", "request", "about", "and", "or", "the", "per", "in"}
                terms = {w for w in words if len(w) >= 3 and w not in stop}
                overlap = sum(1 for t in terms if t in step_ctx)
                score = 0.88 if overlap >= 1 else 0.04
                answers[qid] = DeciderAnswer(question_id=qid, type=q.type, noul=score)
        return DeciderBatchResult(answers=answers, elapsed_ms=11.0)


def test_longmemeval_and_locomo_loaders(tmp_path: Path) -> None:
    lme_path = tmp_path / "lme.json"
    lme_path.write_text(
        json.dumps(
            [
                {
                    "question_id": "q1_abs",
                    "question_type": "knowledge-update",
                    "haystack_dates": ["2026-01-01"],
                    "haystack_sessions": [[{"role": "user", "content": "Hello"}]],
                    "question": "What is my cat's name?",
                    "answer": "",
                }
            ]
        ),
        encoding="utf-8",
    )
    lme = load_longmemeval_json(lme_path)
    assert len(lme) == 1
    assert lme[0].questions[0].should_abstain is True

    loc_path = tmp_path / "locomo.json"
    loc_path.write_text(
        json.dumps(
            [
                {
                    "conversation": {
                        "session_1_date_time": "2026-02-01",
                        "session_1": [{"speaker": "Alice", "text": "We moved to port 5433."}],
                    },
                    "qa": [
                        {"category": 3, "question": "Which port?", "answer": "5433"},
                        {"category": 5, "question": "Unrelated?", "answer": ""},
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    loc = load_locomo_json(loc_path)
    assert len(loc) == 1
    assert loc[0].questions[0].category == "knowledge-update"
    assert loc[0].questions[1].should_abstain is True


def test_memory_benchmark_a4_beats_naive_summary_with_zero_old_fact_leak(tmp_path: Path) -> None:
    ds = build_builtin_memory_benchmark()
    comp = run_memory_benchmark(
        ds,
        work_dir=tmp_path / "bench",
        decider=SemanticOracleDecider(),
        decider_config=DeciderConfig(route_threshold=0.50, tentative_penalty=0.0, max_injected_nodes=4),
    )
    by_name = {r.system_name: r for r in comp.results}
    naive = by_name["NaiveRecursiveSummary"]
    a4 = by_name["A4_GitSleep_Laya"]

    assert a4.fact_update_acc == 100.0
    assert a4.old_fact_leak_rate == 0.0
    assert a4.abstention_f1 == 1.0
    assert a4.passed > naive.passed
    assert naive.old_fact_leak_rate > 0.0

    md_path, json_path = comp.save(tmp_path / "out")
    assert md_path.exists() and json_path.exists()
    assert "A4_GitSleep_Laya" in md_path.read_text(encoding="utf-8")
