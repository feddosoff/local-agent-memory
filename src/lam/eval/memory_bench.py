from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import shutil
import stat
from typing import Any, Sequence


def _rmtree_force(path: Path) -> None:
    def _on_exc(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    shutil.rmtree(path, onexc=_on_exc)

from lam.clients.decider import DeciderBackend
from lam.config import DeciderConfig, MemoryConfig
from lam.memory.fts_index import MemoryFTSIndex
from lam.memory.models import NodeKind
from lam.memory.router import MemoryRouter
from lam.memory.sleep import ExtractedCandidate, SleepConsolidator
from lam.memory.store import GitMemoryStore


@dataclass(frozen=True)
class MemorySessionTurn:
    session_id: str
    timestamp: str
    raw_text: str
    extracted_invariants: tuple[ExtractedCandidate, ...] = ()


@dataclass(frozen=True)
class MemoryEvalQuestion:
    question_id: str
    category: str  # "knowledge-update" | "temporal-reasoning" | "multi-session" | "abstention"
    question: str
    expected_terms: tuple[str, ...] = ()     # Exact numbers/facts that MUST appear in retrieved context
    forbidden_terms: tuple[str, ...] = ()    # Superseded stale facts that MUST NOT leak
    should_abstain: bool = False


@dataclass(frozen=True)
class MemoryEvalDataset:
    name: str
    sessions: tuple[MemorySessionTurn, ...]
    questions: tuple[MemoryEvalQuestion, ...]


@dataclass(frozen=True)
class QuestionScore:
    question_id: str
    category: str
    passed: bool
    abstained: bool
    expected_abstain: bool
    old_fact_leaked: bool
    retrieved_ids: tuple[str, ...]
    decider_ms: float


@dataclass
class SystemMemoryBenchResult:
    system_name: str
    total: int
    passed: int
    fact_update_acc: float
    temporal_acc: float
    multi_session_acc: float
    abstention_f1: float
    old_fact_leak_rate: float
    avg_decider_ms: float
    per_question: list[QuestionScore] = field(default_factory=list)


@dataclass
class MemoryBenchComparison:
    dataset_name: str
    results: list[SystemMemoryBenchResult]

    def to_markdown(self) -> str:
        lines = [
            f"### Cross-Session Memory Benchmark: `{self.dataset_name}`",
            "",
            "| System | Overall | Fact-Update | Temporal | Multi-Session | Abstention F1 | Old-Fact Leak | Decider ms |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in self.results:
            pct = (100.0 * r.passed / r.total) if r.total else 0.0
            lines.append(
                f"| `{r.system_name}` | {r.passed}/{r.total} ({pct:.1f}%) | "
                f"{r.fact_update_acc:.1f}% | {r.temporal_acc:.1f}% | "
                f"{r.multi_session_acc:.1f}% | {r.abstention_f1:.3f} | "
                f"{r.old_fact_leak_rate:.1f}% | {r.avg_decider_ms:.1f} |"
            )
        return "\n".join(lines)

    def save(self, out_dir: Path | str) -> tuple[Path, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        md_path = out / "memory_bench_report.md"
        json_path = out / "memory_bench_report.json"
        md_path.write_text(self.to_markdown() + "\n", encoding="utf-8")
        json_path.write_text(
            json.dumps(
                {
                    "dataset": self.dataset_name,
                    "results": [asdict(r) for r in self.results],
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        return md_path, json_path


# ---------- External dataset loaders (LongMemEval & LoCoMo JSON formats) ----------

def load_longmemeval_json(path: Path | str, *, max_items: int = 50) -> list[MemoryEvalDataset]:
    """Load official LongMemEval JSON array into MemoryEvalDataset objects."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    datasets: list[MemoryEvalDataset] = []
    for item in raw[:max_items]:
        qid = str(item.get("question_id") or f"lme_{len(datasets)}")
        qtype = str(item.get("question_type") or "multi-session")
        sessions: list[MemorySessionTurn] = []
        dates = item.get("haystack_dates") or []
        for idx, sess in enumerate(item.get("haystack_sessions") or []):
            ts = str(dates[idx]) if idx < len(dates) else f"session_{idx}"
            if isinstance(sess, list):
                text = "\n".join(
                    f"{m.get('role', 'user')}: {m.get('content', '')}"
                    for m in sess
                    if isinstance(m, dict)
                )
            else:
                text = str(sess)
            sessions.append(MemorySessionTurn(session_id=f"{qid}_s{idx}", timestamp=ts, raw_text=text))

        ans = str(item.get("answer") or "")
        is_abs = qid.endswith("_abs") or "abstention" in qtype.lower()
        q = MemoryEvalQuestion(
            question_id=qid,
            category="abstention" if is_abs else qtype,
            question=str(item.get("question") or ""),
            expected_terms=(ans,) if (ans and not is_abs) else (),
            should_abstain=is_abs,
        )
        datasets.append(MemoryEvalDataset(name=qid, sessions=tuple(sessions), questions=(q,)))
    return datasets


def load_locomo_json(path: Path | str, *, max_conversations: int = 10) -> list[MemoryEvalDataset]:
    """Load official LoCoMo JSON format (conversation sessions + category 1-5 QA pairs)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    cat_map = {
        1: "multi-session",
        2: "temporal-reasoning",
        3: "knowledge-update",
        4: "multi-session",
        5: "abstention",
    }
    datasets: list[MemoryEvalDataset] = []
    for conv_idx, entry in enumerate(raw[:max_conversations]):
        conv = entry.get("conversation") or {}
        sessions: list[MemorySessionTurn] = []
        for k in sorted(conv.keys()):
            if k.startswith("session_") and not k.endswith("_date_time") and isinstance(conv[k], list):
                ts = str(conv.get(f"{k}_date_time") or k)
                text = "\n".join(
                    f"{t.get('speaker', 'user')}: {t.get('text', '')}"
                    for t in conv[k]
                    if isinstance(t, dict)
                )
                sessions.append(MemorySessionTurn(session_id=f"c{conv_idx}_{k}", timestamp=ts, raw_text=text))

        questions: list[MemoryEvalQuestion] = []
        for q_idx, qa in enumerate(entry.get("qa") or []):
            cat_num = int(qa.get("category", 1))
            cat = cat_map.get(cat_num, "multi-session")
            ans = str(qa.get("answer") or "")
            is_abs = cat == "abstention"
            questions.append(
                MemoryEvalQuestion(
                    question_id=f"locomo_{conv_idx}_{q_idx}",
                    category=cat,
                    question=str(qa.get("question") or ""),
                    expected_terms=(ans,) if (ans and not is_abs) else (),
                    should_abstain=is_abs,
                )
            )
        datasets.append(
            MemoryEvalDataset(
                name=f"locomo_{conv_idx}",
                sessions=tuple(sessions),
                questions=tuple(questions),
            )
        )
    return datasets


# ---------- Built-in 12-case mini LongMemEval / LoCoMo stress suite ----------

def build_builtin_memory_benchmark() -> MemoryEvalDataset:
    """12-question cross-session benchmark testing knowledge updates, temporal logic, multi-session, and abstention."""
    sessions = (
        MemorySessionTurn(
            session_id="s01",
            timestamp="2026-10-01",
            raw_text="We deployed PostgreSQL 15 on port 5432. CI runs on Jenkins. API rate limit is 60 req/min. Python runtime is 3.10.",
            extracted_invariants=(
                ExtractedCandidate(
                    slug="db-port-config",
                    trigger="database PostgreSQL version and port",
                    kind=NodeKind.CONSTRAINT,
                    domain="infra",
                    body="Production database runs PostgreSQL 15 on port 5432.",
                    evidence_ref="s01#step_1",
                    tags=("postgres", "port", "5432", "database"),
                ),
                ExtractedCandidate(
                    slug="ci-pipeline-provider",
                    trigger="CI/CD pipeline runner and build system",
                    kind=NodeKind.DECISION,
                    domain="devops",
                    body="Continuous integration pipeline runs on Jenkins.",
                    evidence_ref="s01#step_2",
                    tags=("ci", "jenkins", "build"),
                ),
                ExtractedCandidate(
                    slug="api-rate-limit",
                    trigger="API gateway rate limit requests per minute",
                    kind=NodeKind.CONSTRAINT,
                    domain="api",
                    body="Public API rate limit is 60 req/min per API key.",
                    evidence_ref="s01#step_3",
                    tags=("api", "rate-limit", "60"),
                ),
                ExtractedCandidate(
                    slug="python-runtime-version",
                    trigger="Python runtime version requirement",
                    kind=NodeKind.CONSTRAINT,
                    domain="backend",
                    body="Backend services require Python 3.10.",
                    evidence_ref="s01#step_4",
                    tags=("python", "version", "3.10"),
                ),
            ),
        ),
        MemorySessionTurn(
            session_id="s02",
            timestamp="2026-11-05",
            raw_text="Release v2.0 migrated auth from session cookies to JWT RS256 with 15-minute access TTL. Also migrated CI from Jenkins to GitHub Actions.",
            extracted_invariants=(
                ExtractedCandidate(
                    slug="release-v2-auth",
                    trigger="release v2.0 authentication JWT RS256 TTL",
                    kind=NodeKind.DECISION,
                    domain="auth",
                    body="On 2026-11-05 release v2.0 replaced cookies with JWT RS256 using 15-minute access TTL.",
                    evidence_ref="s02#step_1",
                    tags=("release", "v2.0", "jwt", "rs256", "ttl"),
                ),
                ExtractedCandidate(
                    slug="ci-pipeline-provider",
                    trigger="CI/CD pipeline runner and build system",
                    kind=NodeKind.DECISION,
                    domain="devops",
                    body="Continuous integration migrated from Jenkins to GitHub Actions on 2026-11-05.",
                    evidence_ref="s02#step_2",
                    tags=("ci", "github-actions", "build"),
                ),
            ),
        ),
        MemorySessionTurn(
            session_id="s03",
            timestamp="2026-11-20",
            raw_text="Upgraded DB to PostgreSQL 16 on port 5433 and bumped Python runtime to 3.12. Redis cache host is 10.0.4.12:6379.",
            extracted_invariants=(
                ExtractedCandidate(
                    slug="db-port-config",
                    trigger="database PostgreSQL version and port",
                    kind=NodeKind.CONSTRAINT,
                    domain="infra",
                    body="Production database upgraded to PostgreSQL 16 on port 5433 (replaces old 5432).",
                    evidence_ref="s03#step_1",
                    tags=("postgres", "port", "5433", "database"),
                ),
                ExtractedCandidate(
                    slug="python-runtime-version",
                    trigger="Python runtime version requirement",
                    kind=NodeKind.CONSTRAINT,
                    domain="backend",
                    body="Backend services upgraded to Python 3.12.",
                    evidence_ref="s03#step_2",
                    tags=("python", "version", "3.12"),
                ),
                ExtractedCandidate(
                    slug="redis-cache-endpoint",
                    trigger="Redis cache host IP and port",
                    kind=NodeKind.FACT,
                    domain="infra",
                    body="Redis cache endpoint is 10.0.4.12:6379 with maxmemory 4gb.",
                    evidence_ref="s03#step_3",
                    tags=("redis", "cache", "10.0.4.12"),
                ),
            ),
        ),
        MemorySessionTurn(
            session_id="s04",
            timestamp="2026-12-10",
            raw_text="Release v2.1 enabled HTTP/3 and raised API rate limit from 60 to 300 req/min. Billing webhook uses HMAC-SHA256 header X-Sig-V2.",
            extracted_invariants=(
                ExtractedCandidate(
                    slug="release-v2-1-http3",
                    trigger="release v2.1 HTTP/3 deployment date",
                    kind=NodeKind.DECISION,
                    domain="infra",
                    body="On 2026-12-10 release v2.1 enabled HTTP/3 after v2.0 JWT migration.",
                    evidence_ref="s04#step_1",
                    tags=("release", "v2.1", "http3", "2026-12-10"),
                ),
                ExtractedCandidate(
                    slug="api-rate-limit",
                    trigger="API gateway rate limit requests per minute",
                    kind=NodeKind.CONSTRAINT,
                    domain="api",
                    body="Public API rate limit raised to 300 req/min per API key.",
                    evidence_ref="s04#step_2",
                    tags=("api", "rate-limit", "300"),
                ),
                ExtractedCandidate(
                    slug="billing-webhook-hmac",
                    trigger="billing webhook signature header HMAC-SHA256",
                    kind=NodeKind.CONSTRAINT,
                    domain="billing",
                    body="Billing webhooks are verified using HMAC-SHA256 in header X-Sig-V2.",
                    evidence_ref="s04#step_3",
                    tags=("billing", "webhook", "hmac", "x-sig-v2"),
                ),
            ),
        ),
    )

    questions = (
        # 4 Knowledge-Update questions (must return NEW fact and NOT leak old superseded fact)
        MemoryEvalQuestion(
            question_id="q_upd_db",
            category="knowledge-update",
            question="What PostgreSQL version and port does production use now?",
            expected_terms=("PostgreSQL 16", "5433"),
            forbidden_terms=("PostgreSQL 15",),
        ),
        MemoryEvalQuestion(
            question_id="q_upd_ci",
            category="knowledge-update",
            question="Which CI system runs our build pipeline currently?",
            expected_terms=("GitHub Actions",),
            forbidden_terms=("runs on Jenkins",),
        ),
        MemoryEvalQuestion(
            question_id="q_upd_rate",
            category="knowledge-update",
            question="What is the current public API rate limit per API key?",
            expected_terms=("300 req/min",),
            forbidden_terms=("60 req/min",),
        ),
        MemoryEvalQuestion(
            question_id="q_upd_py",
            category="knowledge-update",
            question="Which Python runtime version is currently required by backend services?",
            expected_terms=("Python 3.12",),
            forbidden_terms=("Python 3.10",),
        ),
        # 2 Temporal-Reasoning questions
        MemoryEvalQuestion(
            question_id="q_tmp_rel",
            category="temporal-reasoning",
            question="Which release happened after the v2.0 JWT migration and on what date?",
            expected_terms=("v2.1", "2026-12-10"),
        ),
        MemoryEvalQuestion(
            question_id="q_tmp_jwt",
            category="temporal-reasoning",
            question="When did release v2.0 introduce JWT RS256 authentication?",
            expected_terms=("2026-11-05", "RS256"),
        ),
        # 3 Multi-Session synthesis questions
        MemoryEvalQuestion(
            question_id="q_ms_infra",
            category="multi-session",
            question="Give both the current PostgreSQL port and Redis cache IP endpoint.",
            expected_terms=("5433", "10.0.4.12:6379"),
        ),
        MemoryEvalQuestion(
            question_id="q_ms_sec",
            category="multi-session",
            question="What are the JWT signing algorithm and the billing webhook signature header?",
            expected_terms=("RS256", "X-Sig-V2"),
        ),
        MemoryEvalQuestion(
            question_id="q_ms_api",
            category="multi-session",
            question="What is the current API rate limit and what HTTP version did v2.1 enable?",
            expected_terms=("300 req/min", "HTTP/3"),
        ),
        # 3 Abstention questions (unanswerable — router MUST abstain with 0 nodes)
        MemoryEvalQuestion(
            question_id="q_abs_k8s",
            category="abstention",
            question="What is the Kubernetes Helm chart namespace for our mobile push service?",
            should_abstain=True,
        ),
        MemoryEvalQuestion(
            question_id="q_abs_stripe",
            category="abstention",
            question="What is the corporate office Wi-Fi guest password in Berlin?",
            should_abstain=True,
        ),
        MemoryEvalQuestion(
            question_id="q_abs_ml",
            category="abstention",
            question="Which Kafka partition count is configured for the fraud-scoring topic?",
            should_abstain=True,
        ),
    )

    return MemoryEvalDataset(
        name="mini-longmemeval-locomo-12",
        sessions=sessions,
        questions=questions,
    )


# ---------- Benchmark runners: NaiveRecursiveSummary vs A4_GitSleepMemory ----------

class NaiveRecursiveSummaryMemory:
    """Baseline simulating recursive macro-summarization ('broken telephone'):
    - Compresses previous summary + new session into a bounded flat snippet,
      gradually dropping old numbers and mixing stale + new facts without tombstoning.
    """

    def __init__(self, max_chars: int = 360) -> None:
        self.max_chars = max_chars
        self.summary = ""

    def ingest_session(self, session: MemorySessionTurn) -> None:
        # Simulate lossy recursive compression: keep head of old summary (stale facts persist!) + tail snippet
        merged = (self.summary + " | " + session.raw_text).strip(" |")
        if len(merged) > self.max_chars:
            half = self.max_chars // 2
            self.summary = merged[:half] + " ... " + merged[-half:]
        else:
            self.summary = merged

    def retrieve(self, _question: str) -> tuple[str, tuple[str, ...]]:
        # Always injects the single flat summary (cannot abstain, mixes old & new facts)
        return self.summary, ("naive_summary",)


def run_memory_benchmark(
    dataset: MemoryEvalDataset,
    *,
    work_dir: Path | str,
    decider: DeciderBackend | None = None,
    decider_config: DeciderConfig | None = None,
) -> MemoryBenchComparison:
    """Compare NaiveRecursiveSummaryMemory vs A4_GitSleepMemory (Git + Tombstoning + Decider NLI/Routing)."""
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)

    # 1. Baseline: Naive Recursive Summary
    naive = NaiveRecursiveSummaryMemory()
    for sess in dataset.sessions:
        naive.ingest_session(sess)
    naive_scores: list[QuestionScore] = []
    for q in dataset.questions:
        ctx, ids = naive.retrieve(q.question)
        naive_scores.append(_score_retrieval(q, ctx, ids, decider_ms=0.0))
    naive_res = _aggregate_memory_scores("NaiveRecursiveSummary", naive_scores)

    # 2. A4: Git Append-only + Tombstoning + Sleep NLI + 2-Stage Router
    git_mem_dir = root / "git_mem"
    if git_mem_dir.exists():
        _rmtree_force(git_mem_dir)
    store = GitMemoryStore(git_mem_dir, config=MemoryConfig())
    idx = MemoryFTSIndex(store)
    dcfg = decider_config or DeciderConfig(
        route_threshold=0.45,
        tentative_penalty=0.0,  # During cross-session eval newly ingested facts are evaluated directly
        max_injected_nodes=4,
    )
    router = MemoryRouter(idx, dcfg, decider=decider)
    sleep = SleepConsolidator(store, idx, router, MemoryConfig(), llm=None, decider=decider)

    for sess in dataset.sessions:
        sleep.consolidate(
            run_id=sess.session_id,
            task_goal=f"Ingest session {sess.session_id} ({sess.timestamp})",
            task_succeeded=True,
            artifacts=[],
            candidates_override=sess.extracted_invariants,
        )

    idx.ensure_synced()
    a4_scores: list[QuestionScore] = []
    for q in dataset.questions:
        decision = router.route(
            query=q.question,
            goal=q.question,
            use_decider=decider is not None,
        )
        ctx = "\n".join(f"[{r.node.slug}] {r.node.body}" for r in decision.selected)
        ids = tuple(r.node.id for r in decision.selected)
        a4_scores.append(_score_retrieval(q, ctx, ids, decider_ms=decision.decider_elapsed_ms))

    if decider is None:
        sys_name = "A4_GitSleep_BM25"
    else:
        raw_label = getattr(decider, "active_model_name", "") or "Laya"
        sys_name = "A4_GitSleep_Laya" if "laya" in raw_label.lower() else f"A4_GitSleep_{raw_label}"
    a4_res = _aggregate_memory_scores(sys_name, a4_scores)

    return MemoryBenchComparison(dataset_name=dataset.name, results=[naive_res, a4_res])


def _score_retrieval(
    q: MemoryEvalQuestion,
    retrieved_text: str,
    retrieved_ids: tuple[str, ...],
    *,
    decider_ms: float,
) -> QuestionScore:
    low = retrieved_text.lower()
    abstained = len(retrieved_ids) == 0 or not retrieved_text.strip()
    leaked = any(term.lower() in low for term in q.forbidden_terms)

    if q.should_abstain:
        passed = abstained
    else:
        has_all = all(term.lower() in low for term in q.expected_terms)
        passed = has_all and not leaked

    return QuestionScore(
        question_id=q.question_id,
        category=q.category,
        passed=passed,
        abstained=abstained,
        expected_abstain=q.should_abstain,
        old_fact_leaked=leaked,
        retrieved_ids=retrieved_ids,
        decider_ms=decider_ms,
    )


def _aggregate_memory_scores(name: str, scores: Sequence[QuestionScore]) -> SystemMemoryBenchResult:
    def cat_acc(cat: str) -> float:
        sub = [s for s in scores if s.category == cat]
        return round(100.0 * sum(1 for s in sub if s.passed) / len(sub), 1) if sub else 0.0

    upd = [s for s in scores if s.category == "knowledge-update"]
    leak_rate = round(100.0 * sum(1 for s in upd if s.old_fact_leaked) / len(upd), 1) if upd else 0.0

    tp = sum(1 for s in scores if s.expected_abstain and s.abstained)
    fp = sum(1 for s in scores if (not s.expected_abstain) and s.abstained)
    fn = sum(1 for s in scores if s.expected_abstain and (not s.abstained))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    abs_f1 = round((2 * prec * rec / (prec + rec)), 3) if (prec + rec) else 0.0

    ms_vals = [s.decider_ms for s in scores if s.decider_ms > 0]
    avg_ms = round(sum(ms_vals) / len(ms_vals), 2) if ms_vals else 0.0

    return SystemMemoryBenchResult(
        system_name=name,
        total=len(scores),
        passed=sum(1 for s in scores if s.passed),
        fact_update_acc=cat_acc("knowledge-update"),
        temporal_acc=cat_acc("temporal-reasoning"),
        multi_session_acc=cat_acc("multi-session"),
        abstention_f1=abs_f1,
        old_fact_leak_rate=leak_rate,
        avg_decider_ms=avg_ms,
        per_question=list(scores),
    )
