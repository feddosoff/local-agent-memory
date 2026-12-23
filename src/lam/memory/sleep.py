from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import re
from typing import Any, Sequence

from lam.clients.decider import DeciderBackend, DeciderQuestion, QuestionType
from lam.clients.llm import LLMBackend
from lam.config import MemoryConfig, estimate_tokens
from lam.memory.fts_index import MemoryFTSIndex
from lam.memory.models import FailureCard, MemoryNode, NodeKind, NodeStatus
from lam.memory.router import MemoryRouter
from lam.memory.store import GitMemoryStore


@dataclass(frozen=True)
class VerifiedArtifact:
    step_idx: int
    action: str
    exit_code: int
    error_signature: str = ""
    diff_summary: str = ""
    excerpt: str = ""
    paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractedCandidate:
    slug: str
    trigger: str
    kind: NodeKind
    domain: str
    body: str
    evidence_ref: str
    tags: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()


@dataclass(frozen=True)
class GoldenRoutingCase:
    """Regression invariant checked before merging new nodes into HEAD."""

    name: str
    query: str
    goal: str
    expected_node_ids: tuple[str, ...] = ()
    forbidden_node_ids: tuple[str, ...] = ()
    touched_paths: tuple[str, ...] = ()


@dataclass
class SleepReport:
    extracted_count: int = 0
    added_ids: list[str] = field(default_factory=list)
    superseded_pairs: list[tuple[str, str]] = field(default_factory=list)
    duplicated_ids: list[str] = field(default_factory=list)
    conflicted_ids: list[str] = field(default_factory=list)
    quarantined_commits: list[str] = field(default_factory=list)
    promoted_ids: list[str] = field(default_factory=list)
    archived_ids: list[str] = field(default_factory=list)
    misleading_ids: list[str] = field(default_factory=list)
    decider_elapsed_ms: float = 0.0
    golden_gate_passed: bool = True


EXTRACTOR_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "invariants": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "slug": {"type": "string"},
                    "trigger": {"type": "string"},
                    "kind": {
                        "type": "string",
                        "enum": ["decision", "constraint", "rejected_hypothesis", "fact"],
                    },
                    "domain": {"type": "string"},
                    "body": {"type": "string"},
                    "evidence_ref": {"type": "string"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                    "paths": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["slug", "trigger", "kind", "domain", "body", "evidence_ref"],
            },
        }
    },
    "required": ["invariants"],
}


def _slug_to_id(slug: str, body: str) -> str:
    clean = re.sub(r"[^a-z0-9]+", "_", slug.lower()).strip("_")[:24] or "node"
    digest = hashlib.sha1(f"{slug}:{body}".encode("utf-8")).hexdigest()[:6]
    return f"mem_{clean}_{digest}"


class SleepConsolidator:
    """Offline Write Path ('Sleep Phase') on a clean context after task completion.

    1. Extracts dry invariants strictly from verified artifacts (GBNF/JSON schema + evidence_ref).
    2. Classifies each candidate against active HEAD nodes via Decider NLI:
       duplicate | supersedes | contradicts | independent.
    3. Runs Golden Routing Regression Gate; reverts commits if any base invariant regressed.
    4. Applies differential git-blame post-mortem + tentative->confirmed promotion + auto-GC.
    """

    def __init__(
        self,
        store: GitMemoryStore,
        index: MemoryFTSIndex,
        router: MemoryRouter,
        config: MemoryConfig,
        *,
        llm: LLMBackend | None = None,
        decider: DeciderBackend | None = None,
    ) -> None:
        self.store = store
        self.index = index
        self.router = router
        self.config = config
        self.llm = llm
        self.decider = decider

    def consolidate(
        self,
        *,
        run_id: str,
        task_goal: str,
        task_succeeded: bool,
        artifacts: Sequence[VerifiedArtifact],
        failure_cards: Sequence[FailureCard] = (),
        candidates_override: Sequence[ExtractedCandidate] | None = None,
        golden_cases: Sequence[GoldenRoutingCase] = (),
    ) -> SleepReport:
        report = SleepReport()

        # 1. Differential post-mortem & lifecycle on nodes injected during this run
        self._run_postmortem_and_lifecycle(
            run_id=run_id,
            task_goal=task_goal,
            task_succeeded=task_succeeded,
            artifacts=artifacts,
            report=report,
        )

        # 2. Extract atomic invariants from verified artifacts (never raw chat transcripts)
        if candidates_override is not None:
            candidates = list(candidates_override)
        else:
            candidates = self._extract_candidates(
                run_id=run_id,
                task_goal=task_goal,
                artifacts=artifacts,
                failure_cards=failure_cards,
            )
        report.extracted_count = len(candidates)

        # 3. NLI merge via Decider (append-only + tombstoning)
        committed_shas: list[str] = []
        for cand in candidates:
            if not cand.evidence_ref.strip():
                continue  # Strict rule: no evidence_ref -> refuse to pollute memory
            if estimate_tokens(cand.body) > self.config.node_max_tokens:
                continue

            sha = self._merge_candidate(cand, report)
            if sha is not None:
                committed_shas.append(sha)

        # 4. Golden Routing Regression Gate
        if committed_shas and golden_cases:
            self.index.ensure_synced()
            passed = self._check_golden_gate(golden_cases)
            report.golden_gate_passed = passed
            if not passed:
                # Roll back newly added commits cleanly in reverse order
                for sha in reversed(committed_shas):
                    self.store.revert_commit(sha)
                    report.quarantined_commits.append(sha)
                self.index.ensure_synced()

        return report

    def _extract_candidates(
        self,
        *,
        run_id: str,
        task_goal: str,
        artifacts: Sequence[VerifiedArtifact],
        failure_cards: Sequence[FailureCard],
    ) -> list[ExtractedCandidate]:
        if self.llm is None or (not artifacts and not failure_cards):
            return []

        art_payload = [
            {
                "evidence_ref": f"{run_id}#step_{a.step_idx}",
                "action": a.action,
                "exit_code": a.exit_code,
                "error_signature": a.error_signature,
                "diff_summary": a.diff_summary,
                "excerpt": a.excerpt[:600],
                "paths": list(a.paths),
            }
            for a in artifacts
        ]
        fc_payload = [
            {
                "evidence_ref": f"{run_id}#epoch_{fc.epoch_idx}",
                "attempted_action": fc.attempted_action,
                "error_signature": fc.error_signature,
                "reason": fc.reason,
            }
            for fc in failure_cards
        ]

        messages = [
            {
                "role": "system",
                "content": (
                    "You are an offline memory extractor. Extract ONLY dry, reusable atomic invariants "
                    "(decision, constraint, rejected_hypothesis, or fact) supported by verified artifacts. "
                    "NEVER write conversation summaries or logs. Every item MUST cite an exact evidence_ref "
                    "from the input and stay under 250 tokens."
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "task_goal": task_goal,
                        "verified_artifacts": art_payload,
                        "failure_cards": fc_payload,
                    },
                    ensure_ascii=False,
                ),
            },
        ]
        resp = self.llm.chat(
            messages,
            temperature=0.0,
            max_tokens=1024,
            json_schema=EXTRACTOR_JSON_SCHEMA,
            cache_prompt=False,
        )
        try:
            parsed = json.loads(resp.content)
        except json.JSONDecodeError:
            return []

        out: list[ExtractedCandidate] = []
        for item in parsed.get("invariants") or []:
            try:
                out.append(
                    ExtractedCandidate(
                        slug=str(item["slug"]).strip(),
                        trigger=str(item["trigger"]).strip(),
                        kind=NodeKind(str(item["kind"])),
                        domain=str(item["domain"]).strip() or "general",
                        body=str(item["body"]).strip(),
                        evidence_ref=str(item["evidence_ref"]).strip(),
                        tags=tuple(str(t) for t in (item.get("tags") or [])),
                        paths=tuple(str(p) for p in (item.get("paths") or [])),
                    )
                )
            except (KeyError, ValueError):
                continue
        return out

    def _merge_candidate(self, cand: ExtractedCandidate, report: SleepReport) -> str | None:
        self.index.ensure_synced()
        neighbors = self.index.search_candidates(
            f"{cand.slug} {cand.trigger} {cand.body}",
            touched_paths=cand.paths,
            limit=6,
        )
        relation = "independent"
        target_node: MemoryNode | None = None

        if neighbors and self.decider is not None:
            relation, target_node, elapsed = self._classify_nli(cand, [h.node for h in neighbors])
            report.decider_elapsed_ms += elapsed
        elif neighbors:
            # Deterministic fallback: exact slug match -> duplicate or supersedes
            for hit in neighbors:
                if hit.node.slug == cand.slug:
                    target_node = hit.node
                    relation = "duplicate" if hit.node.body.strip() == cand.body.strip() else "supersedes"
                    break

        if relation == "duplicate" and target_node is not None:
            new_conf = target_node.confirmations + 1
            new_status = (
                NodeStatus.CONFIRMED
                if new_conf >= self.config.tentative_confirmations_required
                else target_node.status
            )
            sha = self.store.update_node_metadata(
                target_node.id,
                confirmations=new_conf,
                status=new_status,
                commit_message=f"mem(confirm): {target_node.id} confirmations={new_conf}",
            )
            report.duplicated_ids.append(target_node.id)
            return sha

        new_id = _slug_to_id(cand.slug, cand.body)
        new_node = MemoryNode(
            id=new_id,
            slug=cand.slug,
            trigger=cand.trigger,
            kind=cand.kind,
            domain=cand.domain,
            body=cand.body,
            tags=cand.tags,
            paths=cand.paths,
            status=NodeStatus.TENTATIVE,
            evidence_ref=cand.evidence_ref,
        )

        if relation == "supersedes" and target_node is not None:
            sha = self.store.supersede_node(target_node.id, new_node)
            report.superseded_pairs.append((target_node.id, new_node.id))
            return sha

        if relation == "contradicts" and target_node is not None:
            conflicted = new_node.with_updates(conflict_with=target_node.id)
            sha = self.store.add_node(conflicted, commit_message=f"mem(conflict): {conflicted.id} vs {target_node.id}")
            report.conflicted_ids.append(conflicted.id)
            return sha

        sha = self.store.add_node(new_node)
        report.added_ids.append(new_node.id)
        return sha

    def _classify_nli(
        self,
        cand: ExtractedCandidate,
        neighbors: list[MemoryNode],
    ) -> tuple[str, MemoryNode | None, float]:
        # Fast exact-slug match check first, then focused pairwise NLI via Decider with strict confidence gate
        priority = {"supersedes": 3, "contradicts": 2, "duplicate": 1, "independent": 0}
        best_rel = "independent"
        best_node: MemoryNode | None = None
        best_rank = (0, 0.0)
        total_ms = 0.0

        for n in neighbors:
            state = {
                "existing_note": f"[{n.slug}] ({n.domain}) {n.trigger}: {n.body}",
                "new_note": f"[{cand.slug}] ({cand.domain}) {cand.trigger}: {cand.body}",
            }
            questions = {
                f"topic_{n.id}": DeciderQuestion(
                    type=QuestionType.NOUL,
                    instructions="Are existing_note and new_note about the exact same specific setting, metric, or entity?",
                ),
                f"rel_{n.id}": DeciderQuestion(
                    type=QuestionType.CHOICE,
                    instructions="How does new_note relate to existing_note?",
                    criteria={
                        "duplicate": "Repeats the exact same fact with identical value",
                        "supersedes": "Replaces or updates the value/rule of the same specific setting",
                        "contradicts": "Directly contradicts existing_note without clear upgrade",
                        "independent": "Describes a different setting, component, or topic",
                    },
                ),
            }
            batch = self.decider.decide(state, questions)  # type: ignore[union-attr]
            total_ms += batch.elapsed_ms

            ans_rel = batch.answers.get(f"rel_{n.id}")
            ans_topic = batch.answers.get(f"topic_{n.id}")
            if ans_rel is None or not ans_rel.choice:
                continue
            rel = ans_rel.choice
            rel_conf = ans_rel.confidence
            same_slug = n.slug == cand.slug
            topic_conf = ans_topic.confidence if ans_topic is not None else (1.0 if same_slug else 0.0)

            # Strict safety gate: never tombstone an unrelated node on low-confidence NLI!
            # Chronological same-slug updates where NLI returns 'contradicts' are factual supersessions.
            if same_slug and cand.body.strip() != n.body.strip() and rel == "contradicts":
                rel = "supersedes"
            if rel != "independent":
                if not same_slug and (topic_conf < 0.70 or rel_conf < 0.65):
                    continue
                if same_slug and rel_conf < 0.40:
                    continue
                rank = (priority.get(rel, 0), rel_conf + (0.25 if same_slug else 0.0))
                if rank > best_rank:
                    best_rank = rank
                    best_rel = rel
                    best_node = n

        return best_rel, best_node, total_ms

    def _run_postmortem_and_lifecycle(
        self,
        *,
        run_id: str,
        task_goal: str,
        task_succeeded: bool,
        artifacts: Sequence[VerifiedArtifact],
        report: SleepReport,
    ) -> None:
        injected_ids = set(self.index.run_injected_node_ids(run_id))
        active_nodes = self.store.list_nodes(active_only=True)

        # Differential verdict on failed runs (only blame nodes actually marked misleading)
        verdicts: dict[str, str] = {}
        if injected_ids and not task_succeeded and self.decider is not None:
            injected_nodes = [n for n in active_nodes if n.id in injected_ids]
            if injected_nodes:
                state = {
                    "task_goal": task_goal,
                    "errors": [a.error_signature for a in artifacts if a.exit_code != 0][-6:],
                    "injected_nodes": [
                        {"id": n.id, "slug": n.slug, "body": n.body} for n in injected_nodes
                    ],
                }
                questions = {
                    f"pm_{n.id}": DeciderQuestion(
                        type=QuestionType.CHOICE,
                        instructions=f"Did memory node '{n.slug}' help, remain neutral, or mislead the failed run?",
                        criteria={
                            "helped": "Provided accurate useful guidance",
                            "neutral": "Unrelated to the failure",
                            "misleading": "Contradicted reality or caused a failed step",
                        },
                    )
                    for n in injected_nodes
                }
                batch = self.decider.decide(state, questions)
                report.decider_elapsed_ms += batch.elapsed_ms
                for n in injected_nodes:
                    ans = batch.answers.get(f"pm_{n.id}")
                    v = ans.choice if (ans and ans.choice) else "neutral"
                    verdicts[n.id] = v
                    self.index.set_postmortem_verdict(run_id=run_id, node_id=n.id, verdict=v)
        elif injected_ids and task_succeeded:
            for nid in injected_ids:
                verdicts[nid] = "helped"
                self.index.set_postmortem_verdict(run_id=run_id, node_id=nid, verdict="helped")

        # Update tentative lifecycle: promotion + GC
        for node in active_nodes:
            if node.id in injected_ids:
                v = verdicts.get(node.id, "neutral")
                if v == "helped":
                    new_conf = node.confirmations + 1
                    new_status = (
                        NodeStatus.CONFIRMED
                        if node.status == NodeStatus.TENTATIVE
                        and new_conf >= self.config.tentative_confirmations_required
                        else node.status
                    )
                    self.store.update_node_metadata(
                        node.id,
                        status=new_status,
                        confirmations=new_conf,
                        unused_runs=0,
                    )
                    if new_status == NodeStatus.CONFIRMED and node.status == NodeStatus.TENTATIVE:
                        report.promoted_ids.append(node.id)
                elif v == "misleading":
                    new_mis = node.misleading_count + 1
                    new_status = (
                        NodeStatus.ARCHIVED
                        if node.status == NodeStatus.TENTATIVE
                        and new_mis >= self.config.tentative_gc_misleading_limit
                        else node.status
                    )
                    self.store.update_node_metadata(
                        node.id,
                        status=new_status,
                        misleading_count=new_mis,
                    )
                    report.misleading_ids.append(node.id)
                    if new_status == NodeStatus.ARCHIVED:
                        report.archived_ids.append(node.id)
            elif node.status == NodeStatus.TENTATIVE:
                new_unused = node.unused_runs + 1
                new_status = (
                    NodeStatus.ARCHIVED
                    if new_unused >= self.config.tentative_gc_unused_runs
                    else NodeStatus.TENTATIVE
                )
                self.store.update_node_metadata(
                    node.id,
                    status=new_status,
                    unused_runs=new_unused,
                )
                if new_status == NodeStatus.ARCHIVED:
                    report.archived_ids.append(node.id)

    def _check_golden_gate(self, golden_cases: Sequence[GoldenRoutingCase]) -> bool:
        for case in golden_cases:
            decision = self.router.route(
                query=case.query,
                goal=case.goal,
                touched_paths=case.touched_paths,
                use_decider=self.decider is not None,
            )
            got_ids = {item.node.id for item in decision.selected}
            if not set(case.expected_node_ids).issubset(got_ids):
                return False
            if set(case.forbidden_node_ids) & got_ids:
                return False
        return True
