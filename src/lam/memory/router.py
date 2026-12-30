from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from lam.clients.decider import DeciderBackend, DeciderQuestion, QuestionType
from lam.config import DeciderConfig, estimate_tokens
from lam.memory.fts_index import CandidateHit, MemoryFTSIndex
from lam.memory.models import MemoryNode, NodeStatus


@dataclass(frozen=True)
class RoutedNode:
    node: MemoryNode
    raw_score: float
    effective_score: float
    source: str  # "decider" | "bm25"


@dataclass(frozen=True)
class RouteDecision:
    selected: tuple[RoutedNode, ...]
    candidate_count: int
    decider_elapsed_ms: float
    total_injected_tokens: int


class MemoryRouter:
    """2-stage Read Path: Stage 1 (Pinned + Path + FTS5) -> Stage 2 (Multi-label /v1/systemone Decider)."""

    def __init__(
        self,
        index: MemoryFTSIndex,
        config: DeciderConfig,
        *,
        decider: DeciderBackend | None = None,
    ) -> None:
        self.index = index
        self.config = config
        self.decider = decider

    def route(
        self,
        *,
        query: str,
        goal: str,
        touched_paths: Sequence[str] = (),
        already_in_epoch: set[str] | None = None,
        run_id: str | None = None,
        step_idx: int = 0,
        use_decider: bool = True,
    ) -> RouteDecision:
        skip_ids = already_in_epoch or set()
        candidates = self.index.search_candidates(
            query,
            touched_paths=touched_paths,
            limit=self.config.max_candidates,
        )
        candidates = [c for c in candidates if c.node.id not in skip_ids]
        if not candidates:
            return RouteDecision(selected=(), candidate_count=0, decider_elapsed_ms=0.0, total_injected_tokens=0)

        if use_decider and self.decider is not None:
            scored, elapsed_ms = self._score_with_decider(query=query, goal=goal, candidates=candidates)
        else:
            scored, elapsed_ms = self._score_with_stage1(candidates)

        # Apply strict threshold + top-K + token budget (allows 0 nodes when nothing is relevant)
        chosen: list[RoutedNode] = []
        used_tokens = 0
        for item in scored:
            if item.effective_score < self.config.route_threshold:
                continue
            if len(chosen) >= self.config.max_injected_nodes:
                break
            node_tokens = estimate_tokens(item.node.body) + 24
            if used_tokens + node_tokens > self.config.max_injected_tokens and chosen:
                continue
            chosen.append(item)
            used_tokens += node_tokens

        if run_id is not None:
            for item in chosen:
                self.index.record_injection(
                    run_id=run_id,
                    step_idx=step_idx,
                    node_id=item.node.id,
                    route_score=item.effective_score,
                )

        return RouteDecision(
            selected=tuple(chosen),
            candidate_count=len(candidates),
            decider_elapsed_ms=elapsed_ms,
            total_injected_tokens=used_tokens,
        )

    def _score_with_decider(
        self,
        *,
        query: str,
        goal: str,
        candidates: list[CandidateHit],
    ) -> tuple[list[RoutedNode], float]:
        # Calibrated for prefill-only /v1/systemone decision models (Laya, Kev-4B, Julia-1, etc.):
        # 1. Keep ONLY the active query/goal in `state` (never echo candidates into `state`).
        # 2. Format concise per-candidate trigger questions via config.question_prompt_template.
        if query.strip() == goal.strip():
            state: dict[str, str] = {"query": query[:1500]}
        else:
            state = {"task_goal": goal[:800], "step_context": query[:1500]}
        tmpl = self.config.question_prompt_template or "Is this request about {trigger}?"
        questions = {
            f"mem_{c.node.id}": DeciderQuestion(
                type=QuestionType.NOUL,
                instructions=tmpl.format(
                    trigger=c.node.trigger,
                    slug=c.node.slug,
                    kind=c.node.kind.value,
                ),
            )
            for c in candidates
        }
        try:
            batch = self.decider.decide(state, questions)  # type: ignore[union-attr]
        except Exception:
            return self._score_with_stage1(candidates)
        if not batch.answers:
            return self._score_with_stage1(candidates)

        routed: list[RoutedNode] = []
        for c in candidates:
            ans = batch.answers.get(f"mem_{c.node.id}")
            raw = ans.confidence if ans is not None else 0.0
            penalty = self.config.tentative_penalty if c.node.status == NodeStatus.TENTATIVE else 0.0
            eff = max(0.0, min(1.0, raw - penalty))
            routed.append(RoutedNode(node=c.node, raw_score=raw, effective_score=round(eff, 4), source="decider"))

        routed.sort(key=lambda r: (-r.effective_score, -r.raw_score, r.node.id))
        return routed, batch.elapsed_ms

    def _score_with_stage1(self, candidates: list[CandidateHit]) -> tuple[list[RoutedNode], float]:
        """Deterministic A2 fallback (BM25 + path + pinned without a Decision model)."""
        routed: list[RoutedNode] = []
        for c in candidates:
            # Normalize Stage-1 score into [0, 1] for apples-to-apples threshold behavior
            raw = min(1.0, c.stage1_score / 1.1)
            penalty = self.config.tentative_penalty if c.node.status == NodeStatus.TENTATIVE else 0.0
            eff = max(0.0, min(1.0, raw - penalty))
            routed.append(RoutedNode(node=c.node, raw_score=round(raw, 4), effective_score=round(eff, 4), source="bm25"))
        routed.sort(key=lambda r: (-r.effective_score, r.node.id))
        return routed, 0.0
