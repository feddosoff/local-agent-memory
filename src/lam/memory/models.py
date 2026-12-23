from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
import json
import re
from typing import Any

from lam.config import estimate_tokens


class NodeKind(str, Enum):
    DECISION = "decision"
    CONSTRAINT = "constraint"
    REJECTED_HYPOTHESIS = "rejected_hypothesis"
    FACT = "fact"


class NodeStatus(str, Enum):
    TENTATIVE = "tentative"
    CONFIRMED = "confirmed"
    SUPERSEDED = "superseded"
    ARCHIVED = "archived"


_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass(frozen=True)
class MemoryNode:
    """Level-2 atomic state node (150-400 tokens, strict invariant, never a conversation log)."""

    id: str
    slug: str
    trigger: str
    kind: NodeKind
    domain: str
    body: str
    tags: tuple[str, ...] = ()
    paths: tuple[str, ...] = ()
    pinned: bool = False
    status: NodeStatus = NodeStatus.TENTATIVE
    superseded_by: str | None = None
    replaces: str | None = None
    conflict_with: str | None = None
    evidence_ref: str = ""
    created_at: str = field(default_factory=utc_now_iso)
    confirmations: int = 0
    misleading_count: int = 0
    unused_runs: int = 0

    def __post_init__(self) -> None:
        if not _ID_RE.match(self.id):
            raise ValueError(f"Invalid MemoryNode id: {self.id!r}")
        if not self.slug.strip():
            raise ValueError("MemoryNode slug cannot be empty")
        if not self.trigger.strip():
            raise ValueError("MemoryNode trigger cannot be empty")

    @property
    def is_active(self) -> bool:
        return self.status in {NodeStatus.CONFIRMED, NodeStatus.TENTATIVE}

    @property
    def token_count(self) -> int:
        return estimate_tokens(self.to_markdown())

    def index_line(self) -> str:
        """Compact Level-1 index line: semantic key + short trigger + tags + file link."""
        tag_str = f" [{', '.join(self.tags[:4])}]" if self.tags else ""
        pin_mark = "[PIN] " if self.pinned else ""
        status_mark = " (tentative)" if self.status == NodeStatus.TENTATIVE else ""
        return (
            f"- {pin_mark}`{self.slug}` ({self.domain}/{self.kind.value}){status_mark} — "
            f"{self.trigger}{tag_str} -> `nodes/{self.id}.md`"
        )

    def with_updates(self, **changes: Any) -> MemoryNode:
        return replace(self, **changes)

    def to_markdown(self) -> str:
        meta = {
            "id": self.id,
            "slug": self.slug,
            "trigger": self.trigger,
            "kind": self.kind.value,
            "domain": self.domain,
            "tags": list(self.tags),
            "paths": list(self.paths),
            "pinned": self.pinned,
            "status": self.status.value,
            "superseded_by": self.superseded_by,
            "replaces": self.replaces,
            "conflict_with": self.conflict_with,
            "evidence_ref": self.evidence_ref,
            "created_at": self.created_at,
            "confirmations": self.confirmations,
            "misleading_count": self.misleading_count,
            "unused_runs": self.unused_runs,
        }
        lines = ["---"]
        for key, value in meta.items():
            lines.append(f"{key}: {json.dumps(value, ensure_ascii=False)}")
        lines.append("---")
        lines.append("")
        lines.append(self.body.strip())
        lines.append("")
        return "\n".join(lines)

    @classmethod
    def from_markdown(cls, text: str) -> MemoryNode:
        text = text.replace("\r\n", "\n")
        if not text.startswith("---\n"):
            raise ValueError("MemoryNode markdown missing YAML frontmatter start")
        end_idx = text.find("\n---\n", 4)
        if end_idx == -1:
            raise ValueError("MemoryNode markdown missing YAML frontmatter end")
        header_raw = text[4:end_idx]
        body = text[end_idx + 5 :].strip()

        meta: dict[str, Any] = {}
        for line in header_raw.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            if ":" not in stripped:
                continue
            k, v = stripped.split(":", 1)
            k = k.strip()
            v = v.strip()
            try:
                meta[k] = json.loads(v)
            except json.JSONDecodeError:
                if v in {"null", "~", ""}:
                    meta[k] = None
                elif v == "true":
                    meta[k] = True
                elif v == "false":
                    meta[k] = False
                else:
                    meta[k] = v.strip("'\"")

        return cls(
            id=str(meta["id"]),
            slug=str(meta["slug"]),
            trigger=str(meta["trigger"]),
            kind=NodeKind(str(meta["kind"])),
            domain=str(meta["domain"]),
            body=body,
            tags=tuple(str(t) for t in (meta.get("tags") or [])),
            paths=tuple(str(p) for p in (meta.get("paths") or [])),
            pinned=bool(meta.get("pinned", False)),
            status=NodeStatus(str(meta.get("status", "tentative"))),
            superseded_by=meta.get("superseded_by"),
            replaces=meta.get("replaces"),
            conflict_with=meta.get("conflict_with"),
            evidence_ref=str(meta.get("evidence_ref") or ""),
            created_at=str(meta.get("created_at") or utc_now_iso()),
            confirmations=int(meta.get("confirmations", 0)),
            misleading_count=int(meta.get("misleading_count", 0)),
            unused_runs=int(meta.get("unused_runs", 0)),
        )


@dataclass(frozen=True)
class SessionOverlayFact:
    """Ephemeral invariant discovered inside the active session (lives in Zone 1/2, never mutates HEAD)."""

    key: str
    kind: NodeKind
    summary: str
    evidence_ref: str
    paths: tuple[str, ...] = ()

    def render(self) -> str:
        path_hint = f" [{', '.join(self.paths)}]" if self.paths else ""
        return f"- [{self.kind.value}] `{self.key}`: {self.summary}{path_hint} (ref: {self.evidence_ref})"


@dataclass(frozen=True)
class FailureCard:
    """Anti-pattern recorded on stuck-loop / Epoch Rebase so the LLM never repeats the same dead-end."""

    epoch_idx: int
    attempted_action: str
    error_signature: str
    reason: str
    forbidden_repeat: str
    workspace_summary: str = ""

    def render(self) -> str:
        ws = f" | workspace: {self.workspace_summary}" if self.workspace_summary else ""
        return (
            f"- [Epoch {self.epoch_idx} FAILED] tried: {self.attempted_action} -> "
            f"error: {self.error_signature} ({self.reason}). "
            f"DO NOT REPEAT: {self.forbidden_repeat}{ws}"
        )


@dataclass
class TaskWorkingState:
    """Contour 1 (Task Working Memory): survives Epoch Rebasing without breaking Zone 0 KV cache."""

    goal: str
    constraints: list[str] = field(default_factory=list)
    overlay_facts: list[SessionOverlayFact] = field(default_factory=list)
    failure_cards: list[FailureCard] = field(default_factory=list)
    touched_paths: list[str] = field(default_factory=list)
    workspace_snapshot: str = ""
    epoch_handoff_notes: list[str] = field(default_factory=list)

    def add_overlay_fact(self, fact: SessionOverlayFact) -> None:
        if any(f.key == fact.key and f.summary == fact.summary for f in self.overlay_facts):
            return
        self.overlay_facts.append(fact)

    def add_failure_card(self, card: FailureCard) -> None:
        self.failure_cards.append(card)

    def add_handoff_note(self, note: str, *, max_notes: int = 12) -> None:
        cleaned = " ".join(note.split()).strip()
        if not cleaned:
            return
        self.epoch_handoff_notes.append(cleaned[:240])
        if len(self.epoch_handoff_notes) > max_notes:
            del self.epoch_handoff_notes[:-max_notes]

    def mark_touched(self, path: str) -> None:
        norm = path.replace("\\", "/").strip()
        if norm and norm not in self.touched_paths:
            self.touched_paths.append(norm)

    def render_epoch_block(self, epoch_idx: int) -> str:
        lines = [
            f"## Active Task State (Epoch {epoch_idx})",
            f"Goal: {self.goal}",
        ]
        if self.constraints:
            lines.append("Constraints:")
            lines.extend(f"- {c}" for c in self.constraints)
        if self.workspace_snapshot:
            lines.append(f"Workspace snapshot: {self.workspace_snapshot}")
        if self.touched_paths:
            lines.append(f"Touched paths: {', '.join(self.touched_paths[-12:])}")
        if self.epoch_handoff_notes:
            lines.append("Prior Epoch Summary (Handoff):")
            lines.extend(f"- {n}" for n in self.epoch_handoff_notes[-10:])
        if self.overlay_facts:
            lines.append("Verified Session Facts (Overlay):")
            lines.extend(f.render() for f in self.overlay_facts[-12:])
        if self.failure_cards:
            lines.append("Rejected Attempts / Failure Cards (DO NOT REPEAT):")
            lines.extend(c.render() for c in self.failure_cards[-6:])
        return "\n".join(lines)
