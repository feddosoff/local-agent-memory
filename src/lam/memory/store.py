from __future__ import annotations

from pathlib import Path
import subprocess

from lam.config import MemoryConfig, estimate_tokens
from lam.memory.models import MemoryNode, NodeStatus


class GitMemoryStore:
    """Git-backed 2-level Markdown memory (single Source of Truth).

    Level 1: index.md (<= index_max_tokens, active HEAD slice only)
    Level 2: nodes/<id>.md (atomic state nodes, <= node_max_tokens)
    Write discipline: append-only + tombstoning (old node body is never overwritten).
    """

    def __init__(self, root: Path | str, config: MemoryConfig | None = None) -> None:
        self.root = Path(root).resolve()
        self.config = config or MemoryConfig()
        self.nodes_dir = self.root / "nodes"
        self.index_path = self.root / "index.md"
        self._ensure_initialized()

    def _git(self, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", *args],
            cwd=str(self.root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=check,
        )

    def _ensure_initialized(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self.nodes_dir.mkdir(parents=True, exist_ok=True)
        gitignore = self.root / ".gitignore"
        if not gitignore.exists():
            gitignore.write_text(".cache/\n*.sqlite\n*.sqlite-*\n", encoding="utf-8")

        if not (self.root / ".git").exists():
            self._git("init", "-q")
            self._git("config", "user.name", "lam-memory")
            self._git("config", "user.email", "lam-memory@local")

        if not self.index_path.exists():
            self._write_index([])
            self._git("add", ".gitignore", "index.md")
            self._git("commit", "-q", "-m", "init: create 2-level memory store")

    def head_sha(self) -> str:
        res = self._git("rev-parse", "HEAD")
        return res.stdout.strip()

    def get_frozen_head_snapshot(self) -> tuple[str, str]:
        """Immutable (head_sha, index_md) captured once per session for Zone 0 KV cache."""
        sha = self.head_sha()
        text = self.index_path.read_text(encoding="utf-8") if self.index_path.exists() else ""
        return sha, text

    def list_nodes(self, *, active_only: bool = False) -> list[MemoryNode]:
        nodes: list[MemoryNode] = []
        for path in sorted(self.nodes_dir.glob("*.md")):
            node = MemoryNode.from_markdown(path.read_text(encoding="utf-8"))
            if active_only and not node.is_active:
                continue
            nodes.append(node)
        return nodes

    def get_node(self, node_id: str) -> MemoryNode | None:
        path = self.nodes_dir / f"{node_id}.md"
        if not path.exists():
            return None
        return MemoryNode.from_markdown(path.read_text(encoding="utf-8"))

    def add_node(self, node: MemoryNode, *, commit_message: str | None = None) -> str:
        """Append a brand-new atomic node (rejects overwriting an existing node id)."""
        target = self.nodes_dir / f"{node.id}.md"
        if target.exists():
            raise FileExistsError(
                f"Append-only violation: node {node.id!r} already exists. Use supersede_node() instead."
            )
        self._validate_node_budget(node)
        target.write_text(node.to_markdown(), encoding="utf-8")
        self._rebuild_index()
        msg = commit_message or f"mem(add): {node.id} [{node.slug}] ({node.status.value})"
        return self._commit_all(msg)

    def supersede_node(
        self,
        old_id: str,
        new_node: MemoryNode,
        *,
        commit_message: str | None = None,
    ) -> str:
        """Append-only tombstoning: mark old node superseded_by without altering its body."""
        old = self.get_node(old_id)
        if old is None:
            raise KeyError(f"Cannot supersede missing node: {old_id!r}")
        if (self.nodes_dir / f"{new_node.id}.md").exists():
            raise FileExistsError(f"Replacement node {new_node.id!r} already exists")

        linked_new = new_node.with_updates(replaces=old_id)
        self._validate_node_budget(linked_new)

        tombstoned_old = old.with_updates(
            status=NodeStatus.SUPERSEDED,
            superseded_by=linked_new.id,
        )
        # Invariant check: old body text is never rewritten
        assert tombstoned_old.body == old.body

        (self.nodes_dir / f"{old.id}.md").write_text(tombstoned_old.to_markdown(), encoding="utf-8")
        (self.nodes_dir / f"{linked_new.id}.md").write_text(linked_new.to_markdown(), encoding="utf-8")
        self._rebuild_index()
        msg = commit_message or f"mem(supersede): {old.id} -> {linked_new.id} [{linked_new.slug}]"
        return self._commit_all(msg)

    def update_node_metadata(
        self,
        node_id: str,
        *,
        status: NodeStatus | None = None,
        confirmations: int | None = None,
        misleading_count: int | None = None,
        unused_runs: int | None = None,
        conflict_with: str | None = None,
        commit_message: str | None = None,
    ) -> str:
        """Update lifecycle metadata (tentative->confirmed/archived, counters) without touching body."""
        node = self.get_node(node_id)
        if node is None:
            raise KeyError(f"Unknown node: {node_id!r}")
        updates = {}
        if status is not None:
            updates["status"] = status
        if confirmations is not None:
            updates["confirmations"] = confirmations
        if misleading_count is not None:
            updates["misleading_count"] = misleading_count
        if unused_runs is not None:
            updates["unused_runs"] = unused_runs
        if conflict_with is not None:
            updates["conflict_with"] = conflict_with

        updated = node.with_updates(**updates)
        (self.nodes_dir / f"{node.id}.md").write_text(updated.to_markdown(), encoding="utf-8")
        self._rebuild_index()
        msg = commit_message or f"mem(meta): {node.id} status={updated.status.value}"
        return self._commit_all(msg)

    def revert_commit(self, commit_sha: str) -> str:
        """Surgical git revert of a poisoned node commit (preserves full history).

        Because index.md is derived from nodes/, reverting a non-HEAD commit can conflict on
        index.md; we resolve index.md deterministically by rebuilding it from the reverted nodes/.
        """
        res = self._git("revert", "--no-commit", commit_sha, check=False)
        if res.returncode != 0:
            unmerged = [
                ln.strip()
                for ln in self._git("diff", "--name-only", "--diff-filter=U", check=False).stdout.splitlines()
                if ln.strip()
            ]
            non_index_conflicts = [f for f in unmerged if f != "index.md"]
            if non_index_conflicts or not unmerged:
                self._git("revert", "--abort", check=False)
                raise RuntimeError(
                    f"git revert {commit_sha} failed with conflicts outside index.md: "
                    f"{non_index_conflicts or res.stderr.strip()}"
                )
        # Deterministically rebuild Level-1 index.md from the post-revert Level-2 nodes/
        self._rebuild_index()
        return self._commit_all(f"mem(revert): {commit_sha[:8]}")

    def _validate_node_budget(self, node: MemoryNode) -> None:
        toks = estimate_tokens(node.body)
        if toks > self.config.node_max_tokens:
            raise ValueError(
                f"Node {node.id!r} body too large: {toks} tokens > limit {self.config.node_max_tokens}. "
                "Split into atomic invariants instead of dumping logs."
            )

    def _rebuild_index(self) -> None:
        active = self.list_nodes(active_only=True)
        # Priority order: pinned -> confirmed -> tentative (most confirmed first)
        active.sort(
            key=lambda n: (
                0 if n.pinned else 1,
                0 if n.status == NodeStatus.CONFIRMED else 1,
                -n.confirmations,
                n.domain,
                n.slug,
            )
        )
        self._write_index(active)

    def _write_index(self, active_nodes: list[MemoryNode]) -> None:
        header = [
            "# Memory Index (Active HEAD)",
            f"Active nodes: {len(active_nodes)} | Level-1 map (use router/FTS5 for full recall)",
            "",
        ]
        budget = self.config.index_max_tokens
        lines = list(header)
        used = estimate_tokens("\n".join(lines))
        omitted_domains: dict[str, int] = {}

        for node in active_nodes:
            line = node.index_line()
            cost = estimate_tokens(line + "\n")
            if used + cost <= budget - 40:
                lines.append(line)
                used += cost
            else:
                omitted_domains[node.domain] = omitted_domains.get(node.domain, 0) + 1

        if omitted_domains:
            summary = ", ".join(f"{d}:{c}" for d, c in sorted(omitted_domains.items()))
            lines.append("")
            lines.append(f"_Overflow indexed in FTS5 ({summary})_")

        lines.append("")
        self.index_path.write_text("\n".join(lines), encoding="utf-8")

    def _commit_all(self, message: str) -> str:
        self._git("add", "-A")
        st = self._git("status", "--porcelain").stdout.strip()
        if not st:
            return self.head_sha()
        self._git("commit", "-q", "-m", message)
        return self.head_sha()
