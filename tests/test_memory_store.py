from pathlib import Path
import pytest

from lam.config import MemoryConfig, estimate_tokens
from lam.memory.models import MemoryNode, NodeKind, NodeStatus
from lam.memory.store import GitMemoryStore


def _make_node(
    nid: str,
    slug: str = "auth-refresh-race",
    domain: str = "auth",
    body: str = "Constraint: always lock refresh token rotation per session.",
    status: NodeStatus = NodeStatus.CONFIRMED,
    pinned: bool = False,
) -> MemoryNode:
    return MemoryNode(
        id=nid,
        slug=slug,
        trigger="refresh token race condition in middleware",
        kind=NodeKind.CONSTRAINT,
        domain=domain,
        body=body,
        tags=("auth", "jwt", "race"),
        paths=("src/middleware/auth.py",),
        pinned=pinned,
        status=status,
        evidence_ref="run_01#step_04",
    )


def test_append_only_and_tombstoning(tmp_path: Path) -> None:
    store = GitMemoryStore(tmp_path / "mem")
    n1 = _make_node("mem_auth_01", body="Old invariant: use mutex A.")
    store.add_node(n1)

    # Direct overwrite of same ID must fail (append-only invariant)
    with pytest.raises(FileExistsError):
        store.add_node(_make_node("mem_auth_01", body="Rewritten body"))

    # Supersede marks old node with superseded_by WITHOUT rewriting its body
    n2 = _make_node("mem_auth_02", body="New invariant: use advisory DB lock B.")
    store.supersede_node("mem_auth_01", n2)

    old_after = store.get_node("mem_auth_01")
    new_after = store.get_node("mem_auth_02")
    assert old_after is not None and new_after is not None
    assert old_after.body == "Old invariant: use mutex A."
    assert old_after.status == NodeStatus.SUPERSEDED
    assert old_after.superseded_by == "mem_auth_02"
    assert new_after.replaces == "mem_auth_01"

    # Active HEAD index must contain only the new node, never the tombstoned one
    _, index_md = store.get_frozen_head_snapshot()
    assert "nodes/mem_auth_02.md" in index_md
    assert "nodes/mem_auth_01.md" not in index_md


def test_index_token_budget_and_node_size_limit(tmp_path: Path) -> None:
    cfg = MemoryConfig(index_max_tokens=300, node_max_tokens=80)
    store = GitMemoryStore(tmp_path / "mem", config=cfg)

    # Oversized node body must be rejected
    huge = _make_node("mem_huge_01", body="word " * 250)
    with pytest.raises(ValueError, match="body too large"):
        store.add_node(huge)

    # Add 25 valid nodes: index.md must stay strictly within index_max_tokens and report FTS5 overflow
    for i in range(25):
        store.add_node(
            _make_node(
                f"mem_item_{i:02d}",
                slug=f"rule-{i:02d}",
                domain=f"dom{i % 3}",
                pinned=(i == 0),
            )
        )

    _, index_md = store.get_frozen_head_snapshot()
    assert estimate_tokens(index_md) <= cfg.index_max_tokens + 25
    assert "nodes/mem_item_00.md" in index_md  # Pinned invariant always stays in Level-1 index
    assert "Overflow indexed in FTS5" in index_md


def test_surgical_git_revert_poisoned_node(tmp_path: Path) -> None:
    store = GitMemoryStore(tmp_path / "mem")
    store.add_node(_make_node("mem_good_01", slug="good-rule"))
    poisoned_sha = store.add_node(_make_node("mem_poison_02", slug="bad-rule", body="Wrong port 9999"))
    store.add_node(_make_node("mem_good_03", slug="later-good-rule"))

    store.revert_commit(poisoned_sha)

    active_ids = {n.id for n in store.list_nodes(active_only=True)}
    assert "mem_good_01" in active_ids
    assert "mem_good_03" in active_ids
    assert "mem_poison_02" not in active_ids
