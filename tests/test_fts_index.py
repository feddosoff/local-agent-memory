from pathlib import Path

from lam.memory.fts_index import MemoryFTSIndex
from lam.memory.models import MemoryNode, NodeKind, NodeStatus
from lam.memory.store import GitMemoryStore


def test_fts_rebuilds_on_head_drift_and_matches_russian_trigrams(tmp_path: Path) -> None:
    store = GitMemoryStore(tmp_path / "mem")
    store.add_node(
        MemoryNode(
            id="mem_auth_ru",
            slug="auth-refresh-race",
            trigger="гонка обновления refresh-токена в middleware",
            kind=NodeKind.CONSTRAINT,
            domain="auth",
            body="При параллельном обновлении токенов использовать блокировку по session_id.",
            tags=("авторизация", "токен", "middleware"),
            paths=("src/auth/middleware.py",),
            status=NodeStatus.CONFIRMED,
        )
    )
    store.add_node(
        MemoryNode(
            id="mem_pin_01",
            slug="always-run-pytest",
            trigger="обязательная проверка pytest перед завершением",
            kind=NodeKind.CONSTRAINT,
            domain="testing",
            body="Всегда запускать pytest -q после правок.",
            pinned=True,
            status=NodeStatus.CONFIRMED,
        )
    )

    idx = MemoryFTSIndex(store)
    assert idx.ensure_synced() is True
    assert idx.ensure_synced() is False  # Already synced to HEAD

    # Russian inflected query ("обновлению токен" matches "обновления refresh-токена") + touched path
    hits = idx.search_candidates(
        "падает обновление токенов",
        touched_paths=["src/auth/middleware.py"],
    )
    hit_ids = [h.node.id for h in hits]
    assert "mem_auth_ru" in hit_ids
    assert "mem_pin_01" in hit_ids

    # Delete SQLite cache completely -> zero data loss, rebuilds cleanly from Git HEAD
    idx.db_path.unlink()
    idx2 = MemoryFTSIndex(store)
    assert idx2.ensure_synced() is True
    hits2 = idx2.search_candidates("middleware")
    assert any(h.node.id == "mem_auth_ru" for h in hits2)


def test_injection_telemetry_git_blame(tmp_path: Path) -> None:
    store = GitMemoryStore(tmp_path / "mem")
    idx = MemoryFTSIndex(store)

    idx.record_injection(run_id="r1", step_idx=1, node_id="mem_good", route_score=0.91)
    idx.record_injection(run_id="r1", step_idx=1, node_id="mem_bad", route_score=0.72)
    idx.update_step_outcome(run_id="r1", step_idx=1, step_outcome="error")
    idx.set_postmortem_verdict(run_id="r1", node_id="mem_good", verdict="neutral")
    idx.set_postmortem_verdict(run_id="r1", node_id="mem_bad", verdict="misleading")

    suspects = idx.suspect_nodes(min_misleading=1)
    assert len(suspects) == 1
    assert suspects[0]["node_id"] == "mem_bad"
    assert suspects[0]["misleading_hits"] == 1
