from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Iterator, Sequence

from lam.memory.models import MemoryNode, NodeStatus, utc_now_iso
from lam.memory.store import GitMemoryStore


_WORD_RE = re.compile(r"[0-9A-Za-zА-Яа-яЁё_]{2,}")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "what", "which", "where", "when",
        "does", "did", "are", "was", "were", "have", "has", "had", "our", "your", "their", "now",
        "currently", "both", "give", "into", "about", "after", "before", "use", "used", "using",
        "что", "как", "где", "когда", "для", "или", "это", "все", "при", "под", "над", "без",
        "его", "ее", "они", "наш", "ваш", "был", "была", "были", "есть", "нет", "так", "уже",
    }
)


def _norm(text: str) -> str:
    return text.lower().replace("ё", "е")


@dataclass(frozen=True)
class CandidateHit:
    node: MemoryNode
    stage1_score: float
    reasons: tuple[str, ...] = ()


class MemoryFTSIndex:
    """Rebuildable SQLite FTS5 index (unicode61 + trigram) + injection telemetry ('git blame').

    Deleting .cache/index.sqlite loses zero knowledge: nodes & HEAD live strictly in Git.
    """

    def __init__(self, store: GitMemoryStore, db_path: Path | str | None = None) -> None:
        self.store = store
        cache_dir = store.root / ".cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = Path(db_path) if db_path else (cache_dir / "index.sqlite")
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS nodes_meta (
                    id TEXT PRIMARY KEY,
                    slug TEXT NOT NULL,
                    domain TEXT NOT NULL,
                    status TEXT NOT NULL,
                    pinned INTEGER NOT NULL,
                    paths_json TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS fts_u USING fts5(
                    node_id UNINDEXED,
                    slug,
                    domain,
                    trigger,
                    tags,
                    body,
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS fts_t USING fts5(
                    node_id UNINDEXED,
                    slug,
                    trigger,
                    tags,
                    body,
                    tokenize='trigram'
                );

                CREATE TABLE IF NOT EXISTS injection_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts TEXT NOT NULL,
                    run_id TEXT NOT NULL,
                    step_idx INTEGER NOT NULL,
                    node_id TEXT NOT NULL,
                    route_score REAL NOT NULL,
                    step_outcome TEXT NOT NULL DEFAULT 'pending',
                    verdict TEXT NOT NULL DEFAULT 'unknown'
                );
                CREATE INDEX IF NOT EXISTS idx_inj_run ON injection_log(run_id, step_idx);
                CREATE INDEX IF NOT EXISTS idx_inj_node ON injection_log(node_id, verdict);
                """
            )

    def indexed_head_sha(self) -> str | None:
        with self._connect() as conn:
            row = conn.execute("SELECT value FROM meta WHERE key = 'head_sha'").fetchone()
            return str(row["value"]) if row else None

    def ensure_synced(self) -> bool:
        """Rebuild FTS5 index deterministically whenever Git HEAD changes. Returns True if rebuilt."""
        current_sha = self.store.head_sha()
        if self.indexed_head_sha() == current_sha:
            return False
        self.rebuild(current_sha)
        return True

    def rebuild(self, head_sha: str | None = None) -> int:
        sha = head_sha or self.store.head_sha()
        active_nodes = self.store.list_nodes(active_only=True)
        with self._connect() as conn:
            conn.execute("DELETE FROM nodes_meta")
            conn.execute("DELETE FROM fts_u")
            conn.execute("DELETE FROM fts_t")
            for n in active_nodes:
                tags_str = " ".join(n.tags)
                paths_str = " ".join(n.paths)
                conn.execute(
                    "INSERT INTO nodes_meta(id, slug, domain, status, pinned, paths_json) VALUES (?, ?, ?, ?, ?, ?)",
                    (n.id, n.slug, n.domain, n.status.value, int(n.pinned), paths_str),
                )
                conn.execute(
                    "INSERT INTO fts_u(node_id, slug, domain, trigger, tags, body) VALUES (?, ?, ?, ?, ?, ?)",
                    (n.id, _norm(n.slug), _norm(n.domain), _norm(n.trigger), _norm(tags_str), _norm(n.body)),
                )
                conn.execute(
                    "INSERT INTO fts_t(node_id, slug, trigger, tags, body) VALUES (?, ?, ?, ?, ?)",
                    (n.id, _norm(n.slug), _norm(n.trigger), _norm(tags_str), _norm(n.body)),
                )
            conn.execute(
                "INSERT INTO meta(key, value) VALUES ('head_sha', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (sha,),
            )
        return len(active_nodes)

    def search_candidates(
        self,
        query: str,
        *,
        touched_paths: Sequence[str] = (),
        limit: int = 60,
    ) -> list[CandidateHit]:
        """Stage 1 deterministic recall: Pinned + Path-match + FTS5 (unicode61 + trigram)."""
        self.ensure_synced()
        active_map = {n.id: n for n in self.store.list_nodes(active_only=True)}
        if not active_map:
            return []

        scores: dict[str, float] = {}
        reasons: dict[str, list[str]] = {}

        def _add(nid: str, delta: float, reason: str) -> None:
            if nid not in active_map:
                return
            scores[nid] = scores.get(nid, 0.0) + delta
            reasons.setdefault(nid, []).append(reason)

        # 1. Always-on pinned invariants
        for nid, node in active_map.items():
            if node.pinned:
                _add(nid, 1.0, "pinned")

        # 2. Touched file path matches
        norm_touched = [p.replace("\\", "/").lower() for p in touched_paths if p]
        if norm_touched:
            for nid, node in active_map.items():
                for np_path in node.paths:
                    np_low = np_path.replace("\\", "/").lower()
                    if any(tp.endswith(np_low) or np_low in tp for tp in norm_touched):
                        _add(nid, 0.9, f"path:{np_path}")
                        break

        # 3. FTS5 BM25 (unicode61 OR-query + trigram substring match for Russian/inflected words)
        tokens = [
            t for t in dict.fromkeys(_WORD_RE.findall(_norm(query)))
            if t not in _STOPWORDS and len(t) >= 2
        ][:16]
        if tokens:
            or_query = " OR ".join(f'"{t}"*' if len(t) >= 3 else f'"{t}"' for t in tokens)
            with self._connect() as conn:
                try:
                    rows_u = conn.execute(
                        "SELECT node_id, bm25(fts_u, 4.0, 2.0, 3.0, 2.5, 1.0) AS rank "
                        "FROM fts_u WHERE fts_u MATCH ? ORDER BY rank LIMIT ?",
                        (or_query, limit),
                    ).fetchall()
                    for idx, row in enumerate(rows_u):
                        # Convert negative BM25 rank to smooth positive score in (0, 0.8]
                        boost = 0.8 / (1.0 + idx * 0.2)
                        _add(str(row["node_id"]), boost, "fts_u")
                except sqlite3.OperationalError:
                    pass

                trigram_terms = [t for t in tokens if len(t) >= 3][:8]
                if trigram_terms:
                    tri_query = " OR ".join(f'"{t}"' for t in trigram_terms)
                    try:
                        rows_t = conn.execute(
                            "SELECT node_id, bm25(fts_t) AS rank "
                            "FROM fts_t WHERE fts_t MATCH ? ORDER BY rank LIMIT ?",
                            (tri_query, limit),
                        ).fetchall()
                        for idx, row in enumerate(rows_t):
                            boost = 0.6 / (1.0 + idx * 0.25)
                            _add(str(row["node_id"]), boost, "fts_t")
                    except sqlite3.OperationalError:
                        pass

        # Small tie-breaker for confirmed vs tentative
        hits: list[CandidateHit] = []
        for nid, sc in scores.items():
            node = active_map[nid]
            adj = sc + (0.05 if node.status == NodeStatus.CONFIRMED else 0.0)
            hits.append(CandidateHit(node=node, stage1_score=round(adj, 4), reasons=tuple(reasons[nid])))

        hits.sort(key=lambda h: (-h.stage1_score, h.node.id))
        return hits[:limit]

    # ---------- Telemetry / 'git blame' outside LLM context ----------

    def record_injection(
        self,
        *,
        run_id: str,
        step_idx: int,
        node_id: str,
        route_score: float,
        step_outcome: str = "pending",
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO injection_log(ts, run_id, step_idx, node_id, route_score, step_outcome) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (utc_now_iso(), run_id, step_idx, node_id, float(route_score), step_outcome),
            )

    def update_step_outcome(self, *, run_id: str, step_idx: int, step_outcome: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE injection_log SET step_outcome = ? WHERE run_id = ? AND step_idx = ?",
                (step_outcome, run_id, step_idx),
            )

    def set_postmortem_verdict(self, *, run_id: str, node_id: str, verdict: str) -> None:
        """Record differential post-mortem verdict: helped | neutral | misleading."""
        with self._connect() as conn:
            conn.execute(
                "UPDATE injection_log SET verdict = ? WHERE run_id = ? AND node_id = ?",
                (verdict, run_id, node_id),
            )

    def run_injected_node_ids(self, run_id: str) -> list[str]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT node_id FROM injection_log WHERE run_id = ? ORDER BY node_id",
                (run_id,),
            ).fetchall()
            return [str(r["node_id"]) for r in rows]

    def suspect_nodes(self, *, min_misleading: int = 1) -> list[dict[str, object]]:
        """Query telemetry to pinpoint poisoned nodes for surgical git revert."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT node_id,
                       COUNT(*) AS total_injections,
                       SUM(CASE WHEN verdict = 'misleading' THEN 1 ELSE 0 END) AS misleading_hits,
                       SUM(CASE WHEN verdict = 'helped' THEN 1 ELSE 0 END) AS helped_hits
                FROM injection_log
                GROUP BY node_id
                HAVING misleading_hits >= ?
                ORDER BY misleading_hits DESC, total_injections DESC
                """,
                (min_misleading,),
            ).fetchall()
            return [dict(r) for r in rows]
