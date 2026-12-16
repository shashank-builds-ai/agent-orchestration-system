"""Persistent memory: SQLite storage plus lexical retrieval.

Retrieval is a small TF-IDF cosine ranking written for this project. That
is a deliberate trade-off, not an oversight: it needs no embedding model,
no API key, and no extra service, so memory recall works identically
offline and in tests. The cost is real — it matches words, not meaning,
so a query that shares no vocabulary with a stored note will miss it.
``MemoryStore.search`` is the single seam to replace with embeddings.
"""

from __future__ import annotations

import json
import math
import re
import sqlite3
from collections import Counter
from pathlib import Path

from .models import MemoryHit, MemoryRecord, new_id

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it its of on or that "
    "the to was we what when with you your".split()
)
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOPWORDS and len(t) > 1]


class MemoryStore:
    """Memories in the same SQLite file as runs, so one file is the state."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id TEXT PRIMARY KEY,
                    text TEXT NOT NULL,
                    tags TEXT NOT NULL DEFAULT '[]',
                    source TEXT NOT NULL DEFAULT 'manual',
                    created_at TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def remember(
        self, text: str, *, tags: tuple[str, ...] = (), source: str = "manual"
    ) -> MemoryRecord:
        text = text.strip()
        if not text:
            raise ValueError("cannot store an empty memory")
        record = MemoryRecord(id=new_id("mem"), text=text, tags=tags, source=source)
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO memories (id, text, tags, source, created_at) VALUES (?, ?, ?, ?, ?)",
                (record.id, record.text, json.dumps(list(tags)), source, record.created_at),
            )
        return record

    def all(self) -> list[MemoryRecord]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM memories ORDER BY created_at, id").fetchall()
        return [
            MemoryRecord(
                id=r["id"],
                text=r["text"],
                tags=tuple(json.loads(r["tags"])),
                source=r["source"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def count(self) -> int:
        with self._connect() as conn:
            return int(conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0])

    def search(self, query: str, *, limit: int = 3) -> list[MemoryHit]:
        """Rank memories by TF-IDF cosine similarity to ``query``.

        Only memories sharing at least one meaningful token are returned;
        an empty result is an honest "nothing relevant", not a guess.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        records = self.all()
        query_tokens = tokenize(query)
        if not records or not query_tokens:
            return []

        doc_tokens = [tokenize(r.text + " " + " ".join(r.tags)) for r in records]
        doc_freq: Counter[str] = Counter()
        for tokens in doc_tokens:
            doc_freq.update(set(tokens))
        total = len(records)

        def idf(token: str) -> float:
            # Smoothed so a token present in every memory still counts a little.
            return math.log((total + 1) / (doc_freq.get(token, 0) + 1)) + 1.0

        def vector(tokens: list[str]) -> dict[str, float]:
            counts = Counter(tokens)
            return {t: (c / len(tokens)) * idf(t) for t, c in counts.items()} if tokens else {}

        query_vec = vector(query_tokens)
        query_norm = math.sqrt(sum(v * v for v in query_vec.values()))
        hits: list[MemoryHit] = []
        for record, tokens in zip(records, doc_tokens, strict=True):
            doc_vec = vector(tokens)
            shared = set(query_vec) & set(doc_vec)
            if not shared:
                continue
            doc_norm = math.sqrt(sum(v * v for v in doc_vec.values()))
            if query_norm == 0 or doc_norm == 0:
                continue
            score = sum(query_vec[t] * doc_vec[t] for t in shared) / (query_norm * doc_norm)
            hits.append(MemoryHit(record=record, score=round(score, 4)))
        hits.sort(key=lambda h: (-h.score, h.record.created_at, h.record.id))
        return hits[:limit]
