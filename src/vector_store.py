"""
SQLite-backed vector store for RAG.

Stores chunks + embeddings in a table; performs cosine similarity
retrieval in pure Python (fast enough for small KB ≤ 10k chunks).
"""

from __future__ import annotations
import json
import sqlite3
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
from sentence_transformers import SentenceTransformer


class VectorStore:
    def __init__(self, db_path: str, embedding_model: str = "all-MiniLM-L6-v2"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._model: Optional[SentenceTransformer] = None
        self._model_name = embedding_model
        self._init_db()

    # ── DB helpers ────────────────────────────────────────────────────────────

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    def _init_db(self) -> None:
        conn = self._conn()
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS chunks (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                source      TEXT NOT NULL,
                chunk_id    INTEGER NOT NULL,
                strategy    TEXT NOT NULL,
                text        TEXT NOT NULL,
                text_hash   TEXT NOT NULL,
                embedding   BLOB NOT NULL,
                UNIQUE(text_hash)
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source);
        """)
        conn.commit()
        conn.close()

    # ── Embedding model ───────────────────────────────────────────────────────

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            print(f"[VectorStore] Loading embedding model: {self._model_name}")
            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True)

    def embed_fn(self, texts: list[str]) -> list[list[float]]:
        """Callable for semantic chunker."""
        return self.embed(texts).tolist()

    # ── Indexing ──────────────────────────────────────────────────────────────

    def add_chunks(self, chunks: list) -> int:
        """Embed and store chunks; returns count of newly inserted rows."""
        if not chunks:
            return 0

        texts = [c.text for c in chunks]
        embeddings = self.embed(texts)

        conn = self._conn()
        inserted = 0
        for chunk, emb in zip(chunks, embeddings):
            text_hash = hashlib.sha256(chunk.text.encode()).hexdigest()
            try:
                conn.execute(
                    """INSERT OR IGNORE INTO chunks
                       (source, chunk_id, strategy, text, text_hash, embedding)
                       VALUES (?,?,?,?,?,?)""",
                    (
                        chunk.source,
                        chunk.chunk_id,
                        chunk.strategy,
                        chunk.text,
                        text_hash,
                        emb.tobytes(),
                    ),
                )
                inserted += 1
            except sqlite3.IntegrityError:
                pass
        conn.commit()
        conn.close()
        return inserted

    def clear(self) -> None:
        conn = self._conn()
        conn.execute("DELETE FROM chunks")
        conn.commit()
        conn.close()

    def count(self) -> int:
        conn = self._conn()
        n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        conn.close()
        return n

    def get_sources(self) -> list[str]:
        conn = self._conn()
        rows = conn.execute("SELECT DISTINCT source FROM chunks").fetchall()
        conn.close()
        return [r[0] for r in rows]

    # ── Retrieval ─────────────────────────────────────────────────────────────

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        """Return top-k chunks most similar to query."""
        query_emb = self.embed([query])[0]

        conn = self._conn()
        rows = conn.execute(
            "SELECT id, source, text, embedding FROM chunks"
        ).fetchall()
        conn.close()

        if not rows:
            return []

        results = []
        for row in rows:
            stored_emb = np.frombuffer(row[3], dtype=np.float32)
            # Cosine similarity (embeddings are already normalized)
            score = float(np.dot(query_emb, stored_emb))
            results.append({
                "id": row[0],
                "source": row[1],
                "text": row[2],
                "score": score,
            })

        results.sort(key=lambda x: x["score"], reverse=True)
        return results[:top_k]
