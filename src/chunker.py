"""
Chunking strategies for the RAG pipeline.

Supported strategies:
  - token     : Fixed token-count windows with overlap
  - recursive : Hierarchical split on paragraph/sentence boundaries
  - semantic  : Embedding-similarity based grouping
"""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int
    strategy: str
    metadata: dict = None


# ─────────────────────────────────────────────────────────────────────────────
# 1. Token-based chunking with overlap
# ─────────────────────────────────────────────────────────────────────────────

def _approx_tokens(text: str) -> int:
    """Rough token count: ~4 chars per token."""
    return max(1, len(text) // 4)


def token_chunker(
    text: str,
    source: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """Split text into roughly `chunk_size`-token windows with `overlap` tokens."""
    words = text.split()
    # Convert token counts to word counts (approx 0.75 words/token)
    word_size = max(1, int(chunk_size * 0.75))
    word_overlap = max(0, int(overlap * 0.75))

    chunks = []
    start = 0
    idx = 0
    while start < len(words):
        end = min(start + word_size, len(words))
        chunk_text = " ".join(words[start:end]).strip()
        if chunk_text:
            chunks.append(Chunk(
                text=chunk_text,
                source=source,
                chunk_id=idx,
                strategy="token",
            ))
            idx += 1
        start = end - word_overlap if end < len(words) else end
    return chunks


# ─────────────────────────────────────────────────────────────────────────────
# 2. Recursive / hierarchical chunking
# ─────────────────────────────────────────────────────────────────────────────

def recursive_chunker(
    text: str,
    source: str,
    chunk_size: int = 512,
    overlap: int = 64,
) -> list[Chunk]:
    """
    Split on paragraphs first, then sentences, then words,
    merging until we reach the target size with overlap.
    """
    separators = ["\n\n", "\n", ". ", " ", ""]

    def _split(text: str, seps: list[str]) -> list[str]:
        if not seps:
            return [text]
        sep = seps[0]
        parts = text.split(sep) if sep else list(text)
        return [p.strip() for p in parts if p.strip()]

    def _merge(pieces: list[str], max_chars: int, ovlp: int) -> list[str]:
        merged, current = [], ""
        for piece in pieces:
            if len(current) + len(piece) + 1 <= max_chars:
                current = (current + " " + piece).strip()
            else:
                if current:
                    merged.append(current)
                current = piece
        if current:
            merged.append(current)

        # Add overlap
        result = []
        for i, chunk in enumerate(merged):
            if i > 0 and ovlp > 0:
                prev_words = merged[i - 1].split()
                suffix = " ".join(prev_words[-ovlp:])
                chunk = suffix + " " + chunk
            result.append(chunk.strip())
        return result

    char_size = chunk_size * 4  # rough char count
    char_overlap = max(0, overlap * 3)

    # Try each separator level
    pieces = _split(text, separators)
    # If any piece is still too big, split further
    final_pieces = []
    for piece in pieces:
        if len(piece) > char_size:
            sub = _split(piece, separators[1:])
            final_pieces.extend(sub)
        else:
            final_pieces.append(piece)

    merged = _merge(final_pieces, char_size, char_overlap)
    return [
        Chunk(text=m, source=source, chunk_id=i, strategy="recursive")
        for i, m in enumerate(merged) if m.strip()
    ]


# ─────────────────────────────────────────────────────────────────────────────
# 3. Semantic chunking
# ─────────────────────────────────────────────────────────────────────────────

def semantic_chunker(
    text: str,
    source: str,
    embed_fn: Callable[[list[str]], list[list[float]]] = None,
    similarity_threshold: float = 0.75,
    min_chunk_size: int = 100,
    max_chunk_size: int = 2000,
) -> list[Chunk]:
    """
    Group sentences that are semantically similar into chunks.
    Falls back to recursive chunking if embed_fn is unavailable.
    """
    if embed_fn is None:
        return recursive_chunker(text, source)

    # Split into sentences
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if s.strip() and len(s.strip()) > 10]

    if len(sentences) <= 2:
        return [Chunk(text=text.strip(), source=source, chunk_id=0, strategy="semantic")]

    embeddings = embed_fn(sentences)

    def _cosine(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        na = sum(x**2 for x in a) ** 0.5
        nb = sum(x**2 for x in b) ** 0.5
        return dot / (na * nb + 1e-9)

    chunks = []
    current_group = [sentences[0]]
    chunk_idx = 0

    for i in range(1, len(sentences)):
        sim = _cosine(embeddings[i - 1], embeddings[i])
        current_len = sum(len(s) for s in current_group)
        candidate_len = current_len + len(sentences[i])

        if (sim >= similarity_threshold and candidate_len <= max_chunk_size):
            current_group.append(sentences[i])
        else:
            chunk_text = " ".join(current_group)
            if len(chunk_text) >= min_chunk_size:
                chunks.append(Chunk(
                    text=chunk_text,
                    source=source,
                    chunk_id=chunk_idx,
                    strategy="semantic",
                ))
                chunk_idx += 1
            elif chunks:
                # Merge tiny fragment into previous chunk
                chunks[-1] = Chunk(
                    text=chunks[-1].text + " " + chunk_text,
                    source=chunks[-1].source,
                    chunk_id=chunks[-1].chunk_id,
                    strategy="semantic",
                )
            current_group = [sentences[i]]

    if current_group:
        chunk_text = " ".join(current_group)
        chunks.append(Chunk(
            text=chunk_text,
            source=source,
            chunk_id=chunk_idx,
            strategy="semantic",
        ))

    return chunks if chunks else [Chunk(text=text, source=source, chunk_id=0, strategy="semantic")]


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

STRATEGIES = {
    "token": token_chunker,
    "recursive": recursive_chunker,
    "semantic": semantic_chunker,
}


def chunk_document(
    text: str,
    source: str,
    strategy: str = "recursive",
    chunk_size: int = 512,
    overlap: int = 64,
    embed_fn: Callable = None,
) -> list[Chunk]:
    if strategy == "semantic":
        return semantic_chunker(text, source, embed_fn=embed_fn)
    fn = STRATEGIES.get(strategy, recursive_chunker)
    return fn(text, source, chunk_size=chunk_size, overlap=overlap)
