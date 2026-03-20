"""
RAG pipeline: ingest knowledge base → retrieve → generate.

Supports multi-turn conversation via history passed from SessionManager.

Pipeline per query:
  1. Router    — detect greetings/chitchat and short-circuit before retrieval
  2. Rewriter  — use LLM + history to produce a standalone search query
  3. Retrieve  — embed rewritten query, fetch top-k chunks
  4. Generate  — answer grounded in context with inline citations
"""

from __future__ import annotations
import hashlib
import re
import os
from pathlib import Path

from .chunker import chunk_document, STRATEGIES
from .vector_store import VectorStore
from .llm_providers import LLMProvider


# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant with access to a curated knowledge base.
Answer the user's question using ONLY the provided context chunks below.
If the answer is not in the context, say so clearly.
Be concise, accurate, and friendly.

Citation rules (strictly follow):
- Each context chunk is labelled [Doc: <filename>, Chunk #<n>].
- After every paragraph or distinct point in your answer that draws from a chunk, append an inline citation in the format: [Doc: <filename>, Chunk #<n>]
- Only cite chunks you actually used. Do not cite chunks that did not contribute to the answer.
- If a single paragraph draws from multiple chunks, list all of them: [Doc: file1.md, Chunk #2] [Doc: file2.md, Chunk #5]
- Never fabricate citations or mention documents not present in the context."""

REWRITE_SYSTEM = """You are a search query optimizer for a RAG system.
Your only job is to rewrite the user's latest message into a single, self-contained search query
that captures the full intent — resolving any pronouns, implicit references, or follow-up
phrasing using the conversation history provided.

Rules:
- Output ONLY the rewritten query. No preamble, no explanation, no punctuation at the end.
- The query must be a short, keyword-rich phrase suitable for semantic vector search.
- Resolve all references like "it", "that", "the previous one", "the first point", etc.
- If the message is already self-contained, return it with minor keyword improvements only.
- Never answer the question — only rewrite it as a search query."""

ROUTER_SYSTEM = """You are a message classifier for a customer support chatbot.
Classify the user message into exactly one of two categories:

GREETING  — casual greetings, pleasantries, thanks, farewells, or messages that need
            no knowledge base lookup (e.g. "hi", "hello", "thanks", "bye", "how are you").
QUERY     — any message that requires retrieving information to answer properly.

Respond with ONLY the single word: GREETING or QUERY."""

GREETING_RESPONSE_SYSTEM = """You are a friendly customer support assistant.
Respond naturally and warmly to the user's greeting or pleasantry in one or two sentences.
Do not mention any knowledge base or documents."""

# Simple regex pre-filter — avoids an LLM call for obvious greetings
_GREETING_RE = re.compile(
    r"^\s*(hi|hello|hey|howdy|greetings|good\s+(morning|afternoon|evening|day)|"
    r"what'?s\s+up|sup|yo|thanks?|thank\s+you|cheers|bye|goodbye|see\s+ya?|"
    r"how\s+are\s+you|how'?s\s+it\s+going)\W*$",
    re.IGNORECASE,
)


class RAGPipeline:
    def __init__(
        self,
        vector_store: VectorStore,
        llm: LLMProvider,
        chunk_strategy: str = "recursive",
        chunk_size: int = 512,
        chunk_overlap: int = 64,
        top_k: int = 4,
    ):
        self.vs = vector_store
        self.llm = llm
        self.chunk_strategy = chunk_strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.top_k = top_k

    # ── Ingestion ─────────────────────────────────────────────────────────────

    def ingest_directory(self, kb_path: str, force: bool = False) -> dict:
        """Ingest all markdown files in a directory into the vector store."""
        kb_path = Path(kb_path)
        if not kb_path.exists():
            raise FileNotFoundError(f"Knowledge base path not found: {kb_path}")

        files = list(kb_path.glob("*.md")) + list(kb_path.glob("*.txt"))
        if not files:
            raise ValueError(f"No .md or .txt files found in {kb_path}")

        if force:
            self.vs.clear()

        stats = {"files": 0, "chunks": 0}
        existing_sources = set(self.vs.get_sources())
        embed_fn = self.vs.embed_fn if self.chunk_strategy == "semantic" else None

        for fpath in files:
            source = fpath.name
            if source in existing_sources and not force:
                print(f"  [skip] {source} already indexed")
                continue

            text = fpath.read_text(encoding="utf-8")
            if not text.strip():
                continue

            chunks = chunk_document(
                text=text,
                source=source,
                strategy=self.chunk_strategy,
                chunk_size=self.chunk_size,
                overlap=self.chunk_overlap,
                embed_fn=embed_fn,
            )
            added = self.vs.add_chunks(chunks)
            print(f"  [index] {source} → {len(chunks)} chunks ({added} new)")
            stats["files"] += 1
            stats["chunks"] += added

        return stats

    def ingest_file(self, fpath: str) -> dict:
        """Ingest a single file."""
        fpath = Path(fpath)
        text = fpath.read_text(encoding="utf-8")
        embed_fn = self.vs.embed_fn if self.chunk_strategy == "semantic" else None
        chunks = chunk_document(
            text=text,
            source=fpath.name,
            strategy=self.chunk_strategy,
            chunk_size=self.chunk_size,
            overlap=self.chunk_overlap,
            embed_fn=embed_fn,
        )
        added = self.vs.add_chunks(chunks)
        return {"file": fpath.name, "chunks": len(chunks), "added": added}

    # ── Router ────────────────────────────────────────────────────────────────

    def _route(self, message: str) -> str:
        """
        Returns 'GREETING' or 'QUERY'.
        Uses a regex pre-filter first to avoid an LLM call for obvious cases.
        """
        if _GREETING_RE.match(message.strip()):
            return "GREETING"

        try:
            result = self.llm.chat(
                messages=[{"role": "user", "content": message}],
                system=ROUTER_SYSTEM,
                max_tokens=10,
                temperature=0.0,
            ).strip().upper()
            return "GREETING" if "GREETING" in result else "QUERY"
        except Exception:
            # On any LLM error, default to QUERY so we never silently drop a question
            return "QUERY"

    def _greeting_response(self, message: str) -> str:
        """Generate a warm, direct reply to a greeting without touching the vector DB."""
        try:
            return self.llm.chat(
                messages=[{"role": "user", "content": message}],
                system=GREETING_RESPONSE_SYSTEM,
                max_tokens=80,
                temperature=0.7,
            ).strip()
        except Exception:
            return "Hello! How can I help you today?"

    # ── Query rewriter ────────────────────────────────────────────────────────

    def _rewrite_query(self, question: str, history: list[dict]) -> str:
        """
        Rewrite the user's latest message into a standalone, context-resolved
        search query using the conversation history.

        Returns the rewritten query string. Falls back to the original question
        if the LLM call fails.
        """
        # No history → nothing to resolve, minor keyword cleanup only
        if not history:
            return question

        # Build a compact conversation snippet (last 6 turns max)
        recent = history[-6:]
        convo_lines = []
        for m in recent:
            role = "User" if m["role"] == "user" else "Assistant"
            # Truncate long assistant messages to keep prompt tight
            content = m["content"][:400] if m["role"] == "assistant" else m["content"]
            convo_lines.append(f"{role}: {content}")
        convo_text = "\n".join(convo_lines)

        rewrite_prompt = (
            f"Conversation so far:\n{convo_text}\n\n"
            f"Latest user message: {question}\n\n"
            f"Rewritten search query:"
        )

        try:
            rewritten = self.llm.chat(
                messages=[{"role": "user", "content": rewrite_prompt}],
                system=REWRITE_SYSTEM,
                max_tokens=80,
                temperature=0.0,
            ).strip()
            # Sanity check: reject empty or suspiciously long rewrites
            if rewritten and len(rewritten) < 300:
                return rewritten
        except Exception:
            pass

        return question

    # ── Query ─────────────────────────────────────────────────────────────────

    def query(
        self,
        question: str,
        history: list[dict] = None,
        session_manager=None,
        session_id: str = None,
    ) -> dict:
        """
        Full pipeline: route → rewrite → retrieve → generate.

        Args:
            question:        Raw user message.
            history:         Prior messages [{"role": ..., "content": ...}].
            session_manager: Optional SessionManager for caching.
            session_id:      Session ID for caching.

        Returns:
            dict with keys: answer, chunks_used, cached, routed_as, search_query
        """
        history = history or []

        # ── 1. Route ──────────────────────────────────────────────────────────
        route = self._route(question)

        if route == "GREETING":
            answer = self._greeting_response(question)
            return {
                "answer": answer,
                "chunks_used": 0,
                "cached": False,
                "routed_as": "GREETING",
                "search_query": None,
            }

        # ── 2. Cache check (on raw question, before rewrite) ──────────────────
        q_hash = hashlib.sha256(question.encode()).hexdigest()
        if session_manager and not history:
            cached = session_manager.cache_get(q_hash)
            if cached:
                return {
                    "answer": cached,
                    "chunks_used": 0,
                    "cached": True,
                    "routed_as": "QUERY",
                    "search_query": question,
                }

        # ── 3. Rewrite query using conversation context ────────────────────────
        search_query = self._rewrite_query(question, history)
        print(f"  [rewrite] '{question[:60]}' → '{search_query[:80]}'")

        # ── 4. Retrieve ───────────────────────────────────────────────────────
        hits = self.vs.retrieve(search_query, top_k=self.top_k)
        if not hits:
            return {
                "answer": "I couldn't find relevant information in the knowledge base. Please try rephrasing.",
                "chunks_used": 0,
                "cached": False,
                "routed_as": "QUERY",
                "search_query": search_query,
            }

        context_parts = []
        sources = []
        for hit in hits:
            label = f"[Doc: {hit['source']}, Chunk #{hit['id']}]"
            context_parts.append(f"{label}\n{hit['text']}")
            if hit["source"] not in sources:
                sources.append(hit["source"])

        context = "\n\n---\n\n".join(context_parts)

        # ── 5. Build messages for generation ──────────────────────────────────
        messages = []

        # Inject prior history for multi-turn (exclude the current turn)
        if history:
            messages.extend(history)

        user_content = (
            f"Context chunks from knowledge base:\n\n{context}\n\n"
            f"Question: {question}\n\n"
            f"Answer using only the context above. "
            f"Cite each chunk you use inline as [Doc: <filename>, Chunk #<n>] "
            f"at the end of the paragraph that uses it."
        )
        messages.append({"role": "user", "content": user_content})

        # ── 6. Generate ───────────────────────────────────────────────────────
        answer = self.llm.chat(messages=messages, system=SYSTEM_PROMPT, temperature=0.3)

        # ── 7. Cache (only for first-turn queries with no history) ────────────
        if session_manager and not history:
            session_manager.cache_set(q_hash, question, answer)

        return {
            "answer": answer,
            "chunks_used": len(hits),
            "cached": False,
            "routed_as": "QUERY",
            "search_query": search_query,
        }

    def summarize_session(self, history: list[dict]) -> str:
        """Summarize the current conversation."""
        if not history:
            return "No conversation history to summarize."
        convo_text = "\n".join(
            f"{m['role'].upper()}: {m['content'][:500]}" for m in history[-10:]
        )
        messages = [
            {
                "role": "user",
                "content": f"Please summarize this conversation concisely:\n\n{convo_text}",
            }
        ]
        return self.llm.chat(messages=messages, temperature=0.3)
