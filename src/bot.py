"""
GenAI Bot orchestrator.

RAG and Image Description can use independently configured providers and models.
"""

from __future__ import annotations
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

from .database import SessionManager
from .vector_store import VectorStore
from .llm_providers import get_provider, list_providers, PROVIDERS
from .rag import RAGPipeline
from .image_describer import ImageDescriber


class GenAIBot:
    def __init__(
        self,
        # RAG provider settings
        rag_provider_name: str = None,
        rag_model: str = None,
        # Vision provider settings
        vision_provider_name: str = None,
        vision_model: str = None,
        # Chunking / KB
        chunk_strategy: str = None,
        kb_path: str = None,
        db_path: str = None,
    ):
        self.chunk_strategy = chunk_strategy or os.getenv("CHUNK_STRATEGY", "recursive")
        self.kb_path = kb_path or os.getenv("KB_PATH", "./knowledge_base")
        self.db_path = db_path or os.getenv("DB_PATH", "./data/bot.db")

        # ── RAG provider ──────────────────────────────────────────────────────
        self.rag_provider_name = rag_provider_name or os.getenv("RAG_LLM_PROVIDER") or os.getenv("DEFAULT_LLM_PROVIDER", "ollama")
        self.rag_model = rag_model or os.getenv("RAG_MODEL") or None
        self.rag_llm = get_provider(self.rag_provider_name, model=self.rag_model)

        # ── Vision provider ───────────────────────────────────────────────────
        self.vision_provider_name = vision_provider_name or os.getenv("VISION_LLM_PROVIDER") or os.getenv("DEFAULT_LLM_PROVIDER", "ollama")
        self.vision_model = vision_model or os.getenv("VISION_MODEL") or None
        self.vision_llm = get_provider(self.vision_provider_name, model=self.vision_model)

        # ── Shared infrastructure ─────────────────────────────────────────────
        self.session_manager = SessionManager(self.db_path)

        vs_db = self.db_path.replace("bot.db", "vectors.db")
        embedding_model = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")
        self.vs = VectorStore(vs_db, embedding_model=embedding_model)

        self.rag = RAGPipeline(
            vector_store=self.vs,
            llm=self.rag_llm,
            chunk_strategy=self.chunk_strategy,
            chunk_size=int(os.getenv("CHUNK_SIZE", 512)),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", 64)),
            top_k=int(os.getenv("TOP_K_CHUNKS", 4)),
        )
        self.image_describer = ImageDescriber(self.vision_llm)

    # ── Provider switching ────────────────────────────────────────────────────

    def switch_rag_provider(self, name: str, model: str = None) -> str:
        """Switch the RAG LLM provider and optionally override the model."""
        if name not in PROVIDERS:
            return f"Unknown provider '{name}'. Available: {list(PROVIDERS)}"
        self.rag_provider_name = name
        self.rag_model = model or None
        self.rag_llm = get_provider(name, model=model)
        self.rag.llm = self.rag_llm
        return f"RAG provider → {name} (model: {self.rag_llm.model})"

    def switch_vision_provider(self, name: str, model: str = None) -> str:
        """Switch the Vision LLM provider and optionally override the model."""
        if name not in PROVIDERS:
            return f"Unknown provider '{name}'. Available: {list(PROVIDERS)}"
        self.vision_provider_name = name
        self.vision_model = model or None
        self.vision_llm = get_provider(name, model=model)
        self.image_describer.llm = self.vision_llm
        return f"Vision provider → {name} (model: {self.vision_llm.model})"

    def switch_chunk_strategy(self, strategy: str) -> str:
        from .chunker import STRATEGIES
        if strategy not in STRATEGIES:
            return f"Unknown strategy. Choose from: {list(STRATEGIES)}"
        self.chunk_strategy = strategy
        self.rag.chunk_strategy = strategy
        return f"Chunking strategy set to: {strategy}. Re-index to apply."

    # ── Keep old switch_provider for backward-compat (sets both) ─────────────
    def switch_provider(self, name: str, model: str = None) -> str:
        r = self.switch_rag_provider(name, model)
        v = self.switch_vision_provider(name, model)
        return f"{r}\n{v}"

    # ── KB indexing ───────────────────────────────────────────────────────────

    def index(self, force: bool = False) -> str:
        print(f"Indexing knowledge base at: {self.kb_path} (strategy={self.chunk_strategy})")
        try:
            stats = self.rag.ingest_directory(self.kb_path, force=force)
            total = self.vs.count()
            return (
                f"✅ Indexed {stats['files']} files, {stats['chunks']} new chunks. "
                f"Total chunks in store: {total}"
            )
        except Exception as e:
            return f"❌ Indexing error: {e}"

    # ── RAG ───────────────────────────────────────────────────────────────────

    def ask(self, question: str, session_id: str = None) -> dict:
        if not session_id:
            session_id = self.session_manager.create_session()

        history = self.session_manager.get_llm_history(session_id, last_n=6)

        result = self.rag.query(
            question=question,
            history=history,
            session_manager=self.session_manager,
            session_id=session_id,
        )

        self.session_manager.add_message(session_id, "user", question, mode="rag")
        self.session_manager.add_message(
            session_id, "assistant", result["answer"],
            mode="rag", sources=result.get("sources", [])
        )

        return {
            "session_id": session_id,
            "answer": result["answer"],
            "chunks_used": result.get("chunks_used", 0),
            "cached": result.get("cached", False),
            "routed_as": result.get("routed_as", "QUERY"),
            "search_query": result.get("search_query"),
        }

    # ── Vision ────────────────────────────────────────────────────────────────

    def describe_image(self, image_path: str, session_id: str = None) -> dict:
        if not session_id:
            session_id = self.session_manager.create_session()

        result = self.image_describer.describe(image_path)
        formatted = self.image_describer.format_response(result)

        self.session_manager.add_message(
            session_id, "user", f"[Image uploaded: {Path(image_path).name}]", mode="vision"
        )
        self.session_manager.add_message(session_id, "assistant", formatted, mode="vision")

        return {"session_id": session_id, "formatted": formatted, **result}

    # ── Utils ─────────────────────────────────────────────────────────────────

    def summarize(self, session_id: str) -> str:
        history = self.session_manager.get_history(session_id, last_n=20)
        if not history:
            return "No conversation history found for this session."
        llm_history = [{"role": h["role"], "content": h["content"]} for h in history]
        return self.rag.summarize_session(llm_history)

    def new_session(self) -> str:
        return self.session_manager.create_session()

    def get_status(self) -> dict:
        return {
            "rag_provider": self.rag_provider_name,
            "rag_model": self.rag_llm.model,
            "rag_provider_available": self.rag_llm.is_available(),
            "vision_provider": self.vision_provider_name,
            "vision_model": self.vision_llm.model,
            "vision_provider_available": self.vision_llm.is_available(),
            "chunk_strategy": self.chunk_strategy,
            "total_chunks": self.vs.count(),
            "indexed_sources": self.vs.get_sources(),
            "kb_path": self.kb_path,
            "providers": list_providers(),
        }
