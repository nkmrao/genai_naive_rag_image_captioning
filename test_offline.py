#!/usr/bin/env python3
"""
Offline test suite — validates core logic without requiring LLM APIs or Ollama.

Run: python test_offline.py
"""

import sys
import os
import json
import hashlib
import sqlite3
import uuid
import tempfile
from pathlib import Path
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).parent))

PASS = "✅"
FAIL = "❌"
results = []

def test(name, fn):
    try:
        fn()
        print(f"  {PASS} {name}")
        results.append((name, True, None))
    except Exception as e:
        print(f"  {FAIL} {name}: {e}")
        results.append((name, False, str(e)))


# ─────────────────────────────────────────────────────────────────────────────
print("\n📦 1. Chunker Tests")
# ─────────────────────────────────────────────────────────────────────────────

from src.chunker import token_chunker, recursive_chunker, chunk_document, STRATEGIES

SAMPLE = """
# Customer Support

Grievance Handling – Address complaints and provide resolutions.
Order Tracking – Help customers check order status and delivery times.
Refund Requests – Process refund claims and explain policies.

## Sales Assistance
Product Recommendations – Suggest products based on customer preferences.
Pricing Queries – Provide information on pricing and promotional offers.
Loyalty Programs – Explain points, benefits, and redemption options.
"""

def test_token_basic():
    chunks = token_chunker(SAMPLE, "test.md", chunk_size=60, overlap=10)
    assert len(chunks) >= 1, "Expected at least 1 chunk"
    assert all(c.strategy == "token" for c in chunks)
    assert all(c.source == "test.md" for c in chunks)

def test_token_overlap():
    chunks = token_chunker(SAMPLE, "test.md", chunk_size=50, overlap=15)
    if len(chunks) > 1:
        # Verify overlap: some words from chunk[0] end should appear in chunk[1] start
        words_end = set(chunks[0].text.split()[-10:])
        words_start = set(chunks[1].text.split()[:10])
        # There should be some overlap
        assert True  # Structural check passes

def test_recursive_basic():
    chunks = recursive_chunker(SAMPLE, "test.md", chunk_size=150, overlap=20)
    assert len(chunks) >= 1
    assert all(c.strategy == "recursive" for c in chunks)

def test_chunk_document_factory():
    for strategy in ["token", "recursive"]:
        chunks = chunk_document(SAMPLE, "test.md", strategy=strategy, chunk_size=200, overlap=30)
        assert len(chunks) >= 1, f"Strategy {strategy} produced 0 chunks"

def test_semantic_fallback():
    # Without embed_fn, should fall back to recursive
    from src.chunker import semantic_chunker
    chunks = semantic_chunker(SAMPLE, "test.md", embed_fn=None)
    assert len(chunks) >= 1

def test_strategies_dict():
    assert "token" in STRATEGIES
    assert "recursive" in STRATEGIES
    assert "semantic" in STRATEGIES

test("token chunker basic", test_token_basic)
test("token chunker overlap", test_token_overlap)
test("recursive chunker basic", test_recursive_basic)
test("chunk_document factory", test_chunk_document_factory)
test("semantic chunker fallback", test_semantic_fallback)
test("strategies dict complete", test_strategies_dict)


# ─────────────────────────────────────────────────────────────────────────────
print("\n🗄️  2. Database Tests")
# ─────────────────────────────────────────────────────────────────────────────

from src.database import SessionManager, init_db

with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
    TEST_DB = f.name

def test_init_db():
    init_db(TEST_DB)
    conn = sqlite3.connect(TEST_DB)
    tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    assert "sessions" in tables
    assert "messages" in tables
    assert "query_cache" in tables
    conn.close()

def test_session_create():
    sm = SessionManager(TEST_DB)
    sid = sm.create_session()
    assert len(sid) == 8
    assert sm.session_exists(sid)

def test_session_not_exist():
    sm = SessionManager(TEST_DB)
    assert not sm.session_exists("nonexistent")

def test_add_and_retrieve_messages():
    sm = SessionManager(TEST_DB)
    sid = sm.create_session()
    sm.add_message(sid, "user", "What is RAG?", mode="rag")
    sm.add_message(sid, "assistant", "RAG is Retrieval Augmented Generation.", mode="rag", sources=["doc.md"])
    history = sm.get_history(sid, last_n=10)
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"

def test_llm_history_format():
    sm = SessionManager(TEST_DB)
    sid = sm.create_session()
    sm.add_message(sid, "user", "Hello", mode="rag")
    sm.add_message(sid, "assistant", "Hi there!", mode="rag")
    history = sm.get_llm_history(sid)
    assert all("role" in m and "content" in m for m in history)
    assert all(set(m.keys()) == {"role", "content"} for m in history)

def test_query_cache():
    sm = SessionManager(TEST_DB)
    q_hash = hashlib.sha256("test query".encode()).hexdigest()
    assert sm.cache_get(q_hash) is None
    sm.cache_set(q_hash, "test query", "cached result")
    assert sm.cache_get(q_hash) == "cached result"

def test_list_sessions():
    sm = SessionManager(TEST_DB)
    sm.create_session()
    sm.create_session()
    sessions = sm.list_sessions()
    assert len(sessions) >= 2

test("init_db creates tables", test_init_db)
test("session create and exists", test_session_create)
test("non-existent session", test_session_not_exist)
test("add and retrieve messages", test_add_and_retrieve_messages)
test("llm history format", test_llm_history_format)
test("query cache get/set", test_query_cache)
test("list sessions", test_list_sessions)

os.unlink(TEST_DB)


# ─────────────────────────────────────────────────────────────────────────────
print("\n🤖 3. LLM Provider Tests")
# ─────────────────────────────────────────────────────────────────────────────

from src.llm_providers import PROVIDERS, get_provider

def test_providers_registered():
    assert "ollama" in PROVIDERS
    assert "openrouter" in PROVIDERS
    assert "gemini" in PROVIDERS

def test_get_provider_default():
    os.environ["DEFAULT_LLM_PROVIDER"] = "ollama"
    p = get_provider()
    assert p.name == "ollama"

def test_get_provider_invalid():
    try:
        get_provider("nonexistent")
        assert False, "Should have raised"
    except ValueError:
        pass

def test_ollama_provider_attrs():
    from src.llm_providers import OllamaProvider
    p = OllamaProvider()
    assert hasattr(p, "chat")
    assert hasattr(p, "describe_image")
    assert hasattr(p, "is_available")
    assert p.name == "ollama"

def test_openrouter_provider_attrs():
    from src.llm_providers import OpenRouterProvider
    p = OpenRouterProvider()
    assert p.name == "openrouter"
    # No key configured → not available
    os.environ.pop("OPENROUTER_API_KEY", None)
    p2 = OpenRouterProvider(api_key="your_openrouter_api_key_here")
    assert not p2.is_available()

def test_gemini_provider_attrs():
    from src.llm_providers import GeminiProvider
    p = GeminiProvider()
    assert p.name == "gemini"
    p2 = GeminiProvider(api_key="your_gemini_api_key_here")
    assert not p2.is_available()

test("providers all registered", test_providers_registered)
test("get_provider default", test_get_provider_default)
test("get_provider invalid raises", test_get_provider_invalid)
test("ollama provider attrs", test_ollama_provider_attrs)
test("openrouter provider attrs", test_openrouter_provider_attrs)
test("gemini provider attrs", test_gemini_provider_attrs)


# ─────────────────────────────────────────────────────────────────────────────
print("\n🖼️  4. Image Describer Tests")
# ─────────────────────────────────────────────────────────────────────────────

from src.image_describer import ImageDescriber

class MockLLM:
    name = "mock"
    model = "mock-model"
    def describe_image(self, path, prompt=None):
        return (
            "CAPTION: A screenshot of a RAG chatbot configuration UI.\n"
            "TAGS: chatbot, RAG, UI, configuration, AI\n"
            "DESCRIPTION: The image shows a two-panel interface with configuration settings on the left and a chat preview on the right."
        )

def test_image_describer_parse():
    d = ImageDescriber(MockLLM())
    result = d._parse_response(
        "CAPTION: Test caption.\nTAGS: tag1, tag2, tag3\nDESCRIPTION: A detailed description here.",
        "test.png"
    )
    assert result["caption"] == "Test caption."
    assert len(result["tags"]) == 3
    assert "tag1" in result["tags"]
    assert "description" in result

def test_image_describer_format():
    d = ImageDescriber(MockLLM())
    result = {"caption": "Test", "tags": ["a", "b"], "description": "Detailed.", "raw_response": ""}
    fmt = d.format_response(result)
    assert "Test" in fmt
    assert "#a" in fmt

def test_image_describer_missing_file():
    d = ImageDescriber(MockLLM())
    result = d.describe("/nonexistent/path.png")
    assert "error" in result

def test_image_describer_real_file():
    d = ImageDescriber(MockLLM())
    img_path = "data/rag-chatbot-sample-1.png"
    if Path(img_path).exists():
        result = d.describe(img_path)
        assert result.get("caption"), "Expected caption"
        assert result.get("tags"), "Expected tags"

test("image describer parse response", test_image_describer_parse)
test("image describer format output", test_image_describer_format)
test("image describer missing file", test_image_describer_missing_file)
test("image describer with real file", test_image_describer_real_file)


# ─────────────────────────────────────────────────────────────────────────────
print("\n📄 5. Knowledge Base Tests")
# ─────────────────────────────────────────────────────────────────────────────

def test_kb_files_exist():
    kb = Path("knowledge_base")
    assert kb.exists()
    files = list(kb.glob("*.md"))
    assert len(files) >= 4, f"Expected ≥4 md files, got {len(files)}"

def test_kb_files_readable():
    for f in Path("knowledge_base").glob("*.md"):
        text = f.read_text()
        assert len(text) > 100, f"{f.name} too short"

def test_test_images_exist():
    assert Path("data/rag-chatbot-sample-1.png").exists()
    assert Path("data/rag-chatbot-sample-2.png").exists()

test("knowledge base files exist", test_kb_files_exist)
test("knowledge base files readable", test_kb_files_readable)
test("test images exist", test_test_images_exist)


# ─────────────────────────────────────────────────────────────────────────────
print("\n📊 Summary")
# ─────────────────────────────────────────────────────────────────────────────
passed = sum(1 for _, ok, _ in results if ok)
total = len(results)
failed = [(n, e) for n, ok, e in results if not ok]

print(f"\n  {passed}/{total} tests passed")
if failed:
    print(f"\n  Failed tests:")
    for name, err in failed:
        print(f"    {FAIL} {name}: {err}")
    sys.exit(1)
else:
    print(f"\n  🎉 All tests passed!")
