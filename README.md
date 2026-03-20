# 🤖 GenAI Hybrid Bot

A **Hybrid RAG + Image Description** system with multi-turn conversations, three chunking strategies, independent provider/model configuration for RAG and Vision, and three interfaces: Gradio UI, CLI, and Telegram bot.

---

## Features

| Feature | Details |
|---|---|
| **RAG** | Retrieval-Augmented Generation from markdown documents with inline citations |
| **Vision** | Image captioning, keyword tagging, and detailed description |
| **Multi-turn** | Persistent conversation history per session (SQLite) |
| **Query rewriting** | LLM rewrites ambiguous follow-up questions into standalone search queries using conversation history |
| **Message routing** | Greetings and chitchat are handled directly without touching the vector DB |
| **Independent providers** | RAG and Vision can use different providers and models simultaneously |
| **LLM Providers** | Ollama (local), OpenRouter (cloud), Gemini |
| **Chunking** | Token, Recursive, Semantic strategies |
| **Caching** | Query-level cache to avoid redundant LLM calls |
| **Interfaces** | Gradio UI · CLI · Telegram Bot |

---

## Project Structure

```
genai_bot/
├── src/
│   ├── bot.py              # Orchestrator — ties all components together
│   ├── rag.py              # RAG pipeline: router → rewriter → retrieve → generate
│   ├── image_describer.py  # Vision pipeline: describe → parse → format
│   ├── vector_store.py     # SQLite-backed embedding store + cosine retrieval
│   ├── chunker.py          # Token / Recursive / Semantic chunking strategies
│   ├── database.py         # Session manager + conversation history + query cache
│   ├── llm_providers.py    # Ollama / OpenRouter / Gemini provider abstraction
│   └── __init__.py
├── knowledge_base/         # Markdown documents to index
├── data/                   # SQLite databases + test images
├── ui.py                   # Gradio web UI
├── cli.py                  # Command-line interface
├── telegram_bot.py         # Telegram bot interface
├── test_offline.py         # Offline test suite (no API keys needed)
├── requirements.txt
└── .env.sample
```

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                        Interfaces                            │
│   Gradio UI (ui.py) │ CLI (cli.py) │ Telegram (telegram_bot)│
└───────────────────────────┬──────────────────────────────────┘
                            │
                   ┌────────▼────────┐
                   │    GenAIBot     │  src/bot.py
                   │  (Orchestrator) │
                   └──┬──────────┬──┘
                      │          │
          ┌───────────▼──┐  ┌────▼────────────┐
          │  RAGPipeline │  │  ImageDescriber  │
          │  (src/rag)   │  │  (src/image_d)   │
          └──┬───────────┘  └────────┬─────────┘
             │                       │
     ┌───────▼──────┐      ┌─────────▼────────┐
     │  RAG LLM     │      │   Vision LLM      │
     │ (provider A) │      │  (provider B)     │
     └──────────────┘      └──────────────────┘
             │
     ┌───────▼──────┐    ┌──────────────────┐
     │ VectorStore  │    │  SessionManager  │
     │ (SQLite+emb) │    │ history + cache  │
     └───────┬──────┘    └──────────────────┘
             │
     ┌───────▼──────┐
     │   Chunker    │
     │ Token/Rec/   │
     │ Semantic     │
     └──────────────┘
```

### RAG Query Pipeline (per message)

```
User message
    │
    ▼
1. Router ──── GREETING? ──→ Direct LLM reply (no vector DB)
    │
    │ QUERY
    ▼
2. Query Rewriter
   (resolves pronouns + implicit references using conversation history)
    │
    ▼
3. Vector Retrieval  (rewritten query → embed → cosine similarity → top-k chunks)
    │
    ▼
4. Generation  (context chunks + original question + history → LLM → cited answer)
    │
    ▼
5. Persist to session history (SQLite)
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.sample .env
# Edit .env — minimum required:
#   RAG_LLM_PROVIDER / RAG_MODEL
#   VISION_LLM_PROVIDER / VISION_MODEL
#   API keys for whichever providers you use
```

### 3. (Optional) Start Ollama

```bash
ollama serve
ollama pull llama3.2   # RAG model
ollama pull llava      # vision model
```

### 4. Index the knowledge base

```bash
python cli.py index                       # default: recursive chunking
python cli.py index --strategy token      # token-based
python cli.py index --strategy semantic   # semantic (embedding-based)
python cli.py index --force               # clear and re-index
```

### 5. Run an interface

```bash
# Gradio UI
python ui.py                    # → http://localhost:7860

# CLI — interactive chat
python cli.py chat

# Telegram bot
python telegram_bot.py
```

---

## LLM Providers

RAG and Vision are configured **independently**. Set them in `.env` or pass flags at runtime.

### `.env` configuration

```env
# RAG (text generation, query rewriting, routing)
RAG_LLM_PROVIDER=ollama
RAG_MODEL=llama3.2

# Vision (image description)
VISION_LLM_PROVIDER=ollama
VISION_MODEL=llava

# Fallback if the above are not set
DEFAULT_LLM_PROVIDER=ollama
```

### Provider reference

| Provider | Setup | RAG model examples | Vision model examples |
|---|---|---|---|
| **ollama** | `ollama serve` + pull models | `llama3.2`, `mistral`, `phi3` | `llava`, `moondream` |
| **openrouter** | `OPENROUTER_API_KEY` in `.env` | `mistralai/mistral-7b-instruct` | `google/gemini-flash-1.5` |
| **gemini** | `GEMINI_API_KEY` in `.env` | `gemini-1.5-flash`, `gemini-1.5-pro` | `gemini-1.5-flash` |

### Switching at runtime

**Gradio UI** — each tab has its own Provider dropdown and Model text field. Leave the model field blank to use the `.env` default.

**CLI flags:**
```bash
python cli.py --rag-provider gemini --rag-model gemini-1.5-pro ask "What are the features?"
python cli.py --vision-provider ollama --vision-model llava image photo.jpg
```

---

## Chunking Strategies

| Strategy | How it works | Best for |
|---|---|---|
| **recursive** | Hierarchical split: `\n\n` → `\n` → `.` → ` `, merges with overlap | General prose |
| **token** | Fixed ~N-word windows with M-word overlap | Uniform-density text |
| **semantic** | Groups consecutive sentences by embedding similarity | Thematic/topical content |

```env
CHUNK_STRATEGY=recursive
CHUNK_SIZE=512
CHUNK_OVERLAP=64
```

---

## CLI Reference

```
python cli.py [--rag-provider P] [--rag-model M]
              [--vision-provider P] [--vision-model M] <command>

Commands:
  index                  Index the knowledge base
    --strategy S         token | recursive | semantic  (default: recursive)
    --force              Clear existing index and re-index

  ask <question>         Ask a RAG question
    --session ID         Session ID for multi-turn continuation

  image <path>           Describe an image file

  chat                   Interactive multi-turn REPL
                           /new          Start a new session
                           /summarize    Summarize the conversation
                           /image PATH   Describe an image inline
                           /quit         Exit

  status                 Show system status (providers, chunks, sources)
  summarize <session_id> Summarize a past session
```

---

## Telegram Bot

### Setup

1. Message **@BotFather** on Telegram → `/newbot` → copy the token
2. Add to `.env`: `TELEGRAM_BOT_TOKEN=<your token>`
3. Index the knowledge base first: `python cli.py index`
4. Run: `python telegram_bot.py`

No public server required — the bot uses long polling and runs entirely locally.

### Commands

| Command | Description |
|---|---|
| `/start` | Welcome message + session ID |
| `/help` | Full command reference |
| `/ask <question>` | RAG query with inline citations |
| `/image` | Prompts you to send a photo |
| `/newsession` | Clear session and start fresh |
| _(send any photo)_ | Automatically described |
| _(plain text)_ | Treated as a RAG query — no `/ask` needed |

Each Telegram user gets their own session. Multi-turn context, query rewriting, and the greeting router all apply identically to the Gradio UI and CLI.

---

## Knowledge Base

Place `.md` or `.txt` files in `./knowledge_base/`. The following test documents are included:

| File | Contents |
|---|---|
| `boutique-ecommerce-problems.md` | 20 common boutique retailer pain points |
| `customer-support-chatbot-features.md` | Chatbot feature taxonomy (6 categories) |
| `building-a-sharable-widget.md` | Widget sharing and embedding guide |
| `data-connectors-guidelines.md` | Webhook/API integration patterns |
| `data-science-assignment.md` | Original assignment specification |

---

## Offline Tests

Validates all core logic without requiring any API keys or running models:

```bash
python test_offline.py
# 26/26 tests — chunker, database, providers, image parser, knowledge base
```

---

## Evaluation Criteria Coverage

| Area | Implementation |
|---|---|
| **Code Quality** | Modular `src/` package; type hints; docstrings; clear separation of concerns |
| **System Design** | Layered pipeline: router → rewrite → retrieve → generate → persist |
| **Model Use** | 3 providers, independently configurable for RAG vs Vision; local-first default |
| **Efficiency** | SQLite vector store; query-level cache; incremental indexing; regex pre-filter for routing |
| **User Experience** | Gradio UI + CLI + Telegram; inline citations; multi-turn context; rewritten query shown |
| **Innovation** | 3 chunking strategies; semantic chunker; query rewriter; message router; session summarization |