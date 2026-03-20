"""
Gradio UI for the Hybrid GenAI Bot.

Run:  python ui.py
"""

import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

import gradio as gr
from src.bot import GenAIBot

# ── Singleton bot instance ─────────────────────────────────────────────────
_bot: GenAIBot = None


def get_bot() -> GenAIBot:
    global _bot
    if _bot is None:
        _bot = GenAIBot()
    return _bot


# ── Handlers ───────────────────────────────────────────────────────────────

def do_index(rag_provider, rag_model, strategy, force):
    bot = get_bot()
    bot.switch_rag_provider(rag_provider, rag_model.strip() or None)
    bot.switch_chunk_strategy(strategy)
    msg = bot.index(force=force)
    return msg, json.dumps(bot.get_status(), indent=2)


def do_ask(question, session_id, rag_provider, rag_model, history_state):
    if not question.strip():
        return history_state, session_id, ""

    bot = get_bot()
    bot.switch_rag_provider(rag_provider, rag_model.strip() or None)

    if not session_id:
        session_id = bot.new_session()

    result = bot.ask(question, session_id=session_id)
    answer = result["answer"]
    cached_badge = " 🔄 *(cached)*" if result.get("cached") else ""

    debug_note = ""
    if result.get("routed_as") == "QUERY" and result.get("search_query") and result["search_query"] != question:
        debug_note = f"\n\n*🔍 Search query: \"{result['search_query']}\"*"

    full_answer = f"{answer}{debug_note}{cached_badge}"
    history_state = history_state + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": full_answer},
    ]
    return history_state, result["session_id"], ""


def do_describe_image(image_file, vision_provider, vision_model, session_id):
    if image_file is None:
        return "Please upload an image first.", session_id

    bot = get_bot()
    bot.switch_vision_provider(vision_provider, vision_model.strip() or None)

    if not session_id:
        session_id = bot.new_session()

    result = bot.describe_image(image_file, session_id=session_id)
    return result["formatted"], result["session_id"]


def do_summarize(session_id, rag_provider, rag_model):
    if not session_id:
        return "Start a conversation first."
    bot = get_bot()
    bot.switch_rag_provider(rag_provider, rag_model.strip() or None)
    return bot.summarize(session_id)


def do_new_session():
    bot = get_bot()
    sid = bot.new_session()
    return [], sid, f"New session started: `{sid}`"


def get_status():
    bot = get_bot()
    status = bot.get_status()
    lines = [
        "**RAG Provider:**",
        f"  {status['rag_provider']} — model: `{status['rag_model']}` "
        f"{'✅' if status['rag_provider_available'] else '❌'}",
        "",
        "**Vision Provider:**",
        f"  {status['vision_provider']} — model: `{status['vision_model']}` "
        f"{'✅' if status['vision_provider_available'] else '❌'}",
        "",
        f"**Chunk Strategy:** {status['chunk_strategy']}",
        f"**Total Chunks:** {status['total_chunks']}",
        f"**Indexed Files:** {', '.join(status['indexed_sources']) or 'None'}",
        "",
        "**All Providers:**",
    ]
    for name, avail in status["providers"].items():
        lines.append(f"  - {name}: {'✅ available' if avail else '❌ not configured'}")
    return "\n".join(lines)


# ── Constants ──────────────────────────────────────────────────────────────

PROVIDER_CHOICES = ["ollama", "openrouter", "gemini"]
STRATEGY_CHOICES = ["recursive", "token", "semantic"]

_rag_provider_default    = os.getenv("RAG_LLM_PROVIDER") or os.getenv("DEFAULT_LLM_PROVIDER", "ollama")
_vision_provider_default = os.getenv("VISION_LLM_PROVIDER") or os.getenv("DEFAULT_LLM_PROVIDER", "ollama")
_rag_model_default       = os.getenv("RAG_MODEL", "")
_vision_model_default    = os.getenv("VISION_MODEL", "")

# ── Layout ─────────────────────────────────────────────────────────────────

with gr.Blocks(title="🤖 GenAI Hybrid Bot") as demo:
    gr.Markdown(
        "# 🤖 GenAI Hybrid Bot\n"
        "**RAG + Image Description** | Multi-turn conversations | Ollama · OpenRouter · Gemini"
    )

    session_id_state = gr.State("")
    history_state = gr.State([])

    # ── Global status ─────────────────────────────────────────────────────────
    with gr.Row():
        status_btn = gr.Button("🔍 Check Status", scale=1)
    status_md = gr.Markdown()
    status_btn.click(get_status, inputs=[], outputs=[status_md])

    # ── Setup & Index tab ─────────────────────────────────────────────────────
    with gr.Tab("⚙️ Setup & Index"):
        gr.Markdown("### RAG Provider\nUsed for answering questions from the knowledge base.")
        with gr.Row():
            idx_rag_provider = gr.Dropdown(
                PROVIDER_CHOICES, value=_rag_provider_default, label="RAG Provider", scale=1
            )
            idx_rag_model = gr.Textbox(
                value=_rag_model_default,
                label="RAG Model (leave blank for default)",
                placeholder="e.g. llama3.2 / mistralai/mistral-7b-instruct / gemini-1.5-flash",
                scale=2,
            )

        gr.Markdown("### Knowledge Base")
        with gr.Row():
            strategy_dd = gr.Dropdown(STRATEGY_CHOICES, value="recursive", label="Chunking Strategy")
            force_check = gr.Checkbox(label="Force re-index (clear existing)", value=False)
        index_btn = gr.Button("📚 Index Knowledge Base", variant="primary")
        index_out = gr.Textbox(label="Indexing Result", lines=3)
        index_status = gr.Textbox(label="System Status (JSON)", lines=12)

        index_btn.click(
            do_index,
            inputs=[idx_rag_provider, idx_rag_model, strategy_dd, force_check],
            outputs=[index_out, index_status],
        )

    # ── RAG Chat tab ──────────────────────────────────────────────────────────
    with gr.Tab("💬 RAG Chat"):
        gr.Markdown("### Provider")
        with gr.Row():
            rag_provider_dd = gr.Dropdown(
                PROVIDER_CHOICES, value=_rag_provider_default, label="RAG Provider", scale=1
            )
            rag_model_box = gr.Textbox(
                value=_rag_model_default,
                label="RAG Model (leave blank for default)",
                placeholder="e.g. llama3.2 / mistralai/mistral-7b-instruct / gemini-1.5-flash",
                scale=2,
            )

        gr.Markdown("### Ask questions about the knowledge base (multi-turn supported)")
        chatbot = gr.Chatbot(label="Conversation", height=420)

        with gr.Row():
            question_box = gr.Textbox(
                placeholder="Ask a question about the documents...",
                label="Your question",
                scale=5,
                lines=2,
            )
            ask_btn = gr.Button("Send ↩", scale=1, variant="primary")

        with gr.Row():
            session_display = gr.Textbox(label="Session ID", interactive=False, scale=3)
            new_session_btn = gr.Button("🆕 New Session", scale=1)
            summarize_btn   = gr.Button("📋 Summarize", scale=1)

        summary_out = gr.Textbox(label="Conversation Summary", lines=4)

        ask_btn.click(
            do_ask,
            inputs=[question_box, session_id_state, rag_provider_dd, rag_model_box, history_state],
            outputs=[chatbot, session_id_state, question_box],
        ).then(lambda s: s, session_id_state, session_display)

        question_box.submit(
            do_ask,
            inputs=[question_box, session_id_state, rag_provider_dd, rag_model_box, history_state],
            outputs=[chatbot, session_id_state, question_box],
        ).then(lambda s: s, session_id_state, session_display)

        new_session_btn.click(
            do_new_session,
            inputs=[],
            outputs=[chatbot, session_id_state, summary_out],
        ).then(lambda s: s, session_id_state, session_display)

        summarize_btn.click(
            do_summarize,
            inputs=[session_id_state, rag_provider_dd, rag_model_box],
            outputs=[summary_out],
        )

    # ── Image Description tab ─────────────────────────────────────────────────
    with gr.Tab("🖼️ Image Description"):
        gr.Markdown("### Provider")
        with gr.Row():
            vision_provider_dd = gr.Dropdown(
                PROVIDER_CHOICES, value=_vision_provider_default, label="Vision Provider", scale=1
            )
            vision_model_box = gr.Textbox(
                value=_vision_model_default,
                label="Vision Model (leave blank for default)",
                placeholder="e.g. llava / google/gemini-flash-1.5 / gemini-1.5-flash",
                scale=2,
            )

        gr.Markdown("### Upload an image to get a caption, tags, and description")
        with gr.Row():
            with gr.Column(scale=1):
                image_input = gr.Image(type="filepath", label="Upload Image")
                describe_btn = gr.Button("🔍 Describe Image", variant="primary")
                img_session_display = gr.Textbox(label="Session ID", interactive=False)
            with gr.Column(scale=2):
                image_result = gr.Textbox(label="Image Analysis", lines=12, interactive=False)

        describe_btn.click(
            do_describe_image,
            inputs=[image_input, vision_provider_dd, vision_model_box, session_id_state],
            outputs=[image_result, session_id_state],
        ).then(lambda s: s, session_id_state, img_session_display)

    # ── Help tab ──────────────────────────────────────────────────────────────
    with gr.Tab("❓ Help"):
        gr.Markdown("""
## How to use this bot

### 1. Setup (first time)
1. Configure your `.env` file with API keys
2. Go to **Setup & Index** tab, set your RAG provider/model, and click **Index Knowledge Base**

### 2. RAG Chat
- Select a **RAG Provider** and optionally enter a specific model name
- Type your question and press **Send** or Enter
- Conversations are **multi-turn** — context is remembered within a session
- Click **Summarize** for a session summary, **New Session** to start fresh

### 3. Image Description
- Select a **Vision Provider** and optionally enter a vision-capable model
- Upload an image and click **Describe Image**

### Provider & Model reference
| Provider | RAG model examples | Vision model examples |
|---|---|---|
| **ollama** | `llama3.2`, `mistral`, `phi3` | `llava`, `moondream` |
| **openrouter** | `mistralai/mistral-7b-instruct` | `google/gemini-flash-1.5` |
| **gemini** | `gemini-1.5-flash`, `gemini-1.5-pro` | `gemini-1.5-flash` |

Leave the model field **blank** to use the default from your `.env` file.

### Chunking Strategies
| Strategy | Description |
|---|---|
| **recursive** | Hierarchical split (paragraph → sentence → word) with overlap |
| **token** | Fixed token-window split with overlap |
| **semantic** | Embedding-similarity based grouping |
        """)

if __name__ == "__main__":
    print("🚀 Starting GenAI Bot UI...")
    demo.launch(
        share=False,
        server_name="0.0.0.0",
        server_port=7860,
        theme=gr.themes.Soft(),
    )
