"""
Telegram Bot interface for the GenAI Hybrid Bot.

Commands:
  /start          - Welcome message
  /help           - Show usage instructions
  /ask <query>    - Ask a RAG question (multi-turn within session)
  /image          - Send a photo to get caption, tags, and description
  /newsession     - Start a fresh conversation session

Run:
  python telegram_bot.py

Requirements:
  - TELEGRAM_BOT_TOKEN in .env
  - Knowledge base already indexed (run: python cli.py index)
"""

import os
import sys
import logging
import tempfile
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from telegram import Update, BotCommand
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)
from telegram.constants import ParseMode, ChatAction

from src.bot import GenAIBot

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# ── Bot singleton ─────────────────────────────────────────────────────────────

_bot: GenAIBot = None


def get_bot() -> GenAIBot:
    global _bot
    if _bot is None:
        _bot = GenAIBot()
    return _bot


# ── Per-user session store ────────────────────────────────────────────────────
# Maps Telegram user_id -> session_id so each user has persistent multi-turn context.

_user_sessions: dict[int, str] = {}


def get_session(user_id: int) -> str:
    if user_id not in _user_sessions:
        _user_sessions[user_id] = get_bot().new_session()
        logger.info(f"New session for user {user_id}: {_user_sessions[user_id]}")
    return _user_sessions[user_id]


def reset_session(user_id: int) -> str:
    sid = get_bot().new_session()
    _user_sessions[user_id] = sid
    return sid


# ── Helpers ───────────────────────────────────────────────────────────────────

def escape_md(text: str) -> str:
    """Escape special characters for Telegram MarkdownV2."""
    special = r"\_*[]()~`>#+-=|{}.!"
    return "".join(f"\\{c}" if c in special else c for c in text)


async def send_long(update: Update, text: str, parse_mode: str = None) -> None:
    """Send a message, splitting at 4096 chars if needed (Telegram limit)."""
    limit = 4096
    for i in range(0, len(text), limit):
        await update.message.reply_text(
            text[i : i + limit],
            parse_mode=parse_mode,
        )


# ── Handlers ──────────────────────────────────────────────────────────────────

async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    sid = get_session(user.id)
    await update.message.reply_text(
        f"👋 Hello, {user.first_name}!\n\n"
        f"I'm a Hybrid AI Assistant that can answer questions from a knowledge base "
        f"and describe images.\n\n"
        f"Your session ID: `{sid}`\n\n"
        f"Type /help to see available commands.",
        parse_mode=ParseMode.MARKDOWN,
    )


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    help_text = (
        "🤖 *GenAI Hybrid Bot — Commands*\n\n"
        "📚 *RAG Questions*\n"
        "`/ask <your question>` — Ask anything from the knowledge base\n"
        "_Example:_ `/ask What are the main customer support features?`\n\n"
        "🖼️ *Image Description*\n"
        "`/image` — Send this command, then attach a photo\n"
        "_Or just send a photo directly — the bot will describe it automatically_\n\n"
        "🔄 *Session*\n"
        "`/newsession` — Start a fresh conversation\n\n"
        "ℹ️ *Other*\n"
        "`/start` — Welcome message\n"
        "`/help` — Show this help\n\n"
        "💡 *Tips*\n"
        "• Questions are multi\\-turn: the bot remembers context within your session\n"
        "• Inline citations show which document each answer came from\n"
        "• You can send a photo at any time without `/image` first"
    )
    await update.message.reply_text(help_text, parse_mode=ParseMode.MARKDOWN_V2)


async def cmd_ask(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    question = " ".join(context.args).strip() if context.args else ""

    if not question:
        await update.message.reply_text(
            "Please provide a question after /ask\n"
            "Example: `/ask What are the main customer support features?`",
            parse_mode=ParseMode.MARKDOWN,
        )
        return

    await update.message.chat.send_action(ChatAction.TYPING)

    session_id = get_session(user.id)
    bot = get_bot()

    try:
        result = bot.ask(question, session_id=session_id)
        answer = result["answer"]
        cached_note = "\n\n🔄 _(from cache)_" if result.get("cached") else ""
        routed = result.get("routed_as", "QUERY")

        if routed == "GREETING":
            await send_long(update, answer)
            return

        search_query = result.get("search_query", "")
        query_note = ""
        if search_query and search_query != question:
            query_note = f"\n\n🔍 _Search query: \"{search_query}\"_"

        full_response = f"{answer}{query_note}{cached_note}"
        await send_long(update, full_response)

    except Exception as e:
        logger.exception(f"Error in /ask for user {user.id}")
        await update.message.reply_text(
            f"❌ Error processing your question: {e}\n\nPlease try again."
        )


async def cmd_image_prompt(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Prompt the user to send a photo."""
    await update.message.reply_text(
        "📷 Please send me a photo and I'll describe it!\n"
        "_(You can also just send a photo directly at any time)_",
        parse_mode=ParseMode.MARKDOWN,
    )


async def handle_photo(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """Handle any photo sent to the bot."""
    user = update.effective_user
    await update.message.chat.send_action(ChatAction.TYPING)

    session_id = get_session(user.id)
    bot = get_bot()

    # Download the highest-resolution version of the photo
    photo = update.message.photo[-1]
    tg_file = await context.bot.get_file(photo.file_id)

    suffix = ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp_path = tmp.name

    try:
        await tg_file.download_to_drive(tmp_path)
        result = bot.describe_image(tmp_path, session_id=session_id)
        formatted = result.get("formatted", "Could not generate description.")
        await send_long(update, formatted)
    except Exception as e:
        logger.exception(f"Error describing image for user {user.id}")
        await update.message.reply_text(f"❌ Error describing image: {e}")
    finally:
        Path(tmp_path).unlink(missing_ok=True)


async def cmd_new_session(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    user = update.effective_user
    sid = reset_session(user.id)
    await update.message.reply_text(
        f"🆕 New session started.\nSession ID: `{sid}`\n\n"
        "Previous conversation context has been cleared.",
        parse_mode=ParseMode.MARKDOWN,
    )


async def handle_plain_text(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    """
    Handle plain text messages (no command prefix) as /ask queries.
    This lets users chat naturally without typing /ask every time.
    """
    user = update.effective_user
    question = update.message.text.strip()
    if not question:
        return

    await update.message.chat.send_action(ChatAction.TYPING)
    session_id = get_session(user.id)
    bot = get_bot()

    try:
        result = bot.ask(question, session_id=session_id)
        answer = result["answer"]
        cached_note = "\n\n🔄 _(from cache)_" if result.get("cached") else ""

        search_query = result.get("search_query", "")
        query_note = ""
        if (result.get("routed_as") == "QUERY"
                and search_query
                and search_query != question):
            query_note = f"\n\n🔍 _Search query: \"{search_query}\"_"

        await send_long(update, f"{answer}{query_note}{cached_note}")

    except Exception as e:
        logger.exception(f"Error handling plain text for user {user.id}")
        await update.message.reply_text(f"❌ Error: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not token or token.startswith("your_"):
        print(
            "❌  TELEGRAM_BOT_TOKEN is not set.\n"
            "    1. Message @BotFather on Telegram\n"
            "    2. Send /newbot and follow the steps\n"
            "    3. Copy the token into your .env file:\n"
            "       TELEGRAM_BOT_TOKEN=123456:ABC-your-token-here\n"
            "    4. Re-run this script."
        )
        sys.exit(1)

    print("🤖 Starting GenAI Telegram Bot...")
    print(f"   Provider : {os.getenv('DEFAULT_LLM_PROVIDER', 'ollama')}")
    print(f"   KB path  : {os.getenv('KB_PATH', './knowledge_base')}")

    # Pre-warm the bot (loads embedding model etc.)
    bot = get_bot()
    status = bot.get_status()
    print(f"   Chunks   : {status['total_chunks']} indexed")
    if status["total_chunks"] == 0:
        print("   ⚠️  No chunks indexed. Run: python cli.py index")

    app = Application.builder().token(token).build()

    # Register command handlers
    app.add_handler(CommandHandler("start",      cmd_start))
    app.add_handler(CommandHandler("help",       cmd_help))
    app.add_handler(CommandHandler("ask",        cmd_ask))
    app.add_handler(CommandHandler("image",      cmd_image_prompt))
    app.add_handler(CommandHandler("newsession", cmd_new_session))

    # Photo handler — catches any photo, with or without /image first
    app.add_handler(MessageHandler(filters.PHOTO, handle_photo))

    # Plain text fallback — natural conversation without /ask prefix
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_plain_text))

    print("✅  Bot is running. Press Ctrl+C to stop.\n")
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
