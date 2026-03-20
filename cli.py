#!/usr/bin/env python3
"""
CLI interface for the GenAI Hybrid Bot.

Usage:
  python cli.py index                     # Index knowledge base
  python cli.py ask "your question"       # Ask a RAG question
  python cli.py image path/to/img.png     # Describe an image
  python cli.py chat                      # Interactive multi-turn chat
  python cli.py status                    # Show system status
  python cli.py summarize <session_id>    # Summarize a session
"""

import sys
import os
import json
import argparse
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, str(Path(__file__).parent))
from src.bot import GenAIBot


def print_banner():
    print("""
╔══════════════════════════════════════╗
║     🤖  GenAI Hybrid Bot  (CLI)      ║
║   RAG + Vision | Multi-turn Chat     ║
╚══════════════════════════════════════╝
""")


def cmd_index(bot: GenAIBot, args):
    print(f"📚 Indexing knowledge base ({args.strategy} strategy)...")
    bot.switch_chunk_strategy(args.strategy)
    result = bot.index(force=args.force)
    print(result)


def cmd_ask(bot: GenAIBot, args):
    question = " ".join(args.question)
    session_id = args.session or bot.new_session()

    print(f"\n💬 Session: {session_id}")
    print(f"❓ Q: {question}\n")

    result = bot.ask(question, session_id=session_id)
    print(f"🤖 A: {result['answer']}")
    if result.get("cached"):
        print("🔄 (from cache)")
    print(f"\n(Session ID for follow-up: {result['session_id']})")


def cmd_image(bot: GenAIBot, args):
    image_path = args.image_path
    print(f"\n🖼️  Describing: {image_path}")

    result = bot.describe_image(image_path)
    print("\n" + result["formatted"])
    if result.get("error"):
        print(f"\n⚠️  Error: {result['error']}")


def cmd_chat(bot: GenAIBot, args):
    """Interactive multi-turn REPL."""
    session_id = bot.new_session()
    provider = bot.provider_name

    print(f"\n🗣️  Interactive Chat Mode  (session: {session_id})")
    print("Commands: /new, /summarize, /image <path>, /session, /quit\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nGoodbye! 👋")
            break

        if not user_input:
            continue

        if user_input.lower() in ("/quit", "/exit", "/q"):
            print("Goodbye! 👋")
            break
        elif user_input.lower() == "/new":
            session_id = bot.new_session()
            print(f"[New session started: {session_id}]")
        elif user_input.lower() == "/summarize":
            summary = bot.summarize(session_id)
            print(f"\n📋 Summary:\n{summary}\n")
        elif user_input.lower() == "/session":
            print(f"[Current session: {session_id}]")
        elif user_input.lower().startswith("/image "):
            img_path = user_input[7:].strip()
            r = bot.describe_image(img_path, session_id=session_id)
            print(f"\nBot: {r['formatted']}\n")
        else:
            result = bot.ask(user_input, session_id=session_id)
            cached = result.get("cached", False)

            print(f"\nBot: {result['answer']}")
            if cached:
                print("🔄 (cached)")
            print()


def cmd_status(bot: GenAIBot, args):
    status = bot.get_status()
    print("\n📊 System Status")
    print("─" * 40)
    print(f"RAG Provider:    {status['rag_provider']} (model: {status['rag_model']}) {'✅' if status['rag_provider_available'] else '❌'}")
    print(f"Vision Provider: {status['vision_provider']} (model: {status['vision_model']}) {'✅' if status['vision_provider_available'] else '❌'}")
    print(f"Chunk Strategy:  {status['chunk_strategy']}")
    print(f"Total Chunks:    {status['total_chunks']}")
    print(f"KB Path:         {status['kb_path']}")
    print(f"\nIndexed Sources:")
    for src in status["indexed_sources"]:
        print(f"  - {src}")
    print(f"\nAll Providers:")
    for name, avail in status["providers"].items():
        print(f"  {name:12s}: {'✅ available' if avail else '❌ not configured'}")


def cmd_summarize(bot: GenAIBot, args):
    summary = bot.summarize(args.session_id)
    print(f"\n📋 Summary for session {args.session_id}:\n{summary}")


def main():
    print_banner()

    parser = argparse.ArgumentParser(description="GenAI Hybrid Bot CLI")
    parser.add_argument("--rag-provider",    default=None, help="RAG provider: ollama|openrouter|gemini")
    parser.add_argument("--rag-model",       default=None, help="RAG model override (e.g. llama3.2)")
    parser.add_argument("--vision-provider", default=None, help="Vision provider: ollama|openrouter|gemini")
    parser.add_argument("--vision-model",    default=None, help="Vision model override (e.g. llava)")
    parser.add_argument("--kb",              default=None, help="Knowledge base path")

    subparsers = parser.add_subparsers(dest="command")

    # Index
    p_index = subparsers.add_parser("index", help="Index knowledge base")
    p_index.add_argument("--strategy", "-s", default="recursive",
                         choices=["token", "recursive", "semantic"],
                         help="Chunking strategy")
    p_index.add_argument("--force", "-f", action="store_true",
                         help="Force re-index (clears existing)")

    # Ask
    p_ask = subparsers.add_parser("ask", help="Ask a RAG question")
    p_ask.add_argument("question", nargs="+", help="Your question")
    p_ask.add_argument("--session", default=None, help="Session ID for multi-turn")

    # Image
    p_img = subparsers.add_parser("image", help="Describe an image")
    p_img.add_argument("image_path", help="Path to the image file")

    # Chat
    subparsers.add_parser("chat", help="Interactive multi-turn chat mode")

    # Status
    subparsers.add_parser("status", help="Show system status")

    # Summarize
    p_sum = subparsers.add_parser("summarize", help="Summarize a session")
    p_sum.add_argument("session_id", help="Session ID to summarize")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    bot = GenAIBot(
        rag_provider_name=args.rag_provider,
        rag_model=args.rag_model,
        vision_provider_name=args.vision_provider,
        vision_model=args.vision_model,
        kb_path=args.kb,
    )

    dispatch = {
        "index": cmd_index,
        "ask": cmd_ask,
        "image": cmd_image,
        "chat": cmd_chat,
        "status": cmd_status,
        "summarize": cmd_summarize,
    }
    dispatch[args.command](bot, args)


if __name__ == "__main__":
    main()
