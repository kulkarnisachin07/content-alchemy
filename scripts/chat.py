"""Chat with ContentAlchemy in the terminal (live router; agents are stubs for now).

Usage:
  .venv/bin/python scripts/chat.py
  .venv/bin/python scripts/chat.py --say "Write a blog on cold brew" --say "Make it shorter"

In the chat:
  /artifacts         list artifacts and their versions
  /show ID [N]       print an artifact (latest version, or version N)
  /route             the router's decision for the last message
  /cost              LLM cost so far
  /help, /quit

Memory lasts until you quit (saving sessions to disk comes in step C3).
"""

import argparse
import sys

from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.openai_client import OpenAIClient
from contentalchemy.workflow.session import ChatSession

HELP = __doc__.split("In the chat:")[1].split("Memory")[0].rstrip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--say", action="append", default=[], metavar="MESSAGE",
                        help="send this message, then exit (repeatable: one turn each)")
    args = parser.parse_args()

    try:
        session = ChatSession.in_memory(QueryHandler(OpenAIClient()))
    except ProviderNotConfiguredError as e:
        print(f"❌ {e}. Copy .env.example to .env and add your key.")
        return 1

    if args.say:
        for text in args.say:
            print(f"\nyou> {text}")
            send(session, text)
        return 0

    print(f"ContentAlchemy chat (session {session.thread_id}). Type /help for commands.")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not text:
            continue
        if text.startswith("/"):
            if command(session, text) == "quit":
                return 0
            continue
        send(session, text)


def send(session: ChatSession, text: str) -> None:
    print("  ", end="", flush=True)
    turn = session.send(text, on_step=lambda node: print(f"{node} › " if node != "respond" else "done",
                                                         end="", flush=True))
    cost = f"${turn.cost_usd:.5f}" if turn.cost_usd is not None else "unknown"
    print(f"   [{turn.route.intent}, {cost}]")
    print(f"bot> {turn.reply}")


def command(session: ChatSession, text: str) -> str | None:
    name, *args = text.split()
    if name in ("/quit", "/exit"):
        return "quit"
    if name == "/help":
        print(HELP)
    elif name == "/artifacts":
        artifacts = session.artifacts
        if not artifacts:
            print("  (none yet)")
        for a in artifacts.values():
            print(f"  {a.id:<12} {a.type:<16} v{a.latest.version}  {a.title}")
    elif name == "/show":
        show(session, args)
    elif name == "/route":
        route = session.state.get("route")
        print(route.model_dump_json(indent=2, exclude_none=True) if route else "  (no message yet)")
    elif name == "/cost":
        usage = session.state.get("usage", [])
        costs = [u.cost_usd for u in usage]
        total = "unknown" if None in costs else f"${sum(costs):.5f}"
        print(f"  {len(usage)} LLM-backed steps, total {total}")
    else:
        print(f"  unknown command {name}; type /help")
    return None


def show(session: ChatSession, args: list[str]) -> None:
    if not args:
        print("  usage: /show ID [VERSION]")
        return
    artifact = session.artifacts.get(args[0])
    if artifact is None:
        print(f"  no artifact {args[0]}; see /artifacts")
        return
    version = artifact.latest
    if len(args) > 1:
        wanted = args[1].lstrip("v")
        version = next((v for v in artifact.versions if str(v.version) == wanted), None)
        if version is None:
            print(f"  {artifact.id} has versions {[v.version for v in artifact.versions]}")
            return
    change = f"  (change: {version.change_request})" if version.change_request else ""
    print(f"  {artifact.id} v{version.version} — {artifact.title}{change}\n")
    print(version.content)


if __name__ == "__main__":
    sys.exit(main())
