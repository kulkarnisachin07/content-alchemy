"""Chat with ContentAlchemy in the terminal (all six agents live).

Usage:
  .venv/bin/python scripts/chat.py                      # new session
  .venv/bin/python scripts/chat.py --list               # saved sessions
  .venv/bin/python scripts/chat.py --thread 3f9a1c2e    # resume one (or name a new one)
  .venv/bin/python scripts/chat.py --say "Write a blog on cold brew" --say "Make it shorter"
  .venv/bin/python scripts/chat.py --search tavily      # research with Tavily (default serpapi; "stub" = no searches)
  .venv/bin/python scripts/chat.py --brand brewly       # write as a brand (see /brand); default DEFAULT_BRAND

In the chat:
  /artifacts         list artifacts and their versions
  /show ID [N]       print an artifact (latest version, or version N), with its checks (SEO, LinkedIn rules)
  /history           the conversation so far
  /route             the router's decision for the last message
  /brief             the strategist's brief for the last message
  /open ID           open an image artifact in the default viewer
  /brand [ID|none]   show the brand in use and the ones available, or switch brand
  /cost              LLM cost so far
  /help, /quit

Sessions are saved to SESSIONS_DB (default data/sessions.sqlite) after every
step, so quitting loses nothing. --memory keeps a session in memory only.
"""

import argparse
import sys

from contentalchemy.agents.blog_writer import BlogWriter
from contentalchemy.agents.content_strategist import ContentStrategist
from contentalchemy.agents.image_generator import make_image_agent
from contentalchemy.agents.linkedin_writer import LinkedInWriter
from contentalchemy.agents.quality_gate import QualityGate
from contentalchemy.agents.query_handler import QueryHandler
from contentalchemy.agents.research_agent import SEARCH_PROVIDERS, make_research_agent
from contentalchemy.core.brand import get_brand, load_brands
from contentalchemy.core.config import get_settings
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.integrations.openai_client import OpenAIClient
from contentalchemy.workflow.session import ChatSession, list_sessions

HELP = __doc__.split("In the chat:")[1].split("Sessions are saved")[0].rstrip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--say", action="append", default=[], metavar="MESSAGE",
                        help="send this message, then exit (repeatable: one turn each)")
    parser.add_argument("--thread", metavar="ID", help="resume this saved session (a new id starts a named session)")
    parser.add_argument("--list", action="store_true", help="list saved sessions and exit")
    parser.add_argument("--memory", action="store_true", help="don't save this session to disk")
    parser.add_argument("--no-quality", action="store_true", help="skip the quality gate (no judging or revising)")
    parser.add_argument("--brand", metavar="ID", help="brand profile to write as (none = neutral voice)")
    parser.add_argument("--search", choices=[*SEARCH_PROVIDERS, "stub"], default="serpapi",
                        help="search provider for the research agent; stub = placeholder research")
    args = parser.parse_args()
    db = get_settings().sessions_db

    if args.list:
        print_sessions(db)
        return 0

    try:
        llm = OpenAIClient()
        handler = QueryHandler(llm)
    except ProviderNotConfiguredError as e:
        print(f"❌ {e}. Copy .env.example to .env and add your key.")
        return 1
    agents = {"strategist": ContentStrategist(llm), "blog": BlogWriter(llm), "linkedin": LinkedInWriter(llm)}
    settings = get_settings()
    quality = None if args.no_quality else QualityGate(
        llm, {"blog": agents["blog"], "linkedin": agents["linkedin"]},
        threshold=settings.quality_threshold, max_revisions=settings.quality_max_revisions)
    try:
        agents["image"] = make_image_agent(llm)
    except ProviderNotConfiguredError as e:
        print(f"⚠️  {e}: images will be placeholders. Add CLOUDFLARE_* or OPENAI_API_KEY to .env.")
    if args.search != "stub":
        try:
            agents["research"] = make_research_agent(args.search, llm)
        except ProviderNotConfiguredError as e:
            print(f"⚠️  {e}: research will use placeholder text. Add the key or pass --search tavily.")
    if args.memory:
        session = ChatSession.in_memory(handler, agents, quality)
    else:
        session = ChatSession.persistent(handler, db, thread_id=args.thread, agents=agents, quality=quality)

    # --brand always applies; DEFAULT_BRAND only starts new sessions (a resumed one keeps its own brand)
    brand_id = args.brand if args.brand is not None else (get_settings().default_brand if session.is_new else None)
    if brand_id is not None:
        try:
            session.set_brand(get_brand(brand_id))
        except KeyError as e:
            print(f"❌ {e.args[0]}")
            session.close()
            return 1

    try:
        greet(session, saved=not args.memory)
        if args.say:
            for text in args.say:
                print(f"\nyou> {text}")
                send(session, text)
        else:
            chat_loop(session)
    finally:
        session.close()
    if not args.memory:
        print(f"\nResume with: .venv/bin/python scripts/chat.py --thread {session.thread_id}")
    return 0


def greet(session: ChatSession, saved: bool) -> None:
    where = "saved" if saved else "in memory only"
    brand = session.brand
    voice = f"writing as {brand.name}" if brand else "neutral voice (no brand)"
    if session.is_new:
        print(f"ContentAlchemy chat — new session {session.thread_id} ({where}), {voice}. Type /help for commands.")
        return
    state = session.state
    turns = sum(1 for m in state["messages"] if m.role == "user")
    print(f"ContentAlchemy chat — resumed session {session.thread_id}: {turns} earlier messages, "
          f"{len(session.artifacts)} artifacts. Last exchange:")
    for message in state["messages"][-2:]:
        print(said(message, indent="  "))


def said(message, indent: str = "") -> str:
    return said_text("you" if message.role == "user" else "bot", message.content, indent)


def said_text(who: str, text: str, indent: str = "") -> str:
    """'bot> line one' with later lines lined up under the first."""
    pad = "\n" + indent + " " * (len(who) + 2)
    return f"{indent}{who}> {pad.join(text.splitlines())}"


def chat_loop(session: ChatSession) -> None:
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not text:
            continue
        if text.startswith("/"):
            if command(session, text) == "quit":
                return
            continue
        send(session, text)


def print_sessions(db: str) -> None:
    sessions = list_sessions(db)
    if not sessions:
        print(f"No saved sessions in {db}.")
        return
    print(f"Saved sessions in {db} (newest first):")
    for info in sessions:
        last = info.last_message if len(info.last_message) <= 50 else info.last_message[:49] + "…"
        print(f"  {info.thread_id:<12} {info.updated[:16].replace('T', ' ')}  "
              f"{info.turns:>2} msgs  {info.artifacts:>2} artifacts  \"{last}\"")


def send(session: ChatSession, text: str) -> None:
    print("  ", end="", flush=True)
    turn = session.send(text, on_step=lambda node: print(f"{node} › " if node != "respond" else "done",
                                                         end="", flush=True))
    cost = f"${turn.cost_usd:.5f}" if turn.cost_usd is not None else "unknown"
    print(f"   [{turn.route.intent}, {cost}]")
    print(said_text("bot", turn.reply))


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
    elif name == "/history":
        for message in session.state.get("messages", []):
            print(said(message, indent="  "))
    elif name == "/route":
        route = session.state.get("route")
        print(route.model_dump_json(indent=2, exclude_none=True) if route else "  (no message yet)")
    elif name == "/brand":
        brand_command(session, args)
    elif name == "/open":
        open_image(session, args)
    elif name == "/brief":
        brief = session.state.get("brief")
        print(brief.to_markdown() if brief else "  (no brief this turn: the plan had no strategist step)")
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
    print_metadata(version.metadata)


def brand_command(session: ChatSession, args: list[str]) -> None:
    if args:
        try:
            session.set_brand(get_brand(args[0]))
        except KeyError as e:
            print(f"  {e.args[0]}")
            return
    brand = session.brand
    print(f"  brand: {brand.name} ({brand.id}) — {brand.voice}" if brand else "  brand: none (neutral voice)")
    if not args:
        for b in load_brands(get_settings().brands_file).values():
            print(f"    {b.id:<16} {b.name}: {b.industry}")
        print("  switch with /brand ID, or /brand none")


def open_image(session: ChatSession, args: list[str]) -> None:
    import subprocess

    artifact = session.artifacts.get(args[0]) if args else None
    path = artifact.latest.metadata.get("path") if artifact else None
    if not path:
        print("  usage: /open IMAGE_ID (see /artifacts)")
        return
    opener = {"darwin": "open", "win32": "start"}.get(sys.platform, "xdg-open")
    subprocess.run([opener, path], check=False)
    print(f"  opened {path}")


def print_quality(quality: dict) -> None:
    status = "passed" if quality["passed"] else f"below {quality['threshold']}"
    print(f"\n---- Quality: {quality['score']}/10 ({status}; revisions {quality['revisions']}, "
          f"kept attempt {quality['kept_attempt']}) ----")
    print("  " + "  ".join(f"{k.replace('_', ' ')} {v}" for k, v in quality["scores"].items()))
    print("  attempts: " + " → ".join(f"{h['score']}{'' if h['passed'] else '✗'}" for h in quality["history"]))
    for s in quality.get("strengths", []):
        print(f"  + {s}")
    for s in quality["suggestions"]:
        print(f"  → {s}")
    for b in quality["blocking"]:
        print(f"  ⚠ blocking: {b}")


def print_metadata(meta: dict) -> None:
    if meta.get("quality"):
        print_quality(meta["quality"])
    if meta.get("path") and meta.get("provider"):
        print(f"\n---- Image ----\n  {meta['width']}×{meta['height']} ({meta['aspect_ratio']})  "
              f"{meta['provider']} {meta['model']}" + ("  [from cache]" if meta.get("cached") else "")
              + (f"\n  fallback: {meta['fallback_reason']}" if meta.get("fallback_reason") else "")
              + f"\n  file: {meta['path']}\n  alt: {meta['alt_text']}")
    if meta.get("report"):
        print_linkedin_metadata(meta)
    if not meta.get("seo"):
        return
    seo = meta["seo"]
    print("\n---- SEO ----")
    print(f"  slug: {meta['slug']}")
    print(f"  meta title ({len(meta['meta_title'])}): {meta['meta_title']}")
    print(f"  meta description ({len(meta['meta_description'])}): {meta['meta_description']}")
    print(f"  keyword \"{seo['primary_keyword']}\": {seo['keyword_count']}× ({seo['keyword_density']}%)  "
          f"words: {seo['word_count']}" + (f" (target {seo['target_words']})" if seo["target_words"] else "")
          + f"  readability (Flesch): {seo['flesch_reading_ease']}")
    for link in meta.get("internal_links", []):
        print(f"  internal link idea: {link}")
    print("  checks: " + ("all passed" if not seo["problems"] else ""))
    for problem in seo["problems"]:
        print(f"    ⚠ {problem}")


def print_linkedin_metadata(meta: dict) -> None:
    report = meta["report"]
    print("\n---- LinkedIn ----")
    target = f" (target {report['target_chars']})" if report["target_chars"] else ""
    print(f"  {report['chars']} chars{target}, hook {report['hook_chars']} chars, {report['hashtags']} hashtags"
          + (f", built from {meta['built_from']}" if meta.get("built_from") else ""))
    if report["placeholders"]:
        print(f"  fill in before posting: {', '.join(report['placeholders'])}")
    for n, slide in enumerate(meta.get("carousel", []), 1):
        print(f"  carousel slide {n}: {slide}")
    if meta.get("first_comment"):
        print("  first comment:\n    " + meta["first_comment"].replace("\n", "\n    "))
    print("  checks: " + ("all passed" if not report["problems"] else ""))
    for problem in report["problems"]:
        print(f"    ⚠ {problem}")


if __name__ == "__main__":
    sys.exit(main())
