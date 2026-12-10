"""ContentAlchemy web app: chat, content dashboard and research views.

Run from the project root:
  .venv/bin/streamlit run src/contentalchemy/web_app/streamlit_app.py

Same workflow as scripts/chat.py (built by workflow.factory). Sessions are saved to
SESSIONS_DB after every step, so they can be resumed here or in the terminal chat.
Streamlit reruns this script on every click: the ChatSession lives in
st.session_state, the agents in st.cache_resource, and the conversation itself in
the checkpointer.
"""

from __future__ import annotations

import uuid
from collections import defaultdict
from pathlib import Path

import streamlit as st

from contentalchemy.agents.research_agent import SEARCH_PROVIDERS
from contentalchemy.core.brand import get_brand, load_brands
from contentalchemy.core.config import get_settings
from contentalchemy.integrations.base import ProviderNotConfiguredError
from contentalchemy.web_app.export import (
    TYPE_LABELS, export_zip, file_stem, link_citations, suggest_followups, to_html, to_markdown,
)
from contentalchemy.workflow.factory import Components, build_components
from contentalchemy.workflow.session import ChatSession, list_sessions
from contentalchemy.workflow.state import Artifact

STEP_LABELS = {
    "router": "Understood the request",
    "research": "Researched sources",
    "strategist": "Planned the content",
    "blog": "Wrote the blog post(s)",
    "linkedin": "Wrote the LinkedIn post(s)",
    "image": "Created the image(s)",
    "quality": "Checked quality (and revised where needed)",
    "respond": "Done",
}
TYPE_ICONS = {"blog": "📝", "linkedin_post": "💼", "image": "🖼️", "research_report": "🔎"}


# --------------------------------------------------------------------------- #
# Setup
# --------------------------------------------------------------------------- #


@st.cache_resource(show_spinner="Starting the agents…")
def components(search: str, quality: bool) -> Components:
    return build_components(search, quality)


def current_session(search: str, quality: bool) -> ChatSession:
    """The ChatSession for the selected thread, rebuilt when the thread or the settings change."""
    thread_id = st.session_state.setdefault("thread_id", uuid.uuid4().hex[:8])
    key = (thread_id, search, quality)
    chat: ChatSession | None = st.session_state.get("chat")
    if chat is not None and st.session_state.get("chat_key") == key:
        return chat
    pending_brand = chat._brand_change[:] if chat is not None and chat.thread_id == thread_id else []
    if chat is not None:
        chat.close()
    parts = components(search, quality)
    chat = ChatSession.persistent(parts.handler, get_settings().sessions_db, thread_id, parts.agents, parts.quality)
    chat._brand_change = pending_brand  # a brand picked before a settings change still applies
    if chat.is_new and not pending_brand and get_settings().default_brand:
        chat.set_brand(get_brand(get_settings().default_brand))
    st.session_state.chat, st.session_state.chat_key = chat, key
    return chat


def switch_thread(thread_id: str) -> None:
    st.session_state.thread_id = thread_id
    st.session_state.pop("last_turn", None)


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #


def sidebar() -> tuple[str, bool]:
    """Session picker, brand, providers and cost. Returns (search provider, quality on)."""
    with st.sidebar:
        st.header("⚗️ ContentAlchemy")
        st.button("➕ New session", width="stretch",
                  on_click=switch_thread, args=(uuid.uuid4().hex[:8],))

        sessions = list_sessions(get_settings().sessions_db)
        current = st.session_state.setdefault("thread_id", uuid.uuid4().hex[:8])
        labels = {s.thread_id: f"{s.thread_id} · {s.turns} msgs · {s.last_message[:40] or '(empty)'}"
                  for s in sessions}
        options = list(labels) if current in labels else [current, *labels]
        labels.setdefault(current, f"{current} · new")
        picked = st.selectbox("Session", options, index=options.index(current), format_func=labels.get)
        if picked != current:
            switch_thread(picked)
            st.rerun()

        st.subheader("Settings")
        search = st.selectbox("Search provider (others are fallbacks)", [*SEARCH_PROVIDERS, "stub"],
                              help="stub = placeholder research, no searches")
        quality = st.toggle("Quality gate (judge + revise)", value=True)
    return search, quality


def brand_picker(chat: ChatSession) -> None:
    brands = load_brands(get_settings().brands_file)
    options = ["(none)", *brands]
    current = chat.brand.id if chat.brand else "(none)"
    with st.sidebar:
        picked = st.selectbox(
            "Brand voice", options, index=options.index(current) if current in options else 0,
            format_func=lambda b: "None (neutral voice)" if b == "(none)" else f"{brands[b].name} — {brands[b].industry}",
            help="Shapes voice and image style only. Facts (products, prices, results) never come from it.")
        if picked != current:
            chat.set_brand(None if picked == "(none)" else brands[picked])
            st.caption("Applies from your next message.")
        if chat.brand:
            with st.expander("Brand profile"):
                st.write(chat.brand.voice)
                st.caption(f"Audience: {chat.brand.target_audience}")


def cost_meter(chat: ChatSession, warnings: list[str]) -> None:
    """Sidebar cost meter (only with SHOW_COSTS=true) and missing-key warnings."""
    if not get_settings().show_costs:
        with st.sidebar:
            for warning in warnings:
                st.warning(warning)
        return
    usage = chat.state.get("usage", [])
    known = [u.cost_usd for u in usage if u.cost_usd is not None]
    with st.sidebar:
        st.subheader("Usage")
        st.metric("LLM + image cost this session", f"${sum(known):.4f}",
                  help="Logged on every call. Cached searches and Cloudflare images cost nothing.")
        if len(known) < len(usage):
            st.caption(f"{len(usage) - len(known)} call(s) with unknown price not included.")
        if usage:
            by_node: dict[str, list[float]] = defaultdict(lambda: [0.0, 0])
            for u in usage:
                by_node[u.node][0] += u.cost_usd or 0
                by_node[u.node][1] += 1
            with st.expander("By agent"):
                st.dataframe({"agent": list(by_node), "calls": [v[1] for v in by_node.values()],
                              "cost $": [round(v[0], 5) for v in by_node.values()]},
                             hide_index=True, width="stretch")
        for warning in warnings:
            st.warning(warning)


# --------------------------------------------------------------------------- #
# Chat tab
# --------------------------------------------------------------------------- #


def chat_tab(chat: ChatSession) -> None:
    messages = chat.state.get("messages", [])
    if not messages:
        st.info("Ask for research, a blog post, a LinkedIn post or an image — or all of them at once. "
                "Then refine: *make it shorter*, *more casual*, *turn the blog into a LinkedIn post*.")
    for n, message in enumerate(messages):
        with st.chat_message(message.role):
            st.markdown(message.content)
            if n == len(messages) - 1 and message.role == "assistant" and (turn := st.session_state.get("last_turn")):
                st.caption(turn)

    ideas = suggest_followups(chat.artifacts, chat.state.get("changed", []) if messages else [])
    if ideas:
        columns = st.columns(len(ideas))
        for column, idea in zip(columns, ideas):
            column.button(idea, key=f"idea_{idea}", width="stretch",
                          on_click=lambda text=idea: st.session_state.update(queued=text))

    text = st.chat_input("What should we make?") or st.session_state.pop("queued", None)
    if text:
        run_turn(chat, text)


def run_turn(chat: ChatSession, text: str) -> None:
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        with st.status("Working…", expanded=True) as status:
            try:
                turn = chat.send(text, on_step=lambda node: status.write(f"✓ {STEP_LABELS.get(node, node)}"))
            except Exception as e:  # noqa: BLE001 - show any failure in the UI instead of a stack trace
                status.update(label="Something went wrong", state="error")
                st.error(f"{type(e).__name__}: {e}")
                return
            parts = [turn.route.intent, " → ".join(s for s in turn.steps if s != "respond")]
            if get_settings().show_costs:
                parts.append(f"${turn.cost_usd:.4f}" if turn.cost_usd is not None else "cost unknown")
            status.update(label="Done", state="complete", expanded=False)
    st.session_state.last_turn = " · ".join(parts)
    st.rerun()


# --------------------------------------------------------------------------- #
# Content dashboard tab
# --------------------------------------------------------------------------- #


def content_tab(chat: ChatSession) -> None:
    artifacts = chat.artifacts
    if not artifacts:
        st.info("Nothing yet. Content you create in the chat shows up here.")
        return
    types = sorted({a.type for a in artifacts.values()}, key=list(TYPE_LABELS).index)
    left, right = st.columns([3, 1])
    shown = left.pills("Show", types, selection_mode="multi", default=types,
                       format_func=lambda t: f"{TYPE_ICONS[t]} {TYPE_LABELS[t]}")
    right.download_button("⬇️ Download all (ZIP)", export_zip(artifacts), f"contentalchemy-{chat.thread_id}.zip",
                          "application/zip", width="stretch")
    changed = set(chat.state.get("changed", []))
    for artifact in reversed(list(artifacts.values())):
        if artifact.type in (shown or []):
            artifact_card(chat, artifact, new=artifact.id in changed)


def artifact_card(chat: ChatSession, artifact: Artifact, new: bool) -> None:
    with st.container(border=True):
        head, pick = st.columns([4, 1])
        badge = " :green-badge[new]" if new else ""
        head.markdown(f"#### {TYPE_ICONS[artifact.type]} {artifact.title}{badge}")
        numbers = [v.version for v in artifact.versions]
        chosen = pick.selectbox("Version", numbers[::-1], key=f"ver_{artifact.id}",
                                format_func=lambda n: f"v{n}" + (" (latest)" if n == numbers[-1] else ""))
        version = artifact.versions[numbers.index(chosen)]
        note = f" · change: *{version.change_request}*" if version.change_request else ""
        head.caption(f"`{artifact.id}` · {TYPE_LABELS[artifact.type]}{note}")

        body, side = st.columns([3, 2])
        with body:
            if artifact.type == "image":
                show_image(version.metadata)
            else:
                text_views(chat, artifact, version)
        with side:
            details(version.metadata, artifact.type)
            downloads(artifact, version)


def text_views(chat: ChatSession, artifact: Artifact, version) -> None:
    sources = version.metadata.get("sources", [])
    preview, edit, raw = st.tabs(["Preview", "Edit", "Copy"])
    with preview:
        text = version.content
        if artifact.type == "linkedin_post":
            text = text.replace("\n", "  \n")  # keep the post's line breaks
        st.markdown(link_citations(text, sources) if sources else text)
    with edit:
        key = f"edit_{artifact.id}_{version.version}"
        new_text = st.text_area("Edit the text", version.content, height=420, key=key, label_visibility="collapsed")
        latest = version.version == artifact.latest.version
        label = "💾 Save as new version" if latest else f"💾 Save as new version (from v{version.version})"
        if st.button(label, key=f"save_{key}", disabled=new_text == artifact.latest.content):
            saved = chat.save_edit(artifact.id, new_text,
                                   "edited by hand" if latest else f"edited by hand from v{version.version}")
            st.toast(f"Saved {artifact.id} v{saved.latest.version}")
            st.session_state.pop(f"ver_{artifact.id}", None)
            st.rerun()
        st.caption("Quality and SEO checks describe the generated text; a hand edit isn't re-checked.")
    with raw:
        st.code(version.content, language="markdown", wrap_lines=True)


def show_image(meta: dict) -> None:
    path = meta.get("path")
    if path and Path(path).is_file():
        st.image(path, caption=meta.get("alt_text"))
    else:
        st.warning(f"Image file not found: {path}")
    if meta.get("prompt"):
        with st.expander("Prompt"):
            st.write(meta["prompt"])


def details(meta: dict, artifact_type: str) -> None:
    if quality := meta.get("quality"):
        quality_panel(quality)
    if seo := meta.get("seo"):
        problems = seo["problems"]
        with st.expander(f"SEO — {'all checks passed' if not problems else f'{len(problems)} issue(s)'}"):
            st.markdown(f"**Meta title** ({len(meta['meta_title'])}/60): {meta['meta_title']}  \n"
                        f"**Meta description** ({len(meta['meta_description'])}/155): {meta['meta_description']}  \n"
                        f"**Slug:** `{meta['slug']}`  \n"
                        f"**Keyword** “{seo['primary_keyword']}”: {seo['keyword_count']}× "
                        f"({seo['keyword_density']}%)  \n"
                        f"**Words:** {seo['word_count']}" + (f" (target {seo['target_words']})" if seo["target_words"] else "")
                        + f" · **Readability (Flesch):** {seo['flesch_reading_ease']}")
            for link in meta.get("internal_links", []):
                st.caption(f"Internal link idea: {link}")
            for problem in problems:
                st.warning(problem, icon="⚠️")
    if (report := meta.get("report")) and artifact_type == "linkedin_post":
        problems = report["problems"]
        with st.expander(f"LinkedIn checks — {'all passed' if not problems else f'{len(problems)} issue(s)'}"):
            target = f" (target {report['target_chars']})" if report["target_chars"] else ""
            st.markdown(f"{report['chars']}/3000 chars{target} · hook {report['hook_chars']} chars · "
                        f"{report['hashtags']} hashtags")
            if report["placeholders"]:
                st.info("Fill in before posting: " + ", ".join(report["placeholders"]))
            if meta.get("first_comment"):
                st.caption("Post this as the first comment:")
                st.code(meta["first_comment"], language=None, wrap_lines=True)
            for problem in problems:
                st.warning(problem, icon="⚠️")
    if artifact_type == "image" and meta.get("provider"):
        st.caption(f"{meta['width']}×{meta['height']} ({meta['aspect_ratio']}) · {meta['provider']} {meta['model']}"
                   + (" · from cache" if meta.get("cached") else ""))
        if meta.get("fallback_reason"):
            st.warning(f"Fallback used: {meta['fallback_reason']}")
    if sources := meta.get("sources"):
        with st.expander(f"Sources ({len(sources)})"):
            for n, s in enumerate(sources, 1):
                st.markdown(f"{n}. [{s['title']}]({s['url']})" + (f" · {s['published']}" if s.get("published") else ""))


def quality_panel(quality: dict) -> None:
    passed = quality["passed"]
    revised = quality["revisions"]
    st.metric("Quality", f"{quality['score']}/10",
              delta=("passed" if passed else f"below {quality['threshold']}"),
              delta_color="normal" if passed else "inverse",
              help=f"Revised {revised}× by the quality gate; kept attempt {quality['kept_attempt']}.")
    with st.expander("Scores and suggestions"):
        for name, score in quality["scores"].items():
            st.progress(score / 10, text=f"{name.replace('_', ' ').capitalize()}: {score}")
        if len(quality["history"]) > 1:
            st.caption("Attempts: " + " → ".join(f"{h['score']}{'' if h['passed'] else '✗'}"
                                                 for h in quality["history"]))
        for item in quality["blocking"]:
            st.error(item)
        for item in quality.get("strengths", []):
            st.markdown(f"➕ {item}")
        for item in quality["suggestions"]:
            st.markdown(f"→ {item}")


def downloads(artifact: Artifact, version) -> None:
    stem = file_stem(artifact, version) + f"-v{version.version}"
    key = f"{artifact.id}_{version.version}"
    if artifact.type == "image":
        path = Path(version.metadata.get("path", ""))
        if path.is_file():
            st.download_button("⬇️ Image", path.read_bytes(), f"{stem}{path.suffix}",
                               f"image/{path.suffix.lstrip('.').replace('jpg', 'jpeg')}",
                               key=f"img_{key}", width="stretch")
        return
    a, b = st.columns(2)
    a.download_button("⬇️ Markdown", to_markdown(artifact, version), f"{stem}.md", "text/markdown",
                      key=f"md_{key}", width="stretch")
    b.download_button("⬇️ HTML", to_html(artifact, version), f"{stem}.html", "text/html",
                      key=f"html_{key}", width="stretch")


# --------------------------------------------------------------------------- #
# Research tab
# --------------------------------------------------------------------------- #


def research_tab(chat: ChatSession) -> None:
    state = chat.state
    reports = [a for a in chat.artifacts.values() if a.type == "research_report"]
    latest = state.get("research")
    if not reports and latest is None:
        st.info("No research yet. Try: *Research the latest trends in remote work*.")
        return
    if latest is not None:
        st.subheader("Research behind the last answer")
        sources = [s.model_dump() for s in latest.sources]
        st.markdown(link_citations(latest.to_markdown().replace("# Research:", "### Research:", 1), sources))
        if brief := state.get("brief"):
            with st.expander("Content brief (strategist)"):
                st.markdown(brief.to_markdown())
    for report in reversed(reports):
        with st.expander(report.title, expanded=latest is None and report is reports[-1]):
            st.markdown(link_citations(report.latest.content, report.latest.metadata.get("sources", [])))


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #


def main() -> None:
    st.set_page_config(page_title="ContentAlchemy", page_icon="⚗️", layout="wide")
    search, quality = sidebar()
    try:
        chat = current_session(search, quality)
    except ProviderNotConfiguredError as e:
        st.error(f"{e}. Copy .env.example to .env and add your OpenAI key, then reload.")
        st.stop()
    brand_picker(chat)
    cost_meter(chat, components(search, quality).warnings)

    st.title("ContentAlchemy")
    st.caption("Research, SEO blogs, LinkedIn posts and images — written by six agents, checked before you see them.")
    chat_view, content_view, research_view = st.tabs(["💬 Chat", f"📚 Content ({len(chat.artifacts)})", "🔎 Research"])
    with content_view:
        content_tab(chat)
    with research_view:
        research_tab(chat)
    with chat_view:
        chat_tab(chat)  # last: a new message reruns the page once it is answered


main()
