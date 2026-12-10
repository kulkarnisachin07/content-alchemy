"""Turn artifacts into things to download or display: Markdown, HTML, a ZIP of everything,
clickable citations, and follow-up suggestions.

Plain functions with no Streamlit in them, so they are unit-tested.
"""

from __future__ import annotations

import base64
import html
import io
import mimetypes
import re
import zipfile
from pathlib import Path

import markdown as md

from contentalchemy.workflow.state import Artifact, ArtifactVersion

TEXT_TYPES = {"blog", "linkedin_post", "research_report"}
TYPE_LABELS = {"blog": "Blog", "linkedin_post": "LinkedIn", "image": "Image", "research_report": "Research"}

CITATION = re.compile(r"(?<![\]!\\])\[(\d+(?:\s*,\s*\d+)*)\](?!\()")


def link_citations(text: str, sources: list[dict]) -> str:
    """'… grew 20% [1, 3].' -> '… grew 20% \\[[1](url1), [3](url3)\\].' (numbers 1-based into sources).

    Numbers without a source stay plain; Markdown links ([title](url)) are left alone."""
    def replace(match: re.Match) -> str:
        parts = []
        for number in (int(n) for n in re.split(r"\s*,\s*", match.group(1))):
            url = sources[number - 1].get("url") if 0 < number <= len(sources) else None
            parts.append(f"[{number}]({url})" if url else str(number))
        return "\\[" + ", ".join(parts) + "\\]"

    return CITATION.sub(replace, text)


def file_stem(artifact: Artifact, version: ArtifactVersion | None = None) -> str:
    version = version or artifact.latest
    slug = version.metadata.get("slug")
    return f"{artifact.id}-{slug}" if slug else artifact.id


def to_markdown(artifact: Artifact, version: ArtifactVersion | None = None) -> str:
    """The artifact as a Markdown file. LinkedIn posts keep their line breaks; the first
    comment (sources) is added below a rule. Images become an image link with alt text."""
    version = version or artifact.latest
    meta = version.metadata
    if artifact.type == "image":
        name = Path(meta.get("path", "")).name
        return f"# {artifact.title}\n\n![{meta.get('alt_text', artifact.title)}]({name})\n\nPrompt: {meta.get('prompt', '')}\n"
    text = version.content
    if artifact.type == "linkedin_post" and meta.get("first_comment"):
        text += f"\n\n---\nFirst comment:\n{meta['first_comment']}"
    return text.rstrip() + "\n"


def to_html(artifact: Artifact, version: ArtifactVersion | None = None) -> str:
    """A standalone HTML page (images embedded), with the blog's meta title/description in <head>."""
    version = version or artifact.latest
    meta = version.metadata
    title = html.escape(meta.get("meta_title") or artifact.title)
    head = [f"<title>{title}</title>", '<meta charset="utf-8">']
    if meta.get("meta_description"):
        head.append(f'<meta name="description" content="{html.escape(meta["meta_description"])}">')
    if artifact.type == "image":
        body = f"<h1>{html.escape(artifact.title)}</h1>\n{image_tag(meta)}"
    else:
        text = to_markdown(artifact, version)
        if meta.get("sources"):
            text = link_citations(text, meta["sources"])
        extensions = ["nl2br"] if artifact.type == "linkedin_post" else ["extra"]
        body = md.markdown(text, extensions=extensions)
    style = ("body{font-family:system-ui,sans-serif;max-width:760px;margin:2rem auto;padding:0 1rem;"
             "line-height:1.6;color:#222}img{max-width:100%;height:auto}")
    return (f"<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n{chr(10).join(head)}\n<style>{style}</style>\n</head>\n"
            f"<body>\n{body}\n</body>\n</html>\n")


def image_tag(meta: dict) -> str:
    path = Path(meta.get("path", ""))
    alt = html.escape(meta.get("alt_text", ""))
    if not path.is_file():
        return f"<p>[image missing: {html.escape(str(path))}]</p>"
    mime = mimetypes.guess_type(path.name)[0] or "image/jpeg"
    data = base64.b64encode(path.read_bytes()).decode()
    return f'<img src="data:{mime};base64,{data}" alt="{alt}">'


def export_zip(artifacts: dict[str, Artifact]) -> bytes:
    """Every artifact's latest version: .md + .html for text, the image file for images."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for artifact in artifacts.values():
            stem = file_stem(artifact)
            if artifact.type == "image":
                path = Path(artifact.latest.metadata.get("path", ""))
                if path.is_file():
                    archive.write(path, f"{stem}{path.suffix}")
                archive.writestr(f"{stem}.md", to_markdown(artifact))
                continue
            archive.writestr(f"{stem}.md", to_markdown(artifact))
            archive.writestr(f"{stem}.html", to_html(artifact))
    return buffer.getvalue()


STARTERS = [
    "Research the latest trends in remote work and suggest content ideas",
    "Write a short blog post about cold brew coffee for beginners",
    "Create a blog post, a LinkedIn post and a header image about AI in healthcare",
]


def suggest_followups(artifacts: dict[str, Artifact], changed: list[str], limit: int = 3) -> list[str]:
    """Next messages worth one click, based on what this turn made (starters when nothing yet)."""
    if not artifacts:
        return STARTERS[:limit]
    types = {artifacts[i].type: i for i in changed if i in artifacts}
    ideas: list[str] = []
    if blog := types.get("blog"):
        ideas += [f"Make {blog} shorter and more casual"]
        if "linkedin_post" not in types:
            ideas.append(f"Turn {blog} into a LinkedIn post")
        if "image" not in types:
            ideas.append(f"Create a header image for {blog}")
    if post := types.get("linkedin_post"):
        ideas += [f"Give {post} a stronger hook", f"Make {post} more professional"]
    if image := types.get("image"):
        ideas.append(f"Make {image} brighter, in a flat illustration style")
    if "research_report" in types:
        ideas += ["Write a blog post from this research", "Write a LinkedIn post from this research"]
    return list(dict.fromkeys(ideas))[:limit]
