"""SEO and readability measurements, computed in code (no LLM).

The blog writer stores these with each version; the quality gate (Phase 4)
will use the same numbers to decide whether a post needs revising.
"""

from __future__ import annotations

import re
import unicodedata

from pydantic import BaseModel, Field

META_TITLE_MAX = 60
META_DESCRIPTION_MAX = 155
KEYWORD_DENSITY_RANGE = (0.5, 2.5)  # uses per 100 words (Yoast's measure); above = keyword stuffing
LENGTH_TOLERANCE = 0.25             # ±25% of the target word count counts as on target


class SeoReport(BaseModel):
    word_count: int
    target_words: int | None              # None: no length was asked for (e.g. a refine)
    primary_keyword: str
    keyword_count: int
    keyword_density: float                # keyword uses per 100 words
    flesch_reading_ease: float            # 60-70 = plain English; below 50 = hard
    h2_count: int
    meta_title_chars: int
    meta_description_chars: int
    problems: list[str] = Field(default_factory=list)  # empty = every check passed


def analyse(markdown: str, meta_title: str, meta_description: str, primary_keyword: str,
            target_words: int | None) -> SeoReport:
    text = plain_text(markdown)
    words = _words(text)
    keyword = primary_keyword.strip().lower()
    keyword_count = _count_phrase(text, keyword) if keyword else 0
    density = round(100 * keyword_count / max(len(words), 1), 2)
    headings = re.findall(r"^(#{1,6})\s+(.*)$", markdown, re.M)
    h1 = [t for h, t in headings if len(h) == 1]
    h2 = [t for h, t in headings if len(h) == 2]
    first_100 = " ".join(_words(plain_text(_body_after_h1(markdown)))[:100])

    problems = []
    if len(h1) != 1:
        problems.append(f"needs exactly one H1, found {len(h1)}")
    if len(h2) < 3:
        problems.append(f"only {len(h2)} H2 sections (want 3+)")
    if _h3_before_h2(headings):
        problems.append("an H3 comes before any H2")
    if len(meta_title) > META_TITLE_MAX:
        problems.append(f"meta title is {len(meta_title)} chars (max {META_TITLE_MAX})")
    if len(meta_description) > META_DESCRIPTION_MAX:
        problems.append(f"meta description is {len(meta_description)} chars (max {META_DESCRIPTION_MAX})")
    if keyword:
        for where, value in (("H1", " ".join(h1)), ("meta title", meta_title),
                             ("meta description", meta_description), ("first 100 words", first_100),
                             ("an H2", " ".join(h2))):
            if _count_phrase(value, keyword) == 0:
                problems.append(f'primary keyword "{primary_keyword}" missing from {where}')
        low, high = KEYWORD_DENSITY_RANGE
        if not low <= density <= high:
            problems.append(f"keyword density {density}% (want {low}-{high}%)")
    if target_words and abs(len(words) - target_words) > LENGTH_TOLERANCE * target_words:
        problems.append(f"{len(words)} words (target {target_words})")

    return SeoReport(
        word_count=len(words), target_words=target_words, primary_keyword=primary_keyword,
        keyword_count=keyword_count, keyword_density=density,
        flesch_reading_ease=round(flesch_reading_ease(text), 1), h2_count=len(h2),
        meta_title_chars=len(meta_title), meta_description_chars=len(meta_description), problems=problems,
    )


# --------------------------------------------------------------------------- #
# Text helpers
# --------------------------------------------------------------------------- #


def plain_text(markdown: str) -> str:
    """Markdown -> prose: drop heading marks, links' URLs, citations, emphasis and list bullets."""
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown)       # [text](url) -> text
    text = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", text)              # [1, 2] citations
    text = re.sub(r"^\s{0,3}(#{1,6}|[-*+]|\d+\.)\s+", "", text, flags=re.M)
    text = re.sub(r"[*_`>]", "", text)
    return text


def flesch_reading_ease(text: str) -> float:
    """206.835 - 1.015 (words/sentences) - 84.6 (syllables/words). Higher = easier."""
    words = _words(text)
    if not words:
        return 0.0
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", text)) + text.count("\n\n"))
    syllables = sum(_syllables(w) for w in words)
    return 206.835 - 1.015 * (len(words) / sentences) - 84.6 * (syllables / len(words))


def slugify(title: str, max_words: int = 8) -> str:
    ascii_title = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", ascii_title.lower())
    return "-".join(words[:max_words])


def trim_to(text: str, limit: int, ellipsis: bool = False) -> str:
    """Cut at a word boundary so the result fits in `limit` characters."""
    text = " ".join(text.split())
    if len(text) <= limit:
        return text
    room = limit - (1 if ellipsis else 0)
    cut = text[:room] if text[room] == " " else text[:room].rsplit(" ", 1)[0]  # don't split a word
    cut = cut.rstrip(" ,;:-–—")
    return cut + ("…" if ellipsis else "")


def _words(text: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", text)


def _count_phrase(text: str, phrase: str) -> int:
    if not phrase:
        return 0
    pattern = r"(?<![a-z0-9])" + r"[\s-]+".join(map(re.escape, phrase.lower().split())) + r"(?![a-z0-9])"
    return len(re.findall(pattern, text.lower()))


def _syllables(word: str) -> int:
    word = word.lower()
    if word.isdigit():
        return 1
    groups = re.findall(r"[aeiouy]+", word)
    count = len(groups)
    if word.endswith("e") and not word.endswith(("le", "ee")) and count > 1:
        count -= 1
    return max(1, count)


def _body_after_h1(markdown: str) -> str:
    return re.sub(r"^#\s+.*$", "", markdown, count=1, flags=re.M)


def _h3_before_h2(headings: list[tuple[str, str]]) -> bool:
    for marks, _ in headings:
        if len(marks) == 2:
            return False
        if len(marks) == 3:
            return True
    return False
