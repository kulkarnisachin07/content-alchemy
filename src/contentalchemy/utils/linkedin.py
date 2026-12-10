"""LinkedIn post rules, checked in code (no LLM).

LinkedIn shows roughly the first 210 characters (two or three lines) before
"…see more", so the hook must land there. Posts are capped at 3,000
characters. Links in the post body reduce reach, so sources go in the first
comment instead.
"""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

MAX_CHARS = 3_000
HOOK_MAX_CHARS = 210
HASHTAGS_RANGE = (3, 5)
LONG_PARAGRAPH_CHARS = 350
LENGTH_CHARS = {"short": 600, "medium": 1_300, "long": 2_200}  # target post length, hashtags excluded
LENGTH_TOLERANCE = 0.35
CTA_WORDS = re.compile(r"\b(comment|share|follow|dm|message|reply|tell me|let me know|try|read|download|join|"
                       r"sign up|book|register|link|check out|save this|repost)\b", re.I)
PLACEHOLDER = re.compile(r"\[(?!\d+(?:\s*,\s*\d+)*\])[^\[\]\n]{2,60}\]")  # [what happened], not [3]


class LinkedInReport(BaseModel):
    chars: int
    hook_chars: int
    hashtags: int
    target_chars: int | None
    placeholders: list[str] = Field(default_factory=list)  # [bracketed] details only the user can fill in
    problems: list[str] = Field(default_factory=list)


def normalise_hashtags(tags: list[str], limit: int = HASHTAGS_RANGE[1]) -> list[str]:
    """'#side project', 'SideProject', '#sideproject' -> one '#SideProject'; at most `limit`."""
    result, seen = [], set()
    for tag in tags:
        words = re.findall(r"[^\W_]+", tag)  # letters and digits in any script: #CaféTrends
        if not words:
            continue
        joined = words[0] if len(words) == 1 else "".join(w[:1].upper() + w[1:] for w in words)
        if joined.lower() not in seen:
            seen.add(joined.lower())
            result.append("#" + joined)
    return result[:limit]


def analyse_post(hook: str, body: str, hashtags: list[str], target_chars: int | None) -> LinkedInReport:
    text = f"{hook}\n\n{body}".strip()
    full = f"{text}\n\n{' '.join(hashtags)}".strip()
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    last = paragraphs[-1] if paragraphs else hook

    problems = []
    if len(full) > MAX_CHARS:
        problems.append(f"{len(full)} characters (LinkedIn max {MAX_CHARS})")
    if len(hook) > HOOK_MAX_CHARS:
        problems.append(f"hook is {len(hook)} chars; only about {HOOK_MAX_CHARS} show before 'see more'")
    if hook.count("\n") > 2:
        problems.append("hook is more than 3 lines")
    low, high = HASHTAGS_RANGE
    if not low <= len(hashtags) <= high:
        problems.append(f"{len(hashtags)} hashtags (want {low}-{high})")
    if any(len(p) > LONG_PARAGRAPH_CHARS for p in paragraphs):
        problems.append(f"a paragraph is longer than {LONG_PARAGRAPH_CHARS} chars (hard to read on mobile)")
    if "?" not in last and not CTA_WORDS.search(last):
        problems.append("doesn't end with a question or a call to action")
    if re.search(r"https?://|www\.", text):
        problems.append("contains a link (put links in the first comment)")
    if target_chars and abs(len(text) - target_chars) > LENGTH_TOLERANCE * target_chars:
        problems.append(f"{len(text)} characters (target about {target_chars})")

    return LinkedInReport(
        chars=len(full), hook_chars=len(hook), hashtags=len(hashtags), target_chars=target_chars,
        placeholders=list(dict.fromkeys(m.group(0) for m in PLACEHOLDER.finditer(text))), problems=problems,
    )
