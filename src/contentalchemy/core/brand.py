"""Brand profiles: who we write as, and how.

A profile sets voice and style — tone, phrases to use and avoid, rules, call-to-action
style, hashtags, visual identity — never facts. Writers are told not to invent
products, prices, offers or results for the brand.

Profiles are loaded from YAML (`BRANDS_FILE`, default: the eval brand profiles). With
no brand selected the agents write in a neutral, generic voice.

`evals/schema.py` imports these models, so the eval datasets and the app agree.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ToneSliders(_Strict):
    """1–5 sliders. Rendered as sliders in the UI sidebar later."""

    formality: int = Field(ge=1, le=5, description="1 = very casual, 5 = very formal")
    enthusiasm: int = Field(ge=1, le=5, description="1 = understated, 5 = high energy")
    technicality: int = Field(ge=1, le=5, description="1 = plain language, 5 = expert jargon OK")
    humor: int = Field(ge=1, le=5, description="1 = none, 5 = playful throughout")

    def describe(self) -> str:
        words = {
            "formality": ("very casual", "casual", "neutral", "formal", "very formal"),
            "enthusiasm": ("understated", "calm", "moderate energy", "energetic", "high energy"),
            "technicality": ("plain language", "mostly plain", "some technical terms", "technical",
                             "expert jargon OK"),
            "humor": ("no humour", "rare light humour", "some humour", "playful", "playful throughout"),
        }
        return ", ".join(words[name][getattr(self, name) - 1] for name in words)


class VisualIdentity(_Strict):
    primary_colors: list[str] = Field(min_length=1)
    image_style: str
    avoid_in_images: list[str] = Field(default_factory=list)

    @field_validator("primary_colors")
    @classmethod
    def _hex(cls, colors: list[str]) -> list[str]:
        for c in colors:
            if not re.fullmatch(r"#[0-9A-Fa-f]{6}", c):
                raise ValueError(f"'{c}' is not a #RRGGBB hex colour")
        return colors


class BrandProfile(_Strict):
    id: str = Field(pattern=r"^[a-z0-9_]+$")
    name: str
    kind: str = Field(pattern=r"^(b2c|b2b|creator)$")
    industry: str
    description: str
    target_audience: str
    tone: ToneSliders
    voice_descriptors: list[str] = Field(min_length=2)
    preferred_phrases: list[str] = Field(default_factory=list)
    avoid_phrases: list[str] = Field(default_factory=list)
    style_rules: list[str] = Field(min_length=1)
    cta_style: str
    default_hashtags: list[str] = Field(default_factory=list)
    visual: VisualIdentity
    sample_text: str = Field(min_length=80, description="A paragraph written in the brand voice")

    @field_validator("default_hashtags")
    @classmethod
    def _hashtags(cls, tags: list[str]) -> list[str]:
        for t in tags:
            if not re.fullmatch(r"#[A-Za-z0-9]+", t):
                raise ValueError(f"hashtag '{t}' must start with # and contain no spaces/punctuation")
        return tags

    @property
    def voice(self) -> str:
        return ", ".join(self.voice_descriptors)


# --------------------------------------------------------------------------- #
# Prompt text
# --------------------------------------------------------------------------- #


def writer_guide(brand: BrandProfile | None) -> str:
    """The brand block for strategist and writer prompts ('' without a brand)."""
    if brand is None:
        return ""
    lines = [
        f"Brand: {brand.name} — {brand.industry}. {brand.description.strip()}",
        f"Brand audience: {brand.target_audience}",
        f"Voice: {brand.voice} ({brand.tone.describe()})",
        "Style rules:", *(f"- {rule}" for rule in brand.style_rules),
    ]
    if brand.preferred_phrases:
        lines.append(f"Phrases the brand likes (use one or two where natural): {', '.join(brand.preferred_phrases)}")
    if brand.avoid_phrases:
        lines.append(f"Never use: {', '.join(repr(p) for p in brand.avoid_phrases)}")
    lines += [
        f"Call-to-action style: {brand.cta_style} (an example of tone, not a real offer)",
        f"Sample of the brand voice:\n<<<\n{brand.sample_text.strip()}\n>>>",
        f"The profile sets voice and style, not facts: never invent products, prices, offers, customers or "
        f"results for {brand.name}. If the content needs them, use [placeholders].",
    ]
    return "\n".join(lines)


def visual_guide(brand: BrandProfile | None) -> str:
    if brand is None:
        return ""
    avoid = f" Avoid: {', '.join(brand.visual.avoid_in_images)}." if brand.visual.avoid_in_images else ""
    return (f"Brand visual style ({brand.name}): {brand.visual.image_style} "
            f"Colour palette: {', '.join(brand.visual.primary_colors)}.{avoid}")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


@lru_cache
def load_brands(path: str | Path) -> dict[str, BrandProfile]:
    """Profiles by id from a YAML file with a top-level `profiles:` list."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    return {p.id: p for p in (BrandProfile(**raw) for raw in data.get("profiles", []))}


def get_brand(brand_id: str | None, path: str | Path | None = None) -> BrandProfile | None:
    """The profile with this id, or None for no brand. Raises KeyError for an unknown id."""
    if not brand_id or brand_id.lower() in ("none", "generic", "default"):
        return None
    if path is None:
        from contentalchemy.core.config import get_settings

        path = get_settings().brands_file
    brands = load_brands(str(path))
    if brand_id not in brands:
        raise KeyError(f"unknown brand '{brand_id}'; known: {', '.join(sorted(brands))}")
    return brands[brand_id]
