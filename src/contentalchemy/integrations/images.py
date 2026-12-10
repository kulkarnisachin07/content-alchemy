"""Image generation: provider-neutral interface, Cloudflare and OpenAI clients, fallback, disk cache.

    prompt + aspect ratio ──▶ Cloudflare Workers AI (FLUX schnell, free tier)
                                 └─ fails? retry once if temporary ──▶ OpenAI images (paid)
                           ──▶ crop to the exact aspect ratio ──▶ saved under IMAGE_DIR

* Every provider returns image bytes; `fit_aspect` centre-crops them to the ratio
  asked for (FLUX on Cloudflare only makes squares; OpenAI has three fixed sizes).
* `ImageStore` keeps each image as a file named by a hash of prompt + ratio, so the
  same request is served from disk for free (demos, re-runs).
* Every generation is logged with provider, latency and estimated cost.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import httpx
from PIL import Image
from pydantic import BaseModel

from contentalchemy.core.config import Settings, get_settings
from contentalchemy.integrations.base import ProviderNotConfiguredError

logger = logging.getLogger("contentalchemy.images")

ASPECT_RATIOS = {"1:1": (1, 1), "16:9": (16, 9), "9:16": (9, 16), "4:3": (4, 3), "3:4": (3, 4),
                 "3:2": (3, 2), "2:3": (2, 3), "1.91:1": (191, 100), "4:5": (4, 5)}


class GeneratedImage(BaseModel):
    data: bytes
    mime: str            # image/jpeg or image/png
    provider: str
    model: str
    latency_ms: float
    cost_usd: float | None = None
    cached: bool = False
    fallback_reason: str | None = None


class ImageError(RuntimeError):
    def __init__(self, provider: str, message: str, retryable: bool):
        super().__init__(f"{provider}: {message}")
        self.provider = provider
        self.retryable = retryable


class ImageProvider(ABC):
    name: str
    model: str

    @abstractmethod
    def generate(self, prompt: str, aspect_ratio: str) -> GeneratedImage:
        """One image for `prompt`, roughly at `aspect_ratio` (cropped exactly afterwards). Raises ImageError."""


# --------------------------------------------------------------------------- #
# Cloudflare Workers AI
# --------------------------------------------------------------------------- #


class CloudflareImageClient(ImageProvider):
    """FLUX.1 [schnell] on Cloudflare Workers AI: 1024x1024 JPEG, free within the daily allowance."""

    name = "cloudflare"
    model = "@cf/black-forest-labs/flux-1-schnell"
    cost_per_image_usd = 0.0  # free daily allowance (paid usage is billed in "neurons" beyond it)

    def __init__(self, settings: Settings | None = None, http: httpx.Client | None = None, steps: int = 4):
        settings = settings or get_settings()
        token = settings.cloudflare_api_token.get_secret_value().strip() if settings.cloudflare_api_token else ""
        account = (settings.cloudflare_account_id or "").strip()
        if not token or not account:
            raise ProviderNotConfiguredError("CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID must both be set")
        self._url = f"https://api.cloudflare.com/client/v4/accounts/{account}/ai/run/{self.model}"
        self._headers = {"Authorization": f"Bearer {token}"}
        self._http = http or httpx.Client(timeout=60)
        self.steps = steps  # 1-8; more = more detail, slower

    def generate(self, prompt: str, aspect_ratio: str) -> GeneratedImage:
        start = time.perf_counter()
        try:
            response = self._http.post(self._url, headers=self._headers,
                                       json={"prompt": prompt[:2048], "steps": self.steps})
        except httpx.TimeoutException:
            raise ImageError(self.name, "timed out", retryable=True) from None
        except httpx.TransportError as e:
            raise ImageError(self.name, f"network error: {type(e).__name__}", retryable=True) from None
        try:
            body = response.json()
        except ValueError:
            body = {}
        if response.status_code >= 400 or not (body.get("result") or {}).get("image"):
            errors = "; ".join(e.get("message", "") for e in body.get("errors") or []) or response.reason_phrase
            retryable = response.status_code == 429 or response.status_code >= 500
            raise ImageError(self.name, f"HTTP {response.status_code}: {errors}", retryable=retryable)
        return GeneratedImage(data=base64.b64decode(body["result"]["image"]), mime="image/jpeg", provider=self.name,
                              model=self.model, latency_ms=(time.perf_counter() - start) * 1000,
                              cost_usd=self.cost_per_image_usd)


# --------------------------------------------------------------------------- #
# OpenAI
# --------------------------------------------------------------------------- #

# Estimated USD per image by (model, quality) at the size we request. Check
# https://platform.openai.com/docs/pricing — these only feed cost logs and docs.
# Third-party estimates (Dec 2026), not confirmed on OpenAI's page.
OPENAI_IMAGE_PRICES = {
    ("gpt-image-2", "low"): 0.006, ("gpt-image-2", "medium"): 0.053, ("gpt-image-2", "high"): 0.211,
    ("gpt-image-1", "low"): 0.011, ("gpt-image-1", "medium"): 0.042,
}


class OpenAIImageClient(ImageProvider):
    name = "openai"

    def __init__(self, settings: Settings | None = None, sdk_client=None):
        settings = settings or get_settings()
        self.model = settings.openai_image_model
        self.quality = settings.openai_image_quality
        if sdk_client is None:
            if settings.openai_api_key is None or not settings.openai_api_key.get_secret_value().strip():
                raise ProviderNotConfiguredError("OPENAI_API_KEY is not set")
            from openai import OpenAI

            sdk_client = OpenAI(api_key=settings.openai_api_key.get_secret_value())
        self._sdk = sdk_client

    def generate(self, prompt: str, aspect_ratio: str) -> GeneratedImage:
        import openai

        w, h = ASPECT_RATIOS.get(aspect_ratio, (1, 1))
        size = "1536x1024" if w / h > 1.15 else "1024x1536" if w / h < 0.87 else "1024x1024"
        start = time.perf_counter()
        try:
            result = self._sdk.images.generate(model=self.model, prompt=prompt, size=size, quality=self.quality, n=1)
        except (openai.APITimeoutError, openai.APIConnectionError, openai.RateLimitError,
                openai.InternalServerError) as e:
            # A spend limit is reported as a RateLimitError too, but retrying won't help.
            raise ImageError(self.name, str(e)[:200], retryable="limit" not in str(e).lower()) from None
        except openai.APIError as e:
            raise ImageError(self.name, str(e)[:200], retryable=False) from None
        return GeneratedImage(data=base64.b64decode(result.data[0].b64_json), mime="image/png", provider=self.name,
                              model=self.model, latency_ms=(time.perf_counter() - start) * 1000,
                              cost_usd=OPENAI_IMAGE_PRICES.get((self.model, self.quality)))


# --------------------------------------------------------------------------- #
# Fallback chain
# --------------------------------------------------------------------------- #


class FallbackImages(ImageProvider):
    """Try providers in order; a temporary error is retried once first."""

    def __init__(self, providers: list[ImageProvider], retries: int = 1, retry_delay_s: float = 1.0,
                 sleep: Callable[[float], None] = time.sleep):
        if not providers:
            raise ValueError("FallbackImages needs at least one provider")
        self.providers = providers
        self.name = " → ".join(p.name for p in providers)
        self.model = providers[0].model
        self.retries, self.retry_delay_s, self._sleep = retries, retry_delay_s, sleep

    def generate(self, prompt: str, aspect_ratio: str) -> GeneratedImage:
        reasons: list[str] = []
        for provider in self.providers:
            for attempt in range(self.retries + 1):
                try:
                    image = provider.generate(prompt, aspect_ratio)
                except ImageError as e:
                    if e.retryable and attempt < self.retries:
                        self._sleep(self.retry_delay_s)
                        continue
                    reasons.append(str(e))
                    break
                if reasons:
                    logger.info("fallback answered_by=%s because=%s", provider.name, "; ".join(reasons))
                return image.model_copy(update={"fallback_reason": "; ".join(reasons) or None})
        raise ImageError(self.name, "; ".join(reasons), retryable=False)


# --------------------------------------------------------------------------- #
# Cropping and storage
# --------------------------------------------------------------------------- #


def fit_aspect(data: bytes, aspect_ratio: str) -> tuple[bytes, int, int]:
    """Centre-crop to the ratio; returns (JPEG/PNG bytes in the original format, width, height)."""
    image = Image.open(io.BytesIO(data))
    image_format = image.format or "PNG"
    w, h = ASPECT_RATIOS.get(aspect_ratio, (1, 1))
    width, height = image.size
    if abs(width / height - w / h) > 0.01:
        if width / height > w / h:  # too wide: trim the sides
            new_width = round(height * w / h)
            left = (width - new_width) // 2
            image = image.crop((left, 0, left + new_width, height))
        else:                       # too tall: trim top and bottom
            new_height = round(width * h / w)
            top = (height - new_height) // 2
            image = image.crop((0, top, width, top + new_height))
    out = io.BytesIO()
    image.save(out, format=image_format, **({"quality": 92} if image_format == "JPEG" else {}))
    return out.getvalue(), image.size[0], image.size[1]


class ImageStore:
    """Images on disk, named by a hash of (prompt, ratio), with a JSON sidecar of how they were made."""

    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def key(self, prompt: str, aspect_ratio: str) -> str:
        return hashlib.sha256(json.dumps([" ".join(prompt.split()), aspect_ratio]).encode()).hexdigest()[:16]

    def get(self, prompt: str, aspect_ratio: str) -> tuple[Path, dict] | None:
        sidecar = self.root / f"{self.key(prompt, aspect_ratio)}.json"
        if not sidecar.exists():
            return None
        info = json.loads(sidecar.read_text())
        path = self.root / info["file"]
        return (path, info) if path.exists() else None

    def put(self, prompt: str, aspect_ratio: str, data: bytes, mime: str, info: dict) -> Path:
        key = self.key(prompt, aspect_ratio)
        path = self.root / f"{key}.{'jpg' if mime == 'image/jpeg' else 'png'}"
        path.write_bytes(data)
        (self.root / f"{key}.json").write_text(json.dumps({**info, "file": path.name}, indent=2))
        return path


def log_image(image: GeneratedImage) -> None:
    cost = f"${image.cost_usd:.4f}" if image.cost_usd is not None else "unknown"
    logger.info("provider=%s model=%s latency_ms=%.0f bytes=%d cached=%s cost=%s",
                image.provider, image.model, image.latency_ms, len(image.data), image.cached, cost)
