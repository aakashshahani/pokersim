"""A tiny, provider-agnostic LLM client.

It speaks the OpenAI-compatible /chat/completions protocol, which nearly every
provider now exposes. That means one client covers all of these by changing only
`base_url` and `model`:

  * Ollama   - free, local, runs many open models (llama, qwen, mistral, gemma, phi...)
  * Groq     - free tier, very fast hosted open models
  * OpenRouter - has several ":free" models
  * Together, Gemini, OpenAI, Anthropic-compatible gateways, etc.

This is what makes the "which model plays best" tournament possible *for free*: point
different seats at different local Ollama models, or mix in free-tier hosted ones,
all through the same interface. No paid API is required to run the project.

Uses only the standard library (urllib) so it adds no dependencies.
"""

from __future__ import annotations

import http.client
import json
import os
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

# Base URLs for common OpenAI-compatible providers. Ollama is the zero-cost default.
# gemini and cerebras have far more generous free daily limits than groq for bulk eval.
PROVIDERS: dict[str, str] = {
    "ollama": "http://localhost:11434/v1",
    "groq": "https://api.groq.com/openai/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta/openai",
    "cerebras": "https://api.cerebras.ai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "together": "https://api.together.xyz/v1",
    "openai": "https://api.openai.com/v1",
}


class LLMError(RuntimeError):
    """The model could not be reached or the provider's response was unusable. `chat` raises
    nothing else, so a caller can tell this apart from a model that answered badly."""


# Global pacing so all seats sharing a provider stay under its rate limit. Free hosted
# tiers cap tokens-per-minute; firing as fast as possible just triggers 429s. Pacing to a
# minimum gap between calls keeps the data clean (no rate-limit fallbacks).

_PACE_LOCK = threading.Lock()
_LAST_CALL: dict[str, float] = {}


@dataclass
class LLMConfig:
    model: str
    base_url: str = PROVIDERS["ollama"]
    api_key: str | None = None       # not needed for local Ollama
    temperature: float = 0.7
    timeout: float = 60.0
    min_interval: float = 0.0        # seconds between calls to this provider (rate limiting)

    @classmethod
    def for_provider(cls, provider: str, model: str, *, api_key_env: str | None = None, **kw):
        """Build a config for a named provider, reading the key from an env var.

        e.g. LLMConfig.for_provider("groq", "llama-3.1-8b-instant",
                                    api_key_env="GROQ_API_KEY")
        """
        if provider not in PROVIDERS:
            raise ValueError(f"unknown provider {provider!r}; known: {list(PROVIDERS)}")
        key = os.environ.get(api_key_env) if api_key_env else None
        return cls(model=model, base_url=PROVIDERS[provider], api_key=key, **kw)


class LLMClient:
    """Minimal chat client. `chat()` returns the assistant's text content."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config

    def chat(self, system: str, user: str, *, json_mode: bool = True) -> str:
        payload: dict = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if json_mode:
            # Honored by OpenAI/Groq/Ollama; harmlessly ignored elsewhere.
            payload["response_format"] = {"type": "json_object"}

        if self.config.min_interval > 0:
            with _PACE_LOCK:
                gap = self.config.min_interval - (time.time() - _LAST_CALL.get(self.config.base_url, 0.0))
                if gap > 0:
                    time.sleep(gap)
                _LAST_CALL[self.config.base_url] = time.time()

        req = urllib.request.Request(
            f"{self.config.base_url.rstrip('/')}/chat/completions",
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json",
                # Some hosted providers sit behind Cloudflare, which blocks the default
                # python-urllib user agent; a real one gets through.
                "User-Agent": "pokersim/1.0",
                **({"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}),
            },
            method="POST",
        )
        # Retry on rate limits / transient errors so a 429 doesn't turn into a fallback
        # action and quietly corrupt an evaluation.
        for attempt in range(4):
            last = attempt == 3
            try:
                with urllib.request.urlopen(req, timeout=self.config.timeout) as resp:
                    data = json.loads(resp.read().decode())
                break
            except urllib.error.HTTPError as e:
                if e.code in (429, 500, 502, 503, 504) and not last:
                    time.sleep(_retry_delay(e, attempt))
                    continue
                raise LLMError(f"{self.config.base_url} returned HTTP {e.code}: "
                               f"{e.read().decode()[:200]}") from e
            except (http.client.HTTPException, ValueError) as e:
                raise LLMError(f"{self.config.base_url} sent a broken response: {e}") from e
            except (TimeoutError, OSError) as e:
                # A slow model timing out mid-read is transient (and is not a
                # URLError); a refused connection is not, so it fails fast.
                reason = getattr(e, "reason", e)
                if isinstance(reason, TimeoutError) and not last:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise LLMError(
                    f"could not reach {self.config.base_url} "
                    f"(is Ollama running / is the API key set?): {e}"
                ) from e
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise LLMError(f"unexpected response shape: {data}") from e
        if content is not None and not isinstance(content, str):
            raise LLMError(f"unexpected response shape: {data}")
        return content or ""


def _retry_delay(err: urllib.error.HTTPError, attempt: int) -> float:
    """Back off as the provider asks (Retry-After seconds, capped), else 2s, 4s, 6s."""
    try:
        return min(30.0, max(0.0, float(err.headers.get("Retry-After", ""))))
    except (TypeError, ValueError, AttributeError):
        return 2.0 * (attempt + 1)
