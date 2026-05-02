from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv
from openai import APIError, OpenAI, RateLimitError

load_dotenv()

CACHE_DIR = Path(__file__).resolve().parent / "cache"
CACHE_DIR.mkdir(exist_ok=True)

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


def _client() -> OpenAI:
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Put it in finalproj/.env "
            "(see .env.example)."
        )
    return OpenAI(
        api_key=key,
        base_url=OPENROUTER_BASE_URL,
        default_headers={
            "HTTP-Referer": "https://localhost/icl-eval",
            "X-Title": "mind2web-icl-eval",
        },
    )


def _cache_key(model: str, messages: list[dict], temperature: float,
               max_tokens: int) -> str:
    h = hashlib.sha256()
    h.update(model.encode())
    h.update(f"{temperature}|{max_tokens}".encode())
    h.update(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode())
    return h.hexdigest()


def _cache_path(key: str) -> Path:
    return CACHE_DIR / f"{key}.json"


def _rate_limit_wait(err: RateLimitError, fallback: float) -> float:
    # OR sometimes hides the reset epoch in headers.metadata, sometimes nope
    try:
        body = getattr(err, "body", None) or {}
        headers = body.get("error", {}).get("metadata", {}).get("headers", {})
        reset_ms = int(headers.get("X-RateLimit-Reset", 0))
        if reset_ms:
            now_ms = int(time.time() * 1000)
            wait = (reset_ms - now_ms) / 1000 + 1.0
            return max(2.0, min(90.0, wait))
    except (AttributeError, KeyError, TypeError, ValueError):
        pass
    return min(60.0, fallback)


def call_model(
    model: str,
    messages: list[dict],
    temperature: float = 0.0,
    max_tokens: int = 2048,
    max_retries: int = 8,
) -> dict:
    key = _cache_key(model, messages, temperature, max_tokens)
    path = _cache_path(key)
    if path.exists():
        # print(f"cache hit: {path.name}")
        data = json.loads(path.read_text())
        data["cached"] = True
        return data

    # print(json.dumps(messages, indent=2)[:2000])
    client = _client()
    delay = 2.0
    last_err: Exception | None = None
    for attempt in range(max_retries):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            text = resp.choices[0].message.content or ""
            usage = resp.usage.model_dump() if resp.usage else {}
            data = {"text": text, "usage": usage, "model": model, "cached": False}
            # import pdb; pdb.set_trace()
            path.write_text(json.dumps(data, ensure_ascii=False))
            return data
        except RateLimitError as e:
            last_err = e
            wait = _rate_limit_wait(e, fallback=delay)
            time.sleep(wait)
            delay = min(delay * 2, 90.0)
        except APIError as e:
            last_err = e
            # 5xx = their problem, retry. anything else, bail out.
            if getattr(e, "status_code", 0) >= 500:
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
            else:
                raise
    raise RuntimeError(f"OpenRouter call failed after {max_retries} retries: {last_err}")
