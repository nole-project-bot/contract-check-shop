"""One small client for a chat model behind an OpenAI-compatible API.

Where the key and address come from (first match wins):
1. the Sim Hours sandbox: SIMHOURS_MODEL_OPENAI_BASE_URL + SIMHOURS_MODEL_API_KEY;
2. a Gemini key in .env (GEMINI_KEY / gemini_key), through Google's OpenAI-compatible endpoint;
3. OPENAI_API_KEY (+ optional OPENAI_BASE_URL).
The model name is HARNESS_MODEL (default depends on the provider).

The key is never logged or printed. Each call returns the parsed JSON and its token usage,
and adds the cost to a running total so ledger/RESULTS figures have a source.
Temperature is 0 so the same request gets the same decision (the consistency axis).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time

import httpx2 as httpx

log = logging.getLogger(__name__)

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai/"

# USD per million tokens (input, output). Rough list prices; unknown models count as 0
# and are reported as "price unknown" rather than invented.
PRICES = {"gemini-2.5-flash": (0.30, 2.50), "gemini-2.5-flash-lite": (0.10, 0.40),
          "gpt-4o-mini": (0.15, 0.60), "gpt-4.1-mini": (0.40, 1.60)}

TOTALS = {"calls": 0, "failed": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}


class ModelError(RuntimeError):
    pass


def settings() -> dict | None:
    """(base_url, key, model, provider) or None when no model is configured."""
    env = os.environ
    if env.get("SIMHOURS_MODEL_OPENAI_BASE_URL") and env.get("SIMHOURS_MODEL_API_KEY"):
        return {"base": env["SIMHOURS_MODEL_OPENAI_BASE_URL"], "key": env["SIMHOURS_MODEL_API_KEY"],
                "model": env.get("HARNESS_MODEL", "gpt-4o-mini"), "provider": "simhours"}
    gem = env.get("GEMINI_KEY") or env.get("gemini_key") or env.get("GEMINI_API_KEY")
    if gem:
        return {"base": GEMINI_BASE, "key": gem, "model": env.get("HARNESS_MODEL", "gemini-3.5-flash-lite"),
                "provider": "gemini"}
    if env.get("OPENAI_API_KEY"):
        return {"base": env.get("OPENAI_BASE_URL", "https://api.openai.com/v1/"), "key": env["OPENAI_API_KEY"],
                "model": env.get("HARNESS_MODEL", "gpt-4o-mini"), "provider": "openai"}
    return None


def available() -> bool:
    return settings() is not None


def _parse_json(text: str) -> dict:
    text = (text or "").strip()
    m = re.search(r"\{.*\}", text, re.S)          # tolerate ```json fences or chatter
    if not m:
        raise ModelError("model answer had no JSON object")
    return json.loads(m.group(0))


async def ask_json(system: str, user: str, max_tokens: int = 1200, timeout_s: float = 40.0) -> tuple[dict, dict]:
    """Send one chat turn, get back (parsed JSON object, usage dict). Retries twice on 429/5xx."""
    s = settings()
    if s is None:
        raise ModelError("no model configured")
    url = s["base"].rstrip("/") + "/chat/completions"
    body = {"model": s["model"], "temperature": 0, "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    headers = {"Authorization": f"Bearer {s['key']}", "Content-Type": "application/json"}
    last = None
    for attempt in range(3):
        t0 = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=timeout_s) as client:
                r = await client.post(url, headers=headers, json=body)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                last = f"HTTP {r.status_code}"
                await _sleep(1.5 * (attempt + 1))
                continue
            if r.status_code >= 400:
                raise ModelError(f"HTTP {r.status_code}: {r.text[:200]}")
            data = r.json()
            content = data["choices"][0]["message"]["content"]
            usage = data.get("usage") or {}
            u = {"model": s["model"], "provider": s["provider"],
                 "input_tokens": int(usage.get("prompt_tokens") or 0),
                 "output_tokens": int(usage.get("completion_tokens") or 0),
                 "seconds": round(time.monotonic() - t0, 3)}
            price = PRICES.get(s["model"])
            u["cost_usd"] = round((u["input_tokens"] * price[0] + u["output_tokens"] * price[1]) / 1e6, 6) \
                if price else 0.0
            u["price_known"] = price is not None
            TOTALS["calls"] += 1
            TOTALS["input_tokens"] += u["input_tokens"]
            TOTALS["output_tokens"] += u["output_tokens"]
            TOTALS["cost_usd"] += u["cost_usd"]
            return _parse_json(content), u
        except (httpx.HTTPError, KeyError, ValueError) as exc:
            last = type(exc).__name__
            if attempt < 2:
                await _sleep(1.5 * (attempt + 1))
                continue
    TOTALS["calls"] += 1
    TOTALS["failed"] += 1
    raise ModelError(f"model call failed ({last})")


async def _sleep(s: float) -> None:
    import asyncio
    await asyncio.sleep(s)
