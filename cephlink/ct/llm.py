"""Text-only access to a language model.

What may cross this boundary: two strings (instructions and a request). The interface has no parameter for
images, volumes or files, so patient data cannot be sent by accident; `check_outgoing` additionally rejects
text that looks like encoded binary or a dump of raw numbers. Every request is written to an audit log, and
replies are cached on disk so that a compiled program can be reproduced without calling the model again.

API keys are read from environment variables only and are never written anywhere.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

MAX_CHARS = 20000
MAX_NUMBERS = 400


class PayloadRejected(ValueError):
    """The text was refused before leaving the machine."""


class LLMError(RuntimeError):
    """The provider could not produce a usable reply."""


def check_outgoing(text):
    if not isinstance(text, str):
        raise PayloadRejected(f"only text may be sent, got {type(text).__name__}")
    if len(text) > MAX_CHARS:
        raise PayloadRejected(f"text is {len(text)} characters, limit is {MAX_CHARS}")
    if re.search(r"data:[\w.+-]+/[\w.+-]+;base64", text) or re.search(r"[A-Za-z0-9+/=]{200,}", text):
        raise PayloadRejected("text contains what looks like encoded binary data")
    n = len(re.findall(r"-?\d+(?:\.\d+)?", text))
    if n > MAX_NUMBERS:
        raise PayloadRejected(f"text contains {n} numbers, limit is {MAX_NUMBERS}; this looks like raw data")


class LLM:
    """Wraps a backend `complete(system, user) -> str` with the outgoing check, a disk cache and an audit log."""

    def __init__(self, complete, model, store=None):
        self.complete, self.model = complete, model
        self.store = Path(store) if store else None
        self.calls = 0  # requests that actually reached the backend

    def __call__(self, system, user):
        check_outgoing(system)
        check_outgoing(user)
        key = hashlib.sha256(json.dumps([self.model, system, user]).encode()).hexdigest()[:24]
        cached = self.store / "cache" / f"{key}.json" if self.store else None
        if cached and cached.exists():
            return json.loads(cached.read_text(encoding="utf-8"))["reply"]
        reply = self.complete(system, user)
        self.calls += 1
        if self.store:
            cached.parent.mkdir(parents=True, exist_ok=True)
            record = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "model": self.model, "key": key,
                      "system": system, "user": user, "reply": reply}
            cached.write_text(json.dumps(record, ensure_ascii=False, indent=1), encoding="utf-8")
            with open(self.store / "audit.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps({k: record[k] for k in ("time", "model", "key", "system", "user")}, ensure_ascii=False) + "\n")
        return reply


def anthropic_backend(model="claude-opus-5-5", effort="high", max_tokens=16000):
    """Claude through the official SDK. Credentials come from the environment (ANTHROPIC_API_KEY or a login profile)."""
    import anthropic

    client = anthropic.Anthropic()

    def complete(system, user):
        try:
            r = client.beta.messages.create(
                model=model, max_tokens=max_tokens, system=system,
                thinking={"type": "adaptive"}, output_config={"effort": effort},
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",  # a declined request is rerun on a fallback model
                messages=[{"role": "user", "content": user}],
            )
        except anthropic.AuthenticationError as e:
            raise LLMError("Anthropic credentials are missing or invalid") from e
        except anthropic.RateLimitError as e:
            raise LLMError("rate limited after the SDK's retries; try again later") from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"Anthropic API error {e.status_code}: {e.message}") from e
        except anthropic.APIConnectionError as e:
            raise LLMError("cannot reach the Anthropic API from this machine") from e
        if r.stop_reason in ("refusal", "max_tokens"):
            raise LLMError(f"no complete reply (stop_reason={r.stop_reason})")
        return "".join(b.text for b in r.content if b.type == "text")

    return complete


def _post_json(url, payload, key_env, timeout, retries):
    headers = {"Content-Type": "application/json"}
    if os.environ.get(key_env):
        headers["Authorization"] = "Bearer " + os.environ[key_env]
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, json.dumps(payload).encode(), headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code not in (408, 429) and e.code < 500 or attempt == retries:
                raise LLMError(f"{url} returned HTTP {e.code}: {e.read()[:300].decode(errors='replace')}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == retries:
                raise LLMError(f"cannot reach {url}: {e}") from e
        time.sleep(2 ** attempt)


def openai_compatible_backend(base_url, model, key_env="CEPH_LLM_API_KEY", timeout=300, retries=3):
    """Any provider or local server that speaks the chat-completions protocol (DeepSeek, Qwen, Zhipu, vLLM, Ollama ...)."""
    def complete(system, user):
        r = _post_json(base_url.rstrip("/") + "/chat/completions",
                       {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]},
                       key_env, timeout, retries)
        return r["choices"][0]["message"]["content"]

    return complete


def openai_responses_backend(base_url, model, key_env="CEPH_LLM_API_KEY", timeout=600, retries=3):
    """A provider that speaks the OpenAI Responses protocol (POST /responses)."""
    def complete(system, user):
        r = _post_json(base_url.rstrip("/") + "/responses", {"model": model, "instructions": system, "input": user},
                       key_env, timeout, retries)
        text = "".join(c.get("text", "") for item in r.get("output", []) if item.get("type") == "message"
                       for c in item.get("content", []) if c.get("type") == "output_text")
        if r.get("status") not in (None, "completed") or not text:
            raise LLMError(f"no complete reply (status={r.get('status')}, detail={r.get('incomplete_details') or r.get('error')})")
        return text

    return complete


def from_env(store=None):
    """Build the model named by CEPH_LLM_PROVIDER (anthropic | openai_compatible | openai_responses), CEPH_LLM_MODEL, CEPH_LLM_BASE_URL."""
    provider = os.environ.get("CEPH_LLM_PROVIDER", "")
    if provider == "anthropic":
        model = os.environ.get("CEPH_LLM_MODEL", "claude-opus-5-5")
        return LLM(anthropic_backend(model), model, store)
    backends = {"openai_compatible": openai_compatible_backend, "openai_responses": openai_responses_backend}
    if provider in backends:
        model, url = os.environ.get("CEPH_LLM_MODEL"), os.environ.get("CEPH_LLM_BASE_URL")
        if not model or not url:
            raise LLMError("set CEPH_LLM_MODEL and CEPH_LLM_BASE_URL (and CEPH_LLM_API_KEY if the server needs one)")
        return LLM(backends[provider](url, model), model, store)
    raise LLMError("set CEPH_LLM_PROVIDER to 'anthropic', 'openai_compatible' or 'openai_responses'")
