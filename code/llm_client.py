"""Zero-dependency OpenAI-compatible REST client using Python's standard library."""

from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


class RateLimiter:
    """Simple interval-based rate limiter supporting requests-per-minute pacing."""

    def __init__(self, rpm: float) -> None:
        self.min_interval = (60.0 / rpm) if rpm and rpm > 0 else 0.0
        self._last_call = 0.0

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        now = time.monotonic()
        elapsed = now - self._last_call
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_call = time.monotonic()


def encode_image_data_url(image_path: Path) -> str | None:
    """Encode a local .jpg/.png image as a base64 data URI for multimodal chat input."""
    if not image_path.exists() or not image_path.is_file():
        return None
    ext = image_path.suffix.lower()
    mime = {
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".png": "image/png",
        ".webp": "image/webp",
    }.get(ext)
    if not mime:
        return None
    raw = image_path.read_bytes()
    b64 = base64.b64encode(raw).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _resolve_endpoint(base_url: str) -> str:
    clean = base_url.strip().rstrip("/")
    if clean.endswith("/chat/completions"):
        return clean
    return f"{clean}/chat/completions"


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    return s


class LLMClient:
    """Stdlib HTTP client for Gemini's OpenAI-compatible chat completions endpoint."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        model: str | None = None,
        rpm: float = 30.0,
        timeout_sec: int = 90,
        max_retries: int = 4,
    ) -> None:
        self.base_url = base_url or os.environ.get("LLM_BASE_URL", "")
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")
        self.model = model or os.environ.get("LLM_MODEL", "gemini-4-hydrogen")
        self.endpoint = _resolve_endpoint(self.base_url) if self.base_url else ""
        self.limiter = RateLimiter(rpm)
        self.timeout_sec = timeout_sec
        self.max_retries = max_retries

    def is_configured(self) -> bool:
        return bool(self.endpoint and self.api_key and self.model)

    def chat_json(
        self,
        system_prompt: str,
        user_text: str,
        image_paths: list[Path] | None = None,
    ) -> dict[str, Any]:
        """Execute a single structured JSON completion call with retries and token tracking."""
        if not self.is_configured():
            return {
                "ok": False,
                "error": "LLM client not configured (missing LLM_BASE_URL, LLM_API_KEY, or LLM_MODEL).",
                "data": None,
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "latency_ms": 0,
            }

        text_only_model = self.model == "openai/gpt-oss-120b"
        if text_only_model:
            effective_images: list[Path] = []
        elif self.model == "qwen/qwen3.8-27b":
            effective_images = (image_paths or [])[:2]
        else:
            effective_images = list(image_paths or [])

        def build_user_content(paths: list[Path]) -> Any:
            attached: list[str] = []
            parts: list[dict[str, Any]] = [{"type": "text", "text": user_text}]
            for p in paths:
                data_url = encode_image_data_url(p)
                if data_url:
                    parts.append({"type": "image_url", "image_url": {"url": data_url}})
                    attached.append(p.name)
            return (parts if len(parts) > 1 else user_text), attached

        user_content, attached_images = build_user_content(effective_images)

        # Note: Do NOT pass temperature or top_p in Gemini payload per configuration rules.
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
        }
        if self.model == "qwen/qwen3.8-27b":
            payload["reasoning_effort"] = "low"
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_err = ""
        t0 = time.monotonic()
        for attempt in range(self.max_retries + 1):
            self.limiter.wait()
            req = urllib.request.Request(
                self.endpoint,
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) OrchestrateAgent/1.0",
                    "Accept": "application/json",
                },
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
                    raw = resp.read().decode("utf-8")
                parsed = json.loads(raw)
                choice_msg = parsed["choices"][0]["message"]["content"]
                clean_json_str = _strip_json_fences(choice_msg)
                data = json.loads(clean_json_str)
                usage = parsed.get("usage") or {}
                latency_ms = int((time.monotonic() - t0) * 1000)
                return {
                    "ok": True,
                    "error": None,
                    "data": data,
                    "usage": {
                        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
                        "completion_tokens": int(usage.get("completion_tokens") or 0),
                        "total_tokens": int(usage.get("total_tokens") or 0),
                    },
                    "latency_ms": latency_ms,
                    "attached_images": attached_images,
                }
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")[:400]
                except Exception:
                    pass
                last_err = f"HTTP {exc.code}: {err_body}"
                if effective_images and exc.code in (400, 413, 422):
                    effective_images = []
                    attached_images = []
                    user_content = user_text
                    payload["messages"][1]["content"] = user_text
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    last_err = f"{last_err}; retried text-only"
                    continue
                if exc.code in (403, 429, 500, 502, 503, 504) and attempt < self.max_retries:
                    backoff = min(30.0, 2.0 * (2 ** attempt))
                    time.sleep(backoff)
                    continue
                break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as exc:
                last_err = f"{type(exc).__name__}: {exc}"
                if attempt < self.max_retries:
                    backoff = min(20.0, 1.5 * (2 ** attempt))
                    time.sleep(backoff)
                    continue
                break

        latency_ms = int((time.monotonic() - t0) * 1000)
        return {
            "ok": False,
            "error": last_err,
            "data": None,
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "latency_ms": latency_ms,
            "attached_images": attached_images,
        }
