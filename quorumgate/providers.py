"""HTTP provider adapters. Both return (text, model). Raise ProviderError on
429/5xx/network errors so the cascade can fail over; 429 carries Retry-After."""
from __future__ import annotations

import json

import httpx

USER_AGENT = "quorumgate/0.1"


class ProviderError(Exception):
    def __init__(self, message: str, status: int | None = None, retry_after: str | None = None):
        super().__init__(message)
        self.status = status
        self.retry_after = retry_after


def _parse_retry_after(resp: httpx.Response) -> str | None:
    raw = resp.headers.get("retry-after")
    if raw:
        return raw.strip()
    raw = resp.headers.get("x-ratelimit-reset-requests")
    return raw.strip() if raw else None


def _message(resp: httpx.Response) -> str:
    body = resp.text[:200].replace("\n", " ")
    return f"HTTP {resp.status_code}: {body}"


def _extract_chat_text(content) -> str:
    if isinstance(content, list):
        return "".join(
            p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
        ).strip()
    return (content or "").strip()


def post_openai_chat(
    url: str,
    key: str,
    payload: dict,
    timeout: float = 60.0,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
) -> tuple[str, str]:
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
    }
    try:
        if client is not None:
            resp = client.post(url, json=payload, headers=headers, timeout=timeout)
        elif transport is not None:
            with httpx.Client(transport=transport, timeout=timeout) as c:
                resp = c.post(url, json=payload, headers=headers)
        else:
            resp = httpx.post(url, json=payload, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        raise ProviderError(f"network error: {e}") from e
    if resp.status_code == 429:
        raise ProviderError(_message(resp), status=429, retry_after=_parse_retry_after(resp))
    if resp.status_code >= 500:
        raise ProviderError(_message(resp), status=resp.status_code)
    if resp.status_code >= 400:
        # 4xx other than 429: config/auth problem — not worth failing over the same key,
        # but the cascade may still try another provider.
        raise ProviderError(_message(resp), status=resp.status_code)
    try:
        data = resp.json()
    except ValueError as e:
        raise ProviderError(f"invalid JSON in response: {e}", status=resp.status_code) from e
    if not isinstance(data, dict):
        raise ProviderError("non-object JSON in response", status=resp.status_code)
    choices = data.get("choices") or []
    if not choices:
        raise ProviderError("empty choices in response", status=resp.status_code)
    text = _extract_chat_text((choices[0].get("message") or {}).get("content"))
    model = str(data.get("model") or payload.get("model") or "")
    return text, model


def post_gemini_generate(
    base_url: str,
    key: str,
    model: str,
    payload: dict,
    timeout: float = 60.0,
    transport: httpx.BaseTransport | None = None,
    client: httpx.Client | None = None,
) -> tuple[str, str]:
    url = f"{base_url.rstrip('/')}/{model}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": key, "User-Agent": USER_AGENT}
    try:
        if client is not None:
            resp = client.post(url, json=payload, headers=headers, timeout=timeout)
        elif transport is not None:
            with httpx.Client(transport=transport, timeout=timeout) as c:
                resp = c.post(url, json=payload, headers=headers)
        else:
            resp = httpx.post(url, json=payload, headers=headers, timeout=timeout)
    except httpx.HTTPError as e:
        raise ProviderError(f"network error: {e}") from e
    if resp.status_code == 429:
        raise ProviderError(_message(resp), status=429, retry_after=_parse_retry_after(resp))
    if resp.status_code >= 400:
        raise ProviderError(_message(resp), status=resp.status_code)
    try:
        data = resp.json()
    except ValueError as e:
        raise ProviderError(f"invalid JSON in gemini response: {e}", status=resp.status_code) from e
    if not isinstance(data, dict):
        raise ProviderError("non-object JSON in gemini response", status=resp.status_code)
    try:
        parts = data["candidates"][0]["content"]["parts"]
        text = "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError):
        raise ProviderError(f"unexpected gemini response shape: {json.dumps(data)[:200]}")
    if not text:
        raise ProviderError("empty gemini response")
    return text, model
