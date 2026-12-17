"""API providers: OpenRouter and Google AI Studio (the Gemini API).

Claude and Codex run through a local CLI on a subscription. These two run
over plain HTTPS with an API key you put in ``.env``, and are billed per token
by the provider:

    brain:
      provider: openrouter        # or: gemini
      model: vendor/model-name    # OpenRouter needs one; Gemini has a default

Every call is a single text-in, text-out request. No tools, no function
calling, no browsing and no code execution are ever offered to the model, so
text from a prospect's website or an email reply can't make it act. A failing
provider never falls back to another one.

Keys are read from the environment (``.env`` is loaded) at call time and are
never logged, never put in a URL and never included in an error message.
"""

from __future__ import annotations

import hashlib
import logging
import os
import time
from dataclasses import dataclass, field
from urllib.parse import quote

import httpx

logger = logging.getLogger("sellbird.apillm")

OPENROUTER = "openrouter"
GEMINI = "gemini"
API_PROVIDERS = (OPENROUTER, GEMINI)

# Seconds. Connecting is quick or never; the read timeout is the caller's.
CONNECT_TIMEOUT = 10.0
CHECK_TIMEOUT = 15.0
# A Retry-After longer than this is not waited out inside one call.
MAX_RETRY_AFTER = 60.0
QUOTA_CACHE_TTL = 300.0
QUOTA_FAIL_TTL = 60.0


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    label: str
    key_envs: tuple[str, ...]
    base_url: str
    default_model: str  # "" = the operator must choose one
    key_url: str


SPECS: dict[str, ProviderSpec] = {
    OPENROUTER: ProviderSpec(
        name=OPENROUTER,
        label="OpenRouter",
        key_envs=("OPENROUTER_API_KEY",),
        base_url="https://openrouter.ai/api/v1",
        default_model="",
        key_url="https://openrouter.ai/keys",
    ),
    GEMINI: ProviderSpec(
        name=GEMINI,
        label="Google AI Studio",
        key_envs=("GEMINI_API_KEY", "GOOGLE_API_KEY"),
        base_url="https://generativelanguage.googleapis.com/v1beta",
        # An alias Google keeps pointed at its current Flash model, so a
        # blank model keeps working as model names are retired.
        default_model="gemini-flash-latest",
        key_url="https://aistudio.google.com/apikey",
    ),
}


class ApiError(Exception):
    """A failed API call. The message never contains the API key.

    ``kind``: ``setup`` (no key, no model, unknown model) and ``auth`` (key
    refused) repeat on every call until the operator acts; ``usage_limit``
    means out of credit or over the daily quota; ``transient`` is worth
    retrying; ``request`` means this one prompt was refused (blocked,
    malformed) and says nothing about the provider's health.
    """

    def __init__(self, message: str, kind: str = "transient", retryable: bool = False,
                 retry_after: float | None = None):
        super().__init__(message)
        self.kind = kind
        self.retryable = retryable
        self.retry_after = retry_after


@dataclass
class ApiResult:
    text: str
    model: str = ""
    duration_ms: int = 0
    request_id: str = ""
    usage: dict = field(default_factory=dict)


def spec_for(provider: str) -> ProviderSpec:
    try:
        return SPECS[provider]
    except KeyError:
        raise ValueError(f"not an API provider: {provider!r}") from None


def default_model(provider: str) -> str:
    return spec_for(provider).default_model


def api_key_for(provider: str) -> str:
    """The configured key for this provider ("" if none)."""
    try:
        from dotenv import load_dotenv
        load_dotenv()  # never overrides a variable that is already set
    except Exception:  # pragma: no cover - python-dotenv is a dependency
        pass
    for name in spec_for(provider).key_envs:
        value = os.environ.get(name, "").strip()
        if value:
            return value
    return ""


def _num(value, default=0):
    try:
        return type(default)(value or default)
    except (TypeError, ValueError):
        return default


class ApiClient:
    """One provider, one model. Stateless apart from a check cache."""

    def __init__(self, provider: str, model: str = "", *,
                 http_transport: httpx.AsyncBaseTransport | None = None):
        self.spec = spec_for(provider)
        self.provider = provider
        self.model = (model or "").strip()
        # Tests (and anything needing a proxy) can supply the HTTP transport.
        self._http_transport = http_transport
        self._checked_ok_at = 0.0

    # ── configuration ──

    @property
    def model_id(self) -> str:
        model = self.model or self.spec.default_model
        if self.provider == GEMINI and model.startswith("models/"):
            model = model[len("models/"):]
        return model

    def api_key(self) -> str:
        return api_key_for(self.provider)

    def check_config(self) -> str:
        """Raise ApiError(setup) when there is no key or no model."""
        if not self.api_key():
            env = " or ".join(self.spec.key_envs)
            raise ApiError(
                f"No {self.spec.label} API key. Put {env}=... in your .env file "
                f"(create a key at {self.spec.key_url}), then restart Sellbird.",
                kind="setup")
        if not self.model_id:
            raise ApiError(
                f"{self.spec.label} needs a model. Set brain.model in sellbird.yaml "
                "to one from openrouter.ai/models, in the form vendor/model-name.",
                kind="setup")
        return self.model_id

    def fingerprint(self) -> tuple:
        """Changes when the key or model does, so a paused client is re-checked
        the moment the operator fixes it. Holds a hash, never the key."""
        key = self.api_key()
        digest = hashlib.sha256(key.encode()).hexdigest()[:12] if key else ""
        return (self.provider, digest, self.model_id)

    # ── HTTP ──

    def _client(self, timeout: float) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=CONNECT_TIMEOUT),
            transport=self._http_transport,
            follow_redirects=False,
        )

    def _headers(self, key: str) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.provider == OPENROUTER:
            headers["Authorization"] = f"Bearer {key}"
            headers["X-Title"] = "Sellbird"
        else:
            # In a header, not the URL: URLs end up in logs and tracebacks.
            headers["x-goog-api-key"] = key
        return headers

    def _scrub(self, text: str, key: str) -> str:
        text = str(text or "")
        if key:
            text = text.replace(key, "[key]")
        return " ".join(text.split())[:240]

    async def _request(self, method: str, url: str, *, key: str, timeout: float,
                       json_body: dict | None = None) -> dict:
        """One HTTP call → the decoded JSON body, or ApiError."""
        try:
            async with self._client(timeout) as http:
                response = await http.request(
                    method, url, headers=self._headers(key), json=json_body)
        except httpx.TimeoutException:
            raise ApiError(f"{self.spec.label} did not answer in time.",
                           kind="transient", retryable=True) from None
        except httpx.HTTPError as e:
            # The type only: a message could echo the URL or headers.
            raise ApiError(f"Could not reach {self.spec.label} ({type(e).__name__}).",
                           kind="transient", retryable=True) from None

        try:
            body = response.json()
        except ValueError:
            body = None

        if response.status_code >= 400:
            raise self._error_for(response.status_code, body, response.text, key,
                                  response.headers.get("retry-after"))
        if not isinstance(body, dict):
            raise ApiError(f"{self.spec.label} sent a reply Sellbird could not read.",
                           kind="transient", retryable=True)
        # OpenRouter reports some upstream failures inside a 200.
        err = body.get("error")
        if isinstance(err, dict) and "choices" not in body:
            code = err.get("code")
            status = code if isinstance(code, int) else 502
            raise self._error_for(status, body, "", key, None)
        return body

    def _error_for(self, status: int, body, raw: str, key: str,
                   retry_after_header) -> ApiError:
        message, reason = "", ""
        if isinstance(body, dict):
            err = body.get("error")
            if isinstance(err, dict):
                message = str(err.get("message") or "")
                reason = " ".join(
                    str(x) for x in (err.get("status"), err.get("code"))
                    if isinstance(x, str))
                for detail in err.get("details") or []:
                    if isinstance(detail, dict) and isinstance(detail.get("reason"), str):
                        reason += " " + detail["reason"]
            elif isinstance(err, str):
                message = err
        message = self._scrub(message or raw, key)
        lowered = f"{message} {reason}".lower()
        label = self.spec.label
        suffix = f": {message}" if message else ""

        retry_after = None
        if retry_after_header:
            try:
                retry_after = min(float(retry_after_header), MAX_RETRY_AFTER)
            except ValueError:
                retry_after = None

        if status in (401, 403) or "api_key_invalid" in lowered or "api key not valid" in lowered:
            return ApiError(f"{label} refused the API key (HTTP {status}){suffix}", kind="auth")
        if status == 402:
            return ApiError(f"{label} says the account is out of credit{suffix}",
                            kind="usage_limit")
        if status == 404:
            return ApiError(
                f"{label} has no model '{self.model_id}' (HTTP 404){suffix}", kind="setup")
        if status == 429:
            if "perday" in lowered.replace(" ", "").replace("_", "") or "per day" in lowered \
                    or "daily" in lowered:
                return ApiError(f"{label} daily quota reached{suffix}", kind="usage_limit")
            return ApiError(f"{label} is rate limiting Sellbird{suffix}",
                            kind="transient", retryable=True, retry_after=retry_after)
        if status in (408, 409, 425) or status >= 500:
            return ApiError(f"{label} had a temporary problem (HTTP {status}){suffix}",
                            kind="transient", retryable=True, retry_after=retry_after)
        return ApiError(f"{label} refused the request (HTTP {status}){suffix}", kind="request")

    # ── calls ──

    async def run(self, prompt: str, timeout: float) -> ApiResult:
        """One text-in, text-out call. Raises ApiError."""
        model = self.check_config()
        key = self.api_key()
        started = time.monotonic()
        if self.provider == OPENROUTER:
            body = await self._request(
                "POST", f"{self.spec.base_url}/chat/completions", key=key, timeout=timeout,
                json_body={
                    "model": model,
                    "messages": [{"role": "user", "content": prompt}],
                    "stream": False,
                    "usage": {"include": True},
                })
            result = self._parse_openrouter(body)
        else:
            body = await self._request(
                "POST",
                f"{self.spec.base_url}/models/{quote(model, safe='')}:generateContent",
                key=key, timeout=timeout,
                json_body={"contents": [{"role": "user", "parts": [{"text": prompt}]}]})
            result = self._parse_gemini(body, model)
        result.duration_ms = int((time.monotonic() - started) * 1000)
        return result

    def _parse_openrouter(self, body: dict) -> ApiResult:
        choices = body.get("choices")
        message = choices[0].get("message") if isinstance(choices, list) and choices \
            and isinstance(choices[0], dict) else None
        content = message.get("content") if isinstance(message, dict) else ""
        if isinstance(content, list):  # content parts
            content = "".join(
                p.get("text", "") for p in content if isinstance(p, dict))
        usage = body.get("usage") if isinstance(body.get("usage"), dict) else {}
        details = usage.get("prompt_tokens_details")
        cached = _num(details.get("cached_tokens")) if isinstance(details, dict) else 0
        return ApiResult(
            text=str(content or "").strip(),
            model=str(body.get("model") or self.model_id),
            request_id=str(body.get("id") or ""),
            usage={
                "input_tokens": _num(usage.get("prompt_tokens")),
                "output_tokens": _num(usage.get("completion_tokens")),
                "cache_read_tokens": cached,
                "cost_usd": _num(usage.get("cost"), 0.0),
            },
        )

    def _parse_gemini(self, body: dict, model: str) -> ApiResult:
        feedback = body.get("promptFeedback")
        if isinstance(feedback, dict) and feedback.get("blockReason"):
            raise ApiError(
                f"{self.spec.label} blocked this prompt ({feedback['blockReason']}).",
                kind="request")
        text = ""
        candidates = body.get("candidates")
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content")
            parts = content.get("parts") if isinstance(content, dict) else None
            if isinstance(parts, list):
                # Skip "thought" parts: they are the model's notes, not its answer.
                text = "".join(
                    p.get("text", "") for p in parts
                    if isinstance(p, dict) and not p.get("thought"))
        usage = body.get("usageMetadata") if isinstance(body.get("usageMetadata"), dict) else {}
        return ApiResult(
            text=text.strip(),
            model=str(body.get("modelVersion") or model),
            request_id=str(body.get("responseId") or ""),
            usage={
                "input_tokens": _num(usage.get("promptTokenCount")),
                "output_tokens": _num(usage.get("candidatesTokenCount"))
                + _num(usage.get("thoughtsTokenCount")),
                "cache_read_tokens": _num(usage.get("cachedContentTokenCount")),
                "cost_usd": 0.0,  # the Gemini API reports tokens, not money
            },
        )

    async def check(self) -> None:
        """Validate the key (and that a model is chosen) with a request that
        spends nothing and sends no prompt. Raises ApiError."""
        self.check_config()
        key = self.api_key()
        if self.provider == OPENROUTER:
            await self._request("GET", f"{self.spec.base_url}/key", key=key,
                                timeout=CHECK_TIMEOUT)
        else:
            # Validates the key only; a wrong model name is reported (as a
            # setup problem) by the first real call.
            await self._request("GET", f"{self.spec.base_url}/models?pageSize=1",
                                key=key, timeout=CHECK_TIMEOUT)
        self._checked_ok_at = time.monotonic()

    def checked_recently(self, seconds: float) -> bool:
        return self._checked_ok_at > 0 and time.monotonic() - self._checked_ok_at < seconds


class ApiQuotaClient:
    """Credit gauge for the dashboard and the budget gate.

    OpenRouter reports a key's spend against the credit limit set on it, so
    that is shown (and Sellbird stops at ``usage.max_daily_claude_percent`` of
    it). The Gemini API has no gauge Sellbird can read, so it returns None
    and budgets count Sellbird's own calls instead.
    """

    def __init__(self, client: ApiClient):
        self.client = client
        self._cache: dict | None = None
        self._cached_at = 0.0
        self._cache_ttl = QUOTA_CACHE_TTL

    def invalidate(self) -> None:
        self._cached_at = 0.0

    async def get_utilization(self) -> dict | None:
        if self.client.provider != OPENROUTER:
            return None
        if time.monotonic() - self._cached_at < self._cache_ttl:
            return self._cache
        windows = None
        try:
            key = self.client.api_key()
            if key:
                body = await self.client._request(
                    "GET", f"{self.client.spec.base_url}/key", key=key,
                    timeout=CHECK_TIMEOUT)
                data = body.get("data") if isinstance(body.get("data"), dict) else {}
                limit, used = data.get("limit"), data.get("usage")
                if isinstance(limit, (int, float)) and limit > 0 \
                        and isinstance(used, (int, float)):
                    window = {"utilization": round(100.0 * used / limit, 1)}
                    reset = data.get("limit_reset")
                    if isinstance(reset, str) and reset:
                        window["resets_at"] = reset
                    windows = {"credits": window}
        except Exception as e:
            logger.debug(f"OpenRouter credit lookup failed: {type(e).__name__}")
        self._cache = windows
        self._cached_at = time.monotonic()
        self._cache_ttl = QUOTA_CACHE_TTL if windows else QUOTA_FAIL_TTL
        return windows
