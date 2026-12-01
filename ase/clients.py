"""Model clients for the two routes, using only the standard library.

Errors are sorted by what the runner should do: wait, retry, stop the group
(quota), or halt for a person to look.
"""

from __future__ import annotations

import http.client
import json
import os
import pathlib
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

QUOTA_WORDS = ("quota", "budget", "spend limit", "insufficient credit", "resource_exhausted")


class ModelError(Exception):
    pass


class InfraError(ModelError):
    """Retried up to the planned number of times."""


class RateLimited(ModelError):
    """Waited out. Waiting time is not part of a call's response time."""

    def __init__(self, message, retry_after=None, quota_hint=False):
        super().__init__(message)
        self.retry_after = retry_after
        self.quota_hint = quota_hint


class QuotaExhausted(ModelError):
    pass


class FatalModelError(ModelError):
    """Wrong setup (credentials, model id, context size). The run halts and can be resumed."""


@dataclass
class Reply:
    text: str
    input_tokens: int | None
    output_tokens: int | None
    latency_s: float
    finish_reason: str | None = None
    model_reported: str | None = None
    cached_input_tokens: int | None = None


def classify_http_error(status, body, retry_after=None):
    message = f"HTTP {status}: {body[:500]}"
    quota = any(word in body.lower() for word in QUOTA_WORDS)
    if status == 429:
        return RateLimited(message, retry_after, quota)
    if status in (402, 403) and quota:
        return QuotaExhausted(message)
    if status in (408, 409) or status >= 500:
        return InfraError(message)
    return FatalModelError(message)


def _seconds(value):
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return None


def http_json(url, payload=None, headers=None, timeout=300):
    """POST payload (or GET when it is None). Returns (object, seconds for this attempt)."""
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json", **(headers or {})})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
    except urllib.error.HTTPError as error:
        body = error.read().decode("utf-8", errors="replace")
        raise classify_http_error(error.code, body, _seconds(error.headers.get("Retry-After"))) from None
    except (OSError, http.client.HTTPException) as error:
        raise InfraError(f"{type(error).__name__}: {error}") from None
    elapsed = time.monotonic() - started
    try:
        return json.loads(raw), elapsed
    except json.JSONDecodeError:
        raise InfraError("the server reply is not JSON") from None


def read_env_file(path):
    values = {}
    for line in pathlib.Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip().removeprefix("export ")
        if "=" in line and not line.startswith("#"):
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip().strip("'\"")
    return values


def chat_url(base):
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith(("/openapi", "/v1")):
        return f"{base}/chat/completions"
    return f"{base}/openapi/chat/completions"


class ProxyClient:
    """OpenAI-style chat completions, as served by the Kaggle model proxy.

    Credentials come from MODEL_PROXY_URL and MODEL_PROXY_API_KEY. If
    MODEL_PROXY_ENV_FILE names a file, it is read on every call, so a refreshed
    short-lived key is picked up without restarting. They are never logged.
    """

    def __init__(self, model_id, options=None, timeout=300, env=None, transport=http_json):
        self.model_id = model_id
        self.options = dict(options or {})
        self.timeout = timeout
        self.env = os.environ if env is None else env
        self.transport = transport

    def _credentials(self):
        values = dict(self.env)
        if values.get("MODEL_PROXY_ENV_FILE"):
            values.update(read_env_file(values["MODEL_PROXY_ENV_FILE"]))
        url = values.get("MODEL_PROXY_CHAT_URL") or values.get("MODEL_PROXY_URL")
        key = values.get("MODEL_PROXY_API_KEY")
        if not url or not key:
            raise FatalModelError("set MODEL_PROXY_URL and MODEL_PROXY_API_KEY")
        return chat_url(url), key

    def complete(self, system, user, max_tokens, schema, seed=None):
        url, key = self._credentials()
        payload = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            self.options.get("max_tokens_field", "max_tokens"): max_tokens,
            "stream": False,
        }
        if self.options.get("temperature") is not None:
            payload["temperature"] = self.options["temperature"]
        if self.options.get("send_seed") and seed is not None:
            payload["seed"] = seed
        mode = self.options.get("response_format")
        if mode == "json_schema":
            payload["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "schema": schema, "strict": True}}
        elif mode == "json_object":
            payload["response_format"] = {"type": "json_object"}
        payload.update(self.options.get("extra_body") or {})
        body, elapsed = self.transport(url, payload, {"Authorization": f"Bearer {key}"}, self.timeout)
        try:
            choice = body["choices"][0]
            content = choice["message"].get("content")
        except (KeyError, IndexError, TypeError, AttributeError):
            raise InfraError("the server reply has no choices") from None
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        usage = body.get("usage") or {}
        prompt = usage.get("prompt_tokens")
        output = usage.get("completion_tokens")
        # Some providers leave thinking tokens out of completion_tokens but count them in the total.
        total = usage.get("total_tokens")
        if prompt is not None and output is not None and total is not None:
            output = max(output, total - prompt)
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
        return Reply(content or "", prompt, output, elapsed, choice.get("finish_reason"), body.get("model"), cached)


class OllamaClient:
    """Ollama /api/chat. A prompt that might not fit the context window is refused, never cut."""

    def __init__(self, model_id, num_ctx, count_tokens, options=None, timeout=300, host=None, transport=http_json):
        host = host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434"
        self.host = (host if "://" in host else f"http://{host}").rstrip("/")
        self.model_id = model_id
        self.num_ctx = num_ctx
        self.count_tokens = count_tokens
        self.options = dict(options or {})
        self.timeout = timeout
        self.transport = transport

    def complete(self, system, user, max_tokens, schema, seed=None):
        needed = self.count_tokens(system) + self.count_tokens(user) + 64 + max_tokens
        if needed > self.num_ctx:
            raise FatalModelError(f"prompt plus output may need {needed} tokens, the context window is {self.num_ctx}")
        options = {"num_ctx": self.num_ctx, "num_predict": max_tokens, "temperature": self.options.get("temperature", 0)}
        if seed is not None:
            options["seed"] = seed
        payload = {
            "model": self.model_id,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "truncate": False,
            "shift": False,
            "options": options,
        }
        if self.options.get("structured", True):
            payload["format"] = schema
        if self.options.get("think") is not None:
            payload["think"] = self.options["think"]
        body, elapsed = self.transport(f"{self.host}/api/chat", payload, None, self.timeout)
        try:
            content = body["message"]["content"]
        except (KeyError, TypeError):
            raise InfraError("the server reply has no message") from None
        prompt = body.get("prompt_eval_count")
        output = body.get("eval_count")
        if (prompt or 0) + (output or 0) >= self.num_ctx:
            raise FatalModelError("the context window filled up, so the prompt or reply may have been cut")
        # Loading the model into memory is not part of a question's response time.
        latency = max(0.0, elapsed - (body.get("load_duration") or 0) / 1e9)
        return Reply(content or "", prompt, output, latency, body.get("done_reason"), body.get("model"))

    def digest(self):
        body, _ = self.transport(f"{self.host}/api/tags", None, None, self.timeout)
        for model in body.get("models", []):
            if self.model_id in (model.get("name"), model.get("model")):
                return model.get("digest")
        return None


def make_client(model, config, counter):
    """model: one entry of config['models']."""
    if not model.get("id"):
        raise FatalModelError(f"{model.get('name')}: no model id in config/experiment.json")
    timeout = config["limits"]["request_timeout_s"]
    if model["route"] == "kaggle":
        return ProxyClient(model["id"], model.get("options"), timeout)
    if model["route"] == "ollama":
        return OllamaClient(model["id"], config["limits"]["local_num_ctx"], counter.count, model.get("options"), timeout)
    raise FatalModelError(f"unknown route {model['route']}")
