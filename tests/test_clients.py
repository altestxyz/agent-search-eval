import pytest

from ase import clients


@pytest.mark.parametrize(
    "status,body,expected",
    [
        (429, "slow down", clients.RateLimited),
        (403, "Daily quota exceeded", clients.QuotaExhausted),
        (402, "budget exhausted", clients.QuotaExhausted),
        (403, "forbidden", clients.FatalModelError),
        (401, "token expired", clients.FatalModelError),
        (404, "no such model", clients.FatalModelError),
        (503, "busy", clients.InfraError),
        (408, "timeout", clients.InfraError),
    ],
)
def test_http_errors_are_sorted(status, body, expected):
    assert type(clients.classify_http_error(status, body)) is expected


def test_a_rate_limit_that_mentions_quota_is_waited_out_first():
    error = clients.classify_http_error(429, "check quota", 3.0)
    assert isinstance(error, clients.RateLimited) and error.quota_hint and error.retry_after == 3.0


@pytest.mark.parametrize(
    "base",
    ["https://x/models", "https://x/models/openapi", "https://x/models/openapi/", "https://x/models/openapi/chat/completions"],
)
def test_chat_url(base):
    assert clients.chat_url(base) == "https://x/models/openapi/chat/completions"


def test_proxy_client_sends_the_limit_and_counts_thinking_tokens(tmp_path):
    seen = {}

    def transport(url, payload, headers, timeout):
        seen.update(url=url, payload=payload, headers=headers)
        usage = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 40}
        return {"choices": [{"message": {"content": None}, "finish_reason": "length"}], "usage": usage}, 1.5

    env_file = tmp_path / ".env"
    env_file.write_text("export MODEL_PROXY_API_KEY='first'\nMODEL_PROXY_URL=https://x/models/openapi\n")
    client = clients.ProxyClient("vendor/model", env={"MODEL_PROXY_ENV_FILE": str(env_file)}, transport=transport)
    reply = client.complete("s", "u", 100, {}, seed=1)
    assert (reply.text, reply.input_tokens, reply.output_tokens, reply.latency_s) == ("", 10, 30, 1.5)
    assert seen["payload"]["max_tokens"] == 100 and "temperature" not in seen["payload"] and "seed" not in seen["payload"]
    env_file.write_text("MODEL_PROXY_API_KEY=second\nMODEL_PROXY_URL=https://x/models/openapi\n")
    client.complete("s", "u", 100, {})
    assert seen["headers"]["Authorization"] == "Bearer second"


def test_proxy_client_needs_credentials():
    with pytest.raises(clients.FatalModelError):
        clients.ProxyClient("m", env={}).complete("s", "u", 1, {})


def _ollama(body, num_ctx=1000):
    seen = {}

    def transport(url, payload, headers, timeout):
        seen.update(url=url, payload=payload)
        return body, 5.0

    return clients.OllamaClient("m", num_ctx, len, host="0.0.0.0:1", transport=transport), seen


def test_ollama_refuses_a_prompt_that_might_not_fit():
    client, seen = _ollama({}, num_ctx=200)
    with pytest.raises(clients.FatalModelError):
        client.complete("s" * 50, "u" * 100, 50, {})
    assert not seen


def test_ollama_turns_off_truncation_and_excludes_model_loading_time():
    body = {"message": {"content": "{}"}, "prompt_eval_count": 12, "eval_count": 3, "load_duration": 4_000_000_000}
    client, seen = _ollama(body)
    reply = client.complete("s", "u", 50, {"type": "object"}, seed=7)
    assert seen["url"] == "http://0.0.0.0:1/api/chat"
    assert seen["payload"]["truncate"] is False and seen["payload"]["shift"] is False
    assert seen["payload"]["options"] == {"num_ctx": 1000, "num_predict": 50, "temperature": 0, "seed": 7}
    assert (reply.input_tokens, reply.output_tokens, reply.latency_s) == (12, 3, 1.0)


def test_ollama_halts_when_the_window_filled_up():
    client, _ = _ollama({"message": {"content": "x"}, "prompt_eval_count": 990, "eval_count": 10})
    with pytest.raises(clients.FatalModelError):
        client.complete("s", "u", 50, {})
