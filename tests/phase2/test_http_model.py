"""Real adapter contract tested through in-memory HTTP, never real model evidence."""

import json

import httpx
import pytest
from pydantic import ValidationError

from quakecoord.agents.http_model import HTTPChatModel
from quakecoord.agents.llm_config import LLMSettings, MissingModelConfiguration
from quakecoord.agents.model import ModelError
from quakecoord.evaluation.metrics import usage_totals


def settings(**overrides) -> LLMSettings:
    return LLMSettings(
        base_url="https://example.invalid/v1",
        model="test-model",
        api_key="test-secret",
        **overrides,
    )


def response_body() -> dict:
    return {
        "model": "test-model-snapshot",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call1",
                            "type": "function",
                            "function": {"name": "get_incidents", "arguments": "{}"},
                        }
                    ],
                }
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 2},
        },
    }


def test_request_contract_metadata_and_usage() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://example.invalid/v1/chat/completions"
        assert request.headers["Authorization"] == "Bearer test-secret"
        body = json.loads(request.content)
        assert body["model"] == "test-model"
        assert body["max_tokens"] == 2048
        assert "temperature" not in body
        return httpx.Response(200, json=response_body())

    client = HTTPChatModel(settings(), transport=httpx.MockTransport(handler))
    reply = client.complete([{"role": "user", "content": "test"}], [])
    assert reply.tool_calls[0].function.name == "get_incidents"
    assert client.receipts[0].input_tokens == 12
    assert client.receipts[0].output_tokens == 7
    assert client.receipts[0].cached_tokens == 2
    assert "test-secret" not in json.dumps(client.metadata())
    assert "test-secret" not in repr(client.settings)
    assert client.model_kind == "mock"
    assert usage_totals(client.receipts, client.model_kind)["total_tokens"] is None
    client.close()


def test_transient_retry_tracks_every_attempt(monkeypatch) -> None:
    monkeypatch.setattr("quakecoord.agents.http_model.time.sleep", lambda _: None)
    statuses = iter([429, 200])
    client = HTTPChatModel(
        settings(),
        transport=httpx.MockTransport(
            lambda request: httpx.Response(next(statuses), json=response_body())
        ),
    )
    client.complete([], [])
    assert [r.status for r in client.receipts] == ["http_429", "success"]
    totals = usage_totals(client.receipts, "live_llm")
    assert totals["model_calls"] == 2
    assert totals["input_tokens"] is None  # cannot pretend retry incurred no usage
    assert totals["reported_input_tokens"] == 12
    client.close()


def test_timeout_retry_and_budget(monkeypatch) -> None:
    monkeypatch.setattr("quakecoord.agents.http_model.time.sleep", lambda _: None)

    def timeout(request):
        raise httpx.ReadTimeout("not recorded", request=request)

    client = HTTPChatModel(settings(max_model_calls=2), transport=httpx.MockTransport(timeout))
    with pytest.raises(ModelError, match="transport"):
        client.complete([], [])
    assert len(client.receipts) == 2
    with pytest.raises(ModelError, match="budget"):
        client.complete([], [])
    client.close()


@pytest.mark.parametrize(
    "status,body",
    [
        (401, {"secret": "do not log"}),
        (200, []),
        (200, {"choices": []}),
        (200, {"choices": [{"message": {"tool_calls": [{"id": "bad"}]}}]}),
    ],
)
def test_invalid_response_does_not_leak_or_crash_protocol(status: int, body) -> None:
    client = HTTPChatModel(
        settings(max_retries=0),
        transport=httpx.MockTransport(lambda _: httpx.Response(status, json=body)),
    )
    with pytest.raises(ModelError) as error:
        client.complete([], [])
    assert "do not log" not in str(error.value)
    assert len(client.receipts) == 1
    client.close()


def test_missing_usage_is_unknown() -> None:
    body = response_body()
    body.pop("usage")
    client = HTTPChatModel(
        settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    )
    client.complete([], [])
    assert usage_totals(client.receipts, "live_llm")["total_tokens"] is None
    client.close()


def test_config_explicit_and_redacted() -> None:
    with pytest.raises(MissingModelConfiguration):
        LLMSettings.from_env({})
    cfg = LLMSettings.from_env(
        {
            "QUAKECOORD_LLM_BASE_URL": "https://example.invalid/v1",
            "QUAKECOORD_LLM_MODEL": "m",
            "QUAKECOORD_LLM_API_KEY": "secret",
        }
    )
    assert "secret" not in cfg.model_dump_json()
    with pytest.raises(ValidationError):
        LLMSettings(base_url="https://example.invalid/?key=secret", model="m", api_key="secret")


def test_bailian_reuses_dashscope_only_with_explicit_provider() -> None:
    env = {"DASHSCOPE_API_KEY": "test-key"}
    with pytest.raises(MissingModelConfiguration):
        LLMSettings.from_env(env)
    env["QUAKECOORD_LLM_PROVIDER"] = "bailian"
    cfg = LLMSettings.from_env(env)
    assert cfg.model == "qwen3.7-flash-2026-07-15"
    assert cfg.base_url == "https://dashscope.aliyuncs.com/compatible-mode/v1"
    assert cfg.enable_thinking is False
    assert "test-key" not in cfg.model_dump_json()

    def handler(request):
        body = json.loads(request.content)
        assert body["enable_thinking"] is False
        assert body["stream"] is False
        return httpx.Response(200, json=response_body())

    client = HTTPChatModel(cfg, transport=httpx.MockTransport(handler))
    client.complete([], [])
    client.close()
    env.update(
        {
            "DASHSCOPE_BASE_URL": "https://example.invalid/regional/v1",
            "QUAKECOORD_LLM_MODEL": "explicit-snapshot",
            "QUAKECOORD_LLM_API_KEY": "override-key",
        }
    )
    cfg = LLMSettings.from_env(env)
    assert cfg.base_url == "https://example.invalid/regional/v1"
    assert cfg.model == "explicit-snapshot"
    assert cfg.api_key.get_secret_value() == "override-key"


def test_bailian_indexed_response_and_followup_are_compatible() -> None:
    from quakecoord.agents.probe import check_tool_call

    body = response_body()
    body["choices"][0]["message"]["tool_calls"][0]["index"] = 0
    requests = []

    def handler(request):
        requests.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    client = HTTPChatModel(settings(), transport=httpx.MockTransport(handler))
    check_tool_call(client)
    reply = client.complete([], [])
    assert reply.tool_calls[0].index == 0
    client.complete(
        [reply.message(), {"role": "tool", "tool_call_id": "call1", "content": "{}"}], []
    )
    assert requests[-1]["messages"][0]["tool_calls"][0]["index"] == 0
    assert all(receipt.status == "success" for receipt in client.receipts)
    client.close()


@pytest.mark.parametrize("index", [-1, "0", True])
def test_invalid_tool_index_still_rejected(index) -> None:
    body = response_body()
    body["choices"][0]["message"]["tool_calls"][0]["index"] = index
    client = HTTPChatModel(
        settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    )
    with pytest.raises(ModelError, match="invalid_model_output"):
        client.complete([], [])
    client.close()


def test_generic_tool_call_does_not_gain_null_index() -> None:
    client = HTTPChatModel(
        settings(),
        transport=httpx.MockTransport(lambda _: httpx.Response(200, json=response_body())),
    )
    reply = client.complete([], [])
    assert "index" not in reply.message()["tool_calls"][0]
    client.close()


@pytest.mark.parametrize("arguments", ["not-json", '{"unexpected": true}'])
def test_probe_rejects_bad_arguments(arguments) -> None:
    from quakecoord.agents.probe import check_tool_call

    body = response_body()
    body["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"] = arguments
    client = HTTPChatModel(
        settings(), transport=httpx.MockTransport(lambda _: httpx.Response(200, json=body))
    )
    with pytest.raises(ModelError):
        check_tool_call(client)
    client.close()
