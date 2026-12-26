"""Reasoning updates must survive the Responses dispatch preflight without rewriting the prefix."""

from copy import deepcopy

import pytest

from agent.side_question_request import _append_effort_update
from agent.transports.codex import ResponsesApiTransport
from run_agent import AIAgent
from tests.agent.test_run_agent_codex_responses import _codex_message_response, _patch_agent_bootstrap


def test_generated_effort_update_reaches_direct_openai_responses(monkeypatch):
    _patch_agent_bootstrap(monkeypatch)
    monkeypatch.setattr("agent.model_metadata.fetch_model_metadata", lambda *a, **k: {})
    monkeypatch.setattr("agent.title_generator.maybe_auto_title", lambda *a, **k: None)
    agent = AIAgent(
        model="gpt-6.3-astra",
        provider="openai-api",
        api_mode="codex_responses",
        base_url="https://api.openai.com/v1",
        api_key="fixture-key",
        reasoning_config={"enabled": True, "effort": "high"},
        quiet_mode=True,
        max_iterations=2,
        skip_context_files=True,
        skip_memory=True,
    )
    agent.compression_enabled = False
    agent.skip_background_review = True
    agent.save_trajectories = False
    agent._disable_streaming = True
    captured = []
    originals = []

    def _execution_middleware(request, next_call, **_context):
        originals.append(deepcopy(request))
        replacement = deepcopy(request)
        assert _append_effort_update(agent, replacement, "low")
        return next_call(replacement)

    def _capture_api_call(api_kwargs):
        captured.append(deepcopy(api_kwargs))
        return _codex_message_response("OK")

    monkeypatch.setattr("hermes_cli.middleware.run_llm_execution_middleware", _execution_middleware)
    monkeypatch.setattr(agent, "_interruptible_api_call", _capture_api_call)
    result = agent.run_conversation("Say OK")
    assert result["completed"] is True
    assert len(captured) == 1
    assert captured[0]["input"] == originals[0]["input"] + [
        {"type": "configuration_update", "reasoning": {"effort": "low"}}
    ]
    assert captured[0]["reasoning"] == originals[0]["reasoning"]


def _request(update, *, model="gpt-6.3-astra", reasoning=None):
    return {
        "model": model, "instructions": "Be helpful.",
        "reasoning": reasoning if reasoning is not None else {"effort": "high"},
        "input": [
            {"role": "user", "content": "Read the file"},
            {"type": "function_call", "call_id": "c1", "name": "read_file", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c1", "output": "done"},
            update,
            {"role": "user", "content": "Summarize"},
        ],
    }


@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
def test_preflight_preserves_update_and_adjacent_tool_pair(effort):
    update = {"type": "configuration_update", "reasoning": {"effort": effort}}
    request = _request(update)
    prior = deepcopy(request)
    result = ResponsesApiTransport().preflight_kwargs(request, base_url="https://api.openai.com/v1")
    assert result["input"][1:4] == prior["input"][1:4]
    assert result["input"][0]["role"] == result["input"][4]["role"] == "user"
    assert result["input"][0]["content"] == "Read the file"
    assert result["input"][4]["content"] == "Summarize"
    assert result["reasoning"] == prior["reasoning"] and request == prior


@pytest.mark.parametrize("base_url,model,reasoning", [
    (None, "gpt-6.3-astra", {"effort": "high"}),
    ("https://chatgpt.com/backend-api/codex", "gpt-6.3-astra", {"effort": "high"}),
    ("https://api.openai.com.example.invalid/v1", "gpt-6.3-astra", {"effort": "high"}),
    ("https://example.invalid/v1", "gpt-6.3-astra", {"effort": "high"}),
    ("https://api.openai.com/v1", "gpt-5.5", {"effort": "high"}),
    ("https://api.openai.com/v1", "gpt-6.3-astra", {"effort": "max", "mode": "pro"}),
    ("https://api.openai.com/v1", "gpt-6.3-astra", {
        "effort": "max", "experimental": {"persistent": {"deadline": "24h"}},
    }),
])
def test_preflight_rejects_update_on_unsupported_routes_and_modes(base_url, model, reasoning):
    request = _request({"type": "configuration_update", "reasoning": {"effort": "low"}},
                       model=model, reasoning=reasoning)
    with pytest.raises(ValueError, match="configuration_update requires"):
        ResponsesApiTransport().preflight_kwargs(request, base_url=base_url)


@pytest.mark.parametrize("update", [
    {"type": "configuration_update"},
    {"type": "configuration_update", "reasoning": None},
    {"type": "configuration_update", "reasoning": {"effort": "none"}},
    {"type": "configuration_update", "reasoning": {"effort": "invalid"}},
    {"type": "configuration_update", "reasoning": {"effort": []}},
    {"type": "configuration_update", "reasoning": {"effort": "low", "unknown": True}},
    {"type": "configuration_update", "reasoning": {"effort": "low"}, "unknown": True},
])
def test_preflight_rejects_malformed_update_without_relaxing_validation(update):
    with pytest.raises(ValueError, match="unsupported configuration_update reasoning effort or shape"):
        ResponsesApiTransport().preflight_kwargs(_request(update), base_url="https://api.openai.com/v1")
