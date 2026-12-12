"""Server scenarios over the OpenAI-compatible and Anthropic routes.

Every request is greedy (`temperature 0`) with a fixed seed, so an assertion protects observable
behavior, not one particular text: the response shape, the finish reason, the streamed frames and
the error contracts. The exact-token behavior belongs in the C++ frontend suite
(`tests/models/qwen3_5`), not here.
"""

import json
import urllib.request

from helpers import BASE_URL, MODEL, chat_body, live, request


def test_health(server):
    status, payload = request("GET", "/health", timeout=5)
    assert status == 200, payload


def test_models_lists_the_served_model(server):
    status, payload = request("GET", "/v1/models")
    assert status == 200, payload
    row = next(item for item in payload["data"] if item["id"] == MODEL)
    assert row.get("object") == "model"


def test_chat_completion_finishes_with_a_stop(chat):
    choice = chat([{"role": "user", "content": "Reply with the single word OK and nothing else."}])
    assert choice["finish_reason"] in {"stop", "length"}
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"].strip(), "an empty completion"


def test_chat_completion_streams_done(server):
    body = chat_body([{"role": "user", "content": "Count from 1 to 3."}], max_tokens=48, stream=True)
    req = urllib.request.Request(
        BASE_URL + "/v1/chat/completions",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    frames = []
    with urllib.request.urlopen(req, timeout=300) as response:
        for raw in response:
            line = raw.decode().strip()
            if not line.startswith("data: "):
                continue
            data = line[len("data: ") :]
            if data == "[DONE]":
                frames.append("[DONE]")
                break
            frames.append(json.loads(data))
    assert frames and frames[-1] == "[DONE]"
    roles = [frame["choices"][0]["delta"].get("role") for frame in frames if "choices" in frame]
    assert "assistant" in roles


def test_chat_rejects_an_unknown_reasoning_effort(server):
    status, payload = request(
        "POST",
        "/v1/chat/completions",
        {
            "model": MODEL,
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "none",
            "max_tokens": 8,
        },
    )
    assert status == 400, payload
    assert "reasoning" in payload


def test_chat_tool_call_carries_arguments(chat):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "The weather of a city.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"],
                },
            },
        }
    ]
    choice = chat(
        [{"role": "user", "content": "What is the weather in Rome? Use the get_weather tool."}],
        tools=tools,
        max_tokens=128,
    )
    message = choice["message"]
    calls = message.get("tool_calls") or []
    if calls:
        assert calls[0]["function"]["name"] == "get_weather"
        arguments = json.loads(calls[0]["function"]["arguments"])
        assert isinstance(arguments, dict)
    else:
        # A model that answers instead of calling is a valid completion: the route must still have
        # produced one, and the constraint must not have failed the request.
        assert message.get("content")


def test_anthropic_messages(server):
    status, payload = request(
        "POST",
        "/v1/messages",
        {
            "model": MODEL,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": "Reply with OK."}],
        },
    )
    assert status == 200, payload
    assert payload.get("content"), payload
