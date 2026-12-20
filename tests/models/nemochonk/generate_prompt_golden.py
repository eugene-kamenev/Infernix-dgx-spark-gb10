#!/usr/bin/env python3
"""NemoChonk chat-encoding golden (tests/fixtures/nemochonk/prompt_golden.json).

The reference ids come from mistral-common's InstructTokenizerV15.encode_chat_completion over an
OpenAI-form ChatCompletionRequest (the format the checkpoint's Tekken v15 tokenizer serves):
the V15 normalizer (consecutive same-role merging, tool-result ordering, JSON-normalized tool
arguments) and the V15 instruct encoder (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`,
`[MODEL_SETTINGS]`, `[INST]`, `[TOOL_CALLS]`/`[ARGS]`, `[TOOL_RESULTS]`, `[THINK]`).

The C++ test (test_prompt_golden.cpp) rebuilds each case as a PromptInput with the same
messages, tools, and effort and compares the token ids exactly. Both mistral-common and the
NemoChonk frontend always retain assistant reasoning across turns (never stripping [THINK]).

usage: generate_prompt_golden.py --tekken PATH_TO_tekken.json --out GOLDEN.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

CASES = [
    {
        "name": "simple_user",
        "messages": [{"role": "user", "content": "Hi"}],
    },
    {
        "name": "system_user",
        "messages": [{"role": "system", "content": "Be nice."}, {"role": "user", "content": "Hi"}],
    },
    {
        "name": "two_system",
        "messages": [{"role": "system", "content": "S1"}, {"role": "system", "content": "S2"},
                     {"role": "user", "content": "Hi"}],
    },
    {
        "name": "multi_turn",
        "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello there"},
                     {"role": "user", "content": "Bye"}],
    },
    {
        "name": "reasoning_history_kept",
        "messages": [{"role": "user", "content": "Q1"},
                     {"role": "assistant", "content": "A1", "reasoning_content": "some thought"},
                     {"role": "user", "content": "Q2"}],
    },
    {
        "name": "tools",
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "w",
                                                    "parameters": {"type": "object",
                                                                   "properties": {"city": {"type": "string"}},
                                                                   "required": ["city"]}}}],
        "messages": [{"role": "user", "content": "weather?"}],
    },
    {
        "name": "tools_effort_max",
        "reasoning_effort": "max",
        "tools": [{"type": "function", "function": {"name": "f", "description": "d", "parameters": {}}}],
        "messages": [{"role": "system", "content": "S"}, {"role": "assistant", "content": "m"},
                     {"role": "user", "content": "hi"}],
    },
    {
        "name": "tool_calls_and_results",
        "messages": [
            {"role": "user", "content": "weather?"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "abc123456", "type": "function",
                 "function": {"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}}]},
            {"role": "tool", "tool_call_id": "abc123456", "content": "{\"temp\": 20}"},
            {"role": "user", "content": "thanks"},
        ],
    },
    {
        "name": "tool_calls_out_of_order",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{\"x\": 1}"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "B"},
            {"role": "tool", "tool_call_id": "a", "content": "A"},
            {"role": "user", "content": "r"},
        ],
    },
    {
        "name": "tool_call_arguments_normalized",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{ \"x\" :  1 }"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "  raw  "},
            {"role": "user", "content": "r"},
        ],
    },
    {
        "name": "reasoning_then_tools_kept",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": None, "reasoning_content": "T",
             "tool_calls": [{"id": "a", "type": "function",
                             "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "ok"},
            {"role": "user", "content": "r"},
        ],
    },
    {
        "name": "consecutive_users",
        "messages": [{"role": "user", "content": "A"}, {"role": "user", "content": "B"},
                     {"role": "user", "content": "C"}],
    },
    {
        "name": "multi_text_chunks",
        "messages": [{"role": "user", "content": [{"type": "text", "text": "A"},
                                                   {"type": "text", "text": "B"}]},
                     {"role": "user", "content": "C"}],
    },
    {
        "name": "assistant_first",
        "messages": [{"role": "assistant", "content": "A"}, {"role": "user", "content": "Q"}],
    },
    {
        "name": "assistant_merge_think_kept",
        "messages": [
            {"role": "user", "content": "q"},
            {"role": "assistant", "content": "A", "reasoning_content": "T1"},
            {"role": "assistant", "content": "B", "reasoning_content": "T2"},
            {"role": "user", "content": "r"},
        ],
    },
    {
        "name": "effort_low",
        "reasoning_effort": "low",
        "messages": [{"role": "user", "content": "Hi"}],
    },
    {
        "name": "effort_max",
        "reasoning_effort": "max",
        "messages": [{"role": "user", "content": "Hi"}],
    },
    {
        "name": "system_only",
        "messages": [{"role": "system", "content": "S"}],
    },
    {
        "name": "unicode_text",
        "messages": [{"role": "user", "content": "Caff\u00e8 \u2615 \u65e5\u672c\u8a9e"}],
    },
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tekken", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    tokenizer = MistralTokenizer.from_file(args.tekken)
    golden = {"source": "mistral-common InstructTokenizerV15.encode_chat_completion", "cases": []}
    for case in CASES:
        messages = [dict(message) for message in case["messages"]]
        request = ChatCompletionRequest.from_openai(
            messages=messages,
            tools=case.get("tools"),
            reasoning_effort=case.get("reasoning_effort"),
        )
        encoded = tokenizer.encode_chat_completion(request)
        golden["cases"].append({**case, "ids": encoded.tokens})
    Path(args.out).write_text(json.dumps(golden, ensure_ascii=False, indent=1) + "\n")
    print(f"wrote {args.out}: {len(golden['cases'])} cases")


if __name__ == "__main__":
    main()
