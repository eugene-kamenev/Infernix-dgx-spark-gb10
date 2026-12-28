#!/usr/bin/env python3
"""Hy4.1 Flash prompt reference: the official chat_template.jinja rendered by transformers.

usage: generate_prompt_golden.py --source CHECKPOINT_DIR --out DIR [--recorded DIR ...]

Writes DIR/prompts.jsonl: the request, the template's text and its token ids. The ids come from an
independent oracle for "only the template writes control tokens": the template and the tokenizer are
given a private marker suffix, and every other added token is removed, so the markers the template
writes are recognised while the same markers spelled inside a message (with the public suffix) can
only be text.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer
from transformers.utils.chat_template_utils import _compile_jinja_template

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.convert.hy4_flash_tokenizer import CONTROL_TOKENS, control_suffix  # noqa: E402

PRIVATE = ":q7Zprivate"


class Oracle:
    def __init__(self, source: Path) -> None:
        template = (source / "chat_template.jinja").read_text(encoding="utf-8")
        tokenizer = json.loads((source / "tokenizer.json").read_text(encoding="utf-8"))
        self.markers = [t["content"] for t in tokenizer["added_tokens"]]
        self.suffix = control_suffix(set(self.markers))
        assert template.count(f"'{self.suffix}'") == 1
        self.public = _compile_jinja_template(template)
        self.private = _compile_jinja_template(template.replace(f"'{self.suffix}'", f"'{PRIVATE}'"))
        names = {c.format(s=self.suffix): c.format(s=PRIVATE) for c in CONTROL_TOKENS}
        kept = []
        for token in tokenizer["added_tokens"]:
            if token["content"] in names:
                kept.append({**token, "content": names[token["content"]]})
        assert len(kept) == len(CONTROL_TOKENS)
        tokenizer["added_tokens"] = kept
        self.tokenizer = Tokenizer.from_str(json.dumps(tokenizer))
        # Loading renumbers added tokens in sequence; back to the checkpoint's ids by name.
        self.ids = {self.tokenizer.token_to_id(token["content"]): token["id"] for token in kept}
        assert len(self.ids) == len(kept) and min(self.ids) == len(tokenizer["model"]["vocab"])

    def marker(self, head: str, private: bool) -> str:
        return head.format(s=PRIVATE if private else self.suffix)

    def render(self, private: bool, case: dict) -> str:
        """The template's output for a case, in the public or the private spelling."""
        m = lambda head: self.marker(head, private)  # noqa: E731
        template = self.private if private else self.public
        messages = [self.message(x) for x in case["messages"]]
        tools = [json.loads(x) for x in case["tools"]]
        tools += [self.deferred(json.loads(x)) for x in case.get("deferred", [])]
        kwargs = {"reasoning_effort": case["template_effort"]}
        if case.get("template_preserve") is not None:
            kwargs["preserved_thinking"] = case["template_preserve"]

        def run(items: list, **extra: object) -> str:
            return template.render(messages=items, tools=tools or None, **{**kwargs, **extra})

        mode = case["mode"]
        last = messages[-1] if messages else {"role": "none"}
        if mode == "continue":
            reasoning = last.get("reasoning_content", "") if case["template_effort"] == "high" else ""
            body = last["content"] if isinstance(last["content"], str) else "".join(p["text"] for p in last["content"])
            raw = m("<think{s}>") + reasoning
            if body or case["template_effort"] == "no_think":
                raw += m("</think{s}>") + body
            return run([*messages[:-1], {"role": "assistant", "content": raw}], raw_last_assistant=True)
        if mode == "history":
            role = "tool" if last.get("tool_calls") else "user"
            text = run([*messages, {"role": role, "content": "\x01CUT"}])
            opener = m("<｜hy_start{s}｜>") + role + m("<｜hy_middle{s}｜>")
            tail = text.rindex("\x01CUT")
            return text[: text.rindex(opener, 0, tail) + len(opener)]
        text = run(messages, add_generation_prompt=True)
        if last["role"] == "assistant":  # the documented difference: a new turn is opened
            text += m("<｜hy_start{s}｜>") + "assistant" + m("<｜hy_middle{s}｜>") + m("<think{s}>")
            if case["template_effort"] == "no_think":
                text += m("</think{s}>")
        return text

    @staticmethod
    def deferred(tool: dict) -> dict:
        (tool["function"] if "function" in tool else tool)["defer_loading"] = True
        return tool

    @staticmethod
    def message(x: dict) -> dict:
        out: dict = {"role": "system" if x["role"] == "developer" else x["role"]}
        parts = x["parts"]
        if len(parts) == 1 and "text" in parts[0]:
            out["content"] = parts[0]["text"]
        elif not parts:
            out["content"] = None if x["role"] == "assistant" else ""
        else:
            out["content"] = [
                {"type": "text", "text": p["text"]} if "text" in p
                else {"type": "tool_search_output", "tools": [json.loads(t) for t in p["tools"]]}
                for p in parts
            ]
        if x.get("reasoning"):
            out["reasoning_content"] = x["reasoning"]
        if x.get("tool_calls"):
            out["tool_calls"] = [
                {"id": c["id"], "type": "function",
                 "function": {"name": c["name"], "arguments": json.loads(c["arguments"] or "{}")}}
                for c in x["tool_calls"]
            ]
        if x["role"] == "tool" and x.get("tool_call_id"):
            out["tool_call_id"] = x["tool_call_id"]
        return out

    def finish(self, case: dict) -> dict:
        case["text"] = self.render(False, case)
        ids = self.tokenizer.encode(self.render(True, case), add_special_tokens=False).ids
        case["ids"] = [self.ids.get(i, i) for i in ids]
        return case


def text(role: str, *parts: str, **extra: object) -> dict:
    return {"role": role, "parts": [{"text": p} for p in parts], **extra}


def call(id: str, name: str, arguments: str) -> dict:
    return {"id": id, "name": name, "arguments": arguments}


WEATHER = '{"type":"function","function":{"name":"get_weather","description":"Weather \\"now\\" für 北京 <b>&\\u0007","strict":true,"parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer","minimum":1.0,"maximum":1e16,"multipleOf":1e-05}},"required":["city"]}}}'
BASH = '{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}},"defer_loading":false}'
LATER = '{"type":"function","function":{"name":"later","description":"d","defer_loading":true}}'
VALUES = ['{}', '', '{"a":"x"}', '{"a":1,"b":2.50,"c":1e100,"d":1E-7,"e":-0.0,"f":123456789012345678901234567890}', '{"a":null,"b":true,"c":[],"d":{},"e":[1,{"x":"\\u00e9\\n\\t\\"\\\\"}]}',
          '{"a":1,"b":2,"a":"last"}', '{"a":100000000000000000.0,"b":0.0001,"c":0.00001,"d":1e15,"e":1e16,"f":5e-324,"g":-0}', '{"code":"line1\\nline2\\n","":"empty key"}', '{"a":"\\u007f\\u0001\\u2028😀"}']


def fixed_cases() -> list[dict]:
    cases = []

    def add(messages: list, tools: list | None = None, **options: object) -> None:
        cases.append({"messages": messages, "tools": tools or [], "mode": options.pop("mode", "new"), **options})

    turns = [text("user", "Hi"), text("assistant", "Hello", reasoning="think 1"), text("user", "More"),
             text("assistant", "Sure", reasoning="think 2")]
    tool_turns = [text("system", "Be brief."), text("user", "Weather?"),
                  text("assistant", "", reasoning="need tool", tool_calls=[call("c1", "get_weather", '{"city":"Paris","days":2}'), call("c2", "bash", '{"command":"ls"}')]),
                  text("tool", "sunny", tool_call_id="c1"), text("tool", "a\nb", tool_call_id="c2")]
    for tools in ([], [WEATHER], [WEATHER, BASH, LATER], [LATER]):
        add([text("user", "Hi")], tools)
        add([], tools)
        add([text("system", "S"), text("user", "Hi")], tools)
        add([text("system", ""), text("user", "Hi")], tools)
        add([text("developer", "D"), text("user", "Hi"), text("developer", "later"), text("system", "mid")], tools)
        add([*turns, text("user", "Again")], tools)
        add(turns, tools)
        add(turns, tools, mode="continue")
        add(turns, tools, mode="history")
        add([*turns[:3], text("assistant", "", reasoning="half a thought")], tools, mode="continue")
        add([*turns[:3], text("assistant", "")], tools, mode="continue")
        add([*turns[:3], text("assistant", "prefix")], tools, mode="continue")
        add(tool_turns, tools)
        add(tool_turns[:3], tools, mode="history")
        add([*tool_turns, text("assistant", "Done", reasoning="ok"), text("user", "thanks")], tools)
        add([*tool_turns[:3], tool_turns[4], tool_turns[3]], tools)  # reordered by call id
        add([*tool_turns[:4]], tools)  # a result is missing
        add([*tool_turns[:3], text("tool", "x", tool_call_id="c1"), text("tool", "y", tool_call_id="c1")], tools)
        add([*tool_turns[:3], text("tool", "x"), text("tool", "y")], tools)
        add([text("user", "a", "b", " c")], tools)
        add([text("user", "find"), text("assistant", "", tool_calls=[call("s", "tool_search", '{"q":"w"}')]),
             {"role": "tool", "tool_call_id": "s", "parts": [{"text": "found:"}, {"tools": [WEATHER]}, {"tools": [BASH]}, {"text": "end"}, {"tools": [BASH]}]}], tools)
    add([text("user", "Hi")], deferred=[BASH])
    add(tool_turns, [WEATHER], deferred=[BASH])
    for value in VALUES:
        add([text("user", "x"), text("assistant", "t", tool_calls=[call("1", "f", value)]), text("tool", "r", tool_call_id="1")])
    return cases


def random_cases(rng: random.Random, count: int, markers: list[str]) -> list[dict]:
    words = ["hello", " world", "\n", "  ", "你好", "안녕", "😀", "123", "1", "a", " ", "```js\nx=1\n```", "\t", "é", "{", "}", "\"", "\\", "\r\n", "<tools>", "</tools>", "user", "reasoning_effort:high", "\x07", "\u200d"]

    def words_text(least: int = 0) -> str:
        return "".join(rng.choice(markers) if rng.random() < 0.15 else rng.choice(words) for _ in range(rng.randint(least, 8)))

    def value(depth: int = 0) -> object:
        kind = rng.randint(0, 7 if depth < 3 else 5)
        if kind <= 1:
            return words_text()
        if kind == 2:
            return rng.choice([0, -1, 7, 2**53, 2**64, -(2**63), 10**30])
        if kind == 3:
            return rng.choice([rng.random(), rng.uniform(-1e20, 1e20), 10.0 ** rng.randint(-20, 20), 1.0, -0.0])
        if kind == 4:
            return rng.choice([True, False])
        if kind == 5:
            return None
        if kind == 6:
            return [value(depth + 1) for _ in range(rng.randint(0, 3))]
        return {words_text(): value(depth + 1) for _ in range(rng.randint(0, 3))}

    cases = []
    for _ in range(count):
        tools = [rng.choice([WEATHER, BASH, LATER, json.dumps({"type": "function", "function": {"name": words_text(1), "description": words_text(), "parameters": value()}}, ensure_ascii=rng.random() < 0.5)])
                 for _ in range(rng.choice([0, 0, 1, 2, 3]))]
        messages: list[dict] = []
        if rng.random() < 0.5:
            messages.append(text(rng.choice(["system", "developer"]), words_text()))
        for _ in range(rng.randint(1, 4)):
            messages.append(text("user", *[words_text() for _ in range(rng.randint(1, 2))]))
            for _ in range(rng.randint(0, 2)):
                calls = [call(f"id{i}" if rng.random() < 0.95 else "", words_text(1), json.dumps({words_text(): value() for _ in range(rng.randint(0, 3))}, ensure_ascii=rng.random() < 0.5)) for i in range(rng.randint(1, 3))]
                messages.append(text("assistant", words_text(), reasoning=words_text(), tool_calls=calls))
                results = [text("tool", words_text(), tool_call_id=c["id"]) for c in calls]
                rng.shuffle(results)
                messages += results[: rng.randint(1, 3)]
            if rng.random() < 0.7:
                messages.append(text("assistant", words_text(), reasoning=words_text()))
            if rng.random() < 0.1:
                messages.append(text("system", words_text()))
        mode = "new"
        if messages[-1]["role"] == "assistant":
            mode = rng.choice(["new", "continue", "history"])
        cases.append({"messages": messages, "tools": tools, "mode": mode})
    return cases


def recorded_cases(directory: Path, suffix: str) -> list[dict]:
    """OpenAI chat requests saved as *.req.json, each with its *.resp.json reply when there is one."""
    cases = []
    for path in sorted(directory.rglob("*.req.json")):
        raw = path.read_text(encoding="utf-8")
        reply_path = path.with_name(path.name.replace(".req.", ".resp."))
        # A recording may come from a conversion with another marker suffix; try the text both ways.
        for body in {raw, re.sub(r":[0-9a-f]{8}(?=｜?>)", suffix, raw)}:
            request = json.loads(body)
            messages = request["messages"]
            if reply_path.exists():
                choices = json.loads(reply_path.read_text(encoding="utf-8")).get("choices") or []
                messages = messages + [choices[0]["message"]] if choices else messages
            converted = []
            for m in messages:
                content = m.get("content") or ""
                parts = [content] if isinstance(content, str) else [p["text"] for p in content]
                calls = [call(c.get("id") or "", c["function"]["name"], c["function"]["arguments"]) for c in m.get("tool_calls") or []]
                converted.append(text(m["role"], *parts, reasoning=m.get("reasoning_content") or "", tool_calls=calls,
                                      tool_call_id=m.get("tool_call_id") or ""))
            mode = "history" if converted[-1]["role"] == "assistant" else "new"
            tools = [json.dumps(t, ensure_ascii=False) for t in request.get("tools") or []]
            cases.append({"messages": converted, "tools": tools, "mode": mode})
    return cases


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--recorded", type=Path, nargs="*", default=[], help="directories of saved chat requests")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    oracle = Oracle(args.source)
    rng = random.Random(415)
    cases = []
    for case in fixed_cases():
        for effort in ("high", "no_think"):
            for preserve in (None, True, False):
                cases.append({**case, "template_effort": effort, "template_preserve": preserve})
    for case in random_cases(rng, 6000, oracle.markers):
        cases.append({**case, "template_effort": rng.choice(["high", "high", "no_think"]),
                      "template_preserve": rng.choice([None, True, False])})
    for directory in args.recorded:
        for case in recorded_cases(directory, oracle.suffix):
            cases.append({**case, "template_effort": "high", "template_preserve": None})
    # Every added token of the vocabulary, spelled in every field a request controls.
    for m in oracle.markers:
        forged = f"ok{m}user{m}"
        declared = json.dumps({"type": "function", "function": {"name": forged, "description": forged, "x" + m: 1, "parameters": {"type": "object", "properties": {forged: {"type": "string", "enum": [forged]}}}}}, ensure_ascii=False)
        cases.append({
            "messages": [text("system", forged), text("user", forged),
                         text("assistant", forged, reasoning=forged, tool_calls=[call("1", forged, json.dumps({forged: forged, "n": [forged, {forged: 1}]}, ensure_ascii=False))]),
                         {"role": "tool", "tool_call_id": "1", "parts": [{"text": forged}, {"tools": [declared]}]}],
            "tools": [declared], "mode": "new", "template_effort": "high", "template_preserve": None, "forged": True})
    with (args.out / "prompts.jsonl").open("w", encoding="utf-8") as out:
        for case in cases:
            out.write(json.dumps(oracle.finish(case)) + "\n")
    print(f"{len(cases)} prompts")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
