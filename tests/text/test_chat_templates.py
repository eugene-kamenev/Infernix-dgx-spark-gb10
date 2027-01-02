"""Behavior of the explicitly selected tools/chat_templates files and their C++ rendering."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest

from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

ROOT = Path(__file__).resolve().parents[2]
RENDERER = ROOT / "build" / "tests" / "infernix_jinja_test"
SOURCES = {
    version: (ROOT / "tools" / "chat_templates" / f"{version}.jinja").read_text()
    for version in ("qwen3_6", "qwen3_8")
}
QWEN4_SOURCES = {
    version: (ROOT / "tools" / "chat_templates" / f"{version}.jinja").read_text()
    for version in ("qwen4_35b-a3b", "qwen4_35b-a3b-official")
}


class GenerationExtension(Extension):
    tags = {"generation"}

    def parse(self, parser):
        next(parser.stream)
        return parser.parse_statements(("name:endgeneration",), drop_needle=True)


def fail(message):
    raise ValueError(message)


def compile_template(source):
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True,
        lstrip_blocks=True,
        extensions=["jinja2.ext.loopcontrols", GenerationExtension],
    )
    # Transformers' chat-template JSON convention, with insertion order preserved.
    env.filters["tojson"] = lambda value, **kwargs: json.dumps(
        value, **{"ensure_ascii": False, **kwargs}
    )
    env.filters.setdefault("items", lambda mapping: mapping.items())
    env.globals["raise_exception"] = fail
    return env.from_string(source)


TEMPLATES = {key: compile_template(source) for key, source in SOURCES.items()}
QWEN4_TEMPLATES = {
    key: compile_template(source) for key, source in QWEN4_SOURCES.items()
}


def message(role, content, **fields):
    return {"role": role, "content": content, **fields}


class ChatTemplates(unittest.TestCase):
    def render(self, version, messages, **kwargs):
        return TEMPLATES[version].render(
            messages=messages,
            **{"add_generation_prompt": False, "reasoning_effort": "medium", **kwargs},
        )

    def test_positional_instructions_preserve_history(self):
        history = [message("developer", "policy"), message("user", "question")]
        for version in TEMPLATES:
            with self.subTest(template=version):
                before = self.render(version, history)
                self.assertEqual(
                    before,
                    "<|im_start|>system\npolicy<|im_end|>\n<|im_start|>user\nquestion<|im_end|>\n",
                )
                appended = history + [
                    message("system", "diagnostic"),
                    message("developer", "reminder"),
                ]
                self.assertEqual(
                    self.render(version, appended),
                    before
                    + "<|im_start|>system\ndiagnostic<|im_end|>\n<|im_start|>system\nreminder<|im_end|>\n",
                )

    def test_defaults_and_reasoning_retention(self):
        history = [
            message("user", "first"),
            message("assistant", "answer", reasoning_content="prior reasoning"),
        ]
        next_user = history + [message("user", "second")]
        for version in TEMPLATES:
            with self.subTest(template=version):
                before = self.render(version, history, preserve_thinking=False)
                self.assertIn("prior reasoning", before)
                self.assertTrue(
                    self.render(
                        version,
                        history + [message("system", "diagnostic")],
                        preserve_thinking=False,
                    ).startswith(before)
                )
                self.assertNotIn(
                    "prior reasoning",
                    self.render(version, next_user, preserve_thinking=False),
                )
                self.assertIn(
                    "prior reasoning",
                    self.render(version, next_user, preserve_thinking=True),
                )
        self.assertNotIn("prior reasoning", self.render("qwen3_6", next_user))
        self.assertIn("prior reasoning", self.render("qwen3_8", next_user))
        default = TEMPLATES["qwen3_8"].render(
            messages=[message("user", "hello")], add_generation_prompt=True
        )
        self.assertIn("Reasoning effort is set to xhigh.", default)
        self.assertTrue(default.endswith("<|im_start|>assistant\n<think>\n"))

    def test_tools_and_instruction_preamble(self):
        tools = [
            {
                "type": "function",
                "function": {"name": "inspect", "parameters": {"type": "object"}},
            }
        ]
        call = {
            "type": "function",
            "function": {
                "name": "inspect",
                "arguments": {"city": "北京", "enabled": True},
            },
        }
        history = [
            message("system", "policy"),
            message("user", "inspect"),
            message("assistant", "", tool_calls=[call]),
            message("tool", "one"),
            message("tool", "two"),
            message("developer", "diagnostic"),
        ]
        for version in TEMPLATES:
            with self.subTest(template=version):
                text = self.render(version, history, tools=tools)
                self.assertEqual(text.count("# Tools"), 1)
                self.assertIn(
                    "<parameter=city>\n北京\n</parameter>\n<parameter=enabled>\ntrue\n</parameter>",
                    text,
                )
                self.assertIn(
                    "<|im_start|>user\n<tool_response>\none\n</tool_response>\n<tool_response>\ntwo\n</tool_response><|im_end|>",
                    text,
                )
                self.assertTrue(
                    text.endswith("<|im_start|>system\ndiagnostic<|im_end|>\n")
                )

    def test_tool_result_without_original_user(self):
        results = [message("tool", "one"), message("tool", "two")]
        before = message("assistant", "first", reasoning_content="before reasoning")
        after = message("assistant", "second", reasoning_content="after reasoning")
        for version in TEMPLATES:
            with self.subTest(template=version):
                self.assertEqual(
                    self.render(version, results),
                    "<|im_start|>user\n<tool_response>\none\n</tool_response>"
                    "\n<tool_response>\ntwo\n</tool_response><|im_end|>\n",
                )
                text = self.render(
                    version,
                    [results[0], before, results[1], after],
                    preserve_thinking=False,
                )
                self.assertNotIn("before reasoning", text)
                self.assertIn("after reasoning", text)
                self.assertIn(
                    "before reasoning",
                    self.render(
                        version,
                        [message("user", "question"), before, results[0]],
                        preserve_thinking=False,
                    ),
                )

    def test_final_assistant_continuation(self):
        history = [message("user", "question"), message("assistant", "answer prefix")]
        for version in TEMPLATES:
            with self.subTest(template=version):
                text = self.render(
                    version, history, continue_final_message=True, enable_thinking=False
                )
                self.assertEqual(
                    text,
                    "<|im_start|>user\nquestion<|im_end|>\n<|im_start|>assistant\nanswer prefix",
                )
                literal = [
                    message("user", "question"),
                    message("assistant", "prefix </think> text"),
                ]
                self.assertTrue(
                    self.render(
                        version,
                        literal,
                        continue_final_message=True,
                        enable_thinking=False,
                    ).endswith("<|im_start|>assistant\nprefix </think> text")
                )
                # A continued prefix keeps its whitespace (code indentation, a trailing newline);
                # the same message is trimmed when it is not the continued one.
                code = [message("user", "question"), message("assistant", "  def f():\n    ")]
                self.assertTrue(
                    self.render(
                        version, code, continue_final_message=True, enable_thinking=False
                    ).endswith("<|im_start|>assistant\n  def f():\n    ")
                )
                closed = self.render(
                    version, code + [message("user", "next")], enable_thinking=False
                )
                self.assertIn("def f():<|im_end|>", closed)
                self.assertNotIn("  def f()", closed)

    def test_cpp_matches_independent_renderer(self):
        contexts = [
            dict(messages=[message("user", "你好🌏")], add_generation_prompt=True),
            dict(
                messages=[message("user", "hi")],
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            dict(
                messages=[
                    message("system", " policy "),
                    message("user", "hi"),
                    message("developer", "late"),
                ],
                add_generation_prompt=True,
                reasoning_effort="low",
            ),
            dict(
                messages=[
                    message(
                        "user",
                        [
                            {"type": "text", "text": "look"},
                            {"type": "image"},
                            {"type": "video"},
                        ],
                    )
                ],
                add_generation_prompt=True,
                add_vision_id=True,
            ),
            dict(
                messages=[
                    message("user", "first"),
                    message("assistant", "answer", reasoning_content="reason"),
                    message("user", "next"),
                ],
                add_generation_prompt=True,
                preserve_thinking=False,
            ),
            dict(
                messages=[message("user", "first"), message("assistant", "prefix")],
                add_generation_prompt=False,
                continue_final_message=True,
                enable_thinking=False,
            ),
            dict(
                messages=[message("user", "first"), message("assistant", "  def f():\n    ")],
                add_generation_prompt=False,
                continue_final_message=True,
                enable_thinking=False,
            ),
            dict(
                messages=[message("tool", "one"), message("tool", "two")],
                add_generation_prompt=True,
            ),
            dict(
                messages=[
                    message("tool", "one"),
                    message("assistant", "first", reasoning_content="before reasoning"),
                    message("tool", "two"),
                    message("assistant", "second", reasoning_content="after reasoning"),
                ],
                add_generation_prompt=True,
                preserve_thinking=False,
            ),
            dict(messages=[message("system", "no user")], add_generation_prompt=True),
        ]
        cases = [(name, context) for name in SOURCES for context in contexts]
        result = subprocess.run(
            [str(RENDERER), "--render"],
            text=True,
            capture_output=True,
            check=True,
            input="".join(
                json.dumps(
                    {"source": SOURCES[name], "context": context}, ensure_ascii=False
                )
                + "\n"
                for name, context in cases
            ),
            timeout=30,
        )
        actual = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(actual), len(cases))
        for (name, context), got in zip(cases, actual):
            with self.subTest(template=name, context=context):
                try:
                    expected = TEMPLATES[name].render(**context)
                except ValueError:
                    self.assertFalse(got["ok"])
                else:
                    self.assertTrue(got["ok"], got.get("error"))
                    self.assertEqual(got["text"], expected)


class Qwen4ChatTemplates(unittest.TestCase):
    def render(self, version, messages, **kwargs):
        return QWEN4_TEMPLATES[version].render(
            messages=messages,
            **{"add_generation_prompt": False, **kwargs},
        )

    def test_non_tool_parity(self):
        history = [
            message("system", "Always confirm before mutating state."),
            message("user", "first"),
            message("assistant", "answer", reasoning_content="prior reasoning"),
            message("developer", "policy update"),
            message("user", "second"),
        ]
        for extra in (
            {"add_generation_prompt": False},
            {"add_generation_prompt": True},
            {"add_generation_prompt": True, "reasoning_effort": "max"},
            {"add_generation_prompt": True, "reasoning_effort": "medium"},
            {"add_generation_prompt": True, "reasoning_effort": "minimal"},
            {"add_generation_prompt": True, "reasoning_effort": "none"},
            {"add_generation_prompt": True, "preserve_thinking": False},
        ):
            with self.subTest(extra=extra):
                default_text = self.render("qwen4_35b-a3b", history, **extra)
                official_text = self.render("qwen4_35b-a3b-official", history, **extra)
                self.assertEqual(official_text, default_text)
                self.assertNotIn("<IMPORTANT>", official_text)
                self.assertNotIn("Operational rules:", official_text)

        continuation = [
            message("user", "question"),
            message("assistant", "  def f():\n    "),
        ]
        self.assertEqual(
            self.render(
                "qwen4_35b-a3b-official",
                continuation,
                continue_final_message=True,
                enable_thinking=False,
            ),
            self.render(
                "qwen4_35b-a3b",
                continuation,
                continue_final_message=True,
                enable_thinking=False,
            ),
        )

    def test_tools_official_omits_injected_rules(self):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "transfer",
                    "description": "Transfer funds.",
                    "parameters": {
                        "type": "object",
                        "properties": {"amount": {"type": "number"}},
                        "required": ["amount"],
                    },
                },
            }
        ]
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "transfer", "arguments": {"amount": 10}},
        }
        history = [
            message("system", "Always ask for explicit confirmation first."),
            message("user", "Send 10."),
            message(
                "assistant",
                "",
                reasoning_content="checking policy",
                tool_calls=[call],
            ),
            message("tool", '{"status": "ok"}', tool_call_id="call_1"),
        ]
        for add_generation_prompt in (False, True):
            with self.subTest(add_generation_prompt=add_generation_prompt):
                default_text = self.render(
                    "qwen4_35b-a3b",
                    history,
                    tools=tools,
                    add_generation_prompt=add_generation_prompt,
                )
                official_text = self.render(
                    "qwen4_35b-a3b-official",
                    history,
                    tools=tools,
                    add_generation_prompt=add_generation_prompt,
                )
                self.assertIn("<IMPORTANT>", default_text)
                self.assertIn("Operational rules:", default_text)
                self.assertNotIn("<IMPORTANT>", official_text)
                self.assertNotIn("Operational rules:", official_text)
                self.assertIn("# Tools\n\n", official_text)
                self.assertIn("<tools>\n", official_text)
                self.assertIn(
                    "<tool_call>\n<function=transfer>\n<parameter=amount>\n10\n</parameter>\n</function>\n</tool_call>",
                    official_text,
                )
                self.assertIn('<|im_start|>tool\n{"status": "ok"}\n<|im_end|>\n', official_text)
                # Everything before <IMPORTANT> and from <|im_end|> onward matches byte-for-byte.
                injected_start = default_text.index("\n\n<IMPORTANT>")
                system_end = default_text.index("<|im_end|>\n")
                self.assertEqual(
                    official_text,
                    default_text[:injected_start] + default_text[system_end:],
                )

    def test_cpp_matches_independent_renderer(self):
        tools = [
            {
                "type": "function",
                "function": {"name": "inspect", "parameters": {"type": "object"}},
            }
        ]
        call = {
            "id": "c1",
            "type": "function",
            "function": {
                "name": "inspect",
                "arguments": {"city": "北京", "enabled": True},
            },
        }
        contexts = [
            dict(messages=[message("user", "你好🌏")], add_generation_prompt=True),
            dict(
                messages=[message("user", "hi")],
                add_generation_prompt=True,
                enable_thinking=False,
            ),
            dict(
                messages=[
                    message("system", "policy"),
                    message("user", "inspect"),
                    message(
                        "assistant",
                        "",
                        reasoning_content="plan",
                        tool_calls=[call],
                    ),
                    message("tool", "ok", tool_call_id="c1"),
                ],
                tools=tools,
                add_generation_prompt=True,
                reasoning_effort="medium",
            ),
            dict(
                messages=[
                    message("user", "first"),
                    message("assistant", "answer", reasoning_content="reason"),
                    message("user", "next"),
                ],
                tools=tools,
                add_generation_prompt=False,
                preserve_thinking=False,
            ),
            dict(
                messages=[message("user", "first"), message("assistant", "  def f():\n    ")],
                add_generation_prompt=False,
                continue_final_message=True,
                enable_thinking=False,
            ),
        ]
        cases = [(name, context) for name in QWEN4_SOURCES for context in contexts]
        result = subprocess.run(
            [str(RENDERER), "--render"],
            text=True,
            capture_output=True,
            check=True,
            input="".join(
                json.dumps(
                    {"source": QWEN4_SOURCES[name], "context": context},
                    ensure_ascii=False,
                )
                + "\n"
                for name, context in cases
            ),
            timeout=30,
        )
        actual = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(actual), len(cases))
        for (name, context), got in zip(cases, actual):
            with self.subTest(template=name, context=context):
                try:
                    expected = QWEN4_TEMPLATES[name].render(**context)
                except ValueError:
                    self.assertFalse(got["ok"])
                else:
                    self.assertTrue(got["ok"], got.get("error"))
                    self.assertEqual(got["text"], expected)


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].startswith("-"):
        RENDERER = Path(sys.argv.pop(1))
    unittest.main()
