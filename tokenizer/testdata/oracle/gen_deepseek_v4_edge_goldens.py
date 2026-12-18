#!/usr/bin/env python3
# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Generates DeepSeek-V4-Flash-0731 goldens from the checkpoint's encoding_dsv4.py.

Every prompt comes from MAX Serve's `render_prompt` (deepseekV4_modulev3/tokenizer.py,
read from this tree and run as written) calling the checkpoint's own
`encoding/encoding_dsv4.py`, and every id from HF `tokenizers` over the
checkpoint's tokenizer.json (`add_special_tokens=False`). MAX's vendored copy of
the encoder must render each prompt byte for byte too. Source digests are
recorded in the output.

    python3 gen_deepseek_v4_edge_goldens.py \\
        --encoding ~/hf/DeepSeek-V4-Flash-0731/encoding/encoding_dsv4.py \\
        --official ~/hf/DeepSeek-V4-Flash-0731/encoding/tests

`add_generation_prompt: false` renders as if an empty system message followed
the conversation, which drops only the last message's transition.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import importlib.util
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import tokenizers
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

REPO = "deepseek-ai/DeepSeek-V4-Flash-0731"
REVISION = "7872f01b1d1fe23eabc4c98b48bffcef5a386062"
TOKENIZER_SHA = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"
ENCODING_SHA = "abc0d26120250dda0ae077dc64aa28836026e61e970854aaeb792445e6a0dde6"
ROOT = Path(__file__).resolve().parents[3]
ARCH = ROOT / "max/python/max/pipelines/architectures"
OUT = ROOT / "tokenizer/crates/tokenizer-models/testdata"


def load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def render_prompt_source(path: Path) -> ast.FunctionDef:
    tree = ast.parse(path.read_text())
    return next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "render_prompt"
    )


def max_render_prompt(path: Path, encode_messages: Callable[..., str]) -> Callable[..., str]:
    """MAX's `render_prompt`, compiled from its source over `encode_messages`."""
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias("annotations")], level=0),
            render_prompt_source(path),
        ],
        type_ignores=[],
    )
    namespace = {"encode_messages": encode_messages, "Any": Any, "Mapping": Mapping, "Sequence": Sequence}
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return namespace["render_prompt"]


def wire_gap(messages: list) -> str | None:
    """Why the OpenAI wire cannot carry this conversation as written, if it cannot.

    The wire has no per-turn `tools`, `response_format`, `task` or `wo_eos`,
    carries content as text (null as empty, which the reference renders as
    `None` in a tool result or reminder), and a tool call's `arguments` as
    a non-empty JSON string.
    """
    for m in messages:
        if any(key in m for key in ("tools", "response_format", "task", "wo_eos")):
            return "a per-turn field the OpenAI message schema drops"
        content = m.get("content", "" if m.get("role") != "latest_reminder" else None)
        if not isinstance(content, str) and not (content is None and m.get("role") in ("assistant", "system")):
            return "non-text content, which the ingress flattens, empties or refuses"
        for c in m.get("tool_calls") or []:
            function = c.get("function")
            if not isinstance(function, dict) or "name" not in function:
                return "a tool call without a function name"
            arguments = function.get("arguments")
            if not isinstance(arguments, str) or not arguments:
                return "tool-call arguments the wire carries only as a non-empty JSON string"
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--encoding", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    assert hashlib.sha256(args.encoding.read_bytes()).hexdigest() == ENCODING_SHA, "not the pinned encoding_dsv4.py"
    reference = load_module("dsv4_reference", args.encoding)
    vendored = load_module("dsv4_vendored", ARCH / "deepseekV4_modulev3/encoding_dsv4.py")
    max_tokenizer = ARCH / "deepseekV4_modulev3/tokenizer.py"
    assert ast.dump(render_prompt_source(max_tokenizer)) == ast.dump(
        render_prompt_source(ARCH / "deepseekV4/tokenizer.py")
    ), "the two MAX DeepSeek-V4 render_prompt copies differ"
    render = max_render_prompt(max_tokenizer, reference.encode_messages)
    render_vendored = max_render_prompt(max_tokenizer, vendored.encode_messages)
    tok_path = Path(hf_hub_download(REPO, "tokenizer.json", revision=REVISION))
    assert hashlib.sha256(tok_path.read_bytes()).hexdigest() == TOKENIZER_SHA
    tok = Tokenizer.from_file(str(tok_path))
    cases: list[dict[str, Any]] = []

    def chat(name: str, messages: list, tools: list | None = None, agp: bool = True, **kwargs: Any) -> dict:
        assert all(c["name"] != name for c in cases), name
        case = {"name": name, "kind": "chat", "messages": messages, "tools": tools,
                "add_generation_prompt": agp, "kwargs": kwargs}
        if gap := wire_gap(messages):
            case["wire_gap"] = gap
        rendered = copy.deepcopy(messages)
        if not agp:
            assert messages or tools, f"{name}: nothing for the trailing system message to follow"
            rendered.append({"role": "system", "content": ""})
        outcomes = []
        for renderer in (render, render_vendored):
            try:
                outcomes.append(renderer(copy.deepcopy(rendered), copy.deepcopy(tools), copy.deepcopy(kwargs)))
            except Exception as error:
                outcomes.append(error)
        prompt, vendored_prompt = outcomes
        if isinstance(prompt, Exception):
            assert isinstance(vendored_prompt, Exception), f"{name}: MAX's copy renders what the reference refuses"
            case["ref_error"] = type(prompt).__name__
        else:
            assert prompt == vendored_prompt, f"{name}: MAX's copy renders differently"
            case["ref_prompt"] = prompt
            case["ref_ids"] = tok.encode(prompt, add_special_tokens=False).ids
        cases.append(case)
        return case

    def u(content: Any = "Hi", **extra: Any) -> dict:
        return {"role": "user", "content": content, **extra}

    def ai(content: Any = "Answer", **extra: Any) -> dict:
        return {"role": "assistant", "content": content, **extra}

    def call(arguments: Any, name: str = "weather", cid: str = "c1") -> dict:
        return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}

    def result(content: Any, cid: str = "c1") -> dict:
        return {"role": "tool", "tool_call_id": cid, "content": content}

    def sysm(content: Any = "Be brief", **extra: Any) -> dict:
        return {"role": "system", "content": content, **extra}

    def dev(content: Any = "Follow the rules", **extra: Any) -> dict:
        return {"role": "developer", "content": content, **extra}

    weather = {"type": "function", "function": {"name": "weather", "description": "天気を調べる",
               "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
    ping = {"type": "function", "function": {"name": "ping", "parameters": {"type": "object", "properties": {}}}}
    nested = {"type": "function", "function": {"name": "book", "description": "Book a trip",
              "parameters": {"type": "object", "properties": {
                  "legs": {"type": "array", "items": {"type": "object", "properties": {
                      "from": {"type": "string"}, "to": {"type": "string"}, "date": {"type": "string", "format": "date"}}}},
                  "budget": {"type": "number", "minimum": 0.5}, "flexible": {"type": "boolean", "default": False}}}}}
    history = [u("First"), ai("Answer", reasoning_content="Earlier thought"), u("Second")]
    thinking_flags = {"thinking": {}, "chat": {"thinking": False}}

    for i in range(1, 5):
        source = json.loads((args.official / f"test_input_{i}.json").read_text())
        messages, tools = (source["messages"], source.get("tools")) if isinstance(source, dict) else (source, None)
        # The official vectors call the encoder with no effort, which is `low`.
        kwargs = {"thinking": False} if i == 4 else {"reasoning_effort": "low"}
        case = chat(f"official_{i}", messages, tools, **kwargs)
        assert case["ref_prompt"] == (args.official / f"test_output_{i}.txt").read_text(), f"official {i}"
        case["official_input_sha256"] = hashlib.sha256((args.official / f"test_input_{i}.json").read_bytes()).hexdigest()
        case["official_output_sha256"] = hashlib.sha256((args.official / f"test_output_{i}.txt").read_bytes()).hexdigest()

    # Effort and thinking, as MAX's render_prompt maps them.
    for effort in [None, "none", "minimal", "low", "medium", "high", "xhigh", "max", "bogus", "None", " none", "HIGH",
                   "", 50, 1.5, 0, True, False, {}, []]:
        chat(f"effort_{effort!r}", [u()], reasoning_effort=effort)
    chat("effort_absent", [u()])
    for effort in ["max", "low", "none", None]:
        chat(f"chat_effort_{effort!r}", [u()], thinking=False, reasoning_effort=effort)
    for key in ["thinking", "enable_thinking"]:
        for value in [True, False, None, "", 0, 1, "no", []]:
            chat(f"{key}_{value!r}", [u()], **{key: value})
    chat("thinking_false_enable_true", [u()], thinking=False, enable_thinking=True)
    chat("thinking_true_enable_false", [u()], thinking=True, enable_thinking=False)
    chat("thinking_true_effort_none", [u()], thinking=True, reasoning_effort="none")
    chat("thinking_mode_chat_is_not_read", [u()], thinking_mode="chat")
    chat("orchestrator_off_kwargs", [u()], thinking=False, enable_thinking=False, thinking_mode="disabled")
    chat("orchestrator_on_kwargs", [u()], thinking=True, enable_thinking=True, thinking_mode="enabled")
    chat("drop_thinking_zero", history, drop_thinking=0)
    chat("unread_options", [u()], context=[u("old")], add_default_bos_token=False, response_format={"type": "json_object"})

    # System and developer turns.
    for mode, flags in thinking_flags.items():
        chat(f"system_first_{mode}", [sysm(), u()], **flags)
        chat(f"system_empty_{mode}", [sysm(""), u()], **flags)
        chat(f"system_null_{mode}", [sysm(None), u()], **flags)
        chat(f"system_mid_{mode}", [u(), ai(), sysm("New instructions"), u("Again")], **flags)
        chat(f"system_two_{mode}", [sysm("One"), sysm("Two"), u()], **flags)
        chat(f"system_last_{mode}", [u(), ai(), sysm("Trailing")], **flags)
        chat(f"system_only_{mode}", [sysm()], **flags)
        chat(f"system_response_format_{mode}", [sysm(response_format={"type": "object", "n": 1.0}), u()], **flags)
        chat(f"tools_no_system_{mode}", [u("Weather in Tokyo?")], tools=[weather], **flags)
        chat(f"tools_with_system_{mode}", [sysm(), u("Weather in Tokyo?")], tools=[weather, ping, nested], **flags)
        chat(f"tools_developer_first_{mode}", [dev(), u("Weather?")], tools=[weather], **flags)
        chat(f"developer_only_{mode}", [dev()], **flags)
        chat(f"developer_after_user_{mode}", [u(), ai("ok", reasoning_content="r0"), dev("Now in French")], **flags)
        chat(f"developer_before_last_user_{mode}", [dev("Old rule"), u(), ai("ok", reasoning_content="r0"), u("Next")], **flags)
        chat(f"developer_tools_turn_{mode}", [dev("Use tools", tools=[weather]), u("Weather?")], **flags)
        chat(f"developer_response_format_{mode}", [dev("JSON please", response_format={"type": "object"})], **flags)
    chat("developer_before_last_user_keep", [dev("Old rule"), u(), ai("ok"), u("Next")], drop_thinking=False)
    chat("err_developer_empty", [dev("")])
    chat("err_developer_null", [dev(None)])
    chat("err_developer_list", [dev([{"type": "text", "text": "x"}])])
    chat("tools_empty_messages", [], tools=[weather])
    chat("empty_messages", [])
    chat("err_tool_without_function", [u()], tools=[{"type": "function", "name": "weather"}])

    # Tool calls and their results.
    arguments = [
        '{"city": "東京"}',
        '{"n": 1, "f": 1.5, "b": true, "x": null, "l": [1, "a", {"k": [null]}], "o": {"k": "v", "e": {}}}',
        '{"big": 18446744073709551616, "neg": -9223372036854775809, "tiny": 1e-07, "huge": 1e+21, "one": 1.0}',
        '{"a": 1, "a": 2, "b": 3}',
        '{"s": "line\\nbreak \\"quoted\\" \\u00e9 \\ud83d\\ude00 tab\\t"}',
        '{"html": "<b>&amp;</b>", "dsml": "</｜DSML｜parameter>", "think": "</think>"}',
        '{}',
        '  {"padded": true}  ',
        'raw text',
        '',
        '{"unterminated": ',
        '1',
        '[1, 2]',
        'null',
        '"raw"',
        {"native": "dict"},
        None,
        42,
        ["native", "list"],
    ]
    for i, argument in enumerate(arguments):
        chat(f"arguments_{i}", [u(), ai("", reasoning_content="Reason", tool_calls=[call(argument)]), result("Result")], tools=[weather])
    chat("err_call_without_arguments", [u(), ai("", tool_calls=[{"id": "c1", "function": {"name": "weather"}}]), result("x")])
    chat("err_call_without_function", [u(), ai("", tool_calls=[{"id": "c1", "name": "weather"}]), result("x")])
    chat("call_name_null", [u(), ai("", tool_calls=[{"id": "c1", "function": {"name": None, "arguments": "{}"}}]), result("x")])
    chat("parallel_calls_sorted_results", [u(), ai("Checking.", tool_calls=[call('{"city": "A"}', cid="a"), call('{"city": "B"}', cid="b"), call('{}', name="ping", cid="c")]),
                                           result("C", "c"), result("A", "a"), result("B", "b")], tools=[weather, ping])
    chat("results_split_by_user", [u(), ai("", tool_calls=[call("{}", cid="a"), call("{}", cid="b")]), result("Second", "b"), u("Between"), result("First", "a")], tools=[weather])
    chat("result_list_content", [u(), ai("", tool_calls=[call("{}")]), result([{"type": "text", "text": "one"}, {"type": "image"}, {"type": "text", "text": "two"}])])
    chat("result_null_content", [u(), ai("", tool_calls=[call("{}")]), result(None)])
    chat("result_absent_content", [u(), ai("", tool_calls=[call("{}")]), {"role": "tool", "tool_call_id": "c1"}])
    chat("result_number_content", [u(), ai("", tool_calls=[call("{}")]), result(7)])
    chat("result_unknown_id", [u(), ai("", tool_calls=[call("{}", cid="a"), call("{}", cid="b")]), result("X", "zzz"), result("B", "b"), result("A", "a")])
    chat("orphan_tool", [result("lonely")])
    chat("consecutive_users", [u("one"), u("two"), u("three")])
    chat("user_null_content", [u(None)])
    chat("user_list_content", [u([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])])
    chat("assistant_content_and_calls", [u(), ai("Let me look.", reasoning_content="Plan", tool_calls=[call('{"city": "Paris"}')]), result("Sunny")], tools=[weather])

    # Which reasoning survives: the last user turn, tool-result turns included.
    tool_turn = [u("q1"), ai("a1", reasoning_content="r1"), u("q2"),
                 ai("", reasoning_content="r2", tool_calls=[call('{"city": "Oslo"}')]), result("value")]
    for mode, flags in thinking_flags.items():
        for drop in [True, False]:
            chat(f"history_{mode}_drop_{drop}", history, drop_thinking=drop, **flags)
            chat(f"tool_turn_{mode}_drop_{drop}", tool_turn, drop_thinking=drop, **flags)
            chat(f"tool_turn_with_tools_{mode}_drop_{drop}", tool_turn, tools=[weather], drop_thinking=drop, **flags)
            chat(f"tool_turn_answered_{mode}_drop_{drop}", tool_turn + [ai("Done", reasoning_content="r3"), u("q3")], drop_thinking=drop, **flags)
        chat(f"no_generation_{mode}", history, agp=False, **flags)
        chat(f"no_generation_tool_turn_{mode}", tool_turn, agp=False, **flags)
        chat(f"prefill_{mode}", [u("Q?"), ai("My guess is")], **flags)
        chat(f"prefill_with_reasoning_{mode}", [u("Q?"), ai("My guess is", reasoning_content="Hmm")], **flags)
        chat(f"assistant_wo_eos_{mode}", [u(), ai("Partial", wo_eos=True)], **flags)
        chat(f"latest_reminder_{mode}", [sysm(), {"role": "latest_reminder", "content": "2026-11-12, Paris"}, u(), ai()], **flags)
        chat(f"latest_reminder_last_{mode}", [u(), {"role": "latest_reminder", "content": "Remember"}], **flags)
        for task in ["action", "query", "authority", "domain", "title", "read_url"]:
            chat(f"task_{task}_{mode}", [u(task=task), ai("Task result")], **flags)
    chat("task_bad", [u(task="bad"), ai("x")])
    chat("task_bad_unreached", [u(task="bad"), u("next")])
    chat("task_user_not_merged", [u("one", task="query"), u("two"), ai("x")])
    chat("latest_reminder_null", [u(), {"role": "latest_reminder", "content": None}, ai()])
    chat("unknown_role_before_last_user", [{"role": "narrator", "content": "x"}, u()])
    chat("err_unknown_role_chat", [{"role": "narrator", "content": "x"}, u()], thinking=False)
    chat("err_unknown_role_last", [u(), {"role": "narrator", "content": "x"}])

    # Text that spells special tokens, and other text edges.
    for name, text in [
        ("think_tags", "<think>inner</think> after"),
        ("dsml", "｜DSML｜ and <｜DSML｜tool_calls>"),
        ("v41_system_token", "<｜System｜>not a token here"),
        ("image_tokens", "<｜image｜> <｜image2｜> <｜deepseek_image｜>"),
        ("eos_bos", "<｜end▁of▁sentence｜><｜begin▁of▁sentence｜>"),
        ("unicode", "café café 東京 🙂 ​﻿ ̸ עברית"),
        ("whitespace", "  leading\n\n\ttabs   \r\n trailing  "),
        ("long_digits", "1234567890123 3.14159 -0.0"),
    ]:
        chat(f"text_{name}", [sysm(text), u(text), ai(text, reasoning_content=text), u(text)], drop_thinking=False)
    chat("multiline_tool_schema", [u()], tools=[{"type": "function", "function": {"name": "f", "description": "a\nb \"q\" 東京", "parameters": {}}}])

    for name, body in [
        ("added_soup", "<｜System｜><think></think>｜DSML｜<｜DSML｜<｜image｜><｜image2｜><｜table｜><｜/table>｜<｜place▁holder▁no▁799｜><｜deepseek_image｜><｜action｜>"),
        ("mark_seams", "<｜User｜≯́<｜System｜>́<think≯｜DSML｜́"),
    ]:
        ids = tok.encode(body, add_special_tokens=False).ids
        cases.append({"name": name, "kind": "text", "text": body, "ref_ids": ids,
                      "decode_keep": tok.decode(ids, skip_special_tokens=False),
                      "decode_skip": tok.decode(ids, skip_special_tokens=True)})

    document = {
        "reference": {
            "repo": REPO, "revision": REVISION, "tokenizer_json_sha256": TOKENIZER_SHA,
            "encoding_sha256": ENCODING_SHA,
            "max_tokenizer_py_sha256": hashlib.sha256(max_tokenizer.read_bytes()).hexdigest(),
            "tokenizers": tokenizers.__version__,
            "renderer": "MAX deepseekV4_modulev3/tokenizer.py render_prompt over the checkpoint's encode_messages",
            "add_generation_prompt_false": "renders as if an empty system message followed the conversation",
            "wire_gap": "why the OpenAI wire cannot carry a case's messages as written; the ingress replay skips it",
            "command": "python3 tokenizer/testdata/oracle/gen_deepseek_v4_edge_goldens.py --encoding <checkpoint>/encoding/encoding_dsv4.py --official <checkpoint>/encoding/tests",
        },
        "cases": cases,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "deepseek_v4_edge_goldens.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n")
    print(f"{len(cases)} cases; {sum('ref_error' in c for c in cases)} refusals; "
          f"{sum('wire_gap' in c for c in cases)} not carried by the wire; 4 official byte-identical vectors")


if __name__ == "__main__":
    main()
