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
"""Generate the committed Hy4-preview edge-case goldens.

Reference: tencent/Hy4-preview-FP8 rev 4215ec29 (tokenizer.json + chat_template.jinja)
through transformers 5.17.0, rendered as MAX Serve renders a chat request:

- kwargs pass through hf_oracle's `normalize_hy4_reasoning_kwargs`, a port of
  `normalize_hy4_reasoning_effort` (hy_v4/tokenizer.py);
- tool-call `arguments` strings are decoded to mappings (hf_oracle's
  `normalize_tool_call_arguments`, the serve parser's rule);
- the rendered prompt is encoded with `add_special_tokens=False`
  (TextTokenizer's chat path).

Each chat case keeps the client kwargs (`kwargs`) and what MAX hands the
template (`max_kwargs`). A case named `err_*` must be refused by the reference.

Regenerate (needs `transformers==5.17.0` and a warm HF cache or network):

    python gen_hy4_edge_goldens.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_oracle import (  # noqa: E402
    normalize_hy4_reasoning_kwargs,
    normalize_tool_call_arguments,
)

REPO = "tencent/Hy4-preview-FP8"
REVISION = "4215ec29de873a998e849cee902654490c7ff4d1"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / "crates/tokenizer-models/testdata/hy4_edge_goldens.json"
)

CASES: list[dict[str, Any]] = []


def text(name: str, value: str) -> None:
    CASES.append({"kind": "text", "name": name, "text": value})


def chat(
    name: str,
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None = None,
    add_generation_prompt: bool = True,
    **kwargs: Any,
) -> None:
    CASES.append(
        {
            "kind": "chat",
            "name": name,
            "messages": messages,
            "tools": tools,
            "add_generation_prompt": add_generation_prompt,
            "kwargs": kwargs,
        }
    )


def u(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def s(content: Any) -> dict[str, Any]:
    return {"role": "system", "content": content}


def a(content: Any, **extra: Any) -> dict[str, Any]:
    return {"role": "assistant", "content": content, **extra}


def call(id_: str | None, name: str, args: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": args}}
    if id_ is not None:
        out["id"] = id_
    return out


def tool(id_: str | None, content: Any) -> dict[str, Any]:
    out: dict[str, Any] = {"role": "tool", "content": content}
    if id_ is not None:
        out["tool_call_id"] = id_
    return out


# --- text: the three-stage pre-tokenizer, the vocabulary, added tokens --------
text("digits_runs", "1 12 123 1234 12345 1234567 3.14159 2024-10-01")
text("digits_unicode", "٠١٢٣ ０１２３ ¹²³ ⅠⅡⅢ")
text("cjk_zh", "我们今天要去北京大学参加一个学术会议。")
text("cjk_ja", "日本語の文章にはひらがな、カタカナ、漢字が混ざります。")
text("cjk_ko", "안녕하세요 세계. 이것은 테스트입니다.")
text("mixed_scripts", "中文English混合text测试123")
text("punct_ascii_letters", "a.b,c /usr/bin ./run --flag=x #tag @user $HOME")
text("contractions_not_special", "she said 'it's fine', they've we'll I'd don't")
text("camel_and_marks", "HelloWorld HTTPServer cafe\u0301 क्षत्रिय")
text("code_python", "def f(x):\n    return {'a': x ** 2}  # comment\n\n\nclass A:\n\tpass\n")
text("emoji", "👨‍👩‍👧‍👦 🏳️‍🌈 🇯🇵 👍🏽 ❤️")
text("control_chars", "a\x00b\x07c\x1fd\x7fe")
text("ws_runs", "a  b   c    d\n\n\nb\r\n\r\nc\n \n d\t\t x\u00a0y\u3000z   ")
for n in (63, 64, 65, 513):
    text(f"ws_spaces_{n}_then_word", " " * n + "word")
ADDED_SAMPLE = [
    "<｜hy_start:opensource｜>",
    "<｜hy_middle:opensource｜>",
    "<｜hy_end:opensource｜>",
    "<｜hy_pad:opensource｜>",
    "<think:opensource>",
    "</think:opensource>",
    "<tool_calls:opensource>",
    "</tool_calls:opensource>",
    "<tool_call:opensource>",
    "</tool_call:opensource>",
    "<arg_key:opensource>",
    "</arg_key:opensource>",
    "<arg_value:opensource>",
    "</arg_value:opensource>",
    "<tool_response:opensource>",
    "</tool_response:opensource>",
    "<｜reasoning_mode:opensource｜>",
]
text("added_glued", "".join(ADDED_SAMPLE))
for i, token in enumerate(ADDED_SAMPLE):
    text(f"added_{i:02d}_in_context", f"a{token}b {token}\n{token}中  {token}\t")
text("added_near_misses", "<think> </think <tool_call> <｜hy_start｜> <|hy_end:opensource|>")

# --- chat ------------------------------------------------------------------------
WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city. 中文描述",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
    },
}
SEARCH = {
    "type": "function",
    "function": {
        "name": "search",
        "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
        "strict": True,
    },
}
DEFERRED = {"type": "function", "function": {"name": "later", "defer_loading": True}}

chat("user_only", [u("Hello!")])
chat("user_only_no_gen_prompt", [u("Hello!")], add_generation_prompt=False)
chat("system_and_user", [s("You are terse."), u("hi")])
chat("empty_system", [s(""), u("hi")])
chat("second_system_mid_conversation", [s("first"), u("hi"), s("second"), u("again")])
chat("system_not_first", [u("hi"), s("late system")])
chat(
    "multi_turn",
    [s("Be brief."), u("q1"), a("a1"), u("q2"), a("a2"), u("q3")],
)
chat(
    "multi_turn_reasoning_history_dropped",
    [u("q1"), a("a1", reasoning_content="r1"), u("q2")],
)
chat(
    "reasoning_after_last_user_kept",
    [u("q1"), a("a1", reasoning_content="r1")],
)
chat(
    "reasoning_after_last_user_kept_gen_prompt_off",
    [u("q1"), a("a1", reasoning_content="r1")],
    add_generation_prompt=False,
)
chat(
    "preserved_thinking_kwarg_keeps_history",
    [u("q1"), a("a1", reasoning_content="r1"), u("q2")],
    preserved_thinking=True,
)
chat(
    "last_assistant_with_gen_prompt_no_new_turn",
    [u("q1"), a("partial")],
)
chat(
    "raw_last_assistant_prefill",
    [u("q1"), a("partial answer")],
    raw_last_assistant=True,
)
chat(
    "fallback_strategy_retry",
    [u("q1"), a("draft", reasoning_content="think")],
    fallback_strategy="reasoning_toolcall_retry",
)
chat("null_content_user", [u(None)])
chat("newlines_in_content", [u("line1\n\nline2\n"), a("ok\n"), u("\n")])

# Tools declared.
chat("tools_no_system", [u("weather in Paris?")], tools=[WEATHER])
chat("tools_with_system", [s("Use tools."), u("weather?")], tools=[WEATHER, SEARCH])
chat("tools_with_empty_system", [s(""), u("weather?")], tools=[WEATHER])
chat("tools_strict_and_deferred", [u("x")], tools=[WEATHER, SEARCH, DEFERRED])
chat("tools_empty_list", [u("x")], tools=[])
chat("tools_flat_shape", [u("x")], tools=[WEATHER["function"]])
chat(
    "tools_history_reasoning_preserved",
    [u("q1"), a("a1", reasoning_content="r1"), u("q2")],
    tools=[WEATHER],
)

# Tool calls and tool results.
chat(
    "tool_call_and_result",
    [
        u("weather in Paris?"),
        a("", tool_calls=[call("call_1", "get_weather", '{"city": "Paris", "days": 3}')]),
        tool("call_1", '{"temp": 21}'),
    ],
    tools=[WEATHER],
)
chat(
    "tool_call_with_reasoning_and_content",
    [
        u("weather?"),
        a(
            "Let me check.",
            reasoning_content="need the tool",
            tool_calls=[call("c1", "get_weather", '{"city": "北京"}')],
        ),
        tool("c1", "晴"),
        a("It is sunny.", reasoning_content="done"),
        u("thanks"),
    ],
    tools=[WEATHER],
)
chat(
    "parallel_calls_results_reordered",
    [
        u("two cities"),
        a(
            None,
            tool_calls=[
                call("a", "get_weather", '{"city": "A"}'),
                call("b", "get_weather", '{"city": "B"}'),
            ],
        ),
        tool("b", "result B"),
        tool("a", "result A"),
    ],
    tools=[WEATHER],
)
chat(
    "parallel_calls_missing_id_keeps_order",
    [
        u("two cities"),
        a(
            None,
            tool_calls=[
                call("a", "get_weather", '{"city": "A"}'),
                call("b", "get_weather", '{"city": "B"}'),
            ],
        ),
        tool("b", "result B"),
        tool(None, "result ?"),
    ],
    tools=[WEATHER],
)
chat(
    "parallel_calls_duplicate_id_keeps_order",
    [
        u("two cities"),
        a(
            None,
            tool_calls=[
                call("a", "get_weather", '{"city": "A"}'),
                call("b", "get_weather", '{"city": "B"}'),
            ],
        ),
        tool("a", "first"),
        tool("a", "second"),
    ],
    tools=[WEATHER],
)
chat(
    "call_without_id_does_not_reorder",
    [
        u("x"),
        a(None, tool_calls=[call(None, "get_weather", '{"city": "A"}'), call("b", "search", '{"q": "y"}')]),
        tool("b", "B"),
        tool("a", "A"),
    ],
    tools=[WEATHER, SEARCH],
)
chat(
    "typed_argument_values",
    [
        u("x"),
        a(
            None,
            tool_calls=[
                call(
                    "c",
                    "search",
                    json.dumps(
                        {"q": "plain", "n": 3, "f": 1.5, "b": True, "z": None, "l": [1, "二"], "o": {"k": "v"}},
                        ensure_ascii=False,
                    ),
                )
            ],
        ),
        tool("c", "ok"),
    ],
    tools=[SEARCH],
)
chat(
    "empty_arguments",
    [u("x"), a(None, tool_calls=[call("c", "search", "")]), tool("c", "")],
    tools=[SEARCH],
)
chat(
    "tool_results_then_user_then_more",
    [
        u("x"),
        a(None, tool_calls=[call("c", "search", '{"q": "1"}')]),
        tool("c", "r1"),
        u("y"),
        a(None, tool_calls=[call("d", "search", '{"q": "2"}')]),
        tool("d", "r2"),
    ],
    tools=[SEARCH],
    add_generation_prompt=True,
)
chat(
    "tool_result_without_tools_declared",
    [u("x"), a(None, tool_calls=[call("c", "search", '{"q": "1"}')]), tool("c", "r")],
)
chat(
    "err_malformed_arguments",
    [u("x"), a(None, tool_calls=[call("c", "search", "{not json")]), tool("c", "r")],
    tools=[SEARCH],
)

# Reasoning controls, every way a request can say them.
BASE = [s("sys"), u("q1"), a("a1", reasoning_content="r1"), u("q2")]
for effort in ["high", "no_think", "none", "low", "medium", "minimal", "xhigh", "max", "bogus", "HIGH", " none"]:
    chat(f"effort_{effort.strip() or 'blank'}{'_spaced' if effort != effort.strip() else ''}", BASE, reasoning_effort=effort)
chat("effort_absent", BASE)
chat("effort_none_no_system", [u("q")], reasoning_effort="none")
chat("effort_no_think_tools", [u("q")], tools=[WEATHER], reasoning_effort="no_think")
chat("effort_number", BASE, reasoning_effort=3)
chat("err_effort_null", BASE, reasoning_effort=None)
for key in ("enable_thinking", "thinking"):
    for value in (True, False, None, 0, 1, "", "yes"):
        chat(f"toggle_{key}_{json.dumps(value)}", BASE, **{key: value})
chat("toggle_true_effort_none", BASE, enable_thinking=True, reasoning_effort="none")
chat("toggle_false_effort_high", BASE, enable_thinking=False, reasoning_effort="high")
chat("toggles_disagree", BASE, enable_thinking=True, thinking=False)
chat("no_think_gen_prompt_off", BASE, add_generation_prompt=False, reasoning_effort="no_think")
chat(
    "no_think_tools_history",
    [u("x"), a("a", reasoning_content="r", tool_calls=[call("c", "search", '{"q": "1"}')]), tool("c", "r")],
    tools=[SEARCH],
    reasoning_effort="no_think",
)

# A conversation growing one turn at a time, for the prompt cache.
GROW = [
    s("You help."),
    u("first"),
    a("one", reasoning_content="t1"),
    u("second"),
    a(None, tool_calls=[call("g", "get_weather", '{"city": "Oslo"}')]),
    tool("g", "cold"),
    a("It is cold."),
    u("third"),
]
for n in range(2, len(GROW) + 1):
    chat(f"grow_{n:02d}", GROW[:n], tools=[WEATHER])


def render(tok: Any, case: dict[str, Any]) -> tuple[str | None, str | None]:
    try:
        rendered = tok.apply_chat_template(
            normalize_tool_call_arguments(copy.deepcopy(case["messages"])),
            tools=case["tools"],
            add_generation_prompt=case["add_generation_prompt"],
            tokenize=False,
            **case["max_kwargs"],
        )
    except Exception as e:  # noqa: BLE001 - the error is the golden
        return None, f"{type(e).__name__}: {e}"
    assert isinstance(rendered, str)
    return rendered, None


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="goldens file to write")
    args = p.parse_args()
    names = [c["name"] for c in CASES]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        print(f"duplicate case names: {sorted(dupes)}", file=sys.stderr)
        return 1

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    assert len(tok) == 120_832, f"tokenizer length {len(tok)}"
    for case in CASES:
        if case["kind"] == "chat":
            case["max_kwargs"] = normalize_hy4_reasoning_kwargs(case["kwargs"])
            rendered, err = render(tok, case)
            if case["name"].startswith("err_") != (err is not None):
                print(f"{case['name']}: HF {'refused' if err else 'accepted'} it ({err})", file=sys.stderr)
                return 1
            if err is not None:
                case["hf_error"] = err
                continue
            case["hf_text"] = rendered
            ids = tok.encode(rendered, add_special_tokens=False)
        else:
            ids = tok.encode(case["text"], add_special_tokens=False)
        case["hf_ids"] = list(ids)
        case["hf_decode_skip"] = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    args.out.write_text(json.dumps(CASES, ensure_ascii=False, indent=None), encoding="utf-8")
    chats = sum(c["kind"] == "chat" for c in CASES)
    print(f"{len(CASES)} cases ({chats} chat) -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
