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
"""Generate the committed GLM-5 edge-case goldens.

The goldens carry HF's expected token ids and decodes, so the `Family::Glm5` fast
path is guarded offline on every presubmit: its vocab and GLM-5.3's template are
compiled in, and `crates/tokenizer-models/src/glm5.rs` replays every case
through it.

The cases target what is specific to this checkpoint:

- the pre-tokenizer: Llama 3's pattern, digit runs capped at three, and no
  normalizer, so a decomposed mark stays decomposed;
- `ignore_merges`: the rows only a whole pre-token reaches, alone, extended by a
  letter, and inside longer text;
- all 36 added tokens alone, in context and as near misses, including the 18
  `special: false` ones that survive `skip_special_tokens` and still split out
  of plain text (`/nothink` in the middle of a word);
- whitespace runs around the longest whitespace rows;
- decodes a stream can produce: a lone lead byte before a whole character, and
  the 24 ids past the tokenizer that the model's `vocab_size` still covers;
- GLM-5.3's template as MAX Serve renders it: `apply_chat_template` after MAX's
  own kwarg normalization (`glm5_1_modulev3/tokenizer.py`) and tool-argument decoding.
  That covers the effort ladder against `clear_thinking`, reasoning kept or
  cleared across turns, tool results re-sorted into call order (and left alone
  on a duplicate or missing id), `defer_loading`/`strict` tools, malformed
  arguments, content parts as MAX flattens them, and a conversation growing one
  turn at a time;
- template constructs GLM-5.3 relies on, rendered by jinja2 in transformers'
  own sandbox, for the Rust side to render alike.

Cases are restricted to what the FFI's typed `Message` can express: content is
a string or null. A content-part list reaches the encoder only as MAX flattens
it, text parts joined by a newline; the template's own join is recorded beside
it, since the two differ.

Regenerate (needs `transformers` and a warm HF cache or network):

    python gen_glm5_edge_goldens.py
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hf_oracle import normalize_tool_call_arguments  # noqa: E402

DEFAULT_REPO = "zai-org/GLM-5.3"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / "crates/tokenizer-models/testdata/glm5_edge_goldens.json"
)

CASES: list[dict[str, Any]] = []


def text(name: str, value: str) -> None:
    CASES.append({"kind": "text", "name": name, "text": value})


def decode(name: str, ids: list[int]) -> None:
    CASES.append({"kind": "decode", "name": name, "ids": ids})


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


def construct(name: str, template: str, **context: Any) -> None:
    CASES.append({"kind": "construct", "name": name, "template": template, "context": context})


# --- text: the pre-tokenizer regex ------------------------------------------------
text("digits_runs_of_one_to_four", "1 12 123 1234 12345 1234567 3.14159 2024-10-01")
text("digits_unicode", "٠١٢٣ ０１２３ ¹²³ ⅠⅡⅢ")
text("ascii_contractions", "she said 'it's fine', they've all we'll I'd we're I'm don't")
text("ascii_contractions_upper", "SHE SAID 'IT'S FINE', THEY'VE WE'LL I'D WE'RE I'M DON'T")
text("camel_case_is_one_piece", "HelloWorld HTTPServer getX parseJSON")
text("cjk_zh", "我们今天要去北京大学参加一个学术会议。")
text("cjk_ja", "日本語の文章にはひらがな、カタカナ、漢字が混ざります。")
text("cjk_ko", "안녕하세요 세계. 이것은 테스트입니다.")
text("cyrillic_greek", "Съешь же ещё этих мягких булок. Γειά σου Κόσμε")
text("mixed_scripts", "中文English混合text测试123")
text("combining_devanagari", "क्षत्रिय ज्ञान")
text("nfd_stays_decomposed", "cafe\u0301 re\u0301sume\u0301 A\u030a")
text("code_python", "def f(x):\n    return {'a': x ** 2}  # comment\n\n\nclass A:\n\tpass\n")
text("emoji_zwj_and_flags", "👨‍👩‍👧‍👦 🏳️‍🌈 🇯🇵🇺🇸 👍🏽 ❤️")

# --- text: whitespace, where `\s+(?!\S)` and `\s*[\r\n]+` decide -----------------
text("ws_runs_before_word", "a  b   c    d")
text("ws_trailing", "word   ")
text("ws_newline_runs", "a\n\n\nb\r\n\r\nc\n \n d")
text("ws_tabs_and_nbsp", "\t\ta\u00a0\u00a0b\u3000c")
for n in (511, 512, 513, 1025):
    text(f"ws_spaces_{n}", " " * n)
    text(f"ws_spaces_{n}_then_word", " " * n + "word")
    text(f"ws_newlines_{n}", "\n" * n)

# --- text: rows only `ignore_merges` reaches --------------------------------------
for i, word in enumerate([" 参考", " качестве", " имущества", " самостоятель"]):
    text(f"whole_row_{i}_alone", word)
    text(f"whole_row_{i}_extended", word + "x")
    text(f"whole_row_{i}_doubled", word + word)
    text(f"whole_row_{i}_in_text", f"see{word}, and{word}.")

# --- text: every added token alone, in context, and near misses ----------------
ADDED = [
    "<|endoftext|>",
    "[MASK]",
    "[gMASK]",
    "[sMASK]",
    "<sop>",
    "<eop>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|observation|>",
    "<|begin_of_image|>",
    "<|end_of_image|>",
    "<|begin_of_video|>",
    "<|end_of_video|>",
    "<|begin_of_audio|>",
    "<|end_of_audio|>",
    "<|begin_of_transcription|>",
    "<|end_of_transcription|>",
    "<|code_prefix|>",
    "<|code_middle|>",
    "<|code_suffix|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<arg_key>",
    "</arg_key>",
    "<arg_value>",
    "</arg_value>",
    "/nothink",
    "<|begin_of_box|>",
    "<|end_of_box|>",
    "<|image|>",
    "<|video|>",
]
text("added_all_glued", "".join(ADDED))
for i, token in enumerate(ADDED):
    text(f"added_{i:02d}_alone", token)
    text(f"added_{i:02d}_in_context", f"a{token}b {token}\n{token}中  {token}\t")
text("gmask_sop_prefix", "[gMASK]<sop><|system|>hi<|user|>hello<|assistant|><think>")
text("nothink_mid_word", "use /nothinking now, or/nothink or /nothink.")
text(
    "added_near_misses",
    "<think <think > </think <THINK> [gMASK <sop <|user| <arg_key <tool_call/ /nothin",
)

# --- decode: what a stream can hold ----------------------------------------------
# 126 is the lone byte 0xC2 and 12985 is "»" (C2 BB): the lead byte is invalid, and
# the character after it is whole.
decode("lead_byte_then_whole_char", [126, 12985])
decode("padding_ids_between_text", [6023, 154856, 154870, 154879, 6023])
decode("specials_and_markers", [154822, 154824, 154827, 6023, 154841, 6023, 154842, 154820])
decode("tool_call_markers", [154843, 6023, 154847, 6023, 154848, 154849, 6023, 154850, 154844])


# --- chat: GLM-5.3's template, as MAX Serve renders it ---------------------------
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "City name"},
                "unit": {"type": "string", "enum": ["c", "f"]},
            },
            "required": ["city"],
        },
    },
}
SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "search",
        "description": "Search the web, résumé 中文 🙂",
        "parameters": {
            "type": "object",
            "properties": {
                "q": {"type": "string"},
                "limit": {"type": "integer", "default": 10},
                "threshold": {"type": "number", "default": 0.5},
            },
            "required": ["q"],
        },
    },
}
DEFERRED_TOOL = {
    "type": "function",
    "function": {"name": "lazy", "parameters": {"type": "object"}},
    "defer_loading": True,
}
STRICT_TOOL = {
    "type": "function",
    "function": {"name": "exact", "strict": True, "parameters": {"type": "object"}},
    "strict": True,
}
TOOLS = [WEATHER_TOOL, SEARCH_TOOL]


def u(content: Any) -> dict[str, Any]:
    return {"role": "user", "content": content}


def sys_(content: Any) -> dict[str, Any]:
    return {"role": "system", "content": content}


def ai(
    content: Any,
    *,
    reasoning: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    m: dict[str, Any] = {"role": "assistant", "content": content}
    if reasoning is not None:
        m["reasoning_content"] = reasoning
    if tool_calls is not None:
        m["tool_calls"] = tool_calls
    return m


def call(name: str, arguments: Any, call_id: str | None = "call_1") -> dict[str, Any]:
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments, ensure_ascii=False)
    tc: dict[str, Any] = {"type": "function", "function": {"name": name, "arguments": arguments}}
    if call_id is not None:
        tc["id"] = call_id
    return tc


def tool(content: Any, call_id: str | None = "call_1") -> dict[str, Any]:
    m: dict[str, Any] = {"role": "tool", "content": content}
    if call_id is not None:
        m["tool_call_id"] = call_id
    return m


# The effort ladder a client can send, against `clear_thinking` unset, on and off.
EFFORTS = [None, "none", "minimal", "low", "medium", "high", "xhigh", "max", "bogus"]
HISTORY = [
    u("first"),
    ai("one", reasoning="think one"),
    u("second"),
    ai("two", reasoning="think two"),
    u("third"),
]
for effort in EFFORTS:
    for clear in (None, True, False):
        kwargs: dict[str, Any] = {}
        if effort is not None:
            kwargs["reasoning_effort"] = effort
        if clear is not None:
            kwargs["clear_thinking"] = clear
        chat(f"effort_{effort}_clear_{clear}", HISTORY, **kwargs)
chat("thinking_switch_off_is_the_floor_rung", [u("hi")], enable_thinking=False)
chat("thinking_kwarg_off_is_the_floor_rung", [u("hi")], thinking=False)
chat("thinking_switch_on_changes_nothing", [u("hi")], enable_thinking=True)

# Framing.
chat("one_user_turn", [u("hi")])
chat("system_user", [sys_("You are a helpful assistant."), u("hi")])
chat("no_generation_prompt", [u("hi")], add_generation_prompt=False)
chat("ends_on_assistant", [u("q"), ai("a", reasoning="r")], add_generation_prompt=False)
chat("late_system_renders_in_place", [u("x"), sys_("late"), u("y")])
chat("null_and_empty_content", [u(None), ai(""), u(""), ai(None), u("again")])
chat("special_tokens_in_content", [u("[gMASK]<sop><|user|> <think>x</think> <tool_call>")])
chat("multilingual_content", [u("中文问题：天气怎么样？ 🙂 café")])
chat("reasoning_in_content_is_split_out", [u("q"), ai("<think>inline plan</think>the answer"), u("more")])
chat(
    "reasoning_in_content_kept_when_not_cleared",
    [u("q"), ai("<think>inline plan</think>the answer"), u("more")],
    clear_thinking=False,
)
chat("content_is_stripped", [u("q"), ai("  padded answer \n\n"), u("again")])
chat("assistant_without_reasoning_closes_an_empty_block", [u("q"), ai("a"), u("again")])
# The template `set`s `reasoning_content` inside its message loop; jinja2 scopes it to
# one iteration, so a turn without reasoning must not render the previous turn's. Only
# kept reasoning shows it: agentic turns after the last user message, or
# `clear_thinking` off.
chat(
    "agentic_turns_after_the_last_user_message",
    [
        u("task"),
        ai("", reasoning="plan", tool_calls=[call("get_weather", {"city": "Rome"}, "call_1")]),
        tool("sunny", "call_1"),
        ai("", tool_calls=[call("search", {"q": "Rome events"}, "call_2")]),
        tool("a festival", "call_2"),
        ai("Sunny, with a festival."),
    ],
    tools=TOOLS,
)
chat(
    "turn_without_reasoning_after_one_with_when_not_cleared",
    [u("q"), ai("a", reasoning="r1"), ai("b"), u("again"), ai("c"), u("more")],
    clear_thinking=False,
)

# Tools.
chat("tools_none", [u("hi")], tools=None)
chat("tools_empty_list", [u("hi")], tools=[])
chat("tools_one", [u("hi")], tools=[WEATHER_TOOL])
chat("tools_two_with_system", [sys_("sys"), u("hi")], tools=TOOLS)
chat("tools_defer_loading_and_strict", [u("hi")], tools=[WEATHER_TOOL, DEFERRED_TOOL, STRICT_TOOL])
chat(
    "toolcall_round_trip",
    [
        u("Weather in Paris?"),
        ai(None, reasoning="need the tool", tool_calls=[call("get_weather", {"city": "Paris", "unit": "c"})]),
        tool('{"temp": 21, "sky": "clear"}'),
        ai("It is 21°C and clear."),
        u("And Tokyo?"),
    ],
    tools=TOOLS,
)
chat(
    "toolcall_argument_value_types",
    [
        u("types"),
        ai(
            "",
            tool_calls=[
                call(
                    "search",
                    {
                        "q": "x",
                        "limit": 12345678901234,
                        "threshold": 1e-7,
                        "flag": True,
                        "off": False,
                        "none": None,
                        "list": [1, 2.5, "s"],
                        "obj": {"k": "v", "中": "文"},
                    },
                )
            ],
        ),
    ],
    tools=TOOLS,
)
chat("toolcall_empty_arguments", [u("go"), ai("", tool_calls=[call("get_weather", "")])], tools=TOOLS)
for label, args in [
    ("malformed", "not valid json {"),
    ("null", "null"),
    ("list", "[]"),
    ("number", "42"),
]:
    chat(f"err_toolcall_{label}_arguments", [u("go"), ai("", tool_calls=[call("get_weather", args)])], tools=TOOLS)
chat(
    "toolcall_without_tools_declared",
    [u("go"), ai("calling", tool_calls=[call("get_weather", {"city": "Rome"})]), tool("ok")],
)

# Tool results: re-sorted into the order of the calls, unless an id is missing or
# repeated, which leaves them in arrival order.
PARALLEL = ai(
    "",
    reasoning="both at once",
    tool_calls=[
        call("get_weather", {"city": "東京"}, "call_a"),
        call("search", {"q": "rain", "limit": 3}, "call_b"),
        call("get_weather", {"city": "Oslo"}, "call_c"),
    ],
)
chat("results_in_call_order", [u("all"), PARALLEL, tool("A", "call_a"), tool("B", "call_b"), tool("C", "call_c")], tools=TOOLS)
chat("results_out_of_order_are_resorted", [u("all"), PARALLEL, tool("C", "call_c"), tool("A", "call_a"), tool("B", "call_b")], tools=TOOLS)
chat("results_with_a_missing_id_keep_arrival_order", [u("all"), PARALLEL, tool("C", "call_c"), tool("A", None), tool("B", "call_b")], tools=TOOLS)
chat("results_with_a_repeated_id_keep_arrival_order", [u("all"), PARALLEL, tool("C", "call_c"), tool("A", "call_a"), tool("A2", "call_a")], tools=TOOLS)
chat("results_with_an_unknown_id_keep_arrival_order", [u("all"), PARALLEL, tool("C", "call_c"), tool("X", "call_x"), tool("B", "call_b")], tools=TOOLS)
chat(
    "results_after_calls_without_ids_keep_arrival_order",
    [u("all"), ai("", tool_calls=[call("get_weather", {"city": "a"}, None), call("search", {"q": "b"}, None)]), tool("2", "call_2"), tool("1", "call_1")],
    tools=TOOLS,
)
chat("results_then_more_turns", [u("all"), PARALLEL, tool("B", "call_b"), tool("A", "call_a"), tool("C", "call_c"), ai("done"), u("thanks")], tools=TOOLS)
chat("orphan_tool_result", [u("hi"), tool("stray", "call_9")])

# Content parts reach the encoder flattened, as MAX joins them: text parts with a
# newline. The template's own join is recorded too (see `flatten`).
chat("content_parts_flattened", [u([{"type": "text", "text": "part one"}, {"type": "text", "text": "part two"}])])
chat(
    "content_parts_in_every_role",
    [
        sys_([{"type": "text", "text": "sys a"}, {"type": "text", "text": "sys b"}]),
        u([{"type": "text", "text": "q a"}, {"type": "text", "text": "q b"}]),
        ai([{"type": "text", "text": "ans a"}, {"type": "text", "text": "ans b"}]),
        u("next"),
    ],
)

# A conversation growing one turn at a time, which a cache must not shortcut: each
# new user turn moves `last_user_index`, so `clear_thinking` clears earlier
# reasoning after it.
GROWTH = [
    u("Plan a trip to Kyoto."),
    ai("Here is a plan.", reasoning="consider seasons"),
    u("Check the weather."),
    ai(
        "",
        reasoning="call both tools",
        tool_calls=[call("get_weather", {"city": "Kyoto"}, "call_w"), call("search", {"q": "Kyoto events"}, "call_s")],
    ),
    tool("events: festival", "call_s"),
    tool("sunny, 24C", "call_w"),
    ai("Sunny with a festival.", reasoning="summarize"),
    u("Book it."),
]
for n in range(1, len(GROWTH) + 1):
    for clear in (None, True):
        kwargs = {} if clear is None else {"clear_thinking": clear}
        chat(f"growth_{n:02d}_clear_{clear}", GROWTH[:n], tools=TOOLS, **kwargs)

# --- constructs: what GLM-5.3's template needs jinja2 to mean --------------------
construct(
    "break_in_nested_loops",
    "{%- set ns = namespace(n=0) -%}{%- for a in xs -%}{%- for b in xs -%}"
    "{%- if b > a -%}{%- break -%}{%- endif -%}{%- set ns.n = ns.n + 1 -%}"
    "{%- endfor -%}{%- endfor -%}{{ ns.n }}",
    xs=[1, 2, 3],
)
construct(
    "macro_returning_one_is_a_test",
    "{%- macro flag(x) -%}{%- if x -%}1{%- endif -%}{%- endmacro -%}"
    "{{ 'y' if flag(1) else 'n' }}{{ 'y' if flag(0) else 'n' }}",
)
construct(
    "dot_zero_indexing",
    "{{ m.content.0.type }}|{{ 'y' if m.content.0.output is defined else 'n' }}",
    m={"content": [{"type": "tool_reference"}]},
)
construct("split_last", "{{ s.split('</think>')[-1] }}|{{ s.split('</think>')[0].split('<think>')[-1] }}", s="a<think>r</think>b")
construct("strip_capitalize_replace", "[{{ s.strip() }}]{{ 'max' | capitalize }}{{ 'image_url' | replace('_url', '') | replace('input_', '') }}", s="  x \n")
construct(
    "is_string_mapping_iterable",
    "{%- for v in vs -%}{{ 's' if v is string }}{{ 'm' if v is mapping }}"
    "{{ 'i' if v is iterable and v is not mapping }};{%- endfor -%}",
    vs=["s", {"k": 1}, [1]],
)
construct(
    "visible_text_on_none",
    "{%- if c is string -%}S{%- elif c is iterable and c is not mapping -%}{%- for i in c -%}I{%- endfor -%}"
    "{%- elif c is not none -%}N{%- endif -%}|",
    c=None,
)
construct("bare_iterable_on_none", "{{ 'true' if c is iterable else 'false' }}", c=None)
construct("bool_printing", "{{ t }}|{{ f }}", t=True, f=False)
construct(
    "range_inclusive_and_loop_first",
    "{%- for k in range(1, 3 + 1) -%}{{ k }}{{ 'f' if loop.first }},{%- endfor -%}",
)
construct("items_order_and_tojson", "{%- for k, v in d.items() -%}{{ k }}={{ v | tojson(ensure_ascii=False) }};{%- endfor -%}", d={"b": [1, 2.5], "a": "中", "c": None, "d": True})
construct(
    "in_on_a_list",
    "{{ 'y' if 'low' in ['low', 'high'] else 'n' }}{{ 'y' if 'medium' in ['low', 'high'] else 'n' }}",
)
construct("trim_and_lstrip_blocks", "a\n  {% if true %}\n  b\n  {% endif %}\nc")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gen_glm5_edge_goldens", description=__doc__)
    p.add_argument("--repo", default=DEFAULT_REPO, help="HF repo to derive the goldens from")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="goldens file to write")
    return p.parse_args()


def max_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    """The chat-template kwargs MAX Serve's `GlmTokenizer` passes on for GLM-5.3.

    A port of `normalize_glm_reasoning_effort` (`max/.../glm5_1_modulev3/tokenizer.py`) with
    the rungs its probe finds in GLM-5.3's template: low and high below max, no
    switch.
    """
    options = dict(kwargs)
    effort = options.get("reasoning_effort")
    asks_none = (isinstance(effort, str) and effort.strip().lower() == "none") or any(
        key in options and not options[key] for key in ("enable_thinking", "thinking")
    )
    if asks_none:
        for dead in ("enable_thinking", "thinking"):
            options.pop(dead, None)
        options["reasoning_effort"] = "low"
        return options
    if not isinstance(effort, str):
        return options
    normalized = effort.strip().lower()
    if normalized in ("max", "xhigh"):
        options["reasoning_effort"] = "max"
    elif normalized == "minimal":
        options["reasoning_effort"] = "low"
    elif normalized in ("low", "high"):
        options["reasoning_effort"] = normalized
    else:
        options["reasoning_effort"] = "high"
    return options


def flatten(message: dict[str, Any]) -> dict[str, Any]:
    """`TextGenerationRequestMessage.flatten_content`: text parts joined by a newline."""
    content = message.get("content")
    if not isinstance(content, list):
        return message
    return {**message, "content": "\n".join(part["text"] for part in content)}


def render_ids(tok: Any, messages: list[Any], case: dict[str, Any]) -> tuple[list[int] | None, str | None]:
    try:
        ids = tok.apply_chat_template(
            normalize_tool_call_arguments(messages),
            tools=case["tools"],
            add_generation_prompt=case["add_generation_prompt"],
            tokenize=True,
            **case["max_kwargs"],
        )
    except Exception as e:  # noqa: BLE001 - the error is the golden
        return None, f"{type(e).__name__}: {e}"
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids), None


def jinja2_render(template: str, context: dict[str, Any]) -> str:
    """Renders in transformers' own chat-template sandbox."""
    from transformers.utils.chat_template_utils import _compile_jinja_template

    return _compile_jinja_template(template).render(**context)


def main() -> int:
    args = parse_args()
    names = [c["name"] for c in CASES]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        print(f"duplicate case names: {sorted(dupes)}", file=sys.stderr)
        return 1

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.repo)
    assert [t.content for t in tok.added_tokens_decoder.values()] == ADDED, "added tokens moved"
    assert len(tok) == 154_856, f"tokenizer length {len(tok)}"
    for case in CASES:
        if case["kind"] == "construct":
            case["jinja2"] = jinja2_render(case["template"], case["context"])
            continue
        if case["kind"] == "chat":
            case["max_kwargs"] = max_kwargs(case["kwargs"])
            raw = copy.deepcopy(case["messages"])
            case["messages"] = [flatten(m) for m in raw]
            ids, err = render_ids(tok, case["messages"], case)
            if case["name"].startswith("err_") != (err is not None):
                print(f"{case['name']}: HF {'refused' if err else 'accepted'} it ({err})", file=sys.stderr)
                return 1
            if err is not None:
                case["hf_error"] = err
                continue
            case["hf_ids"] = ids
            if case["messages"] != raw:
                case["hf_ids_unflattened"], _ = render_ids(tok, raw, case)
        elif case["kind"] == "text":
            case["hf_ids"] = list(tok.encode(case["text"], add_special_tokens=False))
        ids = case["ids"] if case["kind"] == "decode" else case["hf_ids"]
        for skip, key in [(False, "hf_decode"), (True, "hf_decode_skip")]:
            case[key] = tok.decode(
                ids, skip_special_tokens=skip, clean_up_tokenization_spaces=False
            )

    args.out.write_text(json.dumps(CASES, ensure_ascii=False), encoding="utf-8")
    print(f"{len(CASES)} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
