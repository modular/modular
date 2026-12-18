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
# The model's own answers keep their typographic characters.
# ruff: noqa: RUF001
"""The canned Beam generations `gen_beam_parse_oracle_vllm.py` records.

`tests/beam.rs` replays every case through FormatSpec's parser for
`beam_modulev3/formatspec.json` and holds its reading to vLLM's. A case is
the output vLLM detokenizes (`text`, without the token that ends it), the
terminator that ends it (`eos`, or `None` for a length stop), the tools its
request declares, and whether the prompt left the turn inside reasoning.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TypedDict

REPO = "reflection/Beam-1.0-501B-A23B-NVFP4"

R = "<|channel|>analysis<|message|>"
F = "<|channel|>final<|message|>"
NEXT = "<|end|><|start|>assistant"
A = NEXT + F


def header(name: str) -> str:
    """A call message's header after the message start."""
    return f" to={name}<|channel|>analysis <|constrain|>xml<|message|>"


def param(key: str, value: str) -> str:
    """One argument, as the chat template writes it."""
    return f'<rfl:parameter name="{key}">\n{value}\n</rfl:parameter>'


def _function(
    name: str, properties: dict[str, object], **extra: object
) -> dict[str, object]:
    parameters = {"type": "object", "properties": properties, **extra}
    return {
        "type": "function",
        "function": {"name": name, "parameters": parameters},
    }


WEATHER = _function(
    "get_weather",
    {
        "city": {"type": "string"},
        "days": {"type": "integer"},
        "units": {"type": "string", "enum": ["c", "f"]},
        "lat": {"type": "number"},
        "detailed": {"type": "boolean"},
        "tags": {"type": "array", "items": {"type": "string"}},
        "filter": {"type": "object"},
        "note": {"type": ["string", "null"]},
        "maybe": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        "opt": {"type": "integer", "nullable": True},
        "either": {"type": ["string", "integer"]},
    },
    required=["city"],
)
TOOLS: dict[str, list[dict[str, object]]] = {
    "beam": [
        WEATHER,
        _function(
            "search",
            {"query": {"type": "string"}, "limit": {"type": "integer"}},
        ),
        _function(
            "bash", {"command": {"type": "string"}}, required=["command"]
        ),
        _function("ping", {}),
        # An integer only u64 holds, and an enum with no `type`, whose value
        # stays text.
        _function(
            "tally", {"total": {"type": "integer"}, "pick": {"enum": [1, 2]}}
        ),
    ],
    # Declares none of the tools the cases call, so their values read untyped.
    "unrelated": [_function("unrelated", {})],
}


class Case(TypedDict):
    """One generation and the request it answers."""

    id: str
    text: str
    eos: str | None
    tools: str | None
    reasoning_active: bool


def case(
    cid: str,
    text: str,
    eos: str | None = "<|return|>",
    tools: str | None = None,
    reasoning_active: bool = False,
) -> Case:
    return Case(
        id=cid,
        text=text,
        eos=eos,
        tools=tools,
        reasoning_active=reasoning_active,
    )


# Responses of the full checkpoint to gsm8k prompts; warm/56 ends inside its
# reasoning, with no answer message.
SMOKE = [
    (
        "smoke/cold/0",
        "<|channel|>analysis<|message|>We need answer problem. Need reason. Janet ducks lay 16 eggs per day. Eats 3 breakfast, bakes muffins with 4. Remainder sold at $2 each. Remainder = 16 - 3 - 4 = 9. Revenue = 9*2 = 18. Final answer 18. Need end with exact.<|end|><|start|>assistant<|channel|>final<|message|>Janet’s ducks lay 16 eggs per day. She uses 3 for breakfast and 4 for muffins, so 16 - 3 - 4 = 9 eggs remain. She sells each for $2, so 9 × 2 = 18 dollars. The final answer is 18",
    ),
    (
        "smoke/cold/1",
        "<|channel|>analysis<|message|>The robe takes 2 bolts of blue fiber. It takes half that much white fiber, so 1 bolt of white fiber. Total = 2 + 1 = 3 bolts. The final answer is 3.<|end|><|start|>assistant<|channel|>final<|message|>The robe takes 2 bolts of blue fiber. It takes half that much white fiber, so 1 bolt of white fiber. Total = 2 + 1 = 3 bolts. The final answer is 3",
    ),
    (
        "smoke/warm/56",
        "<|channel|>analysis<|message|>\n\nEach trip costs 7 + 7 = 14 dollars. He has 42 dollars. 42 / 14 = 3. The final answer is 3",
    ),
]

EDGE = [
    case("edge/normal", R + "think" + A + "answer"),
    case("edge/no_final_end", R + "thinking only<|end|>"),
    case("edge/no_final_end_start", R + "thinking only<|end|><|start|>"),
    case("edge/no_final_end_start_role", R + "thinking only" + NEXT),
    case("edge/empty_analysis", R + A + "answer"),
    case("edge/empty_final", R + "think" + A),
    case("edge/empty_both", R + A),
    case("edge/final_only", F + "answer only"),
    case(
        "edge/final_first_then_analysis", F + "a1" + NEXT + R + "t2" + A + "a2"
    ),
    case("edge/two_analysis", R + "t1" + NEXT + R + "t2" + A + "ans"),
    case("edge/two_final", R + "t" + A + "a1" + NEXT + F + "a2"),
    case("edge/end_in_analysis", R + "a<|end|>b" + A + "ans"),
    case("edge/end_end_in_analysis", R + "a<|end|>" + NEXT + F + "ans"),
    case("edge/start_user_in_analysis", R + "a<|start|>user b" + A + "ans"),
    case(
        "edge/start_start_in_analysis",
        R + "a<|end|><|start|>" + "<|start|>assistant" + F + "ans",
    ),
    case("edge/start_only_close", R + "think<|start|>assistant" + F + "ans"),
    case(
        "edge/constrain_close",
        R + "think<|constrain|><|start|>assistant" + F + "ans",
    ),
    case("edge/constrain_in_analysis", R + "a<|constrain|>json b" + A + "ans"),
    case("edge/channel_in_analysis", R + "a" + F + "b" + A + "ans"),
    case("edge/message_in_analysis", R + "a<|message|>b" + A + "ans"),
    case("edge/garbage_before", "garbage text " + R + "think" + A + "ans"),
    case("edge/no_channel", "<|message|>just text"),
    case("edge/plain_text", "plain text with no markers"),
    case(
        "edge/commentary_channel",
        "<|channel|>commentary<|message|>c1" + NEXT + F + "ans",
    ),
    case("edge/final_end_garbage", R + "t" + A + "ans<|end|> trailing garbage"),
    case("edge/final_return_mid", R + "t" + A + "ans<|return|>more"),
    case("edge/final_call_eos", R + "t" + A + "ans", "<|call|>"),
    case("edge/final_end_eos", R + "t" + A + "ans<|end|>"),
    case("edge/analysis_ends_start", R + "think<|start|>"),
    case("edge/analysis_ends_end_start_ass", R + "think<|end|><|start|>ass"),
    case("edge/analysis_ends_constrain", R + "think<|constrain|>"),
    case("edge/header_cut_channel", R + "t" + NEXT + "<|channel|>"),
    case("edge/header_cut_final", R + "t" + NEXT + "<|channel|>final"),
    case("edge/header_cut_message", R + "t" + NEXT + F),
    case(
        "edge/to_text_in_final", R + "t" + A + "set x to=5 and go to the store"
    ),
    case(
        "edge/unicode",
        R + "\u70ed thinking \U0001f60a" + A + "\u7b54\u6848 is 42 \U0001f60a",
    ),
    case("edge/newlines", R + "\n\nline1\nline2\n\n" + A + "\n\nAnswer\n\n"),
    case("edge/ws_only_final", R + "t" + A + "   "),
    case("edge/analysis_end_then_final_no_start", R + "t<|end|>" + F + "ans"),
    case(
        "edge/prefilled_analysis",
        "more thinking" + A + "ans",
        reasoning_active=True,
    ),
    case("edge/role_merge", R + "t<|end|><|start|>assistants" + F + "ans"),
]

_CALL = header("get_weather") + param("city", "Paris")

TOOL_CASES = [
    case("tool/single", R + "need weather" + NEXT + _CALL, "<|call|>", "beam"),
    case("tool/single_no_analysis", _CALL, "<|call|>", "beam"),
    case(
        "tool/parallel",
        R
        + "two"
        + NEXT
        + _CALL
        + NEXT
        + header("search")
        + param("query", "q")
        + "\n"
        + param("limit", "5"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/three",
        R
        + "x"
        + NEXT
        + _CALL
        + NEXT
        + header("search")
        + param("query", "a")
        + NEXT
        + header("bash")
        + param("command", "ls -la"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/newline_values",
        R
        + "t"
        + NEXT
        + header("bash")
        + param("command", "cat <<EOF\nline1\n\nline3\nEOF\n"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/value_leading_trailing_ws",
        R
        + "t"
        + NEXT
        + header("search")
        + param("query", "  spaced  ")
        + "\n"
        + param("limit", " 7 "),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/typed_values",
        R
        + "t"
        + NEXT
        + header("get_weather")
        + "\n".join(
            [
                param("city", "Paris"),
                param("days", "3"),
                param("units", "c"),
                param("lat", "48.85"),
                param("detailed", "true"),
                param("tags", '["a", "b"]'),
                param("filter", '{"min": 1, "nested": {"x": [1, 2]}}'),
                param("note", "null"),
                param("maybe", "12"),
                param("opt", "None"),
                param("either", "5"),
            ]
        ),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/typed_values_fail",
        R
        + "t"
        + NEXT
        + header("get_weather")
        + "\n".join(
            [
                param("days", "three"),
                param("lat", "nan"),
                param("detailed", "yes"),
                param("tags", "not json"),
                param("filter", "[1,2]"),
                param("note", "text"),
                param("maybe", "abc"),
                param("opt", "x"),
            ]
        ),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/number_forms",
        R
        + "t"
        + NEXT
        + header("get_weather")
        + "\n".join(
            [param("days", "3.0"), param("lat", "1e5"), param("city", "123")]
        ),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/number_forms2",
        R
        + "t"
        + NEXT
        + header("get_weather")
        + "\n".join(
            [param("days", "-4"), param("lat", "2.50"), param("detailed", "0")]
        ),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/json_looking_no_schema",
        R
        + "t"
        + NEXT
        + header("unknown_tool")
        + "\n".join(
            [
                param("obj", '{"a": 1}'),
                param("num", "42"),
                param("bool", "true"),
                param("arr", "[1, 2]"),
            ]
        ),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/json_looking_string_param",
        R
        + "t"
        + NEXT
        + header("search")
        + param("query", '{"looks": "like json"}')
        + "\n"
        + param("limit", "10"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/no_tools_declared",
        R + "t" + NEXT + header("get_weather") + param("days", "3"),
        "<|call|>",
        "unrelated",
    ),
    case(
        "tool/empty_body", R + "t" + NEXT + header("ping"), "<|call|>", "beam"
    ),
    case(
        "tool/body_garbage",
        R + "t" + NEXT + header("ping") + "garbage",
        "<|call|>",
        "beam",
    ),
    case(
        "tool/call_after_final",
        R
        + "t"
        + A
        + "Let me check."
        + NEXT
        + header("search")
        + param("query", "q"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/final_after_call",
        R + "t" + NEXT + header("search") + param("query", "q") + A + "Done.",
        "<|return|>",
        "beam",
    ),
    case(
        "tool/analysis_between_calls",
        R
        + "t1"
        + NEXT
        + header("search")
        + param("query", "q")
        + NEXT
        + R
        + "t2"
        + NEXT
        + header("bash")
        + param("command", "pwd"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/missing_newline_after_open",
        R
        + "t"
        + NEXT
        + header("search")
        + '<rfl:parameter name="query">q\n</rfl:parameter>',
        "<|call|>",
        "beam",
    ),
    case(
        "tool/missing_close_last",
        R + "t" + NEXT + header("search") + '<rfl:parameter name="query">\nq\n',
        "<|call|>",
        "beam",
    ),
    case(
        "tool/missing_close_then_next",
        R
        + "t"
        + NEXT
        + header("search")
        + '<rfl:parameter name="query">\nq\n'
        + param("limit", "3"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/close_without_newline",
        R
        + "t"
        + NEXT
        + header("search")
        + '<rfl:parameter name="query">\nq</rfl:parameter>',
        "<|call|>",
        "beam",
    ),
    case(
        "tool/nested_tag_in_value",
        R
        + "t"
        + NEXT
        + header("bash")
        + param("command", 'echo <rfl:parameter name="x">'),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/duplicate_key",
        R
        + "t"
        + NEXT
        + header("search")
        + param("query", "a")
        + "\n"
        + param("limit", "1")
        + "\n"
        + param("query", "b"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/key_with_space",
        R + "t" + NEXT + header("search") + param("my key", "v"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/empty_value",
        R
        + "t"
        + NEXT
        + header("search")
        + '<rfl:parameter name="query">\n\n</rfl:parameter>',
        "<|call|>",
        "beam",
    ),
    case(
        "tool/truncated_mid_value",
        R + "t" + NEXT + header("search") + '<rfl:parameter name="query">\nhal',
        None,
        "beam",
    ),
    case(
        "tool/truncated_after_param",
        R + "t" + NEXT + header("search") + param("query", "q"),
        None,
        "beam",
    ),
    case(
        "tool/truncated_after_header",
        R + "t" + NEXT + header("search"),
        None,
        "beam",
    ),
    case(
        "tool/truncated_in_header",
        R + "t" + NEXT + " to=search<|channel|>analysis <|constrain|>",
        None,
        "beam",
    ),
    case(
        "tool/ends_end_eos",
        R + "t" + NEXT + header("search") + param("query", "q") + "<|end|>",
        None,
        "beam",
    ),
    case(
        "tool/end_then_call",
        R + "t" + NEXT + header("search") + param("query", "q") + "<|end|>",
        "<|call|>",
        "beam",
    ),
    case(
        "tool/end_in_body",
        R + "t" + NEXT + header("bash") + param("command", "a<|end|>b"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/start_in_body",
        R
        + "t"
        + NEXT
        + header("bash")
        + param("command", "a<|start|>assistant b"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/bad_header_no_space",
        R
        + "t"
        + NEXT
        + " to=search<|channel|>analysis<|constrain|>xml<|message|>"
        + param("query", "q"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/bad_header_json",
        R
        + "t"
        + NEXT
        + " to=search<|channel|>analysis <|constrain|>json<|message|>"
        + param("query", "q"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/header_no_leading_space",
        R
        + "t<|end|><|start|>assistantto=search<|channel|>analysis <|constrain|>xml<|message|>"
        + param("query", "q"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/dotted_name",
        R
        + "t"
        + NEXT
        + header("functions.get_weather")
        + param("city", "Rome"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/name_with_slash_dash",
        R + "t" + NEXT + header("mcp/fs-read_file") + param("path", "/tmp/x"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/unicode_value",
        R
        + "t"
        + NEXT
        + header("search")
        + param("query", '\u6771\u4eac \U0001f60a "quoted" \\ backslash'),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/disabled",
        R + "t" + NEXT + header("search") + param("query", "q"),
        "<|call|>",
    ),
    case(
        "tool/disabled_parallel",
        R
        + "t"
        + NEXT
        + header("search")
        + param("query", "q")
        + NEXT
        + header("bash")
        + param("command", "ls"),
        "<|call|>",
    ),
    case(
        "tool/header_in_final_text",
        R + "t" + A + "Use" + header("search") + "like this",
        "<|return|>",
        "beam",
    ),
    case(
        "tool/u64_and_untyped_enum",
        R
        + "t"
        + NEXT
        + header("tally")
        + param("total", "18446744073709551615")
        + "\n"
        + param("pick", "1"),
        "<|call|>",
        "beam",
    ),
    case(
        "tool/value_has_close_tag_text",
        R
        + "t"
        + NEXT
        + header("bash")
        + param("command", "x\n</rfl:parameter>y"),
        "<|call|>",
        "beam",
    ),
]

# A turn's calls: (function, arguments).
Calls = list[tuple[str, dict[str, object]]]

# Assistant turns the chat template renders into calls: (name, reasoning,
# calls).
TEMPLATE_TURNS: list[tuple[str, str, Calls]] = [
    (
        "one",
        "Checking the weather.",
        [("get_weather", {"city": "Paris", "days": 3})],
    ),
    (
        "parallel",
        "Two lookups.",
        [
            ("get_weather", {"city": "Paris"}),
            ("search", {"query": "news", "limit": 5}),
        ],
    ),
    (
        "types",
        "All types.",
        [
            (
                "get_weather",
                {
                    "city": "S\u00e3o Paulo",
                    "days": 7,
                    "lat": -23.5,
                    "detailed": False,
                    "tags": ["x", "y"],
                    "filter": {"min": 1, "max": [2, 3]},
                    "note": None,
                    "either": 4,
                },
            )
        ],
    ),
    (
        "multiline",
        "Script.",
        [("bash", {"command": "for i in 1 2 3; do\n  echo $i\ndone\n"})],
    ),
    (
        "json_string",
        "JSON in a string.",
        [("search", {"query": '{"q": "a", "n": 1}', "limit": 2})],
    ),
    (
        "numeric_strings",
        "Numeric strings.",
        [("unknown_tool", {"zip": "02139", "flag": "true", "n": 12})],
    ),
    ("noparam", "Ping.", [("ping", {})]),
    ("long", "Long.", [("bash", {"command": "x" * 3000})]),
]


def cases(render_turn: Callable[[str, Calls], str]) -> list[Case]:
    """Every case. `render_turn(reasoning, calls)` is the chat template's
    rendering of an assistant turn that calls tools, without its message
    start and final `<|call|>`."""
    out = []
    for cid, text in SMOKE:
        out += [case(cid, text), case(cid + "/noeos", text, None)]
    for c in EDGE:
        out.append(c)
        if c["eos"] is not None:
            out.append(Case(**{**c, "id": c["id"] + "/noeos", "eos": None}))
    out += TOOL_CASES
    for name, reasoning, calls in TEMPLATE_TURNS:
        body = render_turn(reasoning, calls)
        out += [
            case(f"template/{name}", body, "<|call|>", "beam"),
            case(f"template/{name}/no_schema", body, "<|call|>", "unrelated"),
        ]
    return out
