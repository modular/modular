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
"""The canned MiniMax-M3 generations every oracle script runs, and the fixture I/O.

`tests/minimax_m3_parse_oracle.rs` replays every case through FormatSpec's
parser for `formatspec/crates/formatspec/specs/minimax_m3.json` and checks each agreement
or divergence it claims against what vLLM's and SGLang's MiniMax-M3 parsers
recorded, so a competitor change that moves one of them fails a claim rather
than leaving a stale document.

`gen_minimax_m3_parse_oracle_pieces.py` runs first: it records each case's
token ids and decoded pieces and checks that every case with a
`template_turn` is the chat template's own render of that turn. Then
`vllm_minimax_m3_parse_oracle.rs` and `gen_minimax_m3_parse_oracle_sglang.py`
add each engine's results.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from parse_oracle_common import Call, Result, Tool, still_recorded

REPO = "MiniMaxAI/MiniMax-M3-MXFP8"
FIXTURE = Path(__file__).resolve().parent / "minimax_m3_parse_oracle.json"

NS = "]<]minimax[>["
THINK = "<mm:think>"
THINK_END = "</mm:think>"
EOS = "[e~["


class TemplateTurn(TypedDict):
    """The assistant turn a case's generation is the chat template's render of."""

    reasoning_content: str
    content: str
    tool_calls: list[Call]


class Case(TypedDict, total=False):
    """One fixture case: the generation, then what each engine derived."""

    name: str
    output: str
    thinking_mode: str | None
    tools: str | None
    template_turn: TemplateTurn
    token_ids: list[int]
    pieces: list[str]
    vllm: Result
    vllm_stream: Result
    sglang: Result
    sglang_stream: Result


WEATHER: Tool = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city"],
        },
    },
}
ORDER: Tool = {
    "type": "function",
    "function": {
        "name": "create_order",
        "parameters": {
            "type": "object",
            "properties": {
                "user_id": {"type": "integer"},
                "urgent": {"type": "boolean"},
                "note": {"type": "string"},
                "shipping": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "zip": {"type": "integer"},
                    },
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "sku": {"type": "string"},
                            "qty": {"type": "integer"},
                        },
                    },
                },
                "metadata": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                },
            },
            "required": ["user_id"],
        },
    },
}
SEARCH: Tool = {
    "type": "function",
    "function": {
        "name": "search",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "limit": {"type": "integer"},
                "score": {"type": "number"},
                "exact": {"type": "boolean"},
                "filters": {"type": "object"},
                "tags": {"type": "array", "items": {"type": "string"}},
                "mode": {"type": "string", "enum": ["fast", "deep"]},
                "maybe": {"type": ["string", "null"]},
            },
            "required": ["query"],
        },
    },
}

TOOLS: dict[str, list[Tool]] = {"agent": [WEATHER, ORDER, SEARCH]}


def element(name: str, body: str) -> str:
    return f"{NS}<{name}>{body}{NS}</{name}>"


def invoke(name: str, *params: tuple[str, str]) -> str:
    """One invoke as the template's `to_xml` writes it, closed by its newline."""
    body = "".join(element(k, v) for k, v in params)
    return f'{NS}<invoke name="{name}">{body}{NS}</invoke>\n'


def block(*invokes: str) -> str:
    return f"{NS}<tool_call>\n{''.join(invokes)}{NS}</tool_call>"


PARIS = invoke("get_weather", ("city", "Paris"))
ROME = invoke("get_weather", ("city", "Rome"), ("days", "3"))
ORDER_BODY = (
    ("user_id", "42"),
    ("urgent", "true"),
    ("note", "Leave at the front desk."),
    ("shipping", element("city", "Singapore") + element("zip", "18956")),
    (
        "items",
        element("item", element("sku", "book-001") + element("qty", "2"))
        + element("item", element("sku", "pen-007") + element("qty", "5")),
    ),
    ("metadata", element("source", "mobile") + element("campaign", "may")),
)
ORDER_CALL = invoke("create_order", *ORDER_BODY)

# (name, generated text after `]~b]ai\n` and any prefilled marker,
#  thinking_mode, tools)
CASES: list[tuple[str, str, str | None, str | None]] = [
    (
        "enabled_reasoning_then_content",
        f"Add them.{THINK_END}2 + 2 = 4.",
        "enabled",
        None,
    ),
    ("enabled_reasoning_never_closed", "Still thinking", "enabled", None),
    ("disabled_content", "2 + 2 = 4.", "disabled", None),
    (
        "adaptive_block_then_content",
        f"{THINK}Add them.{THINK_END}4",
        "adaptive",
        None,
    ),
    ("adaptive_leading_close", f"{THINK_END}4", "adaptive", None),
    ("adaptive_plain_content", "4", "adaptive", None),
    ("unset_block_then_content", f"{THINK}Add them.{THINK_END}4", None, None),
    (
        "adaptive_multiline_block",
        f"{THINK}\nStep one.\nStep two.\n{THINK_END}\n\nThe answer is 4.",
        "adaptive",
        None,
    ),
    (
        "mid_content_close",
        f"{THINK}R{THINK_END}Use {THINK_END} to close.",
        "adaptive",
        None,
    ),
    (
        "think_marker_in_answer",
        f"{THINK}R{THINK_END}Wrap it in {THINK}.",
        "adaptive",
        None,
    ),
    (
        "enabled_single_call",
        f"Need the weather.{THINK_END}{block(PARIS)}",
        "enabled",
        "agent",
    ),
    ("disabled_single_call", block(PARIS), "disabled", "agent"),
    (
        "adaptive_leading_close_call",
        f"{THINK_END}{block(PARIS)}",
        "adaptive",
        "agent",
    ),
    (
        "adaptive_block_then_call",
        f"{THINK}R{THINK_END}{block(PARIS)}",
        "adaptive",
        "agent",
    ),
    (
        "parallel_invokes",
        f"R{THINK_END}{block(PARIS, ROME)}",
        "enabled",
        "agent",
    ),
    (
        "dropped_parameter_close",
        f'R{THINK_END}{NS}<tool_call>\n{NS}<invoke name="get_weather">'
        f"{NS}<city>Paris{NS}</invoke>\n{ROME}{NS}</tool_call>",
        "enabled",
        "agent",
    ),
    ("nested_order", f"R{THINK_END}{block(ORDER_CALL)}", "enabled", "agent"),
    (
        "content_before_call",
        f"R{THINK_END}Let me check.{block(PARIS)}",
        "enabled",
        "agent",
    ),
    ("text_after_block", f"{block(PARIS)}Done.", "disabled", "agent"),
    ("terminator_after_block", f"{block(PARIS)}{EOS}", "disabled", "agent"),
    (
        "typed_scalars",
        block(
            invoke(
                "search",
                ("query", "rust"),
                ("limit", "5"),
                ("score", "0.5"),
                ("exact", "false"),
                ("mode", "deep"),
            )
        ),
        "disabled",
        "agent",
    ),
    (
        "json_spelled_values",
        block(
            invoke(
                "search",
                ("query", "q"),
                ("filters", '{"lang": "en", "n": 2}'),
                ("tags", '["a", "b"]'),
            )
        ),
        "disabled",
        "agent",
    ),
    (
        "item_array_of_strings",
        block(
            invoke(
                "search",
                ("query", "q"),
                ("tags", element("item", "a") + element("item", "b")),
            )
        ),
        "disabled",
        "agent",
    ),
    (
        "leading_zero_integer",
        block(invoke("get_weather", ("city", "X"), ("days", "007"))),
        "disabled",
        "agent",
    ),
    (
        "null_spelled_in_string",
        block(invoke("search", ("query", "null"))),
        "disabled",
        "agent",
    ),
    (
        "null_in_nullable",
        block(invoke("search", ("query", "q"), ("maybe", "null"))),
        "disabled",
        "agent",
    ),
    (
        "string_with_edge_whitespace",
        block(invoke("search", ("query", "\n padded \n"))),
        "disabled",
        "agent",
    ),
    (
        "html_entity_in_string",
        block(invoke("search", ("query", "fish &amp; chips"))),
        "disabled",
        "agent",
    ),
    (
        "markup_in_string",
        block(invoke("search", ("query", "<b>bold</b> a<b"))),
        "disabled",
        "agent",
    ),
    (
        "undeclared_parameter",
        block(invoke("get_weather", ("city", "X"), ("unit", "5"))),
        "disabled",
        "agent",
    ),
    (
        "undeclared_function",
        block(invoke("lookup", ("x", "1"))),
        "disabled",
        "agent",
    ),
    ("zero_argument_invoke", block(invoke("get_weather")), "disabled", "agent"),
    (
        "bad_integer",
        block(invoke("get_weather", ("city", "X"), ("days", "five"))),
        "disabled",
        "agent",
    ),
    (
        "truncated_mid_value",
        f'{NS}<tool_call>\n{NS}<invoke name="get_weather">{NS}<city>Par',
        "disabled",
        "agent",
    ),
    (
        "truncated_mid_name",
        f'{NS}<tool_call>\n{NS}<invoke name="get_wea',
        "disabled",
        "agent",
    ),
    (
        "truncated_after_invoke",
        f"{NS}<tool_call>\n{PARIS}",
        "disabled",
        "agent",
    ),
    ("call_opens_inside_reasoning", f"R{block(PARIS)}", "enabled", "agent"),
    (
        "bare_namespace_in_content",
        f"The tag is {NS} here.",
        "disabled",
        "agent",
    ),
    ("no_tools_block_is_content", block(PARIS), "disabled", None),
    # Content that ends on the namespace, which a streaming reader holds back
    # as a possible section opening until the stream ends.
    ("content_ends_on_namespace", f"The tag is {NS}", "disabled", "agent"),
]

# The assistant turn each generation renders from, where it is one the
# template can write: the oracle checks the render rather than trusting it.
TEMPLATE_TURN_OF: dict[str, TemplateTurn] = {
    "disabled_single_call": {
        "reasoning_content": "",
        "content": "",
        "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
    },
    "adaptive_block_then_call": {
        "reasoning_content": "R",
        "content": "",
        "tool_calls": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
    },
    "nested_order": {
        "reasoning_content": "R",
        "content": "",
        "tool_calls": [
            {
                "name": "create_order",
                "arguments": {
                    "user_id": 42,
                    "urgent": True,
                    "note": "Leave at the front desk.",
                    "shipping": {"city": "Singapore", "zip": 18956},
                    "items": [
                        {"sku": "book-001", "qty": 2},
                        {"sku": "pen-007", "qty": 5},
                    ],
                    "metadata": {"source": "mobile", "campaign": "may"},
                },
            }
        ],
    },
}

# The token the prompt ends with for each thinking mode: the template prefills
# `<mm:think>` for `enabled`, `</mm:think>` for `disabled`, nothing otherwise.
PROMPT_TAIL_ID: dict[str | None, int | None] = {
    "enabled": 200059,
    "disabled": 200060,
    "adaptive": None,
    None: None,
}


def kwargs_for(thinking_mode: str | None) -> dict[str, str] | None:
    """The `chat_template_kwargs` a case's request carries."""
    return None if thinking_mode is None else {"thinking_mode": thinking_mode}


def load_cases() -> tuple[dict[str, object], list[Case]]:
    """The fixture, with every case's inputs refreshed from `CASES`."""
    fixture = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
    recorded: dict[str, Case] = {c["name"]: c for c in fixture.get("cases", [])}
    recorded_tools = fixture.get("tools", {})
    cases: list[Case] = []
    for name, output, thinking_mode, tools in CASES:
        request = {
            "output": output,
            "thinking_mode": thinking_mode,
            "tools": tools,
        }
        case = recorded.get(name, Case())
        if not still_recorded(case, request, recorded_tools, TOOLS):
            case = Case()
        case.update({"name": name, **request})
        if name in TEMPLATE_TURN_OF:
            case["template_turn"] = TEMPLATE_TURN_OF[name]
        else:
            case.pop("template_turn", None)
        cases.append(case)
    return fixture, cases


def dump(value: object, depth: int = 0) -> str:
    """The fixture's layout: indented to each case's fields, compact below.

    One line per tool and per case field keeps the file short while a
    regenerated engine result still diffs as its own line.
    `vllm_minimax_m3_parse_oracle.rs` writes the same layout.
    """
    compact = depth >= 3 or not isinstance(value, (dict, list)) or not value
    if compact:
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    pad, inner = "  " * depth, "  " * (depth + 1)
    if isinstance(value, dict):
        items = [
            f"{inner}{json.dumps(k, ensure_ascii=False)}: {dump(v, depth + 1)}"
            for k, v in value.items()
        ]
        return "{\n" + ",\n".join(items) + f"\n{pad}}}"
    items = [f"{inner}{dump(v, depth + 1)}" for v in value]
    return "[\n" + ",\n".join(items) + f"\n{pad}]"


def record(
    engine: str, revision: str, run: Callable[[list[Case]], None]
) -> None:
    """Runs `engine` over every case and rewrites its section of the fixture."""
    fixture, cases = load_cases()
    if engine != "pieces" and any("pieces" not in c for c in cases):
        raise SystemExit(
            "run gen_minimax_m3_parse_oracle_pieces.py first: it records the token pieces"
        )
    run(cases)
    fixture["repo"] = REPO
    fixture.setdefault("sources", {})[engine] = revision
    fixture["tools"] = TOOLS
    fixture["prompt_tail_ids"] = {str(k): v for k, v in PROMPT_TAIL_ID.items()}
    fixture["cases"] = cases
    FIXTURE.write_text(dump(fixture) + "\n")
    print(f"wrote {len(cases)} cases to {FIXTURE}")
