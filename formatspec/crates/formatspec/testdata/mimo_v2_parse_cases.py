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
"""The canned MiMo-V2 generations both oracle scripts run, and the fixture I/O.

`tests/mimo_v2_parse.rs` replays every case through FormatSpec's parser for
`mimo_v2/formatspec.json` and checks each agreement or divergence it claims
against what `gen_mimo_v2_parse_oracle_vllm.py` and
`gen_mimo_v2_parse_oracle_sglang.py` record, so a competitor change that moves
one of them fails a claim rather than leaving a stale document.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from parse_oracle_common import Call, Result, Tool, git_revision, still_recorded

REPO = "XiaomiMiMo/MiMo-V2.6-Flash-RL"
FIXTURE = Path(__file__).resolve().parent / "mimo_v2_parse_oracle.json"


class TemplateTurn(TypedDict):
    """The assistant turn a case's generation is the chat template's render of."""

    reasoning_content: str
    tool_calls: list[Call]


class Case(TypedDict, total=False):
    """One fixture case: the generation, then what each engine derived."""

    name: str
    output: str
    enable_thinking: bool | None
    tools: str | None
    template_turn: TemplateTurn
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
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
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
                "filters": {"type": "object"},
                "exact": {"type": "boolean"},
            },
            "required": ["query"],
        },
    },
}
EDIT_FILE: Tool = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
            },
            "required": ["path", "old_string", "new_string"],
        },
    },
}
WRITE_FILE: Tool = {
    "type": "function",
    "function": {
        "name": "write_file",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string"},
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
}
TOOLS: dict[str, list[Tool]] = {
    "weather_search": [WEATHER, SEARCH],
    "coding": [EDIT_FILE, WRITE_FILE],
}


def call(name: str, *params: tuple[str, str]) -> str:
    """One call as the chat template renders it: no whitespace at any seam."""
    body = "".join(f"<parameter={k}>{v}</parameter>" for k, v in params)
    return f"<tool_call><function={name}>{body}</function></tool_call>"


PARIS = call("get_weather", ("city", "Paris"))
ROME = call("get_weather", ("city", "Rome"))

# (name, generated text after `<|im_start|>assistant\n`, enable_thinking, tools)
CASES: list[tuple[str, str, bool | None, str | None]] = [
    (
        "reasoning_then_content",
        "<think>The user wants 2 + 2.</think>2 + 2 = 4.",
        None,
        None,
    ),
    (
        "multiline_reasoning",
        "<think>\nStep one.\nStep two.\n</think>\n\nThe answer is 4.",
        None,
        None,
    ),
    ("empty_reasoning", "<think></think>Hello!", None, None),
    ("no_reasoning_markers", "The answer is 4.", None, None),
    ("no_reasoning_markers_thinking_on", "The answer is 4.", True, None),
    ("close_without_open", "I should add them.</think>4", None, None),
    ("thinking_off", "4", False, None),
    ("thinking_off_stray_block", "<think>x</think>4", False, None),
    (
        "think_marker_in_the_answer",
        "<think>R</think>Wrap it in <think> tags.",
        None,
        None,
    ),
    (
        "think_marker_in_an_answer_without_a_block",
        "Use the <think> tag to open a block.",
        None,
        None,
    ),
    (
        "single_call",
        f"<think>Need the weather.</think>{PARIS}",
        None,
        "weather_search",
    ),
    ("call_without_reasoning", PARIS, None, "weather_search"),
    (
        "content_before_call",
        f"<think>R</think>Let me check.{PARIS}",
        None,
        "weather_search",
    ),
    (
        "content_after_call",
        f"<think>R</think>{PARIS}Done.",
        None,
        "weather_search",
    ),
    (
        "typed_arguments",
        "<think>R</think>"
        + call(
            "search",
            ("query", "rust"),
            ("limit", "5"),
            ("filters", '{"lang": "en", "tags": ["a", "b"]}'),
            ("exact", "true"),
        ),
        None,
        "weather_search",
    ),
    (
        "parallel_calls",
        f"<think>R</think>{PARIS}{ROME}",
        None,
        "weather_search",
    ),
    (
        "parallel_mixed_calls",
        f"<think>R</think>{PARIS}" + call("search", ("query", "rust")),
        None,
        "weather_search",
    ),
    ("call_opens_inside_reasoning", f"<think>R{PARIS}", None, "weather_search"),
    (
        "truncated_mid_value",
        "<think>R</think><tool_call><function=get_weather><parameter=city>Par",
        None,
        "weather_search",
    ),
    (
        "truncated_mid_name",
        "<think>R</think><tool_call><function=get_wea",
        None,
        "weather_search",
    ),
    (
        "missing_function_close",
        "<tool_call><function=get_weather><parameter=city>Paris</parameter>"
        "</tool_call>",
        None,
        "weather_search",
    ),
    (
        "missing_call_close_before_the_next_call",
        "<tool_call><function=get_weather><parameter=city>Paris</parameter>"
        f"</function>{ROME}",
        None,
        "weather_search",
    ),
    (
        "frame_without_function",
        "<tool_call>oops</tool_call>Done.",
        None,
        "weather_search",
    ),
    (
        "undeclared_function",
        call("lookup", ("x", "1")),
        None,
        "weather_search",
    ),
    (
        "html_entity_in_a_string",
        call("search", ("query", "fish &amp; chips")),
        None,
        "weather_search",
    ),
    (
        "null_spelled_in_a_string",
        call("search", ("query", "null")),
        None,
        "weather_search",
    ),
    (
        "value_with_edge_newlines",
        call("search", ("query", "\nline one\nline two\n")),
        None,
        "weather_search",
    ),
    (
        "value_with_edge_spaces",
        call("search", ("query", " padded ")),
        None,
        "weather_search",
    ),
    (
        "value_containing_function_close",
        call("search", ("query", 'x = "</function>"')),
        None,
        "weather_search",
    ),
    (
        "value_containing_call_open",
        call("search", ("query", "see <tool_call> docs")),
        None,
        "weather_search",
    ),
    ("call_text_without_tools", f"<think>R</think>{PARIS}", None, None),
]

# (name, reasoning_content, function, arguments): assistant turns whose values
# carry edge whitespace, as agentic coding traffic sends them. Each generation
# is what the chat template renders for the turn;
# `gen_mimo_v2_parse_oracle_vllm.py` checks that against `apply_chat_template`
# before it records anything.
TEMPLATE_TURNS: list[tuple[str, str, str, dict[str, str]]] = [
    (
        "indented_code_edit",
        "Widen the product before it overflows.",
        "edit_file",
        {
            "path": "src/rect.rs",
            "old_string": "    fn area(&self) -> u32 {\n"
            "        self.w * self.h\n"
            "    }\n",
            "new_string": "    fn area(&self) -> u64 {\n"
            "        u64::from(self.w) * u64::from(self.h)\n"
            "    }\n",
        },
    ),
    (
        "file_content_ending_in_a_newline",
        "",
        "write_file",
        {"path": "hello.py", "content": 'def main():\n    print("hi")\n'},
    ),
    (
        "value_with_edge_spaces_on_both_sides",
        "",
        "write_file",
        {"path": "notes.txt", "content": "  two spaces each side  "},
    ),
    (
        "value_with_edge_tabs",
        "",
        "write_file",
        {"path": "Makefile", "content": "\tcc -o app main.c\t"},
    ),
    (
        "value_with_edge_carriage_returns",
        "",
        "write_file",
        {"path": "run.bat", "content": "\r\necho hi\r\n"},
    ),
    (
        "value_of_only_whitespace",
        "",
        "write_file",
        {"path": "blank.txt", "content": " \t\n \r\n"},
    ),
    (
        "value_of_one_space",
        "",
        "edit_file",
        {"path": "a.txt", "old_string": "x", "new_string": " "},
    ),
    (
        "value_of_one_newline",
        "",
        "edit_file",
        {"path": "a.txt", "old_string": "\n\n", "new_string": "\n"},
    ),
    (
        "empty_value",
        "",
        "write_file",
        {"path": "empty.txt", "content": ""},
    ),
    (
        "several_empty_values",
        "",
        "edit_file",
        {"path": "a.txt", "old_string": "", "new_string": ""},
    ),
]


def template_turn(
    reasoning: str, function: str, arguments: dict[str, str]
) -> TemplateTurn:
    """The assistant turn that reasons `reasoning`, then calls `function`."""
    return {
        "reasoning_content": reasoning,
        "tool_calls": [{"name": function, "arguments": arguments}],
    }


TEMPLATE_TURN_OF: dict[str, TemplateTurn] = {
    name: template_turn(reasoning, function, arguments)
    for name, reasoning, function, arguments in TEMPLATE_TURNS
}
CASES += [
    (
        name,
        f"<think>{reasoning}</think>" + call(function, *arguments.items()),
        None,
        "coding",
    )
    for name, reasoning, function, arguments in TEMPLATE_TURNS
]


def kwargs_for(thinking: bool | None) -> dict[str, bool] | None:
    """The `chat_template_kwargs` a case's request carries."""
    return None if thinking is None else {"enable_thinking": thinking}


def record(
    engine: str,
    package: Path,
    run: Callable[[list[Case]], None],
    needs_pieces: bool,
) -> None:
    """Runs `engine` over every case and rewrites its section of the fixture.

    `package` is the engine's imported package directory; the checkout holding
    it is recorded by revision.
    """
    revision = git_revision(package)
    fixture = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {}
    recorded: dict[str, Case] = {c["name"]: c for c in fixture.get("cases", [])}
    recorded_tools = fixture.get("tools", {})
    cases: list[Case] = []
    for name, output, thinking, tools in CASES:
        request = {
            "output": output,
            "enable_thinking": thinking,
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
    if needs_pieces and any("pieces" not in c for c in cases):
        raise SystemExit(
            "run gen_mimo_v2_parse_oracle_vllm.py first: it records the token"
            " pieces both engines stream"
        )
    run(cases)
    fixture["repo"] = REPO
    fixture.setdefault("sources", {})[engine] = revision
    fixture["tools"] = TOOLS
    fixture["cases"] = cases
    FIXTURE.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} cases to {FIXTURE}")
