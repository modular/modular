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
"""The canned GLM-5.3 generations both oracle scripts run, and the fixture I/O.

`tests/glm5_3_parse.rs` replays every case through FormatSpec's parser for
`glm5_1_modulev3/formatspec.json` and checks each agreement or divergence it claims
against what `gen_glm5_3_parse_oracle_vllm.py` and
`gen_glm5_3_parse_oracle_sglang.py` record, so a competitor change that moves
one of them fails a claim rather than leaving a stale document.

A live-server oracle run (SGLang `glm47`+`glm45`, vLLM `glm47`) and a MAX run
are what the GLM-5.3 plan's CG3 asks for; until each is recorded, the fixture
carries it under `pending` naming what is missing, and the Rust test fails if
that object stops naming a pending run.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict

from parse_oracle_common import Result, Tool, git_revision, still_recorded

REPO = "nvidia/GLM-5.3-NVFP4"
FIXTURE = Path(__file__).resolve().parent / "glm5_3_parse_oracle.json"


class Case(TypedDict, total=False):
    """One fixture case: the generation, then what each engine derived."""

    name: str
    output: str
    tools: str | None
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
                "exact": {"type": "boolean"},
                "version": {"const": "2.0"},
                "nested": {
                    "type": "object",
                    "properties": {
                        "deep-key": {"type": "string"},
                        "a.dot": {"type": "integer"},
                    },
                },
                "hyphen-key": {"type": "string"},
            },
            "required": ["query"],
        },
    },
}
PING: Tool = {"type": "function", "function": {"name": "ping"}}

TOOLS: dict[str, list[Tool]] = {
    "weather": [WEATHER],
    "search": [SEARCH],
    "mixed": [WEATHER, SEARCH],
    "ping": [PING],
}

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"
CALL_OPEN = "<tool_call>"
CALL_CLOSE = "</tool_call>"
KEY_OPEN = "<arg_key>"
KEY_CLOSE = "</arg_key>"
VALUE_OPEN = "<arg_value>"
VALUE_CLOSE = "</arg_value>"


def pair(key: str, value: str) -> str:
    """One argument pair as the chat template renders it."""
    return f"{KEY_OPEN}{key}{KEY_CLOSE}{VALUE_OPEN}{value}{VALUE_CLOSE}"


def call(name: str, *pairs: str) -> str:
    """One call frame: a bare name, then its pairs, then the close marker."""
    return f"{CALL_OPEN}{name}{''.join(pairs)}{CALL_CLOSE}"


PARIS = call("get_weather", pair("city", "Paris"))
ROME = call("get_weather", pair("city", "Rome"))

# (name, generated text, tools): every generation starts inside the reasoning
# block the template prefilled, so none of them opens it.
CASES: list[tuple[str, str, str | None]] = [
    ("reasoning_then_content", f"Need the sum.{THINK_CLOSE}2 + 2 = 4.", None),
    (
        "multiline_reasoning",
        f"\nStep one.\nStep two.\n{THINK_CLOSE}\n\nThe answer is 4.",
        None,
    ),
    ("no_reasoning_close", "Everything I write is reasoning.", None),
    ("single_call", f"Need the weather.{THINK_CLOSE}{PARIS}", "weather"),
    ("call_without_reasoning", PARIS, "weather"),
    (
        "content_around_a_call",
        f"Let me check.{THINK_CLOSE}Sure thing.{PARIS}Done.",
        "weather",
    ),
    ("zero_arg_call", f"R.{THINK_CLOSE}{call('ping')}", "ping"),
    (
        "typed_and_awkward_keys",
        f"R.{THINK_CLOSE}"
        + call(
            "search",
            pair("query", "rust closures"),
            pair("limit", "5"),
            pair("exact", "true"),
            pair("version", "2.0"),
            pair("nested", '{"deep-key":"42","a.dot":7}'),
            pair("hyphen-key", "x-y"),
        ),
        "search",
    ),
    (
        "parallel_calls",
        f"R.{THINK_CLOSE}{PARIS}{ROME}",
        "mixed",
    ),
    (
        "call_opens_inside_reasoning",
        f"Need it now.{PARIS}",
        "weather",
    ),
    (
        "value_holding_marker_look_alike",
        f"R.{THINK_CLOSE}"
        + call(
            "search",
            # The exact marker spellings inside a value: the tokenizer
            # commits their tokens, so every parser must decide whether they
            # are data or structure. Mask-impossible, robustness only.
            pair("query", f"use {THINK_CLOSE} tag-ish {KEY_CLOSE} freely"),
        ),
        "search",
    ),
    (
        "truncated_mid_value",
        f"R.{THINK_CLOSE}{CALL_OPEN}get_weather{pair('city', 'Paris')}"
        f"{KEY_OPEN}units{KEY_CLOSE}{VALUE_OPEN}c",
        "weather",
    ),
    (
        "truncated_mid_name",
        f"R.{THINK_CLOSE}{CALL_OPEN}get_wea",
        "weather",
    ),
    (
        "call_close_inside_a_value",
        f"R.{THINK_CLOSE}{CALL_OPEN}get_weather{pair('city', 'Paris')}"
        f"{VALUE_OPEN}stray {CALL_CLOSE} text{VALUE_CLOSE}{CALL_CLOSE}",
        "weather",
    ),
    (
        "marker_look_alike_in_content",
        # Near-miss spellings the tokenizer cannot map to the marker tokens.
        f"R.{THINK_CLOSE}Use {CALL_OPEN[:-1]} -ish and {KEY_OPEN[1:]} brackets freely.",
        None,
    ),
]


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
    for name, output, tools in CASES:
        request = {"output": output, "tools": tools}
        case = recorded.get(name, Case())
        if not still_recorded(case, request, recorded_tools, TOOLS):
            # A changed generation or tool set invalidates every result
            # derived from it.
            case = Case()
        case.update({"name": name, **request})
        cases.append(case)
    if needs_pieces and any("pieces" not in c for c in cases):
        raise SystemExit(
            "run gen_glm5_3_parse_oracle_vllm.py first: it records the token"
            " pieces both engines stream"
        )
    run(cases)
    fixture["repo"] = REPO
    fixture.setdefault("sources", {})[engine] = revision
    fixture["tools"] = TOOLS
    fixture["cases"] = cases
    # A run that has been recorded keeps what it recorded; the pending
    # object is for the runs that have not been.
    fixture.setdefault(
        "pending",
        {
            "sglang_live_server": "not yet recorded: run the CG3 golden battery"
            " against a live SGLang server",
            "vllm_live_server": "not yet recorded: run the CG3 golden battery"
            " against a live vLLM server",
            "max": "not yet recorded: run the CG3 golden battery against MAX's"
            " glm45 parser",
        },
    )
    FIXTURE.write_text(json.dumps(fixture, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {len(cases)} cases to {FIXTURE}")
