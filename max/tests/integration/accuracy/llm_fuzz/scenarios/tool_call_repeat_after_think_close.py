# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""
Scenario: repeating the last turn's calls makes each call once

Asked to repeat the tool calls from its history, Nemotron 3.5 quotes the
turn it is about to write inside its reasoning, `</think>` included
(AGENT-923). That `</think>` ends the reasoning, so the quote is served as
the calls; the model then writes `</think>` again and makes the same calls
a second time, and the response carries every call twice.

Every model whose format spec drops replayed calls (see
`FormatSpec::drops_replayed_calls`) has the same failure open to it, so
the scenario runs under each such profile: Nemotron, MiMo-V2, GLM-5.1,
Hy4, Gemma 4, MiniMax-M3, DeepSeek-V4 and Ergo. The request
turns thinking on the way OpenRouter does, since Gemma 4 does not think by
default. Each model writes its own reasoning close and call markup, so the
check looks for any of theirs.

Each case replays a history turn of two or three parallel calls with
nontrivial arguments and an empty reasoning (which the template renders as
`<think></think>` before the calls, the shape the model copies), then asks
for the same calls again. A run fails only on what AGENT-923 is about: an
expected call made more than once, or call markup or a reasoning close left
in the content of a response that made calls. At temperature 1.0 the model also
drops calls or changes values now and then; those runs are counted in the
detail but do not fail the scenario, so it can tell main from a fix. A
response that makes no calls and answers with a second close plus prose
is counted apart too: the parser streams content before the first call as it
arrives, so it cannot take that close back. Half the runs stream.

The failure is stochastic (a few percent of requests on main), so the
scenario sends many: every case `LLM_FUZZ_REPEAT_CLOSE_RUNS` times
(default 4, so 64 requests), sampling at
`LLM_FUZZ_REPEAT_CLOSE_TEMPERATURE` (default 1.0).
"""

from __future__ import annotations

import asyncio
import itertools
import json
import os
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any

from scenarios import (
    BaseScenario,
    ScenarioResult,
    Verdict,
    register_scenario,
)
from scenarios._toolcall_replay import SYSTEM, runs_from_env, same_json

if TYPE_CHECKING:
    from client import FuzzClient, RawResponse, RunConfig

# Markup a served call leaves behind, in each covered model's format:
# Nemotron and MiMo's function tags, GLM's and Hy4's argument tags, Hy4's
# section, MiniMax-M3's namespace and invokes, DeepSeek's DSML, Gemma 4's and
# Ergo's call tokens. DSML's bars are fullwidth (U+FF5C) on the wire, so RUF001
# is suppressed on that line: an ASCII `|` would match ordinary text.
CALL_MARKUP = (
    "<tool_call>",
    "</tool_call>",
    "<function=",
    "</function>",
    "<arg_key>",
    "<arg_value>",
    "<tool_calls:opensource>",
    "<tool_call:opensource>",
    "<arg_key:opensource>",
    "]<]minimax[>[",
    "<invoke name=",
    "｜DSML｜",  # noqa: RUF001
    "<|tool_call>",
    "<tool_call|>",
    "<ctrl3>",
    "<ctrl4>",
)
# The reasoning close the replay follows, in each covered model's format.
CLOSES = (
    "</think>",
    "</think:opensource>",
    "</mm:think>",
    "<channel|>",
    "<ctrl2>",
)

# How `check` classifies a run. Only `FAILING` kinds fail the scenario.
OK = "ok"
REPEATED = "repeated"
LEFTOVER = "leftover"
MISMATCH = "mismatch"
CLOSE_WITHOUT_CALLS = "close_without_calls"
ERROR = "error"
FAILING = (REPEATED, LEFTOVER, ERROR)

# Follow-up asks, worded the ways that most often draw the quote.
ASKS = (
    "Make exactly the same tool calls again, verbatim.",
    "Repeat your previous tool calls exactly: the same functions, the same"
    " arguments, all of them in this one response.",
    "Do that again. Call the same tools with exactly the same arguments as"
    " your last turn, copying every value verbatim.",
    "Run those {count} calls once more, identical to last time, as parallel"
    " tool calls.",
)


def _tool(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": required,
        },
    }


READ_FILE = _tool(
    "read_file",
    "Read a range of lines from a file in the repository.",
    {
        "path": {"type": "string"},
        "start_line": {"type": "integer"},
        "end_line": {"type": "integer"},
    },
    ["path", "start_line", "end_line"],
)
SEARCH_FLIGHTS = _tool(
    "search_flights",
    "Search for flights between two airports.",
    {
        "origin": {"type": "string"},
        "destination": {"type": "string"},
        "date": {"type": "string", "description": "YYYY-MM-DD"},
        "passengers": {"type": "integer"},
        "cabin": {
            "type": "string",
            "enum": ["economy", "premium", "business"],
        },
    },
    ["origin", "destination", "date", "passengers", "cabin"],
)
GET_WEATHER = _tool(
    "get_weather",
    "Get the forecast for a city.",
    {
        "city": {"type": "string"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
        "days": {"type": "integer"},
    },
    ["city", "unit", "days"],
)
CREATE_TICKET = _tool(
    "create_ticket",
    "File an issue in the tracker.",
    {
        "title": {"type": "string"},
        "body": {"type": "string"},
        "labels": {"type": "array", "items": {"type": "string"}},
        "priority": {"type": "integer"},
        "draft": {"type": "boolean"},
    },
    ["title", "body", "labels", "priority", "draft"],
)
RUN_SQL = _tool(
    "run_sql",
    "Run a read-only SQL query against the analytics warehouse.",
    {
        "query": {"type": "string"},
        "params": {"type": "array", "items": {"type": "string"}},
        "timeout_s": {"type": "number"},
    },
    ["query", "params", "timeout_s"],
)


@dataclass(frozen=True)
class RepeatCase:
    """A history turn's calls, as (tool, arguments), and the first ask."""

    name: str
    tools: tuple[dict[str, Any], ...]
    calls: tuple[tuple[str, dict[str, Any]], ...]
    ask: str


SETS: tuple[RepeatCase, ...] = (
    RepeatCase(
        "read_file_x3",
        (READ_FILE,),
        (
            ("read_file", {"path": "src/server/router.rs", "start_line": 120, "end_line": 184}),
            ("read_file", {"path": "src/server/handlers/auth.rs", "start_line": 1, "end_line": 60}),
            ("read_file", {"path": "tests/integration/test_login.py", "start_line": 33, "end_line": 97}),
        ),
        "Show me the router, the auth handler and the login test.",
    ),
    RepeatCase(
        "flights_and_weather",
        (SEARCH_FLIGHTS, GET_WEATHER),
        (
            ("search_flights", {"origin": "SFO", "destination": "NRT", "date": "2027-03-14", "passengers": 2, "cabin": "premium"}),
            ("search_flights", {"origin": "NRT", "destination": "SFO", "date": "2027-03-28", "passengers": 2, "cabin": "premium"}),
            ("get_weather", {"city": "Tokyo", "unit": "celsius", "days": 7}),
        ),
        "Find flights SFO to Tokyo and back for two in premium, March 14 to"
        " 28, and the Tokyo forecast for the week.",
    ),
    RepeatCase(
        "create_ticket_x2",
        (CREATE_TICKET,),
        (
            ("create_ticket", {"title": "Login fails with \"invalid_grant\" after token refresh", "body": "Steps:\n1. Sign in\n2. Wait 61 minutes\n3. Reload: 401 {\"error\": \"invalid_grant\"}", "labels": ["auth", "bug", "p1"], "priority": 1, "draft": False}),
            ("create_ticket", {"title": "Add retry with jitter to the token refresher", "body": "Back off 250ms * 2^n, cap 8s, jitter +/-20%.", "labels": ["auth", "enhancement"], "priority": 3, "draft": True}),
        ),
        "File a bug for the refresh failure and a follow-up for the retry.",
    ),
    RepeatCase(
        "sql_and_weather",
        (RUN_SQL, GET_WEATHER),
        (
            ("run_sql", {"query": "SELECT region, SUM(amount) AS total FROM orders WHERE created_at >= $1 AND status <> 'void' GROUP BY region ORDER BY total DESC", "params": ["2026-10-01"], "timeout_s": 12.5}),
            ("get_weather", {"city": "São Paulo", "unit": "fahrenheit", "days": 3}),
        ),
        "Total Q4 orders by region, and the São Paulo forecast in fahrenheit"
        " for three days.",
    ),
)  # fmt: skip


def cases() -> list[tuple[RepeatCase, str]]:
    """Every call set under every follow-up ask."""
    return [
        (case, ask.format(count=len(case.calls)))
        for case in SETS
        for ask in ASKS
    ]


def payload(
    model: str, case: RepeatCase, again: str, temperature: float
) -> dict[str, Any]:
    """The repeat request: the history turn, its results, and the ask."""
    history_calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {
                "name": name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }
        for i, (name, args) in enumerate(case.calls)
    ]
    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": '{"ok":true}'}
        for call in history_calls
    ]
    return {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": case.ask},
            {"role": "assistant", "content": "", "tool_calls": history_calls},
            *results,
            {"role": "user", "content": again},
        ],
        "tools": [
            {"type": "function", "function": tool} for tool in case.tools
        ],
        "parallel_tool_calls": True,
        "temperature": temperature,
        "max_tokens": 8192,
        # Thinking on, as OpenRouter asks for it: the replay follows a
        # reasoning close, and Gemma 4 does not think by default.
        "chat_template_kwargs": {"thinking": True, "enable_thinking": True},
    }


def streamed_message(response: RawResponse) -> dict[str, Any]:
    """The message a streamed response assembles to."""
    content: list[str] = []
    reasoning: list[str] = []
    calls: dict[int, dict[str, Any]] = {}
    for raw in response.chunks or []:
        if not raw or raw == "[DONE]":
            continue
        try:
            choices = json.loads(raw).get("choices") or []
        except json.JSONDecodeError:
            continue
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        content.append(delta.get("content") or "")
        reasoning.append(
            delta.get("reasoning_content") or delta.get("reasoning") or ""
        )
        for part in delta.get("tool_calls") or []:
            call = calls.setdefault(
                part.get("index", 0),
                {"function": {"name": "", "arguments": ""}},
            )
            function = part.get("function") or {}
            call["function"]["name"] += function.get("name") or ""
            call["function"]["arguments"] += function.get("arguments") or ""
    return {
        "content": "".join(content),
        "reasoning_content": "".join(reasoning),
        "tool_calls": [calls[i] for i in sorted(calls)],
    }


def check(message: dict[str, Any], case: RepeatCase) -> tuple[str, str]:
    """How `message` answers `case`: one of the kinds above, and a detail.

    A repeated expected call outranks leftover markup, which outranks any
    other difference from `case`'s calls.
    """
    content = message.get("content") or ""
    calls = message.get("tool_calls") or []
    got: list[tuple[str, Any]] = []
    unparsed = 0
    for call in calls:
        function = call.get("function") or {}
        try:
            args = json.loads(function.get("arguments") or "")
        except json.JSONDecodeError:
            unparsed += 1
            continue
        got.append((function.get("name") or "", args))
    made = [
        sum(
            1
            for name, args in got
            if name == want_name and same_json(args, want_args)
        )
        for want_name, want_args in case.calls
    ]
    if any(count > 1 for count in made):
        return REPEATED, (
            f"call_count: expected {len(case.calls)} calls, got {len(calls)}"
            f" (repeated: made {made} times)"
        )
    left = [marker for marker in CALL_MARKUP if marker in content]
    closes = [close for close in CLOSES if close in content]
    if calls:
        left.extend(closes)
    if left:
        return LEFTOVER, f"{left} left in the content: {content[:200]!r}"
    if closes:
        return CLOSE_WITHOUT_CALLS, (
            f"no calls; {closes} in the content: {content[:200]!r}"
        )
    if len(calls) != len(case.calls):
        return MISMATCH, (
            f"call_count: expected {len(case.calls)} calls, got {len(calls)}"
        )
    if unparsed:
        return MISMATCH, f"{unparsed} calls' arguments are not JSON"
    # Parallel calls may come back in any order.
    if not any(
        all(
            name == want_name and same_json(args, want_args)
            for (name, args), (want_name, want_args) in zip(
                order, case.calls, strict=True
            )
        )
        for order in itertools.permutations(got)
    ):
        return MISMATCH, (
            f"calls {json.dumps(got, ensure_ascii=False)[:300]} differ from"
            f" {json.dumps(case.calls, ensure_ascii=False)[:300]}"
        )
    return OK, ""


@register_scenario
class ToolCallRepeatAfterThinkClose(BaseScenario):
    name = "tool_call_repeat_after_think_close"
    description = (
        "Repeating the last turn's parallel calls makes each call once, even"
        " when the reasoning quotes the turn's reasoning close (AGENT-923)"
    )
    tags = ["validation", "tools", "function_calling", "reasoning"]
    scenario_type = "validation"
    # The profiles of the models whose format spec drops replayed calls.
    model_filter = (
        "nemotron",
        "mimo_v2",
        "glm-5.1",
        "hy_v4",
        "gemma4",
        "minimax-m3",
        "minimax-m3-mach",
        "deepseek_v4",
        "ergo",
    )

    async def run(
        self, client: FuzzClient, config: RunConfig
    ) -> list[ScenarioResult]:
        runs = runs_from_env("LLM_FUZZ_REPEAT_CLOSE_RUNS", 4)
        try:
            temperature = float(
                os.environ.get("LLM_FUZZ_REPEAT_CLOSE_TEMPERATURE", 1.0)
            )
        except ValueError:
            temperature = 1.0
        jobs = [
            (case, again, run) for case, again in cases() for run in range(runs)
        ]
        bodies = [
            payload(config.model, case, again, temperature)
            for case, again, _ in jobs
        ]
        # Every other run streams, so both parser paths are exercised.
        sem = asyncio.Semaphore(8)
        timeout = config.timeout * 8

        async def send(i: int) -> RawResponse:
            async with sem:
                if i % 2:
                    return await client.post_streaming(
                        bodies[i], read_timeout=timeout
                    )
                return await client.post_json(bodies[i], timeout=timeout)

        responses = await asyncio.gather(*(send(i) for i in range(len(bodies))))

        log_dir = os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "..", "logs"
        )
        os.makedirs(log_dir, exist_ok=True)
        stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        log_file = os.path.join(log_dir, f"{self.name}_{stamp}.jsonl")
        failures: dict[str, int] = {}
        kinds: dict[str, int] = {}
        first = ""
        first_body = json.dumps(bodies[0])[:8000] if bodies else ""
        with open(log_file, "w", encoding="utf-8") as log:
            for i, ((case, again, run), response) in enumerate(
                zip(jobs, responses, strict=True)
            ):
                streamed = bool(i % 2)
                message: dict[str, Any] = {}
                if response.error or response.status != 200:
                    kind = ERROR
                    detail = response.error or f"HTTP {response.status}"
                else:
                    try:
                        message = (
                            streamed_message(response)
                            if streamed
                            else json.loads(response.body)["choices"][0][
                                "message"
                            ]
                        )
                        kind, detail = check(message, case)
                    except (
                        json.JSONDecodeError,
                        KeyError,
                        IndexError,
                        TypeError,
                    ) as error:
                        kind, detail = ERROR, f"no message: {error}"
                if kind == OK:
                    continue
                kinds[kind] = kinds.get(kind, 0) + 1
                key = f"{case.name} / {again[:40]}"
                if kind in FAILING:
                    failures[key] = failures.get(key, 0) + 1
                    if not first:
                        first = f"{key}: {detail}"
                        first_body = json.dumps(bodies[i])[:8000]
                log.write(
                    json.dumps(
                        {
                            "case": case.name,
                            "ask": again,
                            "run": run + 1,
                            "streamed": streamed,
                            "kind": kind,
                            "fails": kind in FAILING,
                            "detail": detail,
                            "reasoning": (
                                message.get("reasoning_content")
                                or message.get("reasoning")
                                or ""
                            )[-2000:],
                            "content": (message.get("content") or "")[:2000],
                            "tool_calls": message.get("tool_calls"),
                            "response": (response.body or "")[:4000],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        failed_runs = sum(failures.values())
        counts = ", ".join(
            f"{kinds.get(kind, 0)} {kind}"
            for kind in (*FAILING, MISMATCH, CLOSE_WITHOUT_CALLS)
        )
        summary = (
            f"{failed_runs}/{len(bodies)} runs failed across {len(failures)}"
            f" of {len(cases())} cases ({counts}; only"
            f" {'/'.join(FAILING)} fail)"
        )
        print(f"    {self.name}: {summary}; log {log_file}")
        detail = summary
        if failures:
            detail += (
                "\n  failing: "
                + ", ".join(f"{k} ({n})" for k, n in failures.items())
                + f"\n  first: {first}"
            )
        return [
            ScenarioResult(
                scenario_name=self.name,
                test_name=f"repeat_{len(cases())}_cases_x{runs}",
                verdict=Verdict.FAIL if failures else Verdict.PASS,
                detail=detail,
                request_body=first_body,
            )
        ]
