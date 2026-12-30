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
"""Tool-call history replay, the shape of OpenRouter's tool-call fuzz suite.

The model's last turn made some calls, the tools answered, and the user asks
for the same calls again with the same arguments. The response must make
exactly those calls, with every argument the same JSON value: `false` is not
`"False"`, `37` is not `"37"`, and no tool markup is left in the content.
"""

from __future__ import annotations

import itertools
import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from scenarios import ScenarioResult, Verdict

if TYPE_CHECKING:
    from client import FuzzClient, RunConfig

SYSTEM = (
    "You are a function-calling assistant. Respond only by calling the"
    " provided tool, passing the requested arguments exactly as given."
)

AGAIN_ONE = (
    "Call the `{name}` tool again with exactly the same arguments as your"
    " last call.\nCopy every value verbatim: keep each value's JSON type,"
    " every character of every string, and do not add or drop keys."
)

AGAIN_MANY = (
    "Make the same {count} `{name}` calls again, as parallel tool calls in"
    " this one response, with exactly the same arguments as your last turn."
    "\nCopy every value verbatim: keep each value's JSON type, every"
    " character of every string, and do not add or drop keys."
)

# Markup the model writes for a call; any of it left in the content means a
# call the parser did not serve.
CALL_MARKUP = ("<tool_call>", "</tool_call>", "<function=", "</function>")


@dataclass(frozen=True)
class ReplayCase:
    """One replay: a tool, the calls the last turn made, and the first ask."""

    name: str
    tool: dict[str, Any]
    calls: list[dict[str, Any]]
    ask: str
    strict: bool = False
    extra_system: str = ""
    expect: list[dict[str, Any]] | None = field(default=None)
    # False sends `ask` alone, with no history: the response must make
    # `calls` fresh.
    replay: bool = True
    # The system prompt `extra_system` follows.
    system: str = SYSTEM

    @property
    def expected(self) -> list[dict[str, Any]]:
        """The calls the replay must make; the history's calls by default."""
        return self.calls if self.expect is None else self.expect


def payload(
    model: str, case: ReplayCase, max_tokens: int = 4096
) -> dict[str, Any]:
    """The replay request for `case`."""
    tool_name = case.tool["name"]
    history_calls = [
        {
            "id": f"call_{i}",
            "type": "function",
            "function": {
                "name": tool_name,
                "arguments": json.dumps(args, ensure_ascii=False),
            },
        }
        for i, args in enumerate(case.calls)
    ]
    results = [
        {"role": "tool", "tool_call_id": call["id"], "content": '{"ok":true}'}
        for call in history_calls
    ]
    again = (
        AGAIN_ONE.format(name=tool_name)
        if len(case.calls) == 1
        else AGAIN_MANY.format(name=tool_name, count=len(case.calls))
    )
    system = " ".join(part for part in (case.system, case.extra_system) if part)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": case.ask},
    ]
    if case.replay:
        messages += [
            {"role": "assistant", "content": "", "tool_calls": history_calls},
            *results,
            {"role": "user", "content": again},
        ]
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "tools": [
            {
                "type": "function",
                "function": {**case.tool, "strict": case.strict},
            }
        ],
        "temperature": 0,
        "max_tokens": max_tokens,
    }
    if len(case.calls) > 1:
        body["parallel_tool_calls"] = True
    return body


def same_json(left: Any, right: Any) -> bool:
    """JSON equality that keeps `true` apart from `1` and `1` from `"1"`."""
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            same_json(left[k], right[k]) for k in left
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            same_json(a, b) for a, b in zip(left, right, strict=True)
        )
    return type(left) is type(right) and left == right


def check(body: str, case: ReplayCase) -> tuple[bool, str]:
    """Whether the response `body` makes exactly `case`'s calls."""
    try:
        message = json.loads(body)["choices"][0]["message"]
    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as error:
        return False, f"no message in the response: {error}"
    content = message.get("content") or ""
    left = [marker for marker in CALL_MARKUP if marker in content]
    if left:
        return (
            False,
            f"call markup {left} left in the content: {content[:200]!r}",
        )
    calls = message.get("tool_calls") or []
    expected = case.expected
    if len(calls) != len(expected):
        return False, f"expected {len(expected)} calls, got {len(calls)}"
    got = []
    for i, call in enumerate(calls):
        function = call.get("function") or {}
        if function.get("name") != case.tool["name"]:
            return False, f"call[{i}] named {function.get('name')!r}"
        try:
            got.append(json.loads(function.get("arguments") or ""))
        except json.JSONDecodeError as error:
            return False, f"call[{i}] arguments are not JSON: {error}"
    # Parallel calls may come back in any order.
    if not any(
        all(same_json(g, e) for g, e in zip(order, expected, strict=True))
        for order in itertools.permutations(got)
    ):
        return False, (
            f"arguments {json.dumps(got, ensure_ascii=False)[:300]} differ from"
            f" {json.dumps(expected, ensure_ascii=False)[:300]}"
        )
    return True, ""


async def run_cases(
    client: FuzzClient,
    config: RunConfig,
    scenario: str,
    cases: list[ReplayCase],
    runs: int,
) -> list[ScenarioResult]:
    """Sends every case `runs` times; one result for the whole scenario.

    One result, not one per case: llm-fuzz's circuit breaker halts the suite
    after five failed results in a row, and a model failing five cases here
    is a finding, not a server that went down. The detail names each failing
    case.
    """
    model = config.model
    bodies = [payload(model, case) for case in cases for _ in range(runs)]
    responses = await client.concurrent_requests(
        bodies, max_concurrent=8, timeout=config.timeout * 8
    )
    log_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "logs"
    )
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    log_file = os.path.join(log_dir, f"{scenario}_{stamp}.jsonl")
    failed: list[str] = []
    failed_runs = 0
    first_failure = ""
    first_body = json.dumps(bodies[0])[:8000] if bodies else ""
    with open(log_file, "w", encoding="utf-8") as log:
        for i, case in enumerate(cases):
            failures: list[str] = []
            for run in range(runs):
                response = responses[i * runs + run]
                if response.error or response.status != 200:
                    ok, detail = (
                        False,
                        response.error or f"HTTP {response.status}",
                    )
                else:
                    ok, detail = check(response.body, case)
                if not ok:
                    failures.append(detail)
                    log.write(
                        json.dumps(
                            {
                                "case": case.name,
                                "run": run + 1,
                                "detail": detail,
                                "response": (response.body or "")[:4000],
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
            if failures:
                failed_runs += len(failures)
                failed.append(f"{case.name} ({len(failures)}/{runs})")
                if not first_failure:
                    first_failure = f"{case.name}: {failures[0]}"
                    first_body = json.dumps(bodies[i * runs])[:8000]
    summary = (
        f"{failed_runs}/{len(bodies)} runs failed across {len(failed)} of"
        f" {len(cases)} cases"
    )
    print(f"    {scenario}: {summary}; log {log_file}")
    detail = summary
    if failed:
        detail += f"\n  failing: {', '.join(failed)}\n  first: {first_failure}"
    return [
        ScenarioResult(
            scenario_name=scenario,
            test_name=f"replay_{len(cases)}_cases_x{runs}",
            verdict=Verdict.FAIL if failed else Verdict.PASS,
            detail=detail,
            request_body=first_body,
        )
    ]


def runs_from_env(variable: str, default: int) -> int:
    """The run count `variable` overrides, at least 1."""
    try:
        return max(1, int(os.environ.get(variable, default)))
    except ValueError:
        return default
