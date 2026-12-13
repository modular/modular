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
Scenario: a typed value in a union with a string comes back typed

MiniMax-M3's template writes `-4200` and `"-4200"` the same way, and a
reader that tries the string arm first returns every integer, number,
boolean and null in such a union as text. A replayed call must come back
with the same JSON types it was made with.

Override run count: LLM_FUZZ_UNION_VALUE_RUNS (default 2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scenarios import BaseScenario, ScenarioResult, register_scenario
from scenarios._toolcall_replay import ReplayCase, run_cases, runs_from_env

if TYPE_CHECKING:
    from client import FuzzClient, RunConfig

# (case name, value schema, the value the last call passed)
_SHAPES: list[tuple[str, dict[str, Any], Any]] = [
    ("type[string,integer]@integer", {"type": ["string", "integer"]}, -4200),
    ("anyOf[string,integer]@integer", {"anyOf": [{"type": "string"}, {"type": "integer"}]}, 4821907365),
    ("type[string,number]@number", {"type": ["string", "number"]}, 21.5),
    ("anyOf[string,number]@number", {"anyOf": [{"type": "string"}, {"type": "number"}]}, -4.5),
    ("type[string,boolean]@boolean", {"type": ["string", "boolean"]}, False),
    ("type[string,integer]@string", {"type": ["string", "integer"]}, "ORD-4200"),
    ("type[string,number]@string", {"type": ["string", "number"]}, "about 21.5"),
]  # fmt: skip


def cases() -> list[ReplayCase]:
    """One single-call replay per shape, non-strict and strict."""
    return [
        ReplayCase(
            name=f"{'strict' if strict else 'loose'}:{name}",
            tool={
                "name": "apply_setting",
                "description": "Apply one value to a workspace setting.",
                "parameters": {
                    "type": "object",
                    "properties": {"value": schema},
                    "required": ["value"],
                    "additionalProperties": False,
                },
            },
            calls=[{"value": value}],
            ask="Apply the setting with the value I gave you.",
            strict=strict,
        )
        for name, schema, value in _SHAPES
        for strict in (False, True)
    ]


@register_scenario
class ToolCallUnionValues(BaseScenario):
    name = "tool_call_union_values"
    description = (
        "A replayed call returns the integers, numbers and booleans of a"
        " union with a string arm as JSON values, not text"
    )
    tags = ["validation", "tools", "function_calling"]
    scenario_type = "validation"
    model_filter = ("minimax-m3", "minimax-m3-mach")

    async def run(
        self, client: FuzzClient, config: RunConfig
    ) -> list[ScenarioResult]:
        runs = runs_from_env("LLM_FUZZ_UNION_VALUE_RUNS", 2)
        return await run_cases(client, config, self.name, cases(), runs)
