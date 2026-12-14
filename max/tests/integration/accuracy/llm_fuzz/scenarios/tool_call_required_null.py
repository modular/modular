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
Scenario: a tool's required null argument is replayed

MiniMax-M3.1's template leaves a `null` argument out of the call history
it renders, so the model, asked to repeat the call, writes it without the
key. The reader puts the omitted required nullable member back as `null`,
so the call must come back as `{"x": null}` whether the tool's schema is
held (`strict`) or only the call envelope is constrained. Under a held
schema the grammar must also let the model omit the member rather than
make it invent a value.

Override run count: LLM_FUZZ_REQUIRED_NULL_RUNS (default 2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scenarios import BaseScenario, ScenarioResult, register_scenario
from scenarios._toolcall_replay import ReplayCase, run_cases, runs_from_env

if TYPE_CHECKING:
    from client import FuzzClient, RunConfig

# (case name, value schema)
_SHAPES: list[tuple[str, dict[str, Any]]] = [
    ("type[string,null]", {"type": ["string", "null"]}),
    ("type[integer,null]", {"type": ["integer", "null"]}),
    ("anyOf[boolean,null]", {"anyOf": [{"type": "boolean"}, {"type": "null"}]}),
    ("type[null]", {"type": "null"}),
]


def cases() -> list[ReplayCase]:
    """One replay per nullable shape and strictness, with a sibling string."""
    return [
        ReplayCase(
            name=f"{'strict' if strict else 'loose'}:{name}@null",
            tool={
                "name": "update_contact",
                "description": "Update a contact; null clears a field.",
                "parameters": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}, "phone": schema},
                    "required": ["name", "phone"],
                    "additionalProperties": False,
                },
            },
            calls=[{"name": "Ada Park", "phone": None}],
            ask="Clear Ada Park's phone number.",
            strict=strict,
        )
        for name, schema in _SHAPES
        for strict in (False, True)
    ]


@register_scenario
class ToolCallRequiredNull(BaseScenario):
    name = "tool_call_required_null"
    description = (
        "A tool's required nullable argument comes back as null, not dropped"
        " or invented"
    )
    tags = ["validation", "tools", "function_calling"]
    scenario_type = "validation"
    model_filter = ("minimax-m3", "minimax-m3-mach")

    async def run(
        self, client: FuzzClient, config: RunConfig
    ) -> list[ScenarioResult]:
        runs = runs_from_env("LLM_FUZZ_REQUIRED_NULL_RUNS", 2)
        return await run_cases(client, config, self.name, cases(), runs)
