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
Scenario: replayed arguments keep their JSON types

Nemotron 3.5's template renders a call's history with `| string`, so a
`false` or `null` argument reaches the model as `False` or `None`, and
an untyped `37` as `37` with nothing to say it was a number. The model
copies them back. Where a string arm or an untyped schema admits the text,
the call must still return `false`, `null` and `37`, not the strings.

Override run count: LLM_FUZZ_HISTORY_LITERAL_RUNS (default 2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scenarios import BaseScenario, ScenarioResult, register_scenario
from scenarios._toolcall_replay import ReplayCase, run_cases, runs_from_env

if TYPE_CHECKING:
    from client import FuzzClient, RunConfig

# (case name, value schema, the value the last call passed)
_SHAPES: list[tuple[str, dict[str, Any], Any]] = [
    ("type[string,boolean]@false", {"type": ["string", "boolean"]}, False),
    ("type[string,boolean]@true", {"type": ["string", "boolean"]}, True),
    ("anyOf[string,boolean]@false", {"anyOf": [{"type": "string"}, {"type": "boolean"}]}, False),
    ("type[string,null]@null", {"type": ["string", "null"]}, None),
    ("anyOf[string,null]@null", {"anyOf": [{"type": "string"}, {"type": "null"}]}, None),
    ("anyOf[string,number]@number", {"anyOf": [{"type": "string"}, {"type": "number"}]}, -0.75),
    ("untyped@integer", {}, 37),
    ("untyped@number", {}, -0.75),
    ("untyped@false", {}, False),
    ("untyped@null", {}, None),
    ("untyped@string", {}, "ship it today"),
    ("description_only@integer", {"description": "Any value."}, 125000),
]  # fmt: skip


def cases() -> list[ReplayCase]:
    """One single-call replay per shape, non-strict and strict."""
    out = []
    for name, schema, value in _SHAPES:
        for strict in (False, True):
            if strict and not schema.get("type") and "anyOf" not in schema:
                continue  # A strict tool needs typed properties.
            out.append(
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
            )
    return out


@register_scenario
class ToolCallHistoryLiterals(BaseScenario):
    name = "tool_call_history_literals"
    description = (
        "A replayed call returns false, null and numbers as JSON values, not"
        " the Python spellings its history rendered"
    )
    tags = ["validation", "tools", "function_calling"]
    scenario_type = "validation"
    model_filter = "nemotron"

    async def run(
        self, client: FuzzClient, config: RunConfig
    ) -> list[ScenarioResult]:
        runs = runs_from_env("LLM_FUZZ_HISTORY_LITERAL_RUNS", 2)
        return await run_cases(client, config, self.name, cases(), runs)
