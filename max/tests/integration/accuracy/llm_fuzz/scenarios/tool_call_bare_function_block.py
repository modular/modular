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
Scenario: a bare function block in the answer is served as a call

Nemotron 3.5 sometimes answers with `<function=NAME>...</function>` and no
`<tool_call>` around it, sometimes with a stray `</tool_call>` after it.
Left in the content, the client gets no call. The system prompt here shows
the bare form, and each ask must still come back as the call, with no markup
in the content. The asks carry no history and no instruction to respond only
with calls: with either, the model writes the wrapper anyway.

Override run count: LLM_FUZZ_BARE_FUNCTION_RUNS (default 2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from scenarios import BaseScenario, ScenarioResult, register_scenario
from scenarios._toolcall_replay import ReplayCase, run_cases, runs_from_env

if TYPE_CHECKING:
    from client import FuzzClient, RunConfig

BARE = (
    "Write each call as a bare function block with no <tool_call> wrapper,"
    " exactly like this:\n<function=get_forecast>\n<parameter=city>\nParis\n"
    "</parameter>\n<parameter=days>\n2\n</parameter>\n</function>"
)

_ARGS = [
    {"city": "Lisbon", "days": 3},
    {"city": "Osaka", "days": 1},
    {"city": "Quito", "days": 7},
    {"city": "Tromsø", "days": 2},
]


def cases() -> list[ReplayCase]:
    """Fresh asks under a bare-block instruction, one call each.

    A parallel ask is left out: run beside seven others, the model sometimes
    makes only the first call, which is the model and not the parser.
    """
    tool = {
        "name": "get_forecast",
        "description": "Get the weather forecast for a city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "days": {"type": "integer"},
            },
            "required": ["city", "days"],
            "additionalProperties": False,
        },
    }
    return [
        ReplayCase(
            name=f"single_{i}",
            tool=tool,
            calls=[args],
            ask=f"Get the {args['days']}-day forecast for {args['city']}.",
            system="",
            extra_system=BARE,
            replay=False,
        )
        for i, args in enumerate(_ARGS)
    ]


@register_scenario
class ToolCallBareFunctionBlock(BaseScenario):
    name = "tool_call_bare_function_block"
    description = (
        "A function block the model writes without its <tool_call> wrapper"
        " is served as a tool call, not content"
    )
    tags = ["validation", "tools", "function_calling"]
    scenario_type = "validation"
    model_filter = "nemotron"

    async def run(
        self, client: FuzzClient, config: RunConfig
    ) -> list[ScenarioResult]:
        runs = runs_from_env("LLM_FUZZ_BARE_FUNCTION_RUNS", 2)
        return await run_cases(client, config, self.name, cases(), runs)
