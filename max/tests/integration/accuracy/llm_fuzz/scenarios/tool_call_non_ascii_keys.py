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
Scenario: an any-key object's non-ASCII keys come back unchanged

Every XML tool-call template writes a key verbatim: MiniMax-M3 as a tag name
at every depth (`<備考>`), Qwen 3.5, Nemotron and MiMo as `<parameter=備考>`,
GLM and Hy4 as `<arg_key>備考</arg_key>`, DeepSeek as `name="備考"`. A grammar
that spells the keys of an object the schema does not list in an identifier
charset leaves the model unable to write `備考`, so it writes the nearest key
it can (`remarks`). A replayed call to a non-strict tool must come back with
every key exactly as it was made.

The flat XML styles write only the top-level keys as markup (a nested
object's keys are JSON there), so the `root:` cases are the ones that reach
their key alphabet; the `member:` cases reach M3's nested tags and Gemma's
bare keys (on Mach; MAX Serve's gemma_4 builtin keeps ASCII keys).

Override run count: LLM_FUZZ_NON_ASCII_KEY_RUNS (default 2).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from scenarios import BaseScenario, ScenarioResult, register_scenario
from scenarios._toolcall_replay import ReplayCase, run_cases, runs_from_env

if TYPE_CHECKING:
    from client import FuzzClient, RunConfig


def _member(schema: dict[str, Any]) -> dict[str, Any]:
    """Arguments holding one any-key object `fields` of `schema`'s values."""
    return {
        "type": "object",
        "properties": {
            "fields": {"type": "object", "additionalProperties": schema}
        },
        "required": ["fields"],
    }


_ROOT_STRINGS: dict[str, Any] = {
    "type": "object",
    "additionalProperties": {"type": "string"},
}

# (case name, parameters schema, the arguments the last call passed)
_SHAPES: list[tuple[str, dict[str, Any], dict[str, Any]]] = [
    ("member:ja-strings", _member({"type": "string"}), {"fields": {"備考": "締切は金曜日", "値": "高"}}),
    ("member:ja-numbers", _member({"type": "number"}), {"fields": {"Offset (°C)": -2.5, "温度 (°C)": 21.5}}),
    ("member:ja-booleans", _member({"type": "boolean"}), {"fields": {"メール通知": True, "プッシュ通知": False}}),
    ("member:zh-strings", _member({"type": "string"}), {"fields": {"状态": "进行中", "优先级": "高"}}),
    ("member:ko-strings", _member({"type": "string"}), {"fields": {"메모": "확인 필요", "담당자": "김민수"}}),
    ("member:de-strings", _member({"type": "string"}), {"fields": {"Größe": "M", "Straße": "Hauptstraße 5"}}),
    ("member:punctuated", _member({"type": "string"}), {"fields": {"Unit price (€)": "12.50", "Lead time, days": "3"}}),
    ("member:nested-object", _member({"type": "object"}), {"fields": {"設定": {"値": 3, "単位": "°C"}}}),
    ("root:any-key-strings", _ROOT_STRINGS, {"備考": "要確認", "担当者": "山田"}),
    ("root:open-object", {"type": "object"}, {"値": 42, "Offset (°C)": 1.5, "メール通知": True}),
    ("root:ja-numbers", {"type": "object", "additionalProperties": {"type": "number"}}, {"Offset (°C)": -2.5, "温度 (°C)": 21.5}),
    ("root:zh-strings", _ROOT_STRINGS, {"状态": "进行中", "优先级": "高"}),
    ("root:ko-strings", _ROOT_STRINGS, {"메모": "확인 필요", "담당자": "김민수"}),
    ("root:de-strings", _ROOT_STRINGS, {"Größe": "M", "Straße": "Hauptstraße 5"}),
    ("root:punctuated", _ROOT_STRINGS, {"Unit price (€)": "12.50", "Lead time, days": "3", "km/h": "80"}),
    ("root:beside-declared", {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"], "additionalProperties": {"type": "string"}}, {"id": "A-17", "備考": "要確認"}),
]  # fmt: skip


def cases() -> list[ReplayCase]:
    """One single-call replay per shape, all to a non-strict tool."""
    return [
        ReplayCase(
            name=name,
            tool={
                "name": "update_record",
                "description": (
                    "Update a record's fields. Field names are the record's"
                    " own column names, in any language."
                ),
                "parameters": parameters,
            },
            calls=[arguments],
            ask=(
                "Update the record with these fields, keeping every field"
                " name exactly as written."
            ),
        )
        for name, parameters, arguments in _SHAPES
    ]


@register_scenario
class ToolCallNonAsciiKeys(BaseScenario):
    name = "tool_call_non_ascii_keys"
    description = (
        "A replayed call to a non-strict tool keeps an any-key object's"
        " non-ASCII and punctuated keys unchanged, top level and nested"
    )
    tags = ["validation", "tools", "function_calling"]
    scenario_type = "validation"
    # Every profile whose tool calls go through an XML style.
    model_filter = (
        "minimax-m3",
        "minimax-m3-mach",
        "nemotron",
        "mimo_v2",
        "glm-5.1",
        "hy_v4",
        "deepseek_v4",
        "gemma4",
    )

    async def run(
        self, client: FuzzClient, config: RunConfig
    ) -> list[ScenarioResult]:
        runs = runs_from_env("LLM_FUZZ_NON_ASCII_KEY_RUNS", 2)
        return await run_cases(client, config, self.name, cases(), runs)
