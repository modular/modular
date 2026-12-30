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
"""What every parse-oracle script shares, whatever model or engine it records.

The MiMo-V2 and MiniMax-M3 case modules describe their own generations and
fixture layout; the result shape, the reuse rule for a recorded case and the
revision a reading came from are the same for both.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import TypedDict

# An OpenAI `tools` entry, as JSON.
Tool = dict[str, object]


class Call(TypedDict):
    name: str
    arguments: object


class Result(TypedDict):
    """One engine's reading of a generation."""

    reasoning: str
    content: str
    calls: list[Call]


def normalize(
    reasoning: str | None, content: str | None, calls: list[tuple[str, str]]
) -> Result:
    """One engine result, with absent channels empty and arguments parsed."""

    def arguments(raw: str) -> object:
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {"__unparsed__": raw}

    return {
        "reasoning": reasoning or "",
        "content": content or "",
        "calls": [{"name": n, "arguments": arguments(a)} for n, a in calls],
    }


def git_revision(checkout: Path) -> str:
    """The commit of the git checkout holding `checkout`."""
    return subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def still_recorded(
    case: Mapping[str, object],
    request: Mapping[str, object],
    recorded_tools: Mapping[str, object],
    tools: Mapping[str, object],
) -> bool:
    """Whether `case`'s recorded readings still answer `request`.

    `request` is every input a reading depends on, `tools` naming its tool
    set; a reading is stale once any of them changed, or once that tool set's
    definitions differ from the ones it was recorded against.
    """
    tool_set = request.get("tools")
    return all(case.get(key) == value for key, value in request.items()) and (
        not isinstance(tool_set, str)
        or recorded_tools.get(tool_set) == tools[tool_set]
    )
