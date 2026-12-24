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
"""Tests DeepSeek-V4.1's reasoning-effort resolution.

V4.1 has three effort levels. The other OpenAI and DeepSeek effort names map
to them the way DeepSeek's API does, so a client that sends ``"medium"`` is
served rather than refused.
"""

from __future__ import annotations

import pytest
from max.pipelines.architectures.deepseekV41.reasoning_effort import (
    INVALID_EFFORT_MESSAGE,
    resolve_reasoning_effort,
)
from max.pipelines.context.exceptions import InputError


def _budget(effort: object) -> int | None:
    mode, budget = resolve_reasoning_effort({"reasoning_effort": effort})
    assert mode == "thinking"
    return budget


@pytest.mark.parametrize(
    ("generic", "level"),
    [
        (None, "high"),
        ("minimal", "low"),
        ("medium", "high"),
        ("xhigh", "high"),
        ("ultra", "max"),
    ],
)
def test_a_generic_effort_maps_onto_a_v41_level(
    generic: object, level: str
) -> None:
    """Checks a name V4.1 lacks resolves like the level it maps to."""
    assert _budget(generic) == _budget(level)


def test_the_v41_levels_are_distinct_and_ordered() -> None:
    """Checks ``low``, ``high`` and ``max`` give increasing budgets."""
    low, high, top = _budget("low"), _budget("high"), _budget("max")
    assert low is not None and high is not None and top is not None
    assert low < high < top


@pytest.mark.parametrize("effort", [1, 100])
def test_an_integer_effort_is_the_budget(effort: int) -> None:
    """Checks an integer from 1 to 100 passes through unchanged."""
    assert _budget(effort) == effort


def test_none_selects_chat_mode() -> None:
    """Checks ``"none"`` turns thinking off."""
    assert resolve_reasoning_effort({"reasoning_effort": "none"}) == (
        "chat",
        None,
    )


def test_a_mapped_effort_is_still_validated_with_thinking_off() -> None:
    """Checks a mapped name is accepted, and has no budget, in chat mode."""
    assert resolve_reasoning_effort(
        {"reasoning_effort": "medium", "thinking": False}
    ) == ("chat", None)


@pytest.mark.parametrize(
    "effort", ["brutal", "HIGH", "None", " none ", 0, 101, 50.0, True, False]
)
def test_an_unknown_effort_names_the_field(effort: object) -> None:
    """Checks a refusal names ``reasoning_effort`` and the accepted values."""
    with pytest.raises(InputError, match="reasoning_effort") as raised:
        resolve_reasoning_effort({"reasoning_effort": effort})
    assert str(raised.value) == INVALID_EFFORT_MESSAGE


def test_the_refusal_matches_the_router_tokenizer() -> None:
    """Checks the text matches ``INVALID_EFFORT`` in the router's tokenizer.

    The router's DeepSeek-V4.1 tokenizer refuses the same efforts, so a
    client reads one message whichever path serves the model.
    """
    assert INVALID_EFFORT_MESSAGE == (
        "invalid value for 'reasoning_effort'; supported values are none, "
        "minimal, low, medium, high, xhigh, max and ultra, or an integer "
        "from 1 to 100"
    )
