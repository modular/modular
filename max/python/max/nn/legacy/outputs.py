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
"""The legacy output modes a graph-API model maps a neutral request through.

The enums live here, and only the legacy graph-API model code imports them.
"""

from __future__ import annotations

from enum import Enum
from typing import Protocol

from max.nn.legacy.layer import Module
from max.nn.outputs import LogitRows, TapSpec

__all__ = [
    "DraftOutputModes",
    "ReturnHiddenStates",
    "ReturnLogits",
    "configure_draft_outputs",
    "legacy_modes",
]


class ReturnLogits(str, Enum):
    """Which logits a transformer model returns per sequence.

    ``LAST_TOKEN`` returns only the final position's logits, ``VARIABLE``
    returns ``return_n_logits`` trailing positions, and ``ALL`` returns
    every position.
    """

    LAST_TOKEN = "last_token"
    """Return only the final token's logits."""

    VARIABLE = "variable"
    """Return ``return_n_logits`` trailing positions' logits."""

    ALL = "all"
    """Return every token's logits."""


class ReturnHiddenStates(str, Enum):
    """Which hidden states a transformer model returns per sequence.

    ``NONE`` returns none, ``LAST`` returns the final token's hidden
    states, and ``ALL`` returns every token's. See each member's
    description for the other modes.
    """

    NONE = "none"
    """Return no hidden states."""

    LAST = "last"
    """Return the final token's hidden states."""

    LAST_PER_DEVICE = "last_per_device"
    """Return the final token's hidden states as per-device tensors,
    one per device, without collapsing identical replicas."""

    ALL_NORMALIZED = "all_normalized"
    """Return every token's hidden states after the model's final norm."""

    ALL = "all"
    """Return every token's hidden states."""

    SELECTED_LAYERS = "selected_layers"
    """Return hidden states captured at specific layer indices."""


def legacy_modes(
    logit_rows: LogitRows, taps: tuple[TapSpec, ...]
) -> tuple[ReturnLogits, ReturnHiddenStates]:
    """Returns the legacy modes a neutral output request maps to.

    A graph-API config reads the request through this mapping alone, so
    no legacy model branches on the neutral fields itself.

    Args:
        logit_rows: The rows of the batch's hidden states the head
            projects.
        taps: The hidden-state taps the deployment declared.

    Returns:
        The legacy logits mode, and the hidden-state mode of the one tap,
        or ``NONE`` with no tap.

    Raises:
        ValueError: If there is more than one tap, since a legacy model
            returns one hidden state, or the tap names rows, layers or a
            final norm a legacy mode can't express.
    """
    return_logits = {
        LogitRows.LAST: ReturnLogits.LAST_TOKEN,
        LogitRows.VERIFY: ReturnLogits.VARIABLE,
        LogitRows.ALL: ReturnLogits.ALL,
    }[logit_rows]
    return return_logits, _legacy_hidden_mode(taps)


_VERIFY_REFUSED = (
    "a legacy model's hidden states take whole-batch rows, not verify rows"
)
_SELECTED_ROWS_REFUSED = (
    "a legacy model's selected layers take every row, not {rows}"
)
_SELECTED_NORM_REFUSED = "a legacy model's selected layers are not normalized"

# Keyed by (selected layers, rows, final norm).
_HIDDEN_MODES: dict[tuple[bool, LogitRows, bool], ReturnHiddenStates] = {
    (True, LogitRows.ALL, False): ReturnHiddenStates.SELECTED_LAYERS,
    (False, LogitRows.LAST, False): ReturnHiddenStates.LAST,
    (False, LogitRows.ALL, False): ReturnHiddenStates.ALL,
    (False, LogitRows.ALL, True): ReturnHiddenStates.ALL_NORMALIZED,
}
_HIDDEN_REFUSALS: dict[tuple[bool, LogitRows, bool], str] = {
    (selected, LogitRows.VERIFY, norm): _VERIFY_REFUSED
    for selected in (False, True)
    for norm in (False, True)
} | {
    (True, LogitRows.LAST, False): _SELECTED_ROWS_REFUSED,
    (True, LogitRows.LAST, True): _SELECTED_ROWS_REFUSED,
    (True, LogitRows.ALL, True): _SELECTED_NORM_REFUSED,
    (False, LogitRows.LAST, True): (
        "a legacy model's last-row hidden states are not normalized"
    ),
}


def _legacy_hidden_mode(taps: tuple[TapSpec, ...]) -> ReturnHiddenStates:
    """Returns the legacy hidden-state mode the declared taps map to.

    Args:
        taps: The hidden-state taps the deployment declared.

    Returns:
        The mode of the one tap, or ``NONE`` with no tap.

    Raises:
        ValueError: If there is more than one tap, since a legacy model
            returns one hidden state, or the tap names rows, layers or a
            final norm a legacy mode can't express.
    """
    if not taps:
        return ReturnHiddenStates.NONE
    if len(taps) > 1:
        raise ValueError(
            f"a legacy model returns one hidden state, not {len(taps)} taps"
        )
    (tap,) = taps
    # A final-layer tap is what LAST and its kin already mean; any other
    # layer list is SELECTED_LAYERS.
    key = (tap.layers != (-1,), tap.rows, tap.final_norm)
    mode = _HIDDEN_MODES.get(key)
    if mode is None:
        raise ValueError(_HIDDEN_REFUSALS[key].format(rows=tap.rows.value))
    # Every-row and selected captures come out one tensor per device; only
    # LAST has a first-device legacy mode.
    if mode is not ReturnHiddenStates.LAST and not tap.per_device:
        raise ValueError(
            "a legacy model's every-row and selected hidden states come"
            f" from every device; got {tap.name}"
        )
    if mode is ReturnHiddenStates.LAST and tap.per_device:
        return ReturnHiddenStates.LAST_PER_DEVICE
    return mode


class DraftOutputModes(Protocol):
    """A draft module whose output modes the proposers set per phase."""

    return_hidden_states: ReturnHiddenStates
    return_logits: ReturnLogits


def configure_draft_outputs(
    draft: Module | DraftOutputModes,
    *,
    prefill: bool,
    step_hidden_tap: TapSpec,
) -> None:
    """Sets a draft's output modes for its prefill or step phase.

    Args:
        draft: The legacy draft module to configure.
        prefill: Whether the draft runs the prefill phase, which returns
            every hidden state and the verify rows' logits, or a step,
            which returns the last token's logits and ``step_hidden_tap``.
        step_hidden_tap: The hidden-state tap a step returns.
    """
    if prefill:
        draft.return_hidden_states = ReturnHiddenStates.ALL
        draft.return_logits = ReturnLogits.VARIABLE
    else:
        draft.return_hidden_states = _legacy_hidden_mode((step_hidden_tap,))
        draft.return_logits = ReturnLogits.LAST_TOKEN
