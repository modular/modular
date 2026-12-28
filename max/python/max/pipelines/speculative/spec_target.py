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
"""What a spec-decode driver's verify callable returns.

A target is the model being verified, so nothing here depends on how the draft
proposes. The drafting strategy shows up in one place only: which batch type
the driver hands its verify callable.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, Generic

from max import tree
from max.graph import TensorValue
from max.nn.outputs import LogitRows, TapSpec
from typing_extensions import TypeVar

__all__ = [
    "NORMALIZED_FINAL_TAP",
    "DistributedVerify",
    "TapBlockTarget",
    "TrunkRun",
    "Verified",
    "require_tap",
]

NORMALIZED_FINAL_TAP = TapSpec(
    (-1,), final_norm=True, rows=LogitRows.ALL, per_device=True
)
"""The target's last normalized layer, every row, one shard per device."""


def require_tap(
    tap: TapSpec,
    *,
    layers: tuple[int, ...],
    final_norm: bool,
    per_device: bool,
    message: str,
    rows: LogitRows = LogitRows.ALL,
) -> None:
    """Refuses a declaration that differs from the adapter's returned rows."""
    expected = TapSpec(
        layers,
        final_norm=final_norm,
        rows=rows,
        per_device=per_device,
    )
    if tap != expected:
        raise ValueError(f"{message} Got {tap}.")


_TargetHiddenT = TypeVar("_TargetHiddenT")
"""The target's hidden-state payload, opaque to whichever driver carries it."""

_LogitsT = TypeVar("_LogitsT", default=TensorValue)
"""The logits' value type: a graph value, or an experimental ``Tensor``."""

_BatchT = TypeVar("_BatchT", default=object)
"""The batch a target's hooks take: the driver's merged batch."""

_TrunkHiddenT = TypeVar("_TrunkHiddenT", default=object)
"""The hidden states a trunk run holds: graph values or ``Tensor``s."""

_StreamT = TypeVar("_StreamT", default=object)
"""The type of a trunk run's stream."""

_PreT = TypeVar("_PreT", default=object)
"""The type of a trunk run's ``pre``."""

_TapsT = TypeVar("_TapsT", default=object)
"""The type of a trunk run's captured taps."""


@tree.dataclass(frozen=True)
class Verified(Generic[_TargetHiddenT, _LogitsT]):
    """What the target contributes: verification logits and hidden states.

    The adapter maps the target's output tree onto these named fields, so
    every arch reads :attr:`logits` and :attr:`hidden` however the target
    positions them.
    """

    logits: _LogitsT
    hidden: _TargetHiddenT
    roll_forward: Callable[[Any], None] | None = None
    """Lands state no cache length rewinds on the accepted prefix, for a
    target that keeps any. The driver calls it with its batch once the
    accepted count is set, before the draft runs."""
    verdict: tuple[_LogitsT, _LogitsT, _LogitsT] | None = None
    """The target's own greedy verdict on the drafts: each row's accepted
    count, and the target's argmax at each draft position and after them,
    as the greedy acceptance sampler returns them, in the drafts' dtype and
    on their device. ``None`` runs the acceptance sampler on
    :attr:`logits`."""
    replica_logits: list[_LogitsT] | None = None
    """The verify logits each data-parallel replica's leader holds for its own
    rows, ``[rows * (num_steps + 1), vocab]``, for a driver that judges the
    proposals where the rows live. ``None`` when only :attr:`logits` exists."""


class DistributedVerify(partial[Verified[Any]]):
    """A verify that reads the distributed inputs.

    Those are the host row offsets, data-parallel splits, per-device context
    lengths and expert-parallel buffers. A fused graph declares them only
    when its verify or its proposer reads them.
    """

    takes_distributed_inputs = True


@dataclass(frozen=True)
class TrunkRun(Generic[_StreamT, _PreT, _TapsT]):
    """One verify's trunk forward, before the target names its payload.

    A block target that taps more than the hidden states overrides
    :meth:`TapBlockTarget.run_trunk` to capture them and builds its own
    payload from ``stream``, ``pre`` and the captured taps.
    """

    stream: _StreamT
    pre: _PreT
    taps: _TapsT | None = None
    """The taps the trunk captured; ``None`` for a run without them."""


_RunT = TypeVar("_RunT", default=TrunkRun)
"""The trunk run a block target's hooks pass: a :class:`TrunkRun`."""


class TapBlockTarget(Generic[_TargetHiddenT, _BatchT, _TrunkHiddenT, _RunT]):
    """Verifies the previous drafts with the target's trunk.

    The trunk runs over the merged window. Two hooks are shared by the
    block targets: :meth:`run_trunk` runs the target once and returns its
    stream, ``pre`` and any captured taps; :meth:`hidden_payload` names
    what the verify hands its proposer. Each subclass writes its own
    ``__call__``: the logits gather, the per-replica split and the
    :class:`Verified` build differ per model.
    """

    def __call__(self, batch: _BatchT) -> Verified[_TargetHiddenT]:
        """Runs the trunk over the merged window and returns its taps."""
        raise NotImplementedError

    def run_trunk(self, batch: _BatchT) -> _RunT:
        """Runs the target once and returns its stream, ``pre`` and taps."""
        raise NotImplementedError

    def hidden_payload(
        self, hidden: _TrunkHiddenT, run: _RunT
    ) -> _TargetHiddenT:
        """Names the hidden states this verify hands its proposer."""
        raise NotImplementedError
