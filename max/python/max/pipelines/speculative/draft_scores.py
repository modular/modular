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
"""The head-free draft score: the top token's log-odds per position."""

from __future__ import annotations

import functools
import operator

from max import functional as F
from max.graph import Dim, DimLike, TensorValue, ops
from max.nn._graph_ops import (
    top_token_logit as _fused_top_token_logit,
)
from max.tensor import Tensor
from max.tensor.sharding.rules import reduce_rule

# Wrapped so eager and mesh tensors dispatch per device; the last-axis
# reduction rule keeps a row-sharded input row-sharded.
_fused_rows = F.functional(_fused_top_token_logit, rule=reduce_rule)


__all__ = [
    "draft_head_outputs",
    "top_token_logit",
]


def _flat_rows(
    logits: TensorValue | Tensor, lead: list[Dim]
) -> TensorValue | Tensor:
    """Flattens the ``lead`` axes of ``logits`` into one rows axis."""
    shape: list[DimLike] = [
        functools.reduce(operator.mul, lead, 1),
        logits.shape[-1],
    ]
    # Graph values take the graph op; F.reshape keeps a sharded Tensor's layout.
    if isinstance(logits, Tensor):
        return F.reshape(logits, shape)
    return ops.reshape(logits, shape)


def top_token_logit(logits: TensorValue | Tensor) -> Tensor:
    """Scores one position's sampling logits by the top token's log-odds.

    The top token's own mass is excluded from the denominator so
    hyper-peaked positions keep their deficit at full float32
    precision. One fused kernel launch reads the logits once.

    Args:
        logits: One position's sampling logits, graph values and
            eager tensors both serve. The last axis is reduced,
            every other axis is kept.

    Returns:
        The top token's log-odds per position, float32, the input
        with the last axis reduced and squeezed.
    """
    # The fused op takes rank-2 rows; flatten the leading axes and
    # restore them after, so any rank scores through the one kernel.
    lead = list(logits.shape[:-1])
    flat = _flat_rows(logits, lead)
    scored = _fused_rows(flat)
    return F.squeeze(F.reshape(scored, [*lead, 1]), axis=-1)


def draft_head_outputs(
    tokens: Tensor, logits: TensorValue | Tensor, confidence_outputs: bool
) -> Tensor | tuple[Tensor, Tensor]:
    """Returns a head's drafts, beside their scores when they are declared.

    Args:
        tokens: The head's sampled drafts.
        logits: The same logits the drafts were sampled from, scored by
            :func:`top_token_logit` when ``confidence_outputs`` is set.
        confidence_outputs: Whether the caller reads one head-free score
            per drafted slot.

    Returns:
        ``tokens`` alone, or ``(tokens, top_token_logit(logits))``.
    """
    if not confidence_outputs:
        return tokens
    return tokens, top_token_logit(logits)
