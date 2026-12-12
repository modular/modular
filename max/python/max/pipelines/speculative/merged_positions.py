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
"""Lays a uniform verify window's positions onto a per-row merge."""

__all__ = ["per_row_merged_positions"]

from max.dtype import DType
from max.graph import Dim, TensorValue, ops

from .ragged_token_merger import _shape_to_scalar


def per_row_merged_positions(
    positions: TensorValue,
    prompt_offsets: TensorValue,
    merged_offsets: TensorValue,
) -> TensorValue:
    """Returns the positions of a per-row merge's rows.

    The engine stages positions on the uniform window, each row's tokens
    then ``w`` drafts, since the device picks each row's draft count. A
    per-row merge keeps ``k_r`` drafts per row, up to the static ``K``, so
    each merged row takes its own request's positions instead: a prompt
    row its staged position, draft ``d`` the row's last position plus
    ``d`` on every axis, as a text token advances them. Filler behind a
    row's live end continues the count; no step commits it.

    Args:
        positions: ``[axes, S + B * w]`` int64 positions on the uniform
            window.
        prompt_offsets: ``[B + 1]`` prompt row offsets.
        merged_offsets: ``[B + 1]`` offsets of the per-row merge over the
            same ``S + B * w`` rows.

    Returns:
        ``[axes, S + B * w]`` int64 positions in the merged frame.
    """
    device = positions.device
    extent = Dim(positions.shape[1])
    batch = Dim(prompt_offsets.shape[0]) - 1
    pos = ops.range(
        start=0,
        stop=extent + 1,
        out_dim=extent + 1,
        device=device,
        dtype=DType.int64,
    )
    rows = ops.rebind(pos[:-1], [extent])
    merged = merged_offsets.cast(DType.int64)
    prompt = prompt_offsets.cast(DType.int64)
    # A merged row's request is the number of request ends at or before it.
    ends = ops.min(merged[1:], pos[-1])
    ones = ops.broadcast_to(
        ops.constant(1, DType.int64, device=device), ends.shape
    )
    ends_per_pos = ops.scatter_add(pos * 0, ones, ends, axis=0)
    batch_size = _shape_to_scalar(batch, device)
    request = ops.min(
        ops.rebind(ops.cumsum(ends_per_pos, axis=0)[:-1], [extent]),
        batch_size - 1,
    )
    start = ops.gather(prompt, request, axis=0)
    tokens = ops.gather(prompt, request + 1, axis=0) - start
    local = rows - ops.gather(merged, request, axis=0)
    width = (_shape_to_scalar(extent, device) - prompt[-1]) // batch_size
    uniform_start = start + request * width
    staged = ops.gather(
        positions, uniform_start + ops.min(local, tokens - 1), axis=1
    )
    advance = ops.max(local - tokens + 1, 0)
    return staged + ops.unsqueeze(advance, 0)
