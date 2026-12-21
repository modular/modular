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
"""Python wrapper for the Mamba-2 SSD chunked-scan kernel.

:func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`
  The Mamba-2 SSD chunked scan, used for both prefill and decode. Decode is
  just a batch of length-1 sequences continuing their pooled state. Per-head
  scalar ``A``, grouped ``B``/``C``, per-head ``dt`` + ``dt_bias`` softplus.
  State resets at each ``query_start_loc`` boundary, and final states are
  written back into a slot-indexed SSM state pool in place, unless the
  per-sequence ``update_state`` flag is false.

With the in-forward checkpoint operands (:mod:`.checkpoints`), either op also
writes the state each requested row would have left after its first ``t``
tokens into its checkpoint row, bit for bit, in the same launch, and changes
no output and no final state.
"""

from __future__ import annotations

from typing import cast

import numpy as np
from max.dtype import DType
from max.graph import BufferValue, Dim, TensorType, TensorValue, ops

from .checkpoints import layer_checkpoint_operands


def mamba2_ssd_chunk_scan_varlen_fwd_inplace(
    x: TensorValue,
    dt: TensorValue,
    A: TensorValue,
    B: TensorValue,
    C: TensorValue,
    D: TensorValue,
    dt_bias: TensorValue,
    ssm_pool: BufferValue,
    query_start_loc: TensorValue,
    has_initial_state: TensorValue,
    cache_indices: TensorValue,
    update_state: TensorValue | None = None,
    xbc: TensorValue | None = None,
    checkpoint_tokens: TensorValue | None = None,
    checkpoint_rows: TensorValue | None = None,
    layer: TensorValue | None = None,
) -> TensorValue:
    """Performs the Mamba-2 SSD chunked-scan forward.

    Writes final states back into the SSM pool in place.

    Writes final states directly into ``ssm_pool[cache_indices[b], ...]``
    in place, so the graph never round-trips the whole pool.

    The kernel picks its algorithm from the launch shape: long prefills run
    the chunked (tensor-core) scan, decode, speculative verify and short
    launches run the token-serial scan. Both read and write the same pool
    layout.

    Args:
        x: The ``[total_len, nheads, head_dim]`` SSM input (model
            dtype).
        dt: The ``[total_len, nheads]`` per-head time deltas (model
            dtype).
        A: The ``[nheads]`` per-head scalar (model dtype; already
            ``-exp(A_log)``).
        B: The ``[total_len, ngroups, dstate]`` grouped input proj (model
            dtype).
        C: The ``[total_len, ngroups, dstate]`` grouped output proj
            (model dtype).
        D: The ``[nheads]`` skip connection (model dtype; empty to
            disable).
        dt_bias: The ``[nheads]`` dt bias (model dtype; empty to disable
            softplus).
        ssm_pool: The ``[max_slots, nheads, head_dim, dstate]`` mutable
            state pool (fp32; bf16 on Apple GPUs — storage only, the
            scan accumulates in fp32). Read at
            ``ssm_pool[cache_indices[b]]`` when ``has_initial_state[b]``
            is true; written in-place with final state.
        query_start_loc: The ``[batch + 1]`` int32 cumulative sequence
            lengths.
        has_initial_state: The ``[batch]`` bool, whether to load initial
            state for each sequence (empty to disable).
        cache_indices: The ``[batch]`` uint32 slot indices into
            ``ssm_pool``, or one ``[1, batch]`` row of a per-layer table.
        update_state: The ``[batch]`` bool, whether each sequence writes its
            final state back to ``ssm_pool[cache_indices[b]]``. ``None``
            writes every sequence's, as before the flag existed. A sequence
            with the flag false leaves its slot untouched, so the scan reads
            the pool without advancing it: a speculative verify can run on the
            live state and a later replay still starts from the pre-verify
            state.
        xbc: The ``[total_len, nheads * head_dim + 2 * ngroups * dstate]``
            conv output that ``x``, ``B`` and ``C`` are column slices of, in
            that order, or ``None``. With it, long prefills on B200 read
            those rows directly with TMA.
        checkpoint_tokens: The int32 ``[batch, C]`` in-forward checkpoint
            offsets, ``-1`` for none (:mod:`.checkpoints`). Comes with
            ``checkpoint_rows`` and ``layer``. A launch with no prefill row
            runs the plain scan and does not check them: it relies on the
            same layer's :func:`.causal_conv1d_varlen_fwd`, given the same
            tables, to trap on a bad request. Pass them to both ops.
        checkpoint_rows: The uint32 ``[num_layers, batch, C]`` rows of
            ``ssm_pool`` that take the checkpoints, read at ``layer``.
        layer: The uint32 CPU scalar selecting the row of
            ``checkpoint_rows``.

    Returns:
        ``y``, the ``[total_len, nheads, head_dim]`` output (model
        dtype). ``ssm_pool`` is mutated in place.
    """
    device = x.device
    total_len = x.shape[0]
    nheads = x.shape[1]
    head_dim = x.shape[2]

    y_type = TensorType(x.dtype, [total_len, nheads, head_dim], device)
    checkpoints = layer_checkpoint_operands(
        "mamba2_ssd_chunk_scan_varlen_fwd_inplace",
        checkpoint_tokens,
        checkpoint_rows,
        layer,
        Dim(0) if checkpoint_tokens is None else checkpoint_tokens.shape[0],
    )
    if update_state is None:
        # An empty flag tensor means every sequence writes.
        update_state = ops.constant(
            np.zeros(0, dtype=np.bool_), DType.bool, device=device
        )

    if xbc is None:
        # An empty conv output (of any dtype) means the slices' rows are
        # not known to the op.
        xbc = ops.constant(
            np.zeros((0, 0), dtype=np.float32), DType.float32, device=device
        )
    results = ops.inplace_custom(
        "mamba2_ssd_chunk_scan_varlen_fwd_inplace_checkpoint"
        if checkpoints
        else "mamba2_ssd_chunk_scan_varlen_fwd_inplace",
        device,
        [
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            ssm_pool,
            query_start_loc,
            has_initial_state,
            cache_indices,
            update_state,
            xbc,
            *checkpoints,
        ],
        [y_type],
        parameters={"dt_softplus": True},
    )
    return cast(TensorValue, results[0])


def mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows(
    x: TensorValue,
    dt: TensorValue,
    A: TensorValue,
    B: TensorValue,
    C: TensorValue,
    D: TensorValue,
    dt_bias: TensorValue,
    ssm_pool: BufferValue,
    query_start_loc: TensorValue,
    has_initial_state: TensorValue,
    cache_indices: TensorValue,
    update_state: TensorValue,
    xbc: TensorValue,
    verify_width: TensorValue,
    checkpoint_tokens: TensorValue | None = None,
    checkpoint_rows: TensorValue | None = None,
    layer: TensorValue | None = None,
) -> TensorValue:
    """Performs the Mamba-2 SSD chunked scan for a mixed verify graph.

    A row longer than ``K + 1`` tokens is a prefill row and commits its
    state at its last real token; the flag keeps its meaning for shorter
    rows.

    Args:
        x: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        dt: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        A: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        B: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        C: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        D: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        dt_bias: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        ssm_pool: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        query_start_loc: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        has_initial_state: As in
            :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        cache_indices: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        update_state: The ``[batch]`` bool; always present here.
        xbc: The conv output; always present here.
        verify_width: The ``[K]`` int64 operand
            :func:`verify_width_operand` returns; read for its length only.
        checkpoint_tokens: As in
            :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`; only a prefill
            row takes checkpoints, inside its real tokens.
        checkpoint_rows: As in
            :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.
        layer: As in :func:`mamba2_ssd_chunk_scan_varlen_fwd_inplace`.

    Returns:
        ``y``, the ``[total_len, nheads, head_dim]`` output (model
        dtype). ``ssm_pool`` is mutated in place.
    """
    device = x.device
    y_type = TensorType(x.dtype, [x.shape[0], x.shape[1], x.shape[2]], device)
    checkpoints = layer_checkpoint_operands(
        "mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows",
        checkpoint_tokens,
        checkpoint_rows,
        layer,
        Dim(0) if checkpoint_tokens is None else checkpoint_tokens.shape[0],
    )
    results = ops.inplace_custom(
        "mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows_checkpoint"
        if checkpoints
        else "mamba2_ssd_chunk_scan_varlen_fwd_inplace_rows",
        device,
        [
            x,
            dt,
            A,
            B,
            C,
            D,
            dt_bias,
            ssm_pool,
            query_start_loc,
            has_initial_state,
            cache_indices,
            update_state,
            xbc,
            verify_width,
            *checkpoints,
        ],
        [y_type],
        parameters={"dt_softplus": True},
    )
    return cast(TensorValue, results[0])
