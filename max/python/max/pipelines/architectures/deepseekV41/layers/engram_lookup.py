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
"""Engram n-gram hashing and table gather on the device.

Each token's preceding n-grams are hashed to rows of large embedding tables
kept in pinned host memory, and those rows are gathered directly into the
quantized form the Engram projection consumes, so they are never
dequantized in between.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from max.dtype import DType
from max.graph import BufferValue, DeviceRef, TensorType, TensorValue, ops
from max.graph.dim import Dim
from max.nn._graph_ops import dynamic_block_scaled_matmul

from ..model_config import engram_host_gather_enabled
from .engram_hash import EngramLayout, compute_hash_multipliers

# The kernels' fixed layout.
_LAYERS = 2
_MAX_NGRAM = 4
_HEADS = 8
_HEAD_DIM = 256
_ROW_SCALES = _HEAD_DIM // 32
# Rows per bucket of the sorted host path, 2^19.
_BUCKET_SHIFT = 19
# The kernels' comptime table capacities and sort geometry
# (Kernels/lib/engram/engram_hash_gather.mojo): the production primes'
# TABLE_ROWS per layer, which _BUCKET_SHIFT buckets into 733 buckets per
# layer whatever the config's tables hold. The ops' work must hold those
# counters even for reduced layouts, so the adapter sizes from this
# constant, never from the layout's rows.
_PRODUCTION_TABLE_ROWS = (384006168, 384016682)
# Tokens from which the full-table op sorts host reads; the sharded op takes
# the same crossover in local rows.
_SORT_MIN_TOKENS = 1024
# Rows per interleaved block of the MXFP8 scales.
_SF_ROWS = 128
_SF_VECTOR_SIZE = 32


# The device stream an overlapped lookup runs on. Models get two side streams
# by default (the `device-context.stream-count` config key is 3), and no other
# op of the DeepSeek-V4.1 graph uses this one.
_ENGRAM_STREAM_ID = 1


@dataclass(frozen=True)
class EngramOperand:
    """One Engram layer's MXFP8 ``wkv`` input."""

    codes: TensorValue
    """``[T, n_hash_cols * head_dim]`` ``float8_e4m3fn``."""

    scales: TensorValue
    """``[ceil(T / 128), K / 128, 32, 4, 4]`` ``float8_e8m0fnu``."""


@dataclass(frozen=True)
class EngramTokens:
    """One device's per-forward hash inputs."""

    ids: TensorValue
    """``[T]`` int32 raw token ids."""

    positions: TensorValue
    """``[T]`` int64 absolute positions."""

    query_start_loc: TensorValue
    """``[R + 1]`` int32 request boundaries."""

    dead_mask: TensorValue
    """``[T]`` bool, true where a token takes no part in an n-gram."""

    lookback: TensorValue
    """``[R, max_ngram_size - 1]`` int32 tokens before each request's chunk.

    Column ``j`` is the token at ``start - 1 - j``, ``-1`` where unknown.
    """

    lookback_dead: TensorValue
    """``[R, max_ngram_size - 1]`` bool, true where a lookback token is dead."""

    def values(self) -> list[TensorValue]:
        """The token values the n-gram slots hold."""
        return [
            self.ids,
            self.positions,
            self.query_start_loc,
            self.dead_mask,
            self.lookback,
            self.lookback_dead,
        ]


@dataclass(frozen=True)
class EngramPending:
    """One device's operands, looked up on a side stream and not yet joined.

    The graph compiler makes the main stream wait for a side-stream region
    at the first op that reads one of its results, and the graph's schedule
    hoists an op as early as its inputs allow. A reader of these tensors
    that needs only them, such as the ``wkv`` projection, could therefore
    land at the start of the trunk and make the main stream wait for the
    whole lookup there. :meth:`join` reads them together with a tensor the
    main stream computes late and returns the operands to use instead; their
    scales are its outputs, so every other reader follows it.
    """

    layer_ids: tuple[int, ...]
    """The Engram layer ids, in operand order."""

    codes: tuple[TensorValue, ...]
    """Per layer, ``[T, n_hash_cols * head_dim]`` ``float8_e4m3fn``."""

    scales: tuple[TensorValue, ...]
    """Per layer, ``[ceil(T / 128), K / 128, 32, 4, 4]`` ``float8_e8m0fnu``."""

    def join(self, anchor: TensorValue) -> dict[int, EngramOperand]:
        """Makes the main stream wait for the lookup once ``anchor`` exists.

        Args:
            anchor: A tensor on the lookup's device that the main stream
                computes just before the operands are needed, such as the
                stream entering the first Engram layer. Its elements are
                not read.

        Returns:
            Each layer's operand.
        """
        scales = ops.custom(
            "engram.join",
            device=anchor.device,
            values=[anchor, *self.scales],
            out_types=[s.type for s in self.scales],
        )
        return {
            layer_id: EngramOperand(codes, scale.tensor)
            for layer_id, codes, scale in zip(
                self.layer_ids, self.codes, scales, strict=True
            )
        }


class EngramLookup:
    """Builds the Engram hash-and-gather ops for one layout and token map.

    The ops' table layout (layer and head counts, n-gram size, row width) is
    fixed when the kernels are compiled, so the constructor rejects a layout
    that differs. ``host_gather`` holds
    :func:`~..model_config.engram_host_gather_enabled` as of construction,
    so every op it builds agrees with its inputs.
    """

    def __init__(
        self, layout: EngramLayout, token_map: npt.NDArray[np.integer]
    ) -> None:
        if (
            len(layout.layer_ids) != _LAYERS
            or layout.max_ngram_size != _MAX_NGRAM
            or layout.n_heads != _HEADS
            or layout.head_dim != _HEAD_DIM
        ):
            raise ValueError(
                "the Engram ops need 2 layers, max_ngram_size 4, 8 heads and "
                f"head_dim 256, got {len(layout.layer_ids)} layers, "
                f"max_ngram_size {layout.max_ngram_size}, {layout.n_heads} "
                f"heads and head_dim {layout.head_dim}"
            )
        rows = [int(r) for r in layout.primes.sum(axis=1)]
        if list(layout.num_embeddings) != rows:
            raise ValueError(
                f"engram_num_embeddings {list(layout.num_embeddings)} do not "
                f"match the hash layout's table rows {rows}"
            )
        if any(rows[i] > cap for i, cap in enumerate(_PRODUCTION_TABLE_ROWS)):
            raise ValueError(
                f"engram_num_embeddings {rows} exceed the kernels' "
                f"production table capacities "
                f"{list(_PRODUCTION_TABLE_ROWS)}"
            )
        token_map_i32 = np.asarray(token_map, dtype=np.int32)
        if not 0 <= layout.pad_token_id < token_map_i32.shape[0]:
            raise ValueError(
                f"pad_token_id {layout.pad_token_id} is out of range for a "
                f"token map of size {token_map_i32.shape[0]}"
            )
        self.layout = layout
        self.layer_ids = layout.layer_ids
        self.n_hash_cols = layout.n_hash_cols
        self.table_rows = rows
        self.pad_id = int(token_map_i32[layout.pad_token_id])
        self._token_map = token_map_i32
        self._multipliers = compute_hash_multipliers(
            layout.layer_ids,
            layout.max_ngram_size,
            layout.compressed_vocab_size,
        )
        # The kernels' BUCKETS is comptime, from the production primes,
        # not from this layout: a reduced table still sorts with production
        # buckets, so its work reserves the production counters.
        self._buckets = (max(_PRODUCTION_TABLE_ROWS) >> _BUCKET_SHIFT) + 1
        self.host_gather = engram_host_gather_enabled()

    @property
    def lookback_depth(self) -> int:
        """How many earlier tokens a slot's n-gram reaches."""
        return self.layout.max_ngram_size - 1

    def heads_per_rank(self, n_ranks: int) -> int:
        """How many heads each rank owns."""
        if n_ranks < 1 or self.n_hash_cols % n_ranks:
            raise ValueError(
                f"{self.n_hash_cols} Engram hash columns do not split over "
                f"{n_ranks} ranks"
            )
        return self.n_hash_cols // n_ranks

    def shard_rows(
        self, layer_index: int, rank: int, n_ranks: int
    ) -> tuple[int, int]:
        """Rank ``rank``'s first row and row count in a layer's table.

        A rank owns hash columns ``[rank * h, (rank + 1) * h)``; their
        buckets are contiguous, so its rows are too.
        """
        h = self.heads_per_rank(n_ranks)
        cols = slice(rank * h, (rank + 1) * h)
        primes = self.layout.primes[layer_index, cols]
        offsets = self.layout.offsets[layer_index, cols]
        return int(offsets[0]), int(primes.sum())

    def _constants(self, device: DeviceRef) -> list[TensorValue]:
        return [
            ops.constant(self._token_map, DType.int32, device=device),
            ops.constant(self._multipliers, DType.int64, device=device),
            ops.constant(self.layout.primes, DType.int64, device=device),
            ops.constant(self.layout.offsets, DType.int64, device=device),
        ]

    def _work_type(
        self, tokens: Dim, heads: int, device: DeviceRef
    ) -> TensorType:
        # rows and order, the bucket counts plus the gather's claim counter,
        # and the bucket cursors
        return TensorType(
            DType.int32,
            [4 * heads * tokens + 4 * self._buckets + 1],
            device=device,
        )

    def _operand_types(
        self, tokens: Dim, device: DeviceRef
    ) -> list[TensorType]:
        k = self.n_hash_cols * _HEAD_DIM
        return [
            TensorType(DType.float8_e4m3fn, [_LAYERS, tokens, k], device),
            TensorType(
                DType.float8_e8m0fnu,
                [
                    _LAYERS,
                    (tokens + _SF_ROWS - 1) // _SF_ROWS,
                    k // 128,
                    32,
                    4,
                    4,
                ],
                device,
            ),
        ]

    def _split(
        self, codes: TensorValue, scales: TensorValue
    ) -> dict[int, EngramOperand]:
        return {
            layer_id: EngramOperand(codes[i], scales[i])
            for i, layer_id in enumerate(self.layer_ids)
        }

    def _check_full_tables(self, tables: Sequence[TensorValue]) -> None:
        """Checks the full tables' static shapes against the layout.

        The op cannot check the runtime primes against the tables without a
        synchronization, and a nonempty but too-short table would let the
        hash read rows past the allocation, so the check belongs here where
        the layout is known.

        Args:
            tables: Each layer's codes ``[rows, head_dim]`` and scales
                ``[rows, head_dim / 32]``, layer-major.

        Raises:
            ValueError: If a table's static shape isn't its layer's
                ``[table_rows, head_dim]`` / ``[table_rows, head_dim / 32]``.
        """
        expected = [
            (rows, cols)
            for rows in self.table_rows
            for cols in (_HEAD_DIM, _ROW_SCALES)
        ]
        for i, (table, shape) in enumerate(zip(tables, expected, strict=True)):
            if [int(dim) for dim in table.shape] != list(shape):
                raise ValueError(
                    f"Engram table {i} must be {list(shape)}, got "
                    f"{[str(dim) for dim in table.shape]}"
                )

    def full(
        self,
        tokens: EngramTokens,
        tables: Sequence[TensorValue],
        device: DeviceRef,
    ) -> dict[int, EngramOperand]:
        """Both layers' operands from the full tables, on one device.

        With ``host_gather``, host threads hash and gather at prefill
        sizes (``engram.hash_gather_host``).

        Args:
            tokens: This forward's hash inputs, on ``device``.
            tables: Each layer's pinned host codes ``[rows, head_dim]`` and
                scales ``[rows, head_dim / 32]``, layer-major.
            device: The GPU the op runs on.

        Raises:
            ValueError: If a table's static shape isn't its layer's.
        """
        self._check_full_tables(tables)
        codes, scales = self._lookup(
            tokens.values(),
            self._lookup_constants(device),
            tables,
            device,
        )
        return self._split(codes, scales)

    def _lookup_constants(self, device: DeviceRef) -> list[TensorValue]:
        """The lookup op's constants: host copies too for the host lookup."""
        constants = self._constants(device)
        if self.host_gather:
            constants += self._constants(DeviceRef.CPU())
        return constants

    def _lookup(
        self,
        tokens: Sequence[TensorValue],
        constants: Sequence[TensorValue],
        tables: Sequence[TensorValue],
        device: DeviceRef,
    ) -> tuple[TensorValue, TensorValue]:
        """Both layers' stacked codes and scales from the full host tables."""
        host = self.host_gather
        t = tokens[0].shape[0]
        codes, scales, _ = ops.custom(
            "engram.hash_gather_host" if host else "engram.hash_gather",
            device=device,
            values=[*tokens, *constants, *tables],
            out_types=[
                *self._operand_types(t, device),
                self._work_type(t, self.n_hash_cols, device),
            ],
            parameters=(
                {"pad_id": self.pad_id}
                if host
                else {"pad_id": self.pad_id, "host_tables": True}
            ),
        )
        return codes.tensor, scales.tensor

    def full_on_side_stream(
        self,
        tokens: EngramTokens,
        tables: Sequence[TensorValue],
        device: DeviceRef,
    ) -> EngramPending:
        """:meth:`full` on a side stream, overlapping the main stream's work.

        At prefill sizes the host lookup's stream waits milliseconds for host
        threads and copies 100 MB to the device. On a side stream that runs
        while the main stream works on the layers before the first Engram
        layer, until :meth:`EngramPending.join`.

        Args:
            tokens: This forward's hash inputs, on ``device``; computed on the
                main stream, which the side stream waits for.
            tables: As in :meth:`full`.
            device: The GPU the op runs on.

        Returns:
            The pending operands; join them before reading them.

        Raises:
            ValueError: If a table's static shape isn't its layer's.
        """
        self._check_full_tables(tables)
        # Constants and tables are captured from the enclosing graph rather
        # than passed as region inputs.
        constants = self._lookup_constants(device)

        def body(*values: TensorValue) -> list[TensorValue]:
            codes, scales = self._lookup(values, constants, tables, device)
            return [
                *(codes[i] for i in range(_LAYERS)),
                *(scales[i] for i in range(_LAYERS)),
            ]

        codes_type, scales_type = self._operand_types(
            tokens.ids.shape[0], device
        )
        layer_codes = TensorType(codes_type.dtype, codes_type.shape[1:], device)
        layer_scales = TensorType(
            scales_type.dtype, scales_type.shape[1:], device
        )
        out = ops.side_stream(
            tokens.values(),
            body,
            result_types=[layer_codes] * _LAYERS + [layer_scales] * _LAYERS,
            stream_id=_ENGRAM_STREAM_ID,
        )
        return EngramPending(
            layer_ids=tuple(self.layer_ids),
            codes=tuple(out[:_LAYERS]),
            scales=tuple(out[_LAYERS:]),
        )

    def full_and_project_on_side_stream(
        self,
        tokens: EngramTokens,
        tables: Sequence[TensorValue],
        weights: Sequence[TensorValue],
        b_scales: Sequence[TensorValue],
        device: DeviceRef,
    ) -> tuple[TensorValue, TensorValue]:
        """Runs ``hash_gather`` and both layers' ``wkv`` GEMMs on the side stream."""
        self._check_full_tables(tables)
        if len(weights) != _LAYERS or len(b_scales) != _LAYERS:
            raise ValueError(
                f"expected {_LAYERS} weight/scale pairs, got "
                f"{len(weights)}/{len(b_scales)}"
            )
        constants = self._lookup_constants(device)
        tok_vals = tokens.values()
        n_tok = len(tok_vals)

        def body(*values: TensorValue) -> list[TensorValue]:
            codes, scales = self._lookup(
                values[:n_tok], constants, tables, device
            )
            w0, bs0, w1, bs1 = values[n_tok:]
            kv0 = dynamic_block_scaled_matmul(
                codes[0],
                w0,
                scales[0],
                bs0,
                sf_vector_size=_SF_VECTOR_SIZE,
                out_type=DType.bfloat16,
            )
            kv1 = dynamic_block_scaled_matmul(
                codes[1],
                w1,
                scales[1],
                bs1,
                sf_vector_size=_SF_VECTOR_SIZE,
                out_type=DType.bfloat16,
            )
            return [kv0, kv1]

        t = tokens.ids.shape[0]
        result_types = [
            TensorType(DType.bfloat16, [t, weights[0].shape[0]], device),
            TensorType(DType.bfloat16, [t, weights[1].shape[0]], device),
        ]
        out = ops.side_stream(
            [*tok_vals, weights[0], b_scales[0], weights[1], b_scales[1]],
            body,
            result_types=result_types,
            stream_id=_ENGRAM_STREAM_ID,
        )
        return out[0], out[1]

    def sharded(
        self,
        tokens: Sequence[EngramTokens],
        tables: Sequence[Sequence[TensorValue]],
        devices: Sequence[DeviceRef],
        signal_buffers: Sequence[BufferValue],
    ) -> list[dict[int, EngramOperand]]:
        """Both layers' operands on every device, heads split over ranks.

        Each rank reads only its own share of the host table, so host-to-
        device table traffic splits across ranks. Each rank gathers its
        contiguous share of the hash columns, the ranks all-gather the packed
        rows, and every rank assembles the full operands.

        Args:
            tokens: Per device, this forward's hash inputs.
            tables: Per device, that rank's table rows
                (:meth:`shard_rows`): codes and scales, layer-major.
            devices: One GPU per rank, in rank order.
            signal_buffers: The all-gather's signal buffers.
        """
        n = len(devices)
        heads = self.heads_per_rank(n)
        packed_codes: list[TensorValue] = []
        packed_scales: list[TensorValue] = []
        for rank, (x, shard, device) in enumerate(
            zip(tokens, tables, devices, strict=True)
        ):
            t = x.ids.shape[0]
            codes, scales, _ = ops.custom(
                "engram.hash_gather_shard",
                device=device,
                values=[*x.values(), *self._constants(device), *shard],
                out_types=[
                    TensorType(
                        DType.uint8, [_LAYERS, t, heads, _HEAD_DIM], device
                    ),
                    TensorType(
                        DType.uint8, [_LAYERS, t, heads, _ROW_SCALES], device
                    ),
                    self._work_type(t, heads, device),
                ],
                parameters={
                    "pad_id": self.pad_id,
                    "head_start": rank * heads,
                    "sort_min_rows": _SORT_MIN_TOKENS * _LAYERS * heads,
                    "host_tables": True,
                },
            )
            packed_codes.append(codes.tensor)
            packed_scales.append(scales.tensor)
        all_codes = ops.allgather(packed_codes, signal_buffers, axis=0)
        all_scales = ops.allgather(packed_scales, signal_buffers, axis=0)
        out = []
        for codes, scales, device in zip(
            all_codes, all_scales, devices, strict=True
        ):
            full_codes, full_scales = ops.custom(
                "engram.assemble_shards",
                device=device,
                values=[codes, scales],
                out_types=self._operand_types(codes.shape[1], device),
            )
            out.append(self._split(full_codes.tensor, full_scales.tensor))
        return out
