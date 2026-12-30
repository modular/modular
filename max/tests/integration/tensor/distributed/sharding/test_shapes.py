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
"""Tests for shard shape helpers:
``local_shard_shape_from_global``, ``even_shard_sizes``."""

from __future__ import annotations

import pytest
from max.driver import CPU, Device
from max.graph import Dim, Shape, StaticDim, SymbolicDim
from max.tensor.sharding import (
    DeviceMesh,
    Partial,
    Replicated,
    Sharded,
)
from max.tensor.sharding.placements import (
    ShardingError,
    even_shard_sizes,
    local_shard_shape_from_global,
    shard_sizes,
)


def cpu_devices(n: int) -> tuple[Device, ...]:
    return tuple(CPU() for _ in range(n))


def mesh_1d(n: int, name: str = "tp") -> DeviceMesh:
    return DeviceMesh(cpu_devices(n), (n,), (name,))


def mesh_2d(rows: int, cols: int) -> DeviceMesh:
    return DeviceMesh(cpu_devices(rows * cols), (rows, cols), ("dp", "tp"))


class TestEvenShardSizes:
    def test_even_split(self) -> None:
        assert even_shard_sizes(8, 4) == [2, 2, 2, 2]

    def test_uneven_split(self) -> None:
        assert even_shard_sizes(10, 4) == [3, 3, 2, 2]

    def test_minus_one_preserved(self) -> None:
        """``-1`` (reshape wildcard) propagates verbatim per shard so each
        rank's local reshape can infer its own extent from the actual
        local input."""
        assert even_shard_sizes(-1, 4) == [-1, -1, -1, -1]

    def test_single_shard(self) -> None:
        assert even_shard_sizes(8, 1) == [8]


class TestShardSizes:
    def test_block_of_one_is_balanced(self) -> None:
        assert shard_sizes(10, 4) == even_shard_sizes(10, 4)

    def test_boundaries_fall_on_blocks(self) -> None:
        assert shard_sizes(2880, 4, 32) == [736, 736, 704, 704]

    def test_partial_last_block_goes_to_the_last_piece(self) -> None:
        assert shard_sizes(2880, 4, 128) == [768, 768, 768, 576]

    def test_fewer_blocks_than_shards_leaves_empty_pieces(self) -> None:
        assert shard_sizes(64, 4, 32) == [32, 32, 0, 0]

    def test_minus_one_preserved(self) -> None:
        assert shard_sizes(-1, 2, 32) == [-1, -1]


# ═════════════════════════════════════════════════════════════════════════
#  local_shard_shape_from_global
# ═════════════════════════════════════════════════════════════════════════


class TestLocalShardShapeFromGlobal:
    def test_even_1d(self) -> None:
        mesh = mesh_1d(4)
        shapes = local_shard_shape_from_global(
            Shape([8, 4]), mesh, [Sharded(0)]
        )
        assert len(shapes) == 4
        for s in shapes:
            assert list(s) == [StaticDim(2), StaticDim(4)]

    def test_uneven_1d(self) -> None:
        mesh = mesh_1d(4)
        shapes = local_shard_shape_from_global(
            Shape([10, 4]), mesh, [Sharded(0)]
        )
        assert len(shapes) == 4
        assert int(shapes[0][0]) == 3
        assert int(shapes[1][0]) == 3
        assert int(shapes[2][0]) == 2
        assert int(shapes[3][0]) == 2

    def test_block_aligned_1d(self) -> None:
        mesh = mesh_1d(4)
        shapes = local_shard_shape_from_global(
            Shape([4, 2880]), mesh, [Sharded(1, block=32)]
        )
        assert [int(s[1]) for s in shapes] == [736, 736, 704, 704]

    def test_block_aligned_symbolic_raises(self) -> None:
        mesh = mesh_1d(2)
        with pytest.raises(ShardingError, match="needs a static extent"):
            local_shard_shape_from_global(
                Shape([SymbolicDim("n")]), mesh, [Sharded(0, block=32)]
            )

    def test_block_of_a_one_device_mesh_axis_does_not_count(self) -> None:
        mesh = mesh_2d(1, 4)
        shapes = local_shard_shape_from_global(
            Shape([10]), mesh, [Sharded(0), Sharded(0, block=2)]
        )
        assert [int(s[0]) for s in shapes] == [4, 2, 2, 2]

    def test_block_of_a_one_device_mesh_axis_takes_a_symbolic_dim(self) -> None:
        mesh = mesh_1d(1)
        shape = Shape([SymbolicDim("n")])
        assert local_shard_shape_from_global(
            shape, mesh, [Sharded(0, block=32)]
        ) == local_shard_shape_from_global(shape, mesh, [Sharded(0)])

    def test_two_blocks_on_one_axis_raise(self) -> None:
        mesh = mesh_2d(2, 2)
        with pytest.raises(ValueError, match="different blocks"):
            local_shard_shape_from_global(
                Shape([18]), mesh, [Sharded(0), Sharded(0, block=4)]
            )

    def test_replicated(self) -> None:
        mesh = mesh_1d(4)
        shapes = local_shard_shape_from_global(
            Shape([8, 4]), mesh, [Replicated()]
        )
        for s in shapes:
            assert list(s) == [StaticDim(8), StaticDim(4)]

    def test_2d_mesh(self) -> None:
        mesh = mesh_2d(2, 2)
        shapes = local_shard_shape_from_global(
            Shape([8, 12]), mesh, [Sharded(0), Sharded(1)]
        )
        assert len(shapes) == 4
        for s in shapes:
            assert list(s) == [StaticDim(4), StaticDim(6)]

    def test_placement_count_mismatch_raises(self) -> None:
        mesh = mesh_1d(4)
        with pytest.raises(ValueError, match="one placement per mesh axis"):
            local_shard_shape_from_global(
                Shape([8]), mesh, [Sharded(0), Replicated()]
            )

    def test_out_of_range_axis_raises(self) -> None:
        mesh = mesh_1d(4)
        with pytest.raises(ValueError, match="out of range"):
            local_shard_shape_from_global(Shape([8]), mesh, [Sharded(5)])

    def test_partial_leaves_shape_unchanged(self) -> None:
        mesh = mesh_1d(4)
        shapes = local_shard_shape_from_global(Shape([8, 4]), mesh, [Partial()])
        for s in shapes:
            assert list(s) == [StaticDim(8), StaticDim(4)]

    def test_2d_mesh_mixed_shard_replicate(self) -> None:
        mesh = mesh_2d(2, 4)
        shapes = local_shard_shape_from_global(
            Shape([8, 12]), mesh, [Sharded(0), Replicated()]
        )
        assert len(shapes) == 8
        for s in shapes:
            assert list(s) == [StaticDim(4), StaticDim(12)]

    def test_symbolic_per_rank_dim_emits_fresh_symbolic(self) -> None:
        """SymbolicDim on a Sharded axis → fresh ``{name}_{axis_name}_{coord}``
        per-rank symbol. Replicated axes pass through unchanged."""
        mesh = mesh_1d(2)
        shapes = local_shard_shape_from_global(
            Shape([Dim("batch"), Dim(4)]), mesh, [Sharded(0)]
        )
        assert len(shapes) == 2
        for rank, s in enumerate(shapes):
            assert list(s) == [SymbolicDim(f"batch_tp_{rank}"), StaticDim(4)]

    def test_negative_axis_wraps(self) -> None:
        mesh = mesh_1d(2)
        shapes = local_shard_shape_from_global(
            Shape([8, 4]), mesh, [Sharded(-1)]
        )
        for s in shapes:
            assert list(s) == [StaticDim(8), StaticDim(2)]

    def test_3d_tensor(self) -> None:
        mesh = mesh_1d(2)
        shapes = local_shard_shape_from_global(
            Shape([4, 6, 8]), mesh, [Sharded(2)]
        )
        assert len(shapes) == 2
        for s in shapes:
            assert list(s) == [StaticDim(4), StaticDim(6), StaticDim(4)]
