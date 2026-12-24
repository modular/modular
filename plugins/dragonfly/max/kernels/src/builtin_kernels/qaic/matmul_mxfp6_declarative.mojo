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
"""Registers the device-side entry point of the Dragonfly MXFP6 matmul, so that it
can join a graph blob. See `declarative.mojo` for the entry-point contract."""

import extensibility
from extensibility import (
    Fused,
    Input,
    Output,
    Storable,
    Tensor,
    TileTensorable,
)
from std.math import ceildiv

from ._device import DRAGONFLY
from .declarative import LaunchConfig
from .gemv_mxfp6 import MXFP6_GEMV_WIN_CHUNKS
from .matmul.adapter import matmul_mxfp6_device
from .mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)
from .utils import DRAGONFLY_NUM_CORES


@always_inline
def _static_dim[T: Tensor, i: Int]() -> Int:
    """Returns dim `i` of `T` if it is static and not empty, or -1."""
    comptime d = T._shape_types[i].static_value
    return d if d > 0 else -1


# TODO(HWB-1195): Every body writes each output vector to DDR through
# `c.store`, which AI200's DMA-only addressing can't do. Replace it with a
# tile-level store form that the kernel writes by DMA.
@extensibility.register("matmul.mxfp6", DRAGONFLY)
struct MatmulMxfp6Op:
    """Computes `c = a @ dequant(b).T` in fp16, where `b` is a weight's fixed
    MXFP6 grid: `ceildiv(N, 32)` row-tiles of `ceildiv(K, 128)` chunks of
    `MXFP6_NUM_BYTES_PER_CHUNK` bytes, each holding its blocks' scales inline.
    `qaic.matmul.matmul_universal_impl._dma_b` documents the byte layout.

    `b` is the grid's bytes viewed as uint16, the way a model holds the
    weight. `b_scale` is never read, since the grid carries its own scales.
    `format` 0, E2M3, is the only element format.

    `gemv_win_chunks`, when positive, sets the one-row GEMV's chunk window in
    place of `MXFP6_GEMV_WIN_CHUNKS`, which was tuned at larger K: a
    vocabulary projection at K=2816 streams near its byte floor with a whole
    row-tile per window.

    When the graph gives `a` and `c` static shapes, the kernel holds only the
    bodies those shapes can choose; otherwise it holds every body and chooses
    on the device (see `matmul_mxfp6_device`).

    `c` is always fused: when nothing fuses into it, its epilogue is a plain
    store. Every device body hands each finished output vector to `c.store`,
    so a fused bias, activation, residual add or cast costs no scratch buffer
    and no second launch.
    """

    @staticmethod
    def execute_configuration(
        c: Some[Tensor],
        a: Some[Tensor],
        b: Some[Tensor],
        b_scale: Some[Tensor],
    ) raises -> LaunchConfig:
        """Returns a launch on every thread of every core; the device body
        splits the output among them.

        Raises:
            If `c` and `a` don't have the same rows, or `b` doesn't hold the
            grid of an `[N, K]` weight.
        """
        var m = Int(a.shape()[0].value())
        var k = Int(a.shape()[1].value())
        var n = Int(c.shape()[1].value())
        if Int(c.shape()[0].value()) != m:
            raise Error("matmul.mxfp6: c must be [M, N] for a [M, K] a")
        var grid_bytes = (
            ceildiv(n, MXFP6_BLOCK_SIZE)
            * ceildiv(k, MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE)
            * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var b_bytes = Int(b.shape()[0].value()) * Int(b.shape()[1].value()) * 2
        if b_bytes != grid_bytes:
            raise Error(
                "matmul.mxfp6: b must hold ceildiv(N, 32) * ceildiv(K, 128) *",
                " 3200 bytes, the MXFP6 grid of an [N, K] weight; got ",
                b_bytes,
                ", expected ",
                grid_bytes,
            )
        return LaunchConfig(num_cores=DRAGONFLY_NUM_CORES)

    @staticmethod
    def execute_device[
        format: Int, gemv_win_chunks: Int = 0
    ](
        c: Some[Output & Fused & Storable & Tensor],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        b_scale: Some[Input & TileTensorable],
    ):
        comptime assert format == 0, "matmul.mxfp6: only E2M3 (format 0)"
        comptime assert (
            type_of(c).dtype == .float16 and type_of(a).dtype == .float16
        ), "matmul.mxfp6: a and c must be fp16"
        comptime assert (
            type_of(b).dtype == .uint16
        ), "matmul.mxfp6: b must be the grid viewed as uint16"
        comptime assert (
            type_of(c).rank == 2
            and type_of(a).rank == 2
            and type_of(b).rank == 2
        ), "matmul.mxfp6: rank 2 only"
        _ = b_scale
        var m = Int(a.shape()[0].value())
        var k = Int(a.shape()[1].value())
        var n = Int(c.shape()[1].value())
        # TODO(HWB-505): Drop the mutable casts of `a` and `b` and the unsafe
        # origins once `matmul_mxfp6_device` takes untracked-origin pointers,
        # immutable for its inputs.
        matmul_mxfp6_device[
            num_cores=DRAGONFLY_NUM_CORES,
            gemv_win_chunks=gemv_win_chunks if gemv_win_chunks
            > 0 else MXFP6_GEMV_WIN_CHUNKS,
            static_M=_static_dim[type_of(a), 0](),
            static_K=_static_dim[type_of(a), 1](),
            static_N=_static_dim[type_of(c), 1](),
        ](
            c,
            rebind[Pointer[Float16, MutUnsafeAnyOrigin]](
                a.to_tile_tensor()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .as_unsafe_any_origin()
            ),
            b.to_tile_tensor()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
            .unsafe_bitcast[UInt8](),
            m,
            k,
            n,
        )
