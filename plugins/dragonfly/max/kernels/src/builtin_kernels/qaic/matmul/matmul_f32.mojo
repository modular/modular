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
"""The fp32 `c = a @ b^T` of `mo.matmul`, on HVX.

Models keep a few small projections in fp32: a router gate, a hyper-connection
mix, an indexer's head weights. Each has a few dozen to a few hundred outputs
`N` over a long reduction `K`:

```text
c[m, n] = sum_k a[m, k] * b[n, k]      a [M, K], b [N, K], all fp32
```

Each core takes a contiguous slice of the `N` rows of `b`. It stages the slice
in VTCM, in chunks of rows when the whole slice doesn't fit, and walks the rows
of `a` in tiles for each chunk; within a tile the compute threads split the
`(m, n)` pairs. A dot product runs in 32-lane fp32 vectors over `K` and ends in
one horizontal sum. Every result goes to `c.store`, which runs the fused
epilogue.

Known limits, correctness first: every core reads all of `a`, so a large `M`
costs `num_cores` reads of it, and each dot product runs on one accumulator.
"""

# TODO(HWONB-1664): Lift the two limits above for a prefill-size `M`, once a
# model that runs this path spends measurable time in it.

from extensibility import Storable
from std.utils.coord import Coord

from qaic_max.dma import DMAOps
from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_num_cores,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from ..glm53.common import DMA_THREAD, NUM_COMPUTE_THREADS, split_range
from ..softmax.reduce import reduce_add
from ..utils import DRAGONFLY_VTCM_BYTES

comptime _f32_bytes: Int = 4

comptime f32_lanes: Int = HVX_VECTOR_SIZE // _f32_bytes
"""The fp32 lanes of an HVX vector, the dot product's `K` step: `K` must be a
multiple of it."""

comptime _vtcm_slack: Int = 2 * HVX_VECTOR_SIZE
"""VTCM lost to aligning the two staging buffers."""


@always_inline
def _dot_f32(
    x: MutPointer[Float32, _], w: MutPointer[Float32, _], k: Int
) -> Float32:
    """Returns `x . w` over `k` elements, both in VTCM and vector-aligned.

    Both are mutable: DMA rewrites the staging buffers between tiles, so their
    loads must not be treated as invariant.
    """
    var acc = SIMD[.float32, f32_lanes](0)
    for i in range(0, k, f32_lanes):
        acc += x.unsafe_load[width=f32_lanes, alignment=HVX_VECTOR_SIZE](
            i
        ) * w.unsafe_load[width=f32_lanes, alignment=HVX_VECTOR_SIZE](i)
    return reduce_add(acc)[0]


def matmul_f32_supports_k(k: Int) -> Bool:
    """Returns whether `k` is a whole number of vectors and one row each of
    `a` and `b` fit in VTCM, the least a core stages."""
    return (
        k > 0
        and k % f32_lanes == 0
        and 2 * k * _f32_bytes + _vtcm_slack <= DRAGONFLY_VTCM_BYTES
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _store_tile(
    c: Some[Storable],
    a_v: MutPointer[Float32, _],
    b_v: MutPointer[Float32, _],
    k: Int,
    row0: Int,
    col0: Int,
    width: Int,
    pair_begin: Int,
    pair_end: Int,
):
    """Stores `c[row0 + r, col0 + j] = a_v[r] . b_v[j]` for the pairs
    `r * width + j` in `[pair_begin, pair_end)`.

    HVX only: the attribute keeps this body out of the kernel, whose DMA
    thread holds no HVX context.
    """
    comptime assert type_of(c).dtype == .float32, "c must be fp32"
    for pair in range(pair_begin, pair_end):
        var r, j = divmod(pair, width)
        var value = _dot_f32(
            a_v.unsafe_offset(r * k), b_v.unsafe_offset(j * k), k
        )
        c.store[1](
            Coord(row0 + r, col0 + j),
            rebind[Scalar[type_of(c).dtype]](value),
        )


@inline(.never)
def matmul_f32_device[
    num_cores: Int
](
    c: Some[Storable],
    a: ImmPointer[Float32, _],
    b: ImmPointer[Float32, _],
    m: Int,
    k: Int,
    n: Int,
):
    """Computes `c[M, N] = a[M, K] @ b[N, K]^T` on the device, for a launch
    on `num_cores` cores with every thread.

    `matmul_f32_supports_k(k)` must hold.

    Parameters:
        num_cores: The number of cores the launch asks for.

    Args:
        c: The `[M, N]` output, written once per element through `c.store`.
        a: The `[M, K]` left operand.
        b: The `[N, K]` right operand.
        m: The rows of `a` and `c`.
        k: The reduction length.
        n: The rows of `b`, the columns of `c`.
    """
    # The driver may run fewer cores than the launch asks for; split over the
    # cores that run so that no slice of `b` is left out. A core past the split
    # has no slice.
    var cores = min(num_cores, npu_num_cores())
    var core = npu_core_idx()
    if core >= cores:
        return
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var slice_begin, slice_end = split_range(core, n, cores)
    var slice_width = slice_end - slice_begin
    if slice_width <= 0:
        return
    var row_bytes = k * _f32_bytes
    debug_assert(
        matmul_f32_supports_k(k), "matmul_f32: a row of a and b exceed VTCM"
    )

    # `b` takes as many of its rows as fit beside one row of `a`; `a` takes
    # the rest, up to a quarter of VTCM.
    var vtcm = VTCMAllocator()
    var chunk = min(
        slice_width, (vtcm.remaining() - _vtcm_slack - row_bytes) // row_bytes
    )
    var b_v = vtcm.alloc[Float32](chunk * k)
    var budget = vtcm.remaining() - HVX_VECTOR_SIZE
    var tile = max(1, min(budget, DRAGONFLY_VTCM_BYTES // 4) // row_bytes)
    var a_v = vtcm.alloc[Float32](tile * k)

    var col0 = slice_begin
    while col0 < slice_end:
        var width = min(chunk, slice_end - col0)
        # The compute threads finished with `b_v` and `a_v` before the barrier
        # that ended the previous chunk. The chunk and each tile of `a` are
        # contiguous, so a linear copy moves them whatever `k` is; a 2-D copy
        # caps a row at 64 KiB.
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    b.unsafe_offset(col0 * k).unsafe_bitcast[UInt8](),
                    width * row_bytes,
                    b_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
        var row0 = 0
        while row0 < m:
            var rows = min(tile, m - row0)
            if tid == DMA_THREAD:
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        tid,
                        a.unsafe_offset(row0 * k).unsafe_bitcast[UInt8](),
                        rows * row_bytes,
                        a_v.unsafe_bitcast[UInt8](),
                        0,
                    )
                )
            sync_threads(tid)

            if is_compute:
                var begin, end = split_range(
                    Int(tid), rows * width, NUM_COMPUTE_THREADS
                )
                _store_tile(c, a_v, b_v, k, row0, col0, width, begin, end)
            sync_threads(tid)
            row0 += rows
        col0 += width
