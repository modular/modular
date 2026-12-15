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
"""The deterministic top-k writes the same slots at any row stride.

A captured decode graph bakes the indexer's score stride `N` at the capture
bound, while an eager step sizes it from the batch's real length, and the
launcher picks its select from `N`. Under `deterministic=True` every row here
is selected twice from the same live scores, once at the stride an eager step
uses and once at a capture-sized stride, and both must equal the CPU ranking's
columns, descending `_phi(score)` then ascending column, sorted into ascending
column order, then the `-1` tail, slot for slot. That is the one slot order of
the unordered deterministic contract on every route. The lengths cover each
route an eager stride takes: the single-block sort, the register-resident
select, its wide payload and the streaming select, and the capture stride
takes the cluster kernel for bf16.

Scores sit on a coarse grid with signed zeros and `-inf`, so ties are dense.
Columns past each bound hold a score above every live one.
"""

from std.builtin.sort import sort
from std.math import align_up
from std.sys import size_of
from std.utils.numerics import neg_inf
from max.gpu.host import DeviceContext

from nn.topk_bitonic import _phi, persistent_topk_block_split, RowBoundsPtr

comptime K = 2048
comptime CAPTURE_STRIDE = 262144 + 8


def _lcg(mut state: UInt32) -> UInt32:
    state = 1664525 * state + 1013904223
    return state


def _scores(rows: Int, bound: Int, seed: UInt32) -> List[Float32]:
    """`rows` rows of `bound + rows` live scores on a grid of 1/8."""
    var width = bound + rows
    var state = seed
    var out = List[Float32](capacity=rows * width)
    for _ in range(rows * width):
        var u = _lcg(state) >> 8
        if u % 97 == 0:
            out.append(neg_inf[DType.float32]())
        elif u % 13 == 0:
            out.append(-Float32(0.0) if (u >> 4) & 1 == 1 else Float32(0.0))
        else:
            out.append(Float32(Int(u % 64) - 32) / 8.0)
    return out^


def _ranked(row: List[Float32], bound: Int) -> List[Int32]:
    """The top `K` of `row[:bound]`, descending `_phi` then ascending column,
    padded to `K` with `-1`."""
    var keys = List[UInt64](capacity=bound)
    for c in range(bound):
        keys.append(
            (UInt64(_phi(row[c])) << 32)
            | UInt64(UInt32(0xFFFFFFFF) - UInt32(c))
        )
    sort(keys)
    var out = List[Int32](capacity=K)
    for i in range(K):
        if i < bound:
            out.append(
                Int32(
                    UInt32(0xFFFFFFFF)
                    - UInt32(keys[bound - 1 - i] & 0xFFFFFFFF)
                )
            )
        else:
            out.append(-1)
    return out^


def _select[
    in_dtype: DType
](
    ctx: DeviceContext,
    scores: List[Float32],
    rows: Int,
    width: Int,
    bounds: List[Int],
    stride: Int,
) raises -> List[Int32]:
    """Runs the deterministic launcher over `scores` laid out at `stride`."""
    var scores_dev = ctx.enqueue_create_buffer[in_dtype](rows * stride)
    var bounds_dev = ctx.enqueue_create_buffer[.int32](rows)
    var out_dev = ctx.enqueue_create_buffer[.int32](rows * K)
    with scores_dev.map_to_host() as h:
        for r in range(rows):
            for c in range(stride):
                var v = Float32(1.0e30)
                if c < bounds[r]:
                    v = scores[r * width + c]
                h[r * stride + c] = v.cast[in_dtype]()
    with bounds_dev.map_to_host() as h:
        for r in range(rows):
            h[r] = Int32(bounds[r])
    out_dev.enqueue_fill(Int32(-2))
    persistent_topk_block_split[deterministic=True](
        ctx,
        rebind[ImmPointer[Scalar[in_dtype], ImmAnyOrigin]](
            scores_dev.unsafe_ptr()
        ),
        rebind[MutPointer[Int32, MutAnyOrigin]](out_dev.unsafe_ptr()),
        stride,
        K,
        rows,
        row_bounds=Optional(
            RowBoundsPtr(
                rebind[ImmPointer[Int32, ImmAnyOrigin]](bounds_dev.unsafe_ptr())
            )
        ),
    )
    ctx.synchronize()
    var out = List[Int32](length=rows * K, fill=0)
    with out_dev.map_to_host() as h:
        for i in range(rows * K):
            out[i] = h[i]
    _ = scores_dev
    _ = bounds_dev
    return out^


def _case[in_dtype: DType](ctx: DeviceContext, rows: Int, bound: Int) raises:
    var width = bound + rows
    var raw = _scores(rows, bound, UInt32(bound * 7 + rows))
    var scores = List[Float32](capacity=len(raw))
    for v in raw:
        scores.append(Float32(v.cast[in_dtype]()))
    # A verify step's rows are causal: row `r` reaches `r` keys further.
    var bounds = List[Int](capacity=rows)
    for r in range(rows):
        bounds.append(bound + r)
    comptime align = 16 // size_of[Scalar[in_dtype]]()
    var eager_stride = align_up(width, align)
    var eager = _select[in_dtype](
        ctx, scores, rows, width, bounds, eager_stride
    )
    var captured = _select[in_dtype](
        ctx, scores, rows, width, bounds, CAPTURE_STRIDE
    )
    for r in range(rows):
        var row = List[Float32](capacity=bounds[r])
        for c in range(bounds[r]):
            row.append(scores[r * width + c])
        var ranked = _ranked(row, bounds[r])
        var live = List[Int32]()
        for s in range(K):
            if ranked[s] >= 0:
                live.append(ranked[s])
        sort(live)
        var want = List[Int32](capacity=K)
        for s in range(K):
            want.append(live[s] if s < len(live) else Int32(-1))
        for s in range(K):
            var e = eager[r * K + s]
            var c = captured[r * K + s]
            if e != want[s] or c != want[s]:
                raise Error(
                    t"{in_dtype} rows={rows} bound={bound} row {r} slot {s}:"
                    t" column order {want[s]}, stride {eager_stride} wrote {e},"
                    t" stride {CAPTURE_STRIDE} wrote {c}"
                )
    print(t"PASS {in_dtype} rows={rows} bound={bound} stride={eager_stride}")


def main() raises:
    with DeviceContext() as ctx:
        comptime for dt in [DType.float32, DType.bfloat16]:
            for bound in [1, 200, 2040, 2600, 5100, 8180, 10200, 16000, 20000]:
                _case[dt](ctx, 4, bound)
            # Rows enough to fill the GPU skip the register-resident select.
            var fill = ctx.device().multiprocessor_count() + 4
            for bound in [200, 2040, 5100]:
                _case[dt](ctx, fill, bound)
