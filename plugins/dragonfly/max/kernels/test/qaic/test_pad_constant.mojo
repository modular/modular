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
#
# Correctness gate for the Dragonfly `mo.pad.constant` kernel.
#
# Every output element is compared with a host reference. The output buffer
# has guard elements after it, so a write past the output also fails.
#
# The cases cover the two FLUX.2 pads (the last axis of the timestep embedding
# and the bottom and right of an NCHW image), a row wider than the DMA
# descriptor's 16-bit limit, fewer rows than cores, padding on every side of
# every axis, an unpadded copy and rank 1.
from std.collections import Array
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.pad import pad_constant

comptime _GUARD: Int = 64


def _run_case[
    dtype: DType,
    rank: Int,
](
    name: StaticString,
    in_shape: Array[Int, rank],
    before: Array[Int, rank],
    after: Array[Int, rank],
    fill: Scalar[dtype],
) raises -> Bool:
    var in_elems = 1
    var out_elems = 1
    for axis in range(rank):
        in_elems *= in_shape[axis]
        out_elems *= before[axis] + in_shape[axis] + after[axis]

    # Outside the input values and every fill value, so an element the kernel
    # did not write never matches its reference.
    var sentinel = Scalar[dtype](-1000)
    var host_src = List(
        length=in_elems,
        fill_with=lambda (i: Int) -> Scalar[dtype]: Scalar[dtype](
            i % 251 - 125
        ),
    )
    var host_out = List(length=out_elems + _GUARD, fill=sentinel)

    with DeviceContext.qaic() as ctx:
        var src_dev = ctx.enqueue_create_buffer[dtype](in_elems)
        var out_dev = ctx.enqueue_create_buffer[dtype](out_elems + _GUARD)
        ctx.enqueue_copy(src_dev, host_src)
        ctx.enqueue_copy(out_dev, host_out)
        ctx.synchronize()

        pad_constant(
            out_dev.unsafe_ptr(),
            src_dev.unsafe_ptr(),
            in_shape,
            before,
            after,
            fill,
            ctx,
        )
        ctx.synchronize()

        ctx.enqueue_copy(host_out, out_dev)
        ctx.synchronize()

    var bad = 0
    for i in range(out_elems):
        # Decompose the output index from the innermost axis outwards and
        # rebuild the matching input index, if the element is not padding.
        var rem = i
        var src_index = 0
        var src_stride = 1
        var is_pad = False
        for j in range(rank):
            var axis = rank - 1 - j
            var out_dim = before[axis] + in_shape[axis] + after[axis]
            var coord = rem % out_dim - before[axis]
            rem //= out_dim
            if coord < 0 or coord >= in_shape[axis]:
                is_pad = True
            src_index += coord * src_stride
            src_stride *= in_shape[axis]
        var expected = fill
        if not is_pad:
            expected = host_src[src_index]
        if host_out[i] != expected:
            bad += 1
    var bad_guard = 0
    for i in range(out_elems, out_elems + _GUARD):
        if host_out[i] != sentinel:
            bad_guard += 1

    print(
        "  ",
        name,
        ": out_elems=",
        out_elems,
        " mismatched=",
        bad,
        " guard_overwritten=",
        bad_guard,
        " ",
        "PASS" if bad == 0 and bad_guard == 0 else "FAIL",
    )

    return bad == 0 and bad_guard == 0


def main() raises:
    print("==== mo.pad.constant on Dragonfly ====")
    var ok = True

    var s2: Array[Int, 2] = [3, 255]
    var b2: Array[Int, 2] = [0, 0]
    var a2: Array[Int, 2] = [0, 1]
    ok = (
        _run_case[DType.float32, 2](
            "timestep_embedding_last_axis", s2, b2, a2, 0.0
        )
        and ok
    )

    var s_nchw: Array[Int, 4] = [1, 128, 32, 32]
    var b_none: Array[Int, 4] = [0, 0, 0, 0]
    var a_nchw: Array[Int, 4] = [0, 0, 1, 1]
    ok = (
        _run_case[DType.float16, 4](
            "vae_downsample_nchw", s_nchw, b_none, a_nchw, 0.0
        )
        and ok
    )

    var s_odd: Array[Int, 4] = [2, 5, 33, 31]
    ok = (
        _run_case[DType.float32, 4](
            "nchw_two_batches_fp32", s_odd, b_none, a_nchw, 0.0
        )
        and ok
    )

    # One row is 300 * 128 fp16, past the descriptor's 16-bit byte limit.
    var s_nhwc: Array[Int, 4] = [1, 40, 300, 128]
    var a_nhwc: Array[Int, 4] = [0, 1, 1, 0]
    ok = (
        _run_case[DType.float16, 4](
            "nhwc_wide_rows", s_nhwc, b_none, a_nhwc, 0.0
        )
        and ok
    )

    var s_all: Array[Int, 4] = [2, 3, 5, 7]
    var b_all: Array[Int, 4] = [1, 2, 3, 4]
    var a_all: Array[Int, 4] = [4, 3, 2, 1]
    ok = (
        _run_case[DType.float16, 4](
            "every_side_nonzero_fill", s_all, b_all, a_all, -1.5
        )
        and ok
    )

    var s_tiny: Array[Int, 4] = [1, 1, 2, 3]
    ok = (
        _run_case[DType.float16, 4](
            "fewer_rows_than_cores", s_tiny, b_all, a_nchw, 2.5
        )
        and ok
    )

    var s_outer: Array[Int, 2] = [4, 64]
    var b_outer: Array[Int, 2] = [2, 0]
    ok = (
        _run_case[DType.float32, 2](
            "outer_axis_only", s_outer, b_outer, b2, -1.5
        )
        and ok
    )

    ok = _run_case[DType.float16, 2]("no_padding", s_outer, b2, b2, 9.0) and ok

    var s1: Array[Int, 1] = [1000]
    var b1: Array[Int, 1] = [3]
    var a1: Array[Int, 1] = [5]
    ok = _run_case[DType.int32, 1]("rank_one_int32", s1, b1, a1, 7) and ok

    if not ok:
        exit(1)
