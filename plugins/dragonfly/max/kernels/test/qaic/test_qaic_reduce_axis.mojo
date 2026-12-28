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
# Correctness gate for `qaic.reduce.axis_reduce`, the non-last-axis reduction,
# launched directly. Each case reduces the middle axis of a
# `(num_outer, axis_len, inner)` view and is checked against a float64 host
# reduction of the same fp16 or fp32 input.
#
# The headline shape is GLM-5.3-Flash's mHC stream mean, `[T, 4, 4096]` over
# axis -2, at T = 1, 64 and 2048. The others cover a slice too large for one
# VTCM tile (cut into column chunks, one with a ragged tail), axis 0 of a 3-D
# tensor, a row that is not a multiple of the HVX width, and a size-1 axis.
#
# Tolerance per element: `rel * |ref| + 2^-23 * axis_len * max|x|`, where
# `rel` is two output roundings (2^-10 for fp16, 2^-22 for fp32) and the
# second term bounds the fp32 accumulation. max/min must be exact. Every
# output starts as NaN, so an element the kernel never writes fails.
from std.math import max, min
from std.sys import exit
from std.utils.numerics import isfinite, nan

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.reduce import axis_reduce
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime KIND_SUM = 0
comptime KIND_MEAN = 1
comptime KIND_MAX = 2
comptime KIND_MIN = 3


@fieldwise_init
struct Rng(Copyable, Movable):
    var state: UInt32

    def next_u32(mut self) -> UInt32:
        self.state ^= self.state << 13
        self.state ^= self.state >> 17
        self.state ^= self.state << 5
        return self.state

    def next_value(mut self) -> Float32:
        """Returns a value in [-2, 2)."""
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(
            16384.0
        ) - Float32(2.0)


def _kind_name[kind: Int]() -> String:
    comptime if kind == KIND_SUM:
        return "sum"
    elif kind == KIND_MEAN:
        return "mean"
    elif kind == KIND_MAX:
        return "max"
    else:
        return "min"


def run_case[
    dtype: DType, kind: Int
](
    name: String, num_outer: Int, axis_len: Int, inner: Int, seed: UInt32
) raises -> Bool:
    comptime acc_dtype = DType.float32 if kind <= KIND_MEAN else dtype
    comptime do_mean = kind == KIND_MEAN

    var num_in = num_outer * axis_len * inner
    var num_out = num_outer * inner
    var host_in = List(length=num_in, fill=Scalar[dtype](0))
    var host_out = List(length=num_out, fill=nan[dtype]())

    var rng = Rng(state=seed)
    var max_abs_in = Float64(0.0)
    for i in range(num_in):
        var x = rng.next_value().cast[dtype]()
        host_in[i] = x
        max_abs_in = max(max_abs_in, abs(x.cast[.float64]()))

    var identity: Scalar[dtype]
    comptime if kind <= KIND_MEAN:
        identity = Scalar[dtype](0)
    elif kind == KIND_MAX:
        identity = Scalar[dtype].min
    else:
        identity = Scalar[dtype].max

    with DeviceContext.qaic() as ctx:
        var in_dev = ctx.enqueue_create_buffer[dtype](num_in)
        var out_dev = ctx.enqueue_create_buffer[dtype](num_out)
        ctx.enqueue_copy(in_dev, host_in)
        ctx.enqueue_copy(out_dev, host_out)
        ctx.synchronize()

        var in_ptr = in_dev.unsafe_ptr().as_unsafe_any_origin()
        var out_ptr = out_dev.unsafe_ptr().as_unsafe_any_origin()
        comptime if kind <= KIND_MEAN:
            axis_reduce[
                op=SIMD.__add__,
                acc_dtype=acc_dtype,
                num_cores=DRAGONFLY_NUM_CORES,
                do_mean=do_mean,
            ](in_ptr, out_ptr, num_outer, axis_len, inner, identity, ctx)
        elif kind == KIND_MAX:
            axis_reduce[
                op=max,
                acc_dtype=acc_dtype,
                num_cores=DRAGONFLY_NUM_CORES,
                do_mean=False,
            ](in_ptr, out_ptr, num_outer, axis_len, inner, identity, ctx)
        else:
            axis_reduce[
                op=min,
                acc_dtype=acc_dtype,
                num_cores=DRAGONFLY_NUM_CORES,
                do_mean=False,
            ](in_ptr, out_ptr, num_outer, axis_len, inner, identity, ctx)
        ctx.synchronize()

        ctx.enqueue_copy(host_out, out_dev)
        ctx.synchronize()

    var rel: Float64
    comptime if dtype == DType.float16:
        rel = 9.765625e-4  # 2^-10
    else:
        rel = 2.384185791015625e-7  # 2^-22
    # 2^-23 per accumulated element.
    var acc_bound = 1.1920928955078125e-7 * Float64(axis_len) * max_abs_in

    var max_abs_err = Float64(0.0)
    var max_abs_ref = Float64(0.0)
    var num_bad = 0
    var num_nonfinite = 0
    for o in range(num_outer):
        for c in range(inner):
            var ref_value: Float64
            comptime if kind <= KIND_MEAN:
                ref_value = 0.0
            elif kind == KIND_MAX:
                ref_value = Float64.min
            else:
                ref_value = Float64.max
            for r in range(axis_len):
                var x = host_in[(o * axis_len + r) * inner + c].cast[.float64]()
                comptime if kind <= KIND_MEAN:
                    ref_value += x
                elif kind == KIND_MAX:
                    ref_value = max(ref_value, x)
                else:
                    ref_value = min(ref_value, x)
            comptime if kind == KIND_MEAN:
                ref_value /= Float64(axis_len)

            var got = host_out[o * inner + c].cast[.float64]()
            if not isfinite(got):
                num_nonfinite += 1
                continue
            var err = abs(got - ref_value)
            max_abs_err = max(max_abs_err, err)
            max_abs_ref = max(max_abs_ref, abs(ref_value))
            var tol: Float64
            comptime if kind <= KIND_MEAN:
                tol = rel * abs(ref_value) + acc_bound
            else:
                tol = 0.0
            if err > tol:
                num_bad += 1

    var max_rel_err = max_abs_err / max(max_abs_ref, Float64(1e-30))
    var passed = num_bad == 0 and num_nonfinite == 0
    print(
        "  ",
        name,
        " ",
        _kind_name[kind](),
        " ",
        dtype,
        " (num_outer=",
        num_outer,
        " axis_len=",
        axis_len,
        " inner=",
        inner,
        ") max_abs_err=",
        max_abs_err,
        " max_rel_err=",
        max_rel_err,
        " out_of_tolerance=",
        num_bad,
        " non_finite=",
        num_nonfinite,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


def run_streams[dtype: DType, kind: Int]() raises -> Bool:
    var ok = True
    for tokens in [1, 64, 2048]:
        ok = (
            run_case[dtype, kind](
                "streams_T" + String(tokens),
                tokens,
                4,
                4096,
                UInt32(0x9E3779B9),
            )
            and ok
        )
    return ok


def main() raises:
    print("==== qaic non-last-axis reduce ====")
    var ok = True

    # GLM-5.3-Flash mHC stream collapse: [T, 4, 4096] over axis -2.
    ok = run_streams[DType.float16, KIND_SUM]() and ok
    ok = run_streams[DType.float16, KIND_MEAN]() and ok
    ok = run_streams[DType.float32, KIND_SUM]() and ok
    ok = run_streams[DType.float32, KIND_MEAN]() and ok
    ok = run_streams[DType.float16, KIND_MAX]() and ok
    ok = run_streams[DType.float16, KIND_MIN]() and ok
    ok = run_streams[DType.float32, KIND_MAX]() and ok
    ok = run_streams[DType.float32, KIND_MIN]() and ok

    # Slices larger than a VTCM tile: column chunks, the fp16 one with a
    # ragged last chunk (inner = 5000 is not a multiple of 64).
    ok = (
        run_case[DType.float32, KIND_SUM](
            "chunked_axis0", 1, 256, 8192, UInt32(0xC0FFEE)
        )
        and ok
    )
    ok = (
        run_case[DType.float16, KIND_MEAN](
            "chunked_ragged", 2, 300, 5000, UInt32(0xBADF00D)
        )
        and ok
    )
    ok = (
        run_case[DType.float16, KIND_MAX](
            "chunked_ragged", 2, 300, 5000, UInt32(0xFACADE)
        )
        and ok
    )

    # Axis 0 of a 3-D [64, 8, 512] tensor: num_outer = 1, inner = 8 * 512.
    ok = (
        run_case[DType.float16, KIND_SUM](
            "axis0_3d", 1, 64, 8 * 512, UInt32(0x1234567)
        )
        and ok
    )
    ok = (
        run_case[DType.float32, KIND_MEAN](
            "axis0_3d", 1, 64, 8 * 512, UInt32(0x7654321)
        )
        and ok
    )

    # [3, 5, 100] over axis 1: rows shorter than and not a multiple of the
    # HVX width, fewer slices than cores.
    ok = (
        run_case[DType.float16, KIND_SUM](
            "ragged_row", 3, 5, 100, UInt32(0xABCDEF)
        )
        and ok
    )
    ok = (
        run_case[DType.float32, KIND_MIN](
            "ragged_row", 3, 5, 100, UInt32(0xFEDCBA)
        )
        and ok
    )

    # [64, 1, 4096] over its size-1 axis: a copy (mean divides by 1).
    ok = (
        run_case[DType.float16, KIND_MEAN](
            "size1_axis", 64, 1, 4096, UInt32(0x13579BD)
        )
        and ok
    )
    ok = (
        run_case[DType.float32, KIND_SUM](
            "size1_axis", 64, 1, 4096, UInt32(0x2468ACE)
        )
        and ok
    )

    print("==== summary:", "PASS" if ok else "FAIL", "====")
    if not ok:
        exit(1)
