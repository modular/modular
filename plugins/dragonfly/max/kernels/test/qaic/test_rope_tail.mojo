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
# `rope.tail` (`rope_tail.mojo`) on one SoC against the float64 goldens in
# `rope_tail_golden.py`: the forward rotation of the last 64 of 512 channels
# per head, then the inverse on the device's result, on YaRN and plain tables,
# at ragged and prime sizes, smallest first. The leading 448 channels must stay
# bit-identical. The out-of-place form (`rope_tail_out`) runs first in each
# direction and must match the in-place result bit for bit, its input
# unchanged.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_rope_tail.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.rope_tail import rope_tail, rope_tail_out

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
# One fp16 rounding of values up to about 10.
comptime _ATOL = 1e-2
comptime _RTOL = 2e-3


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _to_host[
    dtype: DType
](ctx: DeviceContext, buffer: DeviceBuffer[dtype], array: PythonObject) raises:
    ctx.enqueue_copy(array.ctypes.data.unsafe_get_as_pointer[dtype](), buffer)
    ctx.synchronize()


def _same_bits(a: PythonObject, b: PythonObject) raises -> Bool:
    return Bool(py=(a.view("uint16") == b.view("uint16")).all())


def _run(ctx: DeviceContext, golden: PythonObject, name: String) raises -> Bool:
    var inputs = golden.named(name)
    var x = inputs["x"]
    var batch = Int(py=inputs["cache_lengths"].size)
    var x_d = _to_device[.float16](ctx, x)
    var y_d = ctx.enqueue_create_buffer[.float16](Int(py=x.size))
    var freqs_d = _to_device[.float32](ctx, inputs["freqs"])
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var lengths_d = _to_device[.uint32](ctx, inputs["cache_lengths"])
    ctx.synchronize()
    var total = Int(py=x.shape[0])
    var heads = Int(py=x.shape[1])
    var dim = Int(py=x.shape[2])
    var x_p = x_d.unsafe_ptr().as_unsafe_any_origin()
    var y_p = y_d.unsafe_ptr().as_unsafe_any_origin()
    var f_p = freqs_d.unsafe_ptr().as_unsafe_any_origin()
    var o_p = offsets_d.unsafe_ptr().as_unsafe_any_origin()
    var l_p = lengths_d.unsafe_ptr().as_unsafe_any_origin()

    var got = golden.empty(x.shape, "float16")
    var y_host = golden.empty(x.shape, "float16")
    rope_tail_out[False](ctx, x_p, y_p, f_p, o_p, l_p, batch, total, heads, dim)
    ctx.synchronize()
    _to_host(ctx, y_d, y_host)
    _to_host(ctx, x_d, got)
    var ok = _same_bits(got, x)
    if not ok:
        print("rope_tail_out ", name, ": input changed")

    rope_tail[False](ctx, x_p, f_p, o_p, l_p, batch, total, heads, dim)
    ctx.synchronize()
    _to_host(ctx, x_d, got)
    if not _same_bits(y_host, got):
        print("rope_tail_out ", name, ": differs from in place")
        ok = False
    var r_fwd = golden.report(
        String("rope_tail ", name), got, inputs["fwd_ref"], _ATOL, _RTOL
    )
    # The rotated channels must move: against the unrotated input the
    # forward result must fail the same tolerance.
    var moved = Float64(py=golden.max_abs(got, inputs["no_rope"]))
    print(r_fwd[1], " max_abs_vs_unrotated=", moved)
    var ref_moved = Float64(
        py=golden.max_abs(inputs["fwd_ref"], inputs["no_rope"])
    )
    ok = (
        ok
        and r_fwd[0].__bool__()
        and (ref_moved <= 10 * _ATOL or moved > 10 * _ATOL)
    )
    var head_same = golden.max_abs(
        got[:, :, : dim - 64], inputs["orig"][:, :, : dim - 64]
    )
    if Float64(py=head_same) != 0.0:
        print("rope_tail ", name, ": leading channels changed")
        ok = False

    rope_tail_out[True](ctx, x_p, y_p, f_p, o_p, l_p, batch, total, heads, dim)
    ctx.synchronize()
    var fwd = got.copy()
    _to_host(ctx, y_d, y_host)
    _to_host(ctx, x_d, got)
    if not _same_bits(got, fwd):
        print("rope_tail_out inverse ", name, ": input changed")
        ok = False

    rope_tail[True](ctx, x_p, f_p, o_p, l_p, batch, total, heads, dim)
    ctx.synchronize()
    _to_host(ctx, x_d, got)
    if not _same_bits(y_host, got):
        print("rope_tail_out inverse ", name, ": differs from in place")
        ok = False
    var r_inv = golden.report(
        String("rope_tail inverse ", name), got, inputs["inv_ref"], _ATOL, _RTOL
    )
    print(r_inv[1])
    var r_round = golden.report(
        String("rope_tail round trip ", name),
        got,
        inputs["orig"],
        2 * _ATOL,
        2 * _RTOL,
    )
    print(r_round[1])
    # The launches hold raw pointers: keep the buffers alive past them.
    _ = x_d^
    _ = y_d^
    _ = freqs_d^
    _ = offsets_d^
    _ = lengths_d^
    return ok and r_inv[0].__bool__() and r_round[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("rope_tail_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var cases: List[String] = [
            "decode_p0",
            "decode_ragged",
            "prefill_T37",
            "prefill_ragged",
            "prefill_T61_h64",
        ]
        for name in cases:
            if not _run(ctx, golden, name):
                all_ok = False
    print("rope tail:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
