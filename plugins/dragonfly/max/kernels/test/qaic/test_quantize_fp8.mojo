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
# The dynamic FP8 quantize on one SoC: fp16 rows of 128 to E4M3 codes and one
# power-of-two E8M0 scale a row. Codes and scales match `quantize_fp8_rows` in
# `glm53_indexer_golden.py` exactly, and the bytes past them stay unchanged.
#
# Cases:
# - `sweep`: every finite fp16 value up to an anchor, under four scales.
# - `edges`: the absmax at each column, on, just above and just below each
#   power of two times 448, and past `scale_ub`, rows of zeros,
#   and rows with NaNs and infinities.
# - `rows<N>`: random rows, around the padding of the scale row and up to a
#   2048-token chunk of 32 heads. 24001 rows split unevenly over the cores,
#   and leave some a short tile after a full one.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_quantize_fp8.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.quantize_fp8 import quantize_fp8_rows

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"


def _quantize(
    ctx: DeviceContext,
    mut x: DeviceBuffer[.float16],
    mut codes: DeviceBuffer[.uint8],
    mut scales: DeviceBuffer[.uint8],
    rows: Int,
    scale_slots: Int,
) raises:
    quantize_fp8_rows(
        ctx,
        x.unsafe_ptr(),
        codes.unsafe_ptr(),
        scales.unsafe_ptr(),
        rows,
        scale_slots,
    )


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


def _run_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var c = golden.quantize_case(name)
    var x = _to_device[.float16](ctx, c.x)
    # The outputs start with the pattern the golden's guard check expects.
    var codes = _to_device[.uint8](ctx, c.codes_out)
    var scales = _to_device[.uint8](ctx, c.scales_out)
    ctx.synchronize()
    _quantize(
        ctx,
        x,
        codes,
        scales,
        Int(py=c.rows),
        Int(py=c.slots),
    )
    ctx.synchronize()
    _to_host(ctx, codes, c.codes_out)
    _to_host(ctx, scales, c.scales_out)
    return c.check(c.codes_out, c.scales_out).__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_indexer_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var cases: List[String] = [
            "sweep",
            "edges",
            "rows1",
            "rows15",
            "rows16",
            "rows17",
            "rows32",
            "rows96",
            "rows128",
            "rows160",
            "rows256",
            "rows1024",
            "rows24001",
            "rows65536",
        ]
        for name in cases:
            if not _run_case(ctx, golden, name):
                all_ok = False
    print("quantize fp8:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
