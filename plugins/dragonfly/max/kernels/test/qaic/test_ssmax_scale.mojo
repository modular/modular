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
# SSMax query scaling (`attention.ssmax.scale`, Mistral Large 4) on one SoC
# against `ssmax_golden.py`, smallest case first: MLA queries at TP8 (8 heads,
# 128 or 192 wide) and the indexer's (32 heads of 128), decode and prefill,
# prime and ragged row counts, positions up to 2^20.
#
# The repeat case launches the ragged decode case `SSMAX_REPEATS` times in one
# device context, alternating two queries through one output buffer; every
# output must be bit-identical to the first one of its query.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_ssmax_scale.mojo.test
# One case: --test_env=SSMAX_CASES=decode_T1_h8 (comma separated; "repeat" is
# the repeat case).

from std.os import getenv
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.ssmax import ssmax_scale

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime SSMAX_REPEATS = 300


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


struct _Case:
    var inputs: PythonObject
    var q_d: DeviceBuffer[DType.float16]
    var q_alt_d: DeviceBuffer[DType.float16]
    var s_d: DeviceBuffer[DType.float16]
    var b_d: DeviceBuffer[DType.float16]
    var offsets_d: DeviceBuffer[DType.uint32]
    var cache_d: DeviceBuffer[DType.uint32]
    var out_d: DeviceBuffer[DType.float16]

    def __init__(
        out self, ctx: DeviceContext, golden: PythonObject, name: String
    ) raises:
        self.inputs = golden.named(name)
        self.q_d = _to_device[.float16](ctx, self.inputs["q"])
        self.q_alt_d = _to_device[.float16](ctx, self.inputs["q_alt"])
        self.s_d = _to_device[.float16](ctx, self.inputs["s"])
        self.b_d = _to_device[.float16](ctx, self.inputs["b"])
        self.offsets_d = _to_device[.uint32](ctx, self.inputs["row_offsets"])
        self.cache_d = _to_device[.uint32](ctx, self.inputs["cache_lengths"])
        self.out_d = ctx.enqueue_create_buffer[.float16](
            Int(py=self.inputs["q"].size)
        )
        ctx.synchronize()

    def launch(
        mut self, ctx: DeviceContext, golden: PythonObject, alt: Bool
    ) raises -> PythonObject:
        var q = self.inputs["q"]
        ssmax_scale(
            ctx,
            (self.q_alt_d if alt else self.q_d)
            .unsafe_ptr()
            .as_unsafe_any_origin(),
            self.out_d.unsafe_ptr().as_unsafe_any_origin(),
            self.s_d.unsafe_ptr().as_unsafe_any_origin(),
            self.b_d.unsafe_ptr().as_unsafe_any_origin(),
            self.offsets_d.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_d.unsafe_ptr().as_unsafe_any_origin(),
            Int(py=self.inputs["cache_lengths"].size),
            Int(py=q.shape[0]),
            Int(py=q.shape[1]),
            Int(py=q.shape[2]),
        )
        ctx.synchronize()
        var out = golden.empty(q.shape, "float16")
        ctx.enqueue_copy(
            out.ctypes.data.unsafe_get_as_pointer[DType.float16](), self.out_d
        )
        ctx.synchronize()
        return out


def _run_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var c = _Case(ctx, golden, name)
    var out = c.launch(ctx, golden, False)
    var report = golden.report(
        String("ssmax ", name),
        out,
        c.inputs["out_ref"],
        c.inputs["out_exact"],
        c.inputs["positions"],
    )
    print(report[1])
    return report[0].__bool__()


def _run_repeat(ctx: DeviceContext, golden: PythonObject) raises -> Bool:
    var c = _Case(ctx, golden, "decode_ragged_h8")
    var first = c.launch(ctx, golden, False)
    var first_alt = c.launch(ctx, golden, True)
    var report = golden.report(
        "ssmax repeat first",
        first,
        c.inputs["out_ref"],
        c.inputs["out_exact"],
        c.inputs["positions"],
    )
    print(report[1])
    var ok = report[0].__bool__()
    var differing = 0
    for i in range(SSMAX_REPEATS):
        var alt = i % 2 == 1
        var out = c.launch(ctx, golden, alt)
        if not golden.bit_identical(
            out, first_alt if alt else first
        ).__bool__():
            differing += 1
            if differing <= 3:
                print("  repeat", i, "alt" if alt else "main", "DIFFERS")
    print(
        "ssmax repeat: launches=",
        SSMAX_REPEATS + 2,
        " differing=",
        differing,
        " -> ",
        "PASS" if differing == 0 and ok else "FAIL",
    )
    return ok and differing == 0


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("ssmax_golden")
    var selected = getenv("SSMAX_CASES")
    var cases: List[String] = [
        "decode_T1_h8",
        "decode_ragged_h8",
        "indexer_decode_ragged_h32",
        "rope_T13_h8_d192",
        "prefill_ragged_h32",
        "prefill_T1031_h8",
        "repeat",
    ]
    if selected:
        cases = []
        for part in selected.split(","):
            cases.append(String(part))
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        for name in cases:
            var ok: Bool
            if name == "repeat":
                ok = _run_repeat(ctx, golden)
            else:
                ok = _run_case(ctx, golden, name)
            if not ok:
                all_ok = False
    print("ssmax scale:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
