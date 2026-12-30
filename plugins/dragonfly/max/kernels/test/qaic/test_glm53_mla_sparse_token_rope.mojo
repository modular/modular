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
# Sparse absorbed MLA over a token-level top-2048 selection with a 64-wide
# rope tail (`mla_sparse_attention[selection_width=2048, rope_dim=64]`),
# Mistral Large 4's rope layers: query and cache rows 576 wide (the key the
# whole row, the value its leading 512), scale 128^-0.5, 8 heads. The
# same test as `test_glm53_mla_sparse_token.mojo` (its NoPE layers), in a
# file of its own: a module holds only so many attention instantiations.
#
# The repeat case launches the ragged decode case `ML4_MLA_REPEATS` times in
# one device context, alternating two queries through one output buffer, and
# requires every output to be bit-identical to the first one of its query: a
# lost store would leave the other query's output in the buffer.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_mla_sparse_token_rope.mojo.test
# One case: --test_env=ML4_MLA_CASES=decode_ctx1 (comma separated; "repeat"
# is the repeat case).
#
# Skye 200 adds `decode_lazy_rescale`
# (`glm53_golden.ml4_mla_lazy_rescale_case`): one key tile scoring up to 5
# above the rest of its core's keys, whose P.V tile overflows fp16 to NaN
# under the kernel's default lazy rescale and stays finite at Mistral Large
# 4's threshold.

from std.os import getenv
from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.target import is_aic200

from builtin_kernels.qaic.glm53.mla import (
    GLM53_MLA_LAZY_RESCALE,
    mla_sparse_attention,
)

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = 8
comptime _WIDTH = 2048
comptime _ROPE_DIM = 64
# Mistral Large 4's `attn_lazy_rescale_threshold` (model_config.py), the
# value it serves with on Skye 200; Skye 100 keeps the kernel default.
comptime _LAZY_RESCALE: Float32 = (
    2.0 if is_aic200() else GLM53_MLA_LAZY_RESCALE
)
comptime _ATTN_ATOL = 1e-2
comptime _ATTN_RTOL = 1e-2
comptime ML4_MLA_REPEATS = 300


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


struct _Case:
    var inputs: PythonObject
    var q_d: DeviceBuffer[DType.float16]
    var q_alt_d: DeviceBuffer[DType.float16]
    var pool_d: DeviceBuffer[DType.float16]
    var offsets_d: DeviceBuffer[DType.uint32]
    var cache_d: DeviceBuffer[DType.uint32]
    var lut_d: DeviceBuffer[DType.uint32]
    var selection_d: DeviceBuffer[DType.int32]
    var out_d: DeviceBuffer[DType.float16]

    def __init__(
        out self, ctx: DeviceContext, golden: PythonObject, name: String
    ) raises:
        self.inputs = golden.ml4_mla_named(name, _ROPE_DIM)
        self.q_d = _to_device[.float16](ctx, self.inputs["q"])
        self.q_alt_d = _to_device[.float16](ctx, self.inputs["q_alt"])
        self.pool_d = _to_device[.float16](ctx, self.inputs["pool"])
        self.offsets_d = _to_device[.uint32](ctx, self.inputs["row_offsets"])
        self.cache_d = _to_device[.uint32](ctx, self.inputs["cache_lengths"])
        self.lut_d = _to_device[.uint32](ctx, self.inputs["lut"])
        self.selection_d = _to_device[.int32](ctx, self.inputs["selection"])
        self.out_d = ctx.enqueue_create_buffer[.float16](
            Int(py=self.inputs["out_ref"].size)
        )
        ctx.synchronize()

    def launch(
        mut self, ctx: DeviceContext, golden: PythonObject, alt: Bool
    ) raises -> PythonObject:
        var q = self.inputs["q"]
        var lut = self.inputs["lut"]
        mla_sparse_attention[
            _HEADS,
            selection_width=_WIDTH,
            rope_dim=_ROPE_DIM,
            lazy_rescale_threshold=_LAZY_RESCALE,
        ](
            ctx,
            (self.q_alt_d if alt else self.q_d)
            .unsafe_ptr()
            .as_unsafe_any_origin(),
            self.pool_d.unsafe_ptr().as_unsafe_any_origin(),
            self.out_d.unsafe_ptr().as_unsafe_any_origin(),
            self.offsets_d.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_d.unsafe_ptr().as_unsafe_any_origin(),
            self.lut_d.unsafe_ptr().as_unsafe_any_origin(),
            self.selection_d.unsafe_ptr().as_unsafe_any_origin(),
            Int(py=lut.shape[1]),
            Int(py=golden.MLA_LAYERS),
            UInt32(Int(py=golden.MLA_LAYER)),
            Int(py=self.inputs["cache_lengths"].size),
            Int(py=q.shape[0]),
            Float16(Float64(py=golden.ML4_SCALE)),
        )
        ctx.synchronize()
        var out = golden.empty(self.inputs["out_ref"].shape, "float16")
        _to_host(ctx, self.out_d, out)
        return out


def _run_case(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var c = _Case(ctx, golden, name)
    var out = c.launch(ctx, golden, False)
    var report = golden.report(
        String("ml4 mla rope_dim ", _ROPE_DIM, " ", name, " out_lat"),
        out,
        c.inputs["out_ref"],
        _ATTN_ATOL,
        _ATTN_RTOL,
    )
    print(report[1])
    return report[0].__bool__()


def _run_repeat(ctx: DeviceContext, golden: PythonObject) raises -> Bool:
    var c = _Case(ctx, golden, "decode_ragged")
    var first = c.launch(ctx, golden, False)
    var first_alt = c.launch(ctx, golden, True)
    var report = golden.report(
        "ml4 mla repeat first",
        first,
        c.inputs["out_ref"],
        _ATTN_ATOL,
        _ATTN_RTOL,
    )
    print(report[1])
    var ok = report[0].__bool__()
    var differing = 0
    for i in range(ML4_MLA_REPEATS):
        var alt = i % 2 == 1
        var out = c.launch(ctx, golden, alt)
        var same = golden.bit_identical(out, first_alt if alt else first)
        if not same.__bool__():
            differing += 1
            if differing <= 3:
                print("  repeat", i, "alt" if alt else "main", "DIFFERS")
    print(
        "ml4 mla repeat: launches=",
        ML4_MLA_REPEATS + 2,
        " differing=",
        differing,
        " -> ",
        "PASS" if differing == 0 and ok else "FAIL",
    )
    return ok and differing == 0


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var selected = getenv("ML4_MLA_CASES")
    var cases: List[String] = [
        "decode_ctx1",
        "decode_ctx7",
        "decode_ragged",
        "prefill_T7",
        "prefill_T131_ctx1990",
        "prefill_ragged",
        "prefill_T521_ctx2500",
        "repeat",
    ]
    # The key split that puts the hot tile behind a cooler one on its core
    # is Skye 200's (4 cores).
    comptime if is_aic200():
        cases.append("decode_lazy_rescale")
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
    print(
        "ml4 mla sparse rope_dim", _ROPE_DIM, ":", "PASS" if all_ok else "FAIL"
    )
    if not all_ok:
        exit(1)
