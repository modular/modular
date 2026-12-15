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
# `attention.glm53.kda.conv1d` on one SoC against the numpy golden of the torch
# oracle's `causal_conv1d` (`glm53_golden.py`), at GLM-5.3-Flash's TP8 width:
# 3072 channels, kernel 4, fp32 throughout.
#
# Cases (seeds in `glm53_golden.KDA_CASES`): one sequence of T = 1, 64 and 2048
# tokens in row 1 of a 3-row pool, and a ragged batch of 1, 2 and 61 tokens in
# rows 2, 0 and 1. `main` adds the prefill chunk length (T = 1024),
# decode batches of 8 and of 20 (more sequences than one tile holds),
# sequences shorter than the window and an empty one mixed with long ones,
# and sequences whose last tile holds fewer tokens than the window. The whole
# pool is compared after the launch, so a row no sequence names must come
# back unchanged and a written row must equal the oracle's new window exactly
# (the kernel only moves those values).
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_kda_conv.mojo.test

from std.python import Python, PythonObject
from std.sys import exit

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.kda_conv import kda_conv1d

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _OUT_ATOL = 1e-6
comptime _OUT_RTOL = 1e-5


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
    ctx: DeviceContext, inputs: PythonObject, golden: PythonObject, name: String
) raises -> Bool:
    var qkv = inputs["qkv"]
    var pool = inputs["pool"]
    var total_tokens = Int(py=qkv.shape[0])
    var channels = Int(py=qkv.shape[1])
    var kernel_size = Int(py=inputs["weight"].shape[1])
    var batch = Int(py=inputs["slot_idx"].size)

    var qkv_d = _to_device[.float32](ctx, qkv)
    var weight_d = _to_device[.float32](ctx, inputs["weight"])
    var pool_d = _to_device[.float32](ctx, pool)
    var slot_d = _to_device[.uint32](ctx, inputs["slot_idx"])
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var out_d = ctx.enqueue_create_buffer[.float32](total_tokens * channels)
    ctx.synchronize()

    kda_conv1d(
        qkv_d.unsafe_ptr().as_unsafe_any_origin(),
        weight_d.unsafe_ptr().as_unsafe_any_origin(),
        pool_d.unsafe_ptr().as_unsafe_any_origin(),
        slot_d.unsafe_ptr().as_unsafe_any_origin(),
        offsets_d.unsafe_ptr().as_unsafe_any_origin(),
        out_d.unsafe_ptr().as_unsafe_any_origin(),
        channels,
        kernel_size,
        batch,
        ctx,
    )
    ctx.synchronize()

    var out = golden.empty(qkv.shape, "float32")
    var pool_out = golden.empty(pool.shape, "float32")
    _to_host(ctx, out_d, out)
    _to_host(ctx, pool_d, pool_out)

    var out_report = golden.report(
        String("kda_conv1d ", name, " conv_out"),
        out,
        inputs["out_ref"],
        _OUT_ATOL,
        _OUT_RTOL,
    )
    var pool_report = golden.report(
        String("kda_conv1d ", name, " conv_state"),
        pool_out,
        inputs["pool_ref"],
        0.0,
        0.0,
    )
    print(out_report[1])
    print(pool_report[1])
    return out_report[0].__bool__() and pool_report[0].__bool__()


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var names: List[String] = ["T1", "T64", "T2048", "ragged"]
        for name in names:
            if not _run_case(ctx, golden.kda_conv_named(name), golden, name):
                all_ok = False
        # (name, sequence lengths, pool rows named, pool rows, seed).
        var extra_cases: List[Tuple[String, String, String, Int, Int]] = [
            ("T1024", "[1024]", "[1]", 3, 105),
            ("decode_b8", "[1] * 8", "[5, 2, 7, 0, 9, 3, 1, 6]", 10, 106),
            ("decode_b20", "[1] * 20", "list(range(19, -1, -1))", 20, 107),
            (
                "ragged_mixed",
                "[2, 300, 1, 0, 129, 1, 2, 3, 257, 1]",
                "[3, 8, 0, 9, 5, 1, 7, 2, 6, 4]",
                11,
                108,
            ),
            ("short_tiles", "[129, 130, 127]", "[2, 0, 3]", 4, 109),
        ]
        for spec in extra_cases:
            var inputs = golden.kda_conv_case(
                Python.evaluate(spec[1]),
                Python.evaluate(spec[2]),
                spec[3],
                spec[4],
            )
            if not _run_case(ctx, inputs, golden, spec[0]):
                all_ok = False
    print("kda_conv1d:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
