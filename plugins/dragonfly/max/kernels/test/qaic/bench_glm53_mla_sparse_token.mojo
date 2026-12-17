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
# Wall time per launch of the sparse absorbed MLA over a token-level top-2048
# selection at 8 heads, Mistral Large 4's two layer kinds on the same
# shapes: NoPE (512-wide rows, `rope_dim` 0) and rope (576-wide rows,
# `rope_dim` 64). Shapes: decode at batch 1, 8 and 32 over a context of 8192,
# and a 512-row prefill chunk on a cache of 7680. Timed back to back
# (`OUTER` launches, one sync), in the order NoPE, rope, NoPE per shape, after
# `WARMUP` launches each: the first shapes of a process run slower for many
# launches.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_glm53_mla_sparse_token.mojo.test

from std.python import Python, PythonObject
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.mla import mla_sparse_attention

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _HEADS = 8
comptime WARMUP = 50
comptime OUTER = 20


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _time[
    rope_dim: Int
](
    ctx: DeviceContext,
    golden: PythonObject,
    label: String,
    lengths: PythonObject,
    cache_lens: PythonObject,
) raises:
    var inputs = golden.ml4_mla_case(lengths, cache_lens, 7, rope_dim, False)
    var q = inputs["q"]
    var lut = inputs["lut"]
    var q_d = _to_device[.float16](ctx, q)
    var pool_d = _to_device[.float16](ctx, inputs["pool"])
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var cache_d = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var lut_d = _to_device[.uint32](ctx, lut)
    var selection_d = _to_device[.int32](ctx, inputs["selection"])
    var out_d = ctx.enqueue_create_buffer[.float16](
        Int(py=q.shape[0]) * Int(py=q.shape[1]) * 512
    )
    ctx.synchronize()
    var batch = Int(py=inputs["cache_lengths"].size)
    var rows = Int(py=q.shape[0])
    var pages = Int(py=lut.shape[1])
    var scale = Float16(Float64(py=golden.ML4_SCALE))

    var q_p = q_d.unsafe_ptr().as_unsafe_any_origin()
    var pool_p = pool_d.unsafe_ptr().as_unsafe_any_origin()
    var out_p = out_d.unsafe_ptr().as_unsafe_any_origin()
    var offsets_p = offsets_d.unsafe_ptr().as_unsafe_any_origin()
    var cache_p = cache_d.unsafe_ptr().as_unsafe_any_origin()
    var lut_p = lut_d.unsafe_ptr().as_unsafe_any_origin()
    var selection_p = selection_d.unsafe_ptr().as_unsafe_any_origin()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def call() raises {imm}:
        mla_sparse_attention[_HEADS, selection_width=2048, rope_dim=rope_dim](
            ctx,
            q_p,
            pool_p,
            out_p,
            offsets_p,
            cache_p,
            lut_p,
            selection_p,
            pages,
            Int(py=golden.MLA_LAYERS),
            UInt32(Int(py=golden.MLA_LAYER)),
            batch,
            rows,
            scale,
        )

    for _ in range(WARMUP):
        call()
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        call()
    ctx.synchronize()
    var us = Float64(Int(perf_counter_ns() - t0)) / Float64(OUTER) / 1000.0
    _ = q_d^
    _ = pool_d^
    _ = out_d^
    _ = offsets_d^
    _ = cache_d^
    _ = lut_d^
    _ = selection_d^
    print(
        "  ",
        label,
        " rope_dim=",
        rope_dim,
        " rows=",
        rows,
        " | ",
        us,
        " us/launch",
    )


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var builtins = Python.import_module("builtins")
    var shapes: List[Tuple[String, Int, Int, Int]] = [
        ("decode_b1_ctx8192", 1, 1, 8191),
        ("decode_b8_ctx8192", 8, 1, 8191),
        ("decode_b32_ctx8192", 32, 1, 8191),
        ("prefill_T512_ctx8192", 1, 512, 7680),
    ]
    print("sparse MLA, token-level top-2048 selection (8 heads):")
    with DeviceContext.qaic() as ctx:
        for shape in shapes:
            var lengths = builtins.list()
            var cache_lens = builtins.list()
            for _ in range(shape[1]):
                lengths.append(shape[2])
                cache_lens.append(shape[3])
            # A, B, A: a drift shows as the two A rows differing.
            _time[0](ctx, golden, shape[0], lengths, cache_lens)
            _time[64](ctx, golden, shape[0], lengths, cache_lens)
            _time[0](ctx, golden, shape[0], lengths, cache_lens)
