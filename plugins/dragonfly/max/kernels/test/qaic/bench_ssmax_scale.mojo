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
# Wall time per launch of SSMax query scaling (`attention.ssmax.scale`) at
# Mistral Large 4's TP8 shapes: the MLA query (8 heads of 128) and the
# indexer's (32 heads of 128), decode at batch 1 and 32 and a 4096-row
# prefill chunk. Timed back to back (`OUTER` launches, one sync); GB/s counts
# the query read and written once.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:bench_ssmax_scale.mojo.test

from std.python import Python, PythonObject
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.ssmax import ssmax_scale

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime WARMUP = 50
comptime OUTER = 20


def _to_device[
    dtype: DType
](ctx: DeviceContext, array: PythonObject) raises -> DeviceBuffer[dtype]:
    var buffer = ctx.enqueue_create_buffer[dtype](Int(py=array.size))
    ctx.enqueue_copy(buffer, array.ctypes.data.unsafe_get_as_pointer[dtype]())
    return buffer^


def _time(
    ctx: DeviceContext,
    golden: PythonObject,
    label: String,
    batch: Int,
    rows: Int,
    cache: Int,
    heads: Int,
) raises:
    var builtins = Python.import_module("builtins")
    var lengths = builtins.list()
    var cache_lens = builtins.list()
    for _ in range(batch):
        lengths.append(rows)
        cache_lens.append(cache)
    var inputs = golden.case(lengths, cache_lens, heads, 128, 7)
    var q = inputs["q"]
    var q_d = _to_device[.float16](ctx, q)
    var s_d = _to_device[.float16](ctx, inputs["s"])
    var b_d = _to_device[.float16](ctx, inputs["b"])
    var offsets_d = _to_device[.uint32](ctx, inputs["row_offsets"])
    var cache_d = _to_device[.uint32](ctx, inputs["cache_lengths"])
    var out_d = ctx.enqueue_create_buffer[.float16](Int(py=q.size))
    ctx.synchronize()
    var tokens = batch * rows

    var q_p = q_d.unsafe_ptr().as_unsafe_any_origin()
    var out_p = out_d.unsafe_ptr().as_unsafe_any_origin()
    var s_p = s_d.unsafe_ptr().as_unsafe_any_origin()
    var b_p = b_d.unsafe_ptr().as_unsafe_any_origin()
    var offsets_p = offsets_d.unsafe_ptr().as_unsafe_any_origin()
    var cache_p = cache_d.unsafe_ptr().as_unsafe_any_origin()

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def call() raises {imm}:
        ssmax_scale(
            ctx,
            q_p,
            out_p,
            s_p,
            b_p,
            offsets_p,
            cache_p,
            batch,
            tokens,
            heads,
            128,
        )

    for _ in range(WARMUP):
        call()
    ctx.synchronize()
    var t0 = perf_counter_ns()
    for _ in range(OUTER):
        call()
    ctx.synchronize()
    var ns = Float64(Int(perf_counter_ns() - t0)) / Float64(OUTER)
    var gbs = Float64(2 * tokens * heads * 128 * 2) / ns
    _ = q_d^
    _ = out_d^
    _ = s_d^
    _ = b_d^
    _ = offsets_d^
    _ = cache_d^
    print(
        "  ",
        label,
        " tokens=",
        tokens,
        " heads=",
        heads,
        " | ",
        ns / 1000.0,
        " us/launch ",
        gbs,
        " GB/s",
    )


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("ssmax_golden")
    print("ssmax scale (head_dim 128):")
    with DeviceContext.qaic() as ctx:
        _time(ctx, golden, "mla_decode_b1", 1, 1, 4095, 8)
        _time(ctx, golden, "mla_decode_b32", 32, 1, 4095, 8)
        _time(ctx, golden, "mla_prefill_T4096", 1, 4096, 0, 8)
        _time(ctx, golden, "indexer_decode_b1", 1, 1, 4095, 32)
        _time(ctx, golden, "indexer_decode_b32", 32, 1, 4095, 32)
        _time(ctx, golden, "indexer_prefill_T4096", 1, 4096, 0, 32)
