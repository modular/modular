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
# `attention.glm53.kda.chunk` on one SoC against the float64 golden of the torch
# oracle (`glm53_golden.py`) and against `attention.glm53.kda.recurrence` (K2) on the
# same inputs, at GLM-5.3-Flash's TP8 shape: 8 heads x 128, fp32 state.
#
# Cases (`glm53_golden.KDA_CHUNK_CASES`): T = 64, 256 and 2048 from a zero and
# from a non-zero state, and a ragged batch of 1, 17, 1100 and 250 tokens in a
# permuted 6-row pool. Graded the way the GPU suite grades `kda_chunk`:
# relative RMS error under 5e-3 and max abs error under 1e-2, all finite;
# pool rows outside the batch must come back bit-exact.
#
# Then wall time at T = 2048 from a non-zero state: K2 and the chunked kernel
# alternate, `_TIMED_RUNS` launches each after one warm-up, median reported.
#
# Run:
#   ./bazelw test --config=local-ai100 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_glm53_kda_chunk.mojo.test

from std.python import Python, PythonObject
from std.sys import exit
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.glm53.kda_chunk import kda_chunk
from builtin_kernels.qaic.glm53.kda_recurrence import kda_recurrence

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime _TIMED_RUNS = 5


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
    """One case's device inputs; the pool is reloaded before every launch."""

    var inputs: PythonObject
    var num_heads: Int
    var head_dim: Int
    var batch: Int
    var q: DeviceBuffer[DType.float32]
    var k: DeviceBuffer[DType.float32]
    var v: DeviceBuffer[DType.float32]
    var gate: DeviceBuffer[DType.float32]
    var beta: DeviceBuffer[DType.float32]
    var decay_rate: DeviceBuffer[DType.float32]
    var dt_bias: DeviceBuffer[DType.float32]
    var cu: DeviceBuffer[DType.int32]
    var idx: DeviceBuffer[DType.int32]
    var pool: DeviceBuffer[DType.float32]
    var out: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, inputs: PythonObject) raises:
        self.inputs = inputs
        var q = inputs["q"]
        self.num_heads = Int(py=q.shape[1])
        self.head_dim = Int(py=q.shape[2])
        self.batch = Int(py=inputs["state_indices"].size)
        self.q = _to_device[.float32](ctx, q)
        self.k = _to_device[.float32](ctx, inputs["k"])
        self.v = _to_device[.float32](ctx, inputs["v"])
        self.gate = _to_device[.float32](ctx, inputs["raw_gate"])
        self.beta = _to_device[.float32](ctx, inputs["beta_logits"])
        self.decay_rate = _to_device[.float32](ctx, inputs["decay_rate"])
        self.dt_bias = _to_device[.float32](ctx, inputs["dt_bias"])
        self.cu = _to_device[.int32](ctx, inputs["cu_seqlens"])
        self.idx = _to_device[.int32](ctx, inputs["state_indices"])
        self.pool = _to_device[.float32](ctx, inputs["pool"])
        self.out = ctx.enqueue_create_buffer[.float32](Int(py=q.size))
        ctx.synchronize()

    def reset_pool(mut self, ctx: DeviceContext) raises:
        ctx.enqueue_copy(
            self.pool,
            self.inputs["pool"].ctypes.data.unsafe_get_as_pointer[
                DType.float32
            ](),
        )
        ctx.synchronize()

    def launch(mut self, ctx: DeviceContext, chunked: Bool) raises:
        if chunked:
            kda_chunk(
                self.q.unsafe_ptr().as_unsafe_any_origin(),
                self.k.unsafe_ptr().as_unsafe_any_origin(),
                self.v.unsafe_ptr().as_unsafe_any_origin(),
                self.gate.unsafe_ptr().as_unsafe_any_origin(),
                self.beta.unsafe_ptr().as_unsafe_any_origin(),
                self.decay_rate.unsafe_ptr().as_unsafe_any_origin(),
                self.dt_bias.unsafe_ptr().as_unsafe_any_origin(),
                self.cu.unsafe_ptr().as_unsafe_any_origin(),
                self.pool.unsafe_ptr().as_unsafe_any_origin(),
                self.idx.unsafe_ptr().as_unsafe_any_origin(),
                self.out.unsafe_ptr().as_unsafe_any_origin(),
                self.num_heads,
                self.head_dim,
                self.batch,
                ctx,
            )
        else:
            kda_recurrence(
                self.q.unsafe_ptr().as_unsafe_any_origin(),
                self.k.unsafe_ptr().as_unsafe_any_origin(),
                self.v.unsafe_ptr().as_unsafe_any_origin(),
                self.gate.unsafe_ptr().as_unsafe_any_origin(),
                self.beta.unsafe_ptr().as_unsafe_any_origin(),
                self.decay_rate.unsafe_ptr().as_unsafe_any_origin(),
                self.dt_bias.unsafe_ptr().as_unsafe_any_origin(),
                self.cu.unsafe_ptr().as_unsafe_any_origin(),
                self.pool.unsafe_ptr().as_unsafe_any_origin(),
                self.idx.unsafe_ptr().as_unsafe_any_origin(),
                self.out.unsafe_ptr().as_unsafe_any_origin(),
                self.num_heads,
                self.head_dim,
                self.batch,
                ctx,
            )
        ctx.synchronize()

    def run(
        mut self, ctx: DeviceContext, golden: PythonObject, chunked: Bool
    ) raises -> Tuple[PythonObject, PythonObject]:
        """Launches from the case's starting pool; returns (output, pool)."""
        self.reset_pool(ctx)
        self.launch(ctx, chunked)
        var out = golden.empty(self.inputs["q"].shape, "float32")
        var pool = golden.empty(self.inputs["pool"].shape, "float32")
        _to_host(ctx, self.out, out)
        _to_host(ctx, self.pool, pool)
        return (out, pool)


def _check(
    ctx: DeviceContext, golden: PythonObject, name: String
) raises -> Bool:
    var kda_case = _Case(ctx, golden.kda_chunk_named(name))
    var chunk = kda_case.run(ctx, golden, True)
    var recurrence = kda_case.run(ctx, golden, False)
    var slots = kda_case.inputs["state_indices"]
    var initial = kda_case.inputs["pool"]
    var ok = True
    var reports: List[PythonObject] = [
        golden.chunk_report(
            String("kda_chunk ", name, " output vs golden"),
            chunk[0],
            kda_case.inputs["out_ref"],
        ),
        golden.chunk_pool_report(
            String("kda_chunk ", name, " state vs golden"),
            chunk[1],
            kda_case.inputs["pool_ref"],
            initial,
            slots,
        ),
        golden.chunk_report(
            String("kda_chunk ", name, " output vs K2"),
            chunk[0],
            recurrence[0],
        ),
        golden.chunk_pool_report(
            String("kda_chunk ", name, " state vs K2"),
            chunk[1],
            recurrence[1],
            initial,
            slots,
        ),
    ]
    for report in reports:
        print(report[1])
        if not report[0].__bool__():
            ok = False
    return ok


def _median(var values: List[Float64]) -> Float64:
    for i in range(len(values)):
        for j in range(i + 1, len(values)):
            if values[j] < values[i]:
                var t = values[i]
                values[i] = values[j]
                values[j] = t
    return values[len(values) // 2]


def _time(ctx: DeviceContext, golden: PythonObject, name: String) raises:
    var kda_case = _Case(ctx, golden.kda_chunk_named(name))
    var times_chunk: List[Float64] = []
    var times_recurrence: List[Float64] = []
    for run in range(_TIMED_RUNS + 1):
        for chunked in [False, True]:
            kda_case.reset_pool(ctx)
            var t0 = perf_counter_ns()
            kda_case.launch(ctx, chunked)
            var ms = Float64(perf_counter_ns() - t0) * 1e-6
            if run == 0:
                continue
            if chunked:
                times_chunk.append(ms)
            else:
                times_recurrence.append(ms)
    var line = String("timing ", name, " K2 ms:")
    for t in times_recurrence:
        line += String(" ", t)
    line += " | chunk ms:"
    for t in times_chunk:
        line += String(" ", t)
    print(line)
    var k2 = _median(times_recurrence.copy())
    var ch = _median(times_chunk.copy())
    print(
        "timing",
        name,
        "median K2 ms:",
        k2,
        "median chunk ms:",
        ch,
        "speedup:",
        k2 / ch,
    )


def main() raises:
    Python.add_to_path(_GOLDEN_DIR)
    var golden = Python.import_module("glm53_golden")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        var names: List[String] = [
            "T64_zero",
            "T256_zero",
            "T2048_zero",
            "T64",
            "T256",
            "T2048",
            "ragged",
        ]
        for name in names:
            if not _check(ctx, golden, name):
                all_ok = False
        _time(ctx, golden, "T2048")
    print("kda_chunk:", "PASS" if all_ok else "FAIL")
    if not all_ok:
        exit(1)
