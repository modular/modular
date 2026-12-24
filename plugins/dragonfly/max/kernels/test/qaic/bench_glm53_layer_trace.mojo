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
"""Stage trace of the GLM-5.3-Flash KDA decode layer kernel on eight SoCs.

Built with `-D GLM53_LAYER_STAMP=True` (see `layer_trace.mojo`; the default
build records nothing and only prints the launches' host wall time, the control
arm of the stamps' cost). Launches `glm53_kda_layer_kernel` (MoE feed-forward,
one token) on ranks 0 to 7 with the GLM-5.3-Flash TP8 device shapes (hidden
4096, 8 heads of 128, 288 MXFP4 experts of 256 rows, top 8, shared expert 256)
and random weights of those shapes, with the qshmem all-reduce live between
the ranks. Every thread stamps the end of each stage and barrier; after the
last launch this bench writes, into `TEST_UNDECLARED_OUTPUTS_DIR`,
`glm53_layer_r<rank>.slots.bin`, the rank's slot region (`GLM53_TRACE_BYTES`),
for `glm53_layer_mtrace` and the stage table.

Environment: `GLM53_TRACE_LAUNCHES` (launches; the last is traced, the earlier
ones warm the kernel; default 6).
"""

from std.builtin.sort import sort
from std.math import sqrt
from std.memory import bitcast
from std.os import getenv
from std.python import Python, PythonObject
from std.time import perf_counter_ns
from std.utils import StaticTuple

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.glm53.kda_layer import (
    KdaLayerScratch,
    glm53_kda_layer_kernel,
)
from builtin_kernels.qaic.glm53.layer_common import enqueue_layer
from builtin_kernels.qaic.glm53.layer_trace import (
    GLM53_LAYER_STAMP,
    GLM53_TRACE_BYTES,
    GLM53_TRACE_SLOT_WORDS,
    GLM53_TRACE_SLOTS,
)
from builtin_kernels.qaic.glm53.moe_decode import glm53_moe_rows_per_pass
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from glm53_layer_mtrace import read_slots, write_layer_mtrace

comptime _GOLDEN_DIR = "plugins/dragonfly/max/kernels/test/qaic"
comptime NUM_RANKS: Int = 8
comptime HIDDEN = 4096
comptime HEADS = 8
comptime HEAD_DIM = 128
comptime QKV = HEADS * HEAD_DIM
comptime EXPERTS = 288
comptime TOP_K = 8
comptime SHARED_DIM = 256
comptime MOE_DIM = 256
comptime NPTR = 35
comptime ARENA = 2
"""Index of the arena among the kernel's pointer arguments."""

comptime _Ptrs = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], NPTR]


def _normal(
    np: PythonObject, seed: Int, std: Float64, *shape: Int
) raises -> PythonObject:
    var dims = Python.list()
    for d in shape:
        dims.append(d)
    var rng = np.random.default_rng(seed)
    return (rng.standard_normal(dims) * std).astype("float16")


def _inputs(np: PythonObject, moe: PythonObject) raises -> List[PythonObject]:
    """The kernel's pointer arguments as host arrays, in kernel order; the
    arena's slot is a placeholder."""
    var weights = moe.make_case(1, 7)
    var f32 = "float32"
    var ones16 = np.ones(Python.list(HIDDEN)).astype("float16")
    var ones32 = np.ones(Python.list(HEAD_DIM)).astype(f32)
    var a = List[PythonObject]()
    a.append(
        (
            np.random.default_rng(1).standard_normal(Python.list(1, 4, HIDDEN))
        ).astype("float16")
    )  # streams
    a.append(np.zeros(Python.list(1, 4, HIDDEN)).astype("float16"))  # out
    a.append(np.zeros(Python.list(1)).astype("float16"))  # arena
    for site in range(2):
        a.append(_normal(np, 10 + site, 0.02, 24, 4 * HIDDEN))  # fn
        a.append(_normal(np, 12 + site, 0.1, 24).astype(f32))  # base
        a.append(np.full(Python.list(3), 0.1).astype(f32))  # scale
        a.append(ones16)  # gamma
        if site == 0:
            a.append(_normal(np, 20, 0.02, QKV, HIDDEN))  # q
            a.append(_normal(np, 21, 0.02, QKV, HIDDEN))  # k
            a.append(_normal(np, 22, 0.02, QKV, HIDDEN))  # v
            a.append(_normal(np, 23, 0.02, HEAD_DIM, HIDDEN))  # f_a
            a.append(_normal(np, 24, 0.02, QKV, HEAD_DIM))  # f_b
            a.append(_normal(np, 25, 0.02, HEADS, HIDDEN))  # b
            a.append(_normal(np, 26, 0.02, HEAD_DIM, HIDDEN))  # g_a
            a.append(_normal(np, 27, 0.02, QKV, HEAD_DIM))  # g_b
            a.append(_normal(np, 28, 0.02, HIDDEN, QKV))  # o
            a.append(
                _normal(np, 29, 0.2, 3 * QKV, 4).astype(f32)
            )  # conv_weight
            a.append(np.ones(Python.list(HEADS)).astype(f32))  # decay_rate
            a.append(
                np.zeros(Python.list(HEADS, HEAD_DIM)).astype(f32)
            )  # dt_bias
            a.append(ones32)  # norm_weight
            a.append(
                np.zeros(Python.list(2, 3 * QKV, 3)).astype(f32)
            )  # conv_pool
            a.append(
                np.zeros(Python.list(2, HEADS, HEAD_DIM, HEAD_DIM)).astype(f32)
            )  # state_pool
            a.append(np.zeros(Python.list(1)).astype("uint32"))  # slot_idx
    a.append(weights["gate_weight"])
    a.append(weights["bias"])
    a.append(weights["shared_gate"])
    a.append(weights["shared_up"])
    a.append(weights["shared_down"])
    a.append(weights["experts_gate"])
    a.append(weights["experts_up"])
    a.append(weights["experts_down"])
    return a^


struct RankBuffers(Movable):
    """One rank's device buffers, kept alive for the launches."""

    var bufs: List[DeviceBuffer[DType.uint8]]
    var addrs: List[Int]

    def __init__(out self):
        self.bufs = List[DeviceBuffer[DType.uint8]]()
        self.addrs = List[Int]()

    def ptrs(self) -> _Ptrs:
        var p = _Ptrs()
        for i in range(NPTR):
            p[i] = Pointer[NoneType, MutUnsafeAnyOrigin](
                unsafe_from_address=self.addrs[i]
            )
        return p


def _upload(
    ctx: DeviceContext, array: PythonObject
) raises -> DeviceBuffer[DType.uint8]:
    var nbytes = Int(py=array.nbytes)
    var buffer = ctx.enqueue_create_buffer[DType.uint8](nbytes)
    ctx.enqueue_copy(
        buffer, array.ctypes.data.unsafe_get_as_pointer[DType.uint8]()
    )
    return buffer^


def _arena_bytes() -> Int:
    return (
        KdaLayerScratch(
            HIDDEN,
            QKV,
            HEADS,
            HEAD_DIM,
            EXPERTS,
            TOP_K,
            SHARED_DIM,
            MOE_DIM,
            True,
        ).total
        + GLM53_TRACE_BYTES
    )


def _launch_rank(
    ctx: DeviceContext, ptrs: _Ptrs, rank: Int, rows_per_pass: Int
) raises:
    comptime kernel = glm53_kda_layer_kernel[
        DRAGONFLY_NUM_CORES,
        True,
        TOP_K,
        Float32(10.0),
        Float32(2.5),
        20,
        Float32(1e-6),
        Float32(1e-5),
        Float32(1e-5),
    ]
    var ints = StaticTuple[Int, 10](
        HIDDEN,
        QKV,
        HEADS,
        HEAD_DIM,
        EXPERTS,
        SHARED_DIM,
        MOE_DIM,
        rows_per_pass,
        NUM_RANKS,
        Int(bitcast[DType.uint32](Float32(1.0 / sqrt(Float64(HEAD_DIM))))),
    )
    enqueue_layer[kernel, packed=True](
        ctx, ptrs, ints, UInt32(rank), UInt32(NUM_RANKS)
    )


def main() raises:
    var launches = Int(getenv("GLM53_TRACE_LAUNCHES", "12"))
    Python.add_to_path(_GOLDEN_DIR)
    var np = Python.import_module("numpy")
    var moe = Python.import_module("glm53_moe_golden")
    var host = _inputs(np, moe)

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var ctx4 = DeviceContext.qaic(4)
    var ctx5 = DeviceContext.qaic(5)
    var ctx6 = DeviceContext.qaic(6)
    var ctx7 = DeviceContext.qaic(7)
    var dev_ctxs = DeviceContextArray[NUM_RANKS, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3, ctx4, ctx5, ctx6, ctx7
    )
    var rows_per_pass = glm53_moe_rows_per_pass(
        DRAGONFLY_NUM_CORES, EXPERTS, TOP_K, HIDDEN, SHARED_DIM, MOE_DIM
    )

    var ranks = List[RankBuffers]()
    for r in range(NUM_RANKS):
        var rb = RankBuffers()
        for i in range(NPTR):
            if i == ARENA:
                rb.bufs.append(
                    dev_ctxs[r].enqueue_create_buffer[DType.uint8](
                        _arena_bytes()
                    )
                )
            else:
                rb.bufs.append(_upload(dev_ctxs[r], host[i]))
            rb.addrs.append(Int(rb.bufs[i].unsafe_ptr()))
        ranks.append(rb^)
    for r in range(NUM_RANKS):
        dev_ctxs[r].synchronize()

    @inline(.always)
    def launch[
        index: Int
    ]() raises {imm ranks, imm dev_ctxs, imm rows_per_pass}:
        _launch_rank(dev_ctxs[index], ranks[index].ptrs(), index, rows_per_pass)

    var spans = List[Float64]()
    var span_arena = List(length=_arena_bytes(), fill=UInt8(0))
    for i in range(launches):
        var t0 = perf_counter_ns()
        _launch_per_device[NUM_RANKS](launch, dev_ctxs, "layer")
        for r in range(NUM_RANKS):
            dev_ctxs[r].synchronize()
        print("WALL launch=", i, " ns=", perf_counter_ns() - t0, sep="")
        comptime if GLM53_LAYER_STAMP:
            # Rank 0's span from the UTIMER words of every slot header.
            dev_ctxs[0].enqueue_copy(span_arena, ranks[0].bufs[ARENA])
            dev_ctxs[0].synchronize()
            var slots = (
                span_arena.unsafe_ptr()
                .unsafe_offset(_arena_bytes() - GLM53_TRACE_BYTES)
                .unsafe_bitcast[UInt64]()
            )
            var first = UInt64.max
            var last = UInt64(0)
            for slot in range(GLM53_TRACE_SLOTS):
                first = min(
                    first,
                    slots.unsafe_offset(slot * GLM53_TRACE_SLOT_WORDS + 5)[],
                )
                last = max(
                    last,
                    slots.unsafe_offset(slot * GLM53_TRACE_SLOT_WORDS + 6)[],
                )
            var span_us = Float64(Int(last - first)) / 19.2
            spans.append(span_us)
            print("SPAN launch=", i, " rank0_us=", span_us, sep="")
    if len(spans) > 1:
        var sorted_spans = spans.copy()
        sort(sorted_spans)
        print(
            "SPAN median_us=",
            sorted_spans[len(sorted_spans) // 2],
            " min_us=",
            sorted_spans[0],
            sep="",
        )

    comptime if not GLM53_LAYER_STAMP:
        # The control arm: the unstamped kernel, host wall time only.
        return
    var outputs = getenv("TEST_UNDECLARED_OUTPUTS_DIR", ".")
    var arena_bytes = _arena_bytes()
    var host_arena = List(length=arena_bytes, fill=UInt8(0))
    for r in range(NUM_RANKS):
        dev_ctxs[r].enqueue_copy(host_arena, ranks[r].bufs[ARENA])
        dev_ctxs[r].synchronize()
        with open(String(outputs, "/glm53_layer_r", r, ".slots.bin"), "w") as f:
            f.write_all(
                Span(
                    unsafe_ptr=host_arena.unsafe_ptr().unsafe_offset(
                        arena_bytes - GLM53_TRACE_BYTES
                    ),
                    length=GLM53_TRACE_BYTES,
                )
            )
        var name = String("glm53_layer_r", r)
        var summary = write_layer_mtrace(
            read_slots(
                host_arena.unsafe_ptr()
                .unsafe_offset(arena_bytes - GLM53_TRACE_BYTES)
                .unsafe_bitcast[UInt64](),
                DRAGONFLY_NUM_CORES,
            ),
            name,
            DRAGONFLY_VTCM_BYTES,
            String(outputs, "/", name, ".plan.json"),
            String(outputs, "/", name, ".trace.bin"),
        )
        print(
            "TRACE",
            name,
            "kernel_us=",
            summary.span_us,
            "clock_hz=",
            summary.clock_hz,
            "events_dropped=",
            summary.events_dropped,
            sep=" ",
        )
    print(
        "TRACE written ranks=", NUM_RANKS, " bytes=", GLM53_TRACE_BYTES, sep=""
    )
