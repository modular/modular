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
"""`moe.glm53.router.matmul_f32`: the MoE router's fp32 logits, `x @ W^T`.

Target: AI100 (aic100); nothing here is aic100-specific beyond the thread
counts `qaic_max.target` supplies.

GLM-5.3-Flash computes its router logits in fp32: `glm5_next` builds the gate
as DeepSeek-V3.2's `DeepseekV3_2TopKRouter`, whose `FloatCastingLinear` casts
the hidden state and the stored gate weight to float32 and multiplies them,
`x.cast(f32) @ W.cast(f32).T`, with the weight in its stored `[num_experts,
hidden]` layout. This op is that product. The fp32 path of QAIC's `mo.matmul`
computes it too; this op differs in staging the whole weight slice at once
and storing its output by DMA. The product is:

```text
logits[t, e] = sum_k x[t, k] * W[e, k]      x [T, K], W [E, K], all fp32
```

Each NSP takes a contiguous slice of the experts (288 / 16 = 18 at GLM's
shape) and stages its weight rows in VTCM once, then walks the tokens in
tiles; within a tile the compute threads split the (token, expert) pairs. A
dot product runs on HVX in 32-lane fp32 vectors over K and ends in one
horizontal sum. Correctness first: no tuning, no timing taken.
"""

import extensibility
from extensibility import Input, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..softmax.reduce import reduce_add
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps
from .common import (
    DMA_THREAD,
    NUM_COMPUTE_THREADS,
    largest_power_of_two_within,
    split_range,
)

comptime _F32_BYTES: Int = 4

comptime _LANES: Int = HVX_VECTOR_SIZE // _F32_BYTES
"""fp32 lanes per HVX vector, the dot product's K step."""

comptime _GLM_HIDDEN: Int = 4096
"""GLM-5.3-Flash's hidden width, the router's K: the default width the token
tile is sized for."""


def _max_tile_tokens(tile_hidden: Int) -> Int:
    """Tokens staged per tile: as many fp32 rows of `tile_hidden` as fit a
    quarter of VTCM."""
    return largest_power_of_two_within(
        DRAGONFLY_VTCM_BYTES // 4, tile_hidden * _F32_BYTES
    )


@__llvm_metadata(`llvm.hexagon_hvx`)
def _router_tile(
    x_v: Pointer[Float32, MutUnsafeAnyOrigin],
    w_v: Pointer[Float32, MutUnsafeAnyOrigin],
    out_v: Pointer[Float32, MutUnsafeAnyOrigin],
    hidden: Int,
    width: Int,
    pair_begin: Int,
    pair_end: Int,
):
    """`out_v[t, j] = x_v[t] . w_v[j]` for the pairs `t * width + j` in
    `[pair_begin, pair_end)`, all operands in VTCM.

    HVX only: the attribute keeps this body out of the kernel, whose DMA
    thread holds no HVX context.
    """
    for pair in range(pair_begin, pair_end):
        var t = pair // width
        var j = pair - t * width
        var x_row = x_v.unsafe_offset(t * hidden)
        var w_row = w_v.unsafe_offset(j * hidden)
        var acc = SIMD[.float32, _LANES](0)
        for k in range(0, hidden, _LANES):
            acc += x_row.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](
                k
            ) * w_row.unsafe_load[width=_LANES, alignment=HVX_VECTOR_SIZE](k)
        out_v.unsafe_store(pair, reduce_add(acc)[0])


@inline(.never)
def router_matmul_f32_body[
    num_cores: Int, tile_hidden: Int = _GLM_HIDDEN
](
    x: Pointer[Float32, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    experts: Int,
):
    """One NSP's expert slice for every token; see the module docstring.
    `tile_hidden` is the model's hidden width, which sizes the token tile."""
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var expert_range = split_range(core, experts, num_cores)
    var e0 = expert_range[0]
    var width = expert_range[1] - e0
    if width <= 0:
        return
    var row_bytes = hidden * _F32_BYTES

    var vtcm = VTCMAllocator()
    var w_v = vtcm.alloc[Float32](width * hidden)
    var budget = vtcm.remaining() - 2 * HVX_VECTOR_SIZE
    comptime max_tile = _max_tile_tokens(tile_hidden)
    var tile = min(max_tile, budget // (row_bytes + width * _F32_BYTES))
    var x_v = vtcm.alloc[Float32](tile * hidden)
    var out_v = vtcm.alloc[Float32](tile * width)

    if tid == DMA_THREAD:
        _ = DMAOps.wait(
            DMAOps.submit_2d(
                tid,
                weight.unsafe_offset(e0 * hidden).unsafe_bitcast[UInt8](),
                w_v.unsafe_bitcast[UInt8](),
                UInt32(width),
                UInt32(row_bytes),
                UInt32(row_bytes),
                UInt32(row_bytes),
                0,
            )
        )

    var t0 = 0
    while t0 < tokens:
        var n = min(tile, tokens - t0)
        # The previous tile's output copy has finished on this same thread, so
        # `x_v` and `out_v` are free once the barrier below is passed.
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_2d(
                    tid,
                    x.unsafe_offset(t0 * hidden).unsafe_bitcast[UInt8](),
                    x_v.unsafe_bitcast[UInt8](),
                    UInt32(n),
                    UInt32(row_bytes),
                    UInt32(row_bytes),
                    UInt32(row_bytes),
                    0,
                )
            )
        sync_threads(tid)

        if is_compute:
            var mine = split_range(Int(tid), n * width, NUM_COMPUTE_THREADS)
            _router_tile(x_v, w_v, out_v, hidden, width, mine[0], mine[1])
        sync_threads(tid)

        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_2d(
                    tid,
                    out_v.unsafe_bitcast[UInt8](),
                    output.unsafe_offset(t0 * experts + e0).unsafe_bitcast[
                        UInt8
                    ](),
                    UInt32(n),
                    UInt32(width * _F32_BYTES),
                    UInt32(experts * _F32_BYTES),
                    UInt32(width * _F32_BYTES),
                    0,
                )
            )
        t0 += n


def router_matmul_f32_kernel[
    num_cores: Int, tile_hidden: Int = _GLM_HIDDEN
](
    x: Pointer[Float32, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    experts: Int,
):
    """Launches `router_matmul_f32_body`."""
    router_matmul_f32_body[num_cores, tile_hidden](
        x, weight, output, tokens, hidden, experts
    )


def router_matmul_f32[
    num_cores: Int = DRAGONFLY_NUM_CORES, tile_hidden: Int = _GLM_HIDDEN
](
    x: Pointer[Float32, MutUnsafeAnyOrigin],
    weight: Pointer[Float32, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    tokens: Int,
    hidden: Int,
    experts: Int,
    ctx: DeviceContext,
) raises:
    """Launches `router_matmul_f32_kernel` over `num_cores` NSPs.

    `hidden` must be a multiple of 32 (one fp32 HVX vector). `tile_hidden`
    sizes the token tile: the model's hidden width (6144 for GLM-5's 744B
    config).
    """
    if hidden <= 0 or hidden % _LANES != 0:
        raise Error(
            "router_matmul_f32: hidden must be a positive multiple of ",
            _LANES,
        )
    comptime func = router_matmul_f32_kernel[num_cores, tile_hidden]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        x,
        weight,
        output,
        tokens,
        hidden,
        experts,
    )


@extensibility.register("moe.glm53.router.matmul_f32", DRAGONFLY)
struct Glm53RouterMatmulF32:
    """The MoE router's logits in fp32: `logits = hidden_states @
    gate_weight^T`, as `FloatCastingLinear` computes them.

    Operands: `logits [T, E] f32` out; `hidden_states [T, K] f32` and
    `gate_weight [E, K] f32` (the gate's stored layout, not transposed). K
    must be a multiple of 32.
    """

    @staticmethod
    def execute(
        logits: Some[Output & Tensor],
        hidden_states: Some[Input & Tensor],
        gate_weight: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(hidden_states), TileTensorable)
        comptime assert conforms_to(type_of(gate_weight), TileTensorable)
        comptime assert conforms_to(type_of(logits), TileTensorable)
        comptime assert type_of(logits).dtype == .float32
        comptime assert type_of(hidden_states).dtype == .float32
        comptime assert type_of(gate_weight).dtype == .float32
        comptime assert type_of(logits).rank == 2
        comptime assert type_of(hidden_states).rank == 2
        comptime assert type_of(gate_weight).rank == 2
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "moe.glm53.router.matmul_f32: unsupported target ",
                ctx.target.device_kind_label(),
            )
        var tokens = Int(hidden_states.shape()[0].value())
        var hidden = Int(hidden_states.shape()[1].value())
        var experts = Int(gate_weight.shape()[0].value())
        if Int(gate_weight.shape()[1].value()) != hidden:
            raise Error(
                "moe.glm53.router.matmul_f32: gate_weight must be [E, K]"
            )
        if (
            Int(logits.shape()[0].value()) != tokens
            or Int(logits.shape()[1].value()) != experts
        ):
            raise Error("moe.glm53.router.matmul_f32: logits must be [T, E]")
        var hidden_states_ptr = (
            hidden_states.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var gate_weight_ptr = (
            gate_weight.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var logits_ptr = (
            logits.to_tile_tensor[.float32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        router_matmul_f32(
            hidden_states_ptr,
            gate_weight_ptr,
            logits_ptr,
            tokens,
            hidden,
            experts,
            ctx,
        )
