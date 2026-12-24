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
"""Device correctness for the dragonfly fused MoE FFN kernel (`ffn_mega_dispatch`).

The reference is the unfused chain's own kernels, not a CPU re-derivation:
`matmul.grouped.ragged`'s dispatch (gate_up, `b_form="transposed"`) ->
the in-house gated activation (`gelu_gate_up_prod`, the same `gelu_op` the
fused kernel uses) -> that dispatch again (down), checked against the
fused kernel's own `C` output.

Tolerance is `moe_dim * 0.001` in fp16, matching the fp16 grouped-matmul
tests; the max error is printed so a real drift is visible long before it
trips the bound.

The chain's activation kernel vectorizes over `moe_dim` in whole HVX
vectors with no tail, so the reference runs it at the 64-aligned width
`NCg` on a zero-padded copy of `gu` (`_reference_intermediate`); at
`moe_dim=176` the unpadded call leaves columns 128..175 unwritten.

The combine (`ffn_combine_dispatch`, phase B of the fused `moe.combine`
as its own launch) is held to a stricter gate: fed the chain's own down
outputs in expert-sorted order plus `restore_token_order` (the partials
layout of spec 7.5.7, option B'; the kernel gathers), its output must match
`moe.combine`'s kernel on the same rows unpermuted on the host bit for
bit, because absorbing the combine makes the FFN kernel apply the router
weights and the per-expert scale folded into them, which is a correctness
change and not a tolerance question. The one allowance is the reference's
own scalar tail at `hidden % 64 != 0`, held to one fp16 ulp
(`_combine_compare`); the production `hidden` has none.

The fused kernel with the combine absorbed (`ffn_mega_combine_dispatch`)
is held to the same bit gate against the level-1 path:
`ffn_mega_dispatch`'s expert-sorted output, unpermuted to token
order on the host and put through `moe.combine`'s kernel, must equal the
fused kernel's output element for element. Level 1 is validated against the
unfused chain above, so it is the reference here. The production shape is
launched 300 times through the same buffers for both the standalone combine
and the fused kernel: a store ring one deeper than the two used here fails
at launch 255 on this hardware, and only a launch count can see that class
of failure; the fused kernel adds the cross-core barrier as an outstanding
resource, which the same count covers.

A fused combine given more than one partials plane may split each expert
into `moe_dim` slices whose partial rows it then sums, which reorders the
fp32 summation. Those cases (`SLICES > 1`) are held to the FFN tolerance
`moe_dim * 0.001` against the same level-1 reference instead of the bit
gate, report how many elements moved, and keep the bit gate between the
permuted and the gathered loads, which split identically.

Expert parallelism (`run_ep_combine_case`, fp16 and MXFP6) leaves the
rows routed to experts a rank does not own unwritten, with a router weight
of 0, and reads a weight stack holding only the rank's experts. Both
combine paths must skip those terms: with the unowned rows NaN, the fused
and unfused outputs must equal the full-table run on the same masked
weights bit for bit.

Every shape's and mode's max error is collected and the test asserts once
at the end, so a single failure cannot hide the rest of the matrix.

Run with:
  ./bazelw test --config=local-ai100 --local_test_jobs=1 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_ffn_mega_moe.mojo.test
"""

from std.math import ceildiv, exp
from std.memory import bitcast
from std.testing import assert_true
from max.gpu.host import DeviceBuffer, DeviceContext, Dim

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.elemwise import gelu_gate_up_prod
from builtin_kernels.qaic.ffn_mega_moe import (
    FFN_HMX_STRIPS,
    FFN_NC2,
    FFNArena,
    ffn_combine_dispatch,
    ffn_gemv_arm_applies,
    ffn_gemv_combine_dispatch,
    ffn_mega_combine_dispatch,
    ffn_mega_dispatch,
    ffn_select_tile,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_activation import get_ffn_activation
from builtin_kernels.qaic.ffn_mega_moe.ffn_io import (
    FFN_A_LOAD_GATHER_BATCH,
    FFN_A_LOAD_GATHER_RING,
    FFN_DMA_TID,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_tile_config import FFN_MIN_NC2
from builtin_kernels.qaic.ffn_mega_moe.ffn_vector import (
    _COMBINE_ACC,
    _ffn_combine_token_rm,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_vtcm import (
    FFN_MAX_A_STAGES,
    FFN_MAX_BD_SLOTS,
    FFN_OFFSET0_PAD,
    FFNTileShape,
)
from builtin_kernels.qaic.moe_combine import combine_kernel
from builtin_kernels.qaic.grouped_matmul_ragged.grouped_matmul_ragged_kernel import (
    grouped_matmul_ragged_dispatch,
    _GROUPED_NUM_CORES,
    _GROUPED_SCHED_MC,
)
from builtin_kernels.qaic.mxfp6 import (
    compress_fp16_d32_weights_tensor_to_mxfp6,
    get_compressed_tensor_size,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.dma import DMAOps
from qaic_max.sync import sync_threads
from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    NPU_ALL_THREADS,
)
from qaic_max.qshim import (
    qshim_get_base_vtcm_addr,
    qshim_udma_wait,
)
from std.sys import size_of
from std.utils.numerics import isfinite, nan
from pre_pack_crouton_test_utils import (
    pre_pack_crouton_b_transposed_npu_kernel,
)

comptime FFN_MC_FALLBACK: Int = 512
comptime FFN_NC2_FALLBACK: Int = 512
comptime FFN_NCG_GEMMA4_TP4: Int = 192
comptime FFN_NCGU_GEMMA4_TP4: Int = 384
comptime FFN_KC1: Int = 704
comptime FFN_MC_SMALL: Int = 128
comptime FFN_MC_LARGE: Int = 768
comptime FFN_KC1_MXFP6: Int = 1408
comptime FFN_MC_MXFP6_LARGE: Int = 384


def _identity_epilogue[
    w: SIMDLength, ot: DType
](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
    return val


def _rand_fp16(mut rng: UInt32, scale: Float64) -> Float16:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return Float16((Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0) * scale)


def _grouped_transposed(
    ctx: DeviceContext,
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    B: Pointer[Float16, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    starts: Pointer[UInt32, MutUnsafeAnyOrigin],
    ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_total_experts: Int,
    K: Int,
    N: Int,
    total_tokens: Int,
) raises:
    """`C[T, N] = A[T, K] @ B[e, N, K]^T` per expert group through the
    production grouped-matmul dispatch, exactly as `GroupedMatmulRagged.
    execute` drives it for `b_form="transposed"`."""
    grouped_matmul_ragged_dispatch[
        DType.float16,
        sched_mc=_GROUPED_SCHED_MC,
        num_cores=_GROUPED_NUM_CORES,
        b_form="transposed",
    ](
        ctx,
        A,
        B,
        C,
        starts,
        ids,
        num_total_experts,
        K,
        N,
        _identity_epilogue,
    )
    ctx.synchronize()


def _max_abs_err(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
) -> Float32:
    var max_err: Float32 = 0.0
    for i in range(n):
        var d = abs(
            Float32(got.unsafe_offset(i)[]) - Float32(want.unsafe_offset(i)[])
        )
        if d > max_err:
            max_err = d
    return max_err


@fieldwise_init
struct _StageResult(Copyable, Movable):
    """One shape's max error in one mode against its bound. `bits_differ`
    is the count of output elements failing the combine's bit-level gate
    (`_combine_compare`); the tolerance stages leave it 0 and the combine
    stage requires it to be 0 (a `NaN` never compares under a tolerance, so
    the abs-error bound alone cannot see a `NaN` mismatch)."""

    var label: String
    var stage: String
    var max_err: Float32
    var tol: Float32
    var bits_differ: Int

    def passed(self) -> Bool:
        return self.max_err <= self.tol and self.bits_differ == 0


def _report(r: _StageResult):
    print(
        r.label,
        "[" + r.stage + "] ->",
        "PASS" if r.passed() else "FAIL",
        "(max_err:",
        r.max_err,
        "tol:",
        r.tol,
        "bits_differ:",
        r.bits_differ,
        ")",
    )


def _count_bit_mismatches(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float16, MutUnsafeAnyOrigin],
    n: Int,
) -> Int:
    var count = 0
    for i in range(n):
        if bitcast[.uint16, 1](got.unsafe_offset(i)[]) != bitcast[.uint16, 1](
            want.unsafe_offset(i)[]
        ):
            count += 1
    return count


def _check_gather_arms[
    TOP_K: Int,
    B_MXFP6: Bool = False,
](
    ctx: DeviceContext,
    x: Pointer[Float16, MutUnsafeAnyOrigin],
    w_gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    w_down: Pointer[Float16, MutUnsafeAnyOrigin],
    mut out_dev: DeviceBuffer[.float16],
    out_h: Pointer[Float16, MutUnsafeAnyOrigin],
    permuted_out_h: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float16, MutUnsafeAnyOrigin],
    starts: Pointer[UInt32, MutUnsafeAnyOrigin],
    eids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_w: Pointer[Float16, MutUnsafeAnyOrigin],
    token_expert_order: Pointer[UInt32, MutUnsafeAnyOrigin],
    num_slots: Int,
    hidden: Int,
    moe_dim: Int,
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    num_tokens: Int,
    NC1: Int,
    launches: Int,
    label: String,
    mut results: List[_StageResult],
    slices: Int = 1,
) raises:
    """Checks both gathered A loads, reading the un-permuted `x` through
    `token_expert_order`, against the permuted load's own output. The gather
    only moves the same bytes into the same VTCM rows, so the gate is bit
    equality over every element, at the first and the last of `launches`.
    `partials` holds `slices` planes."""
    var x_elems = num_tokens * hidden
    comptime for mode_idx in range(2):
        comptime A_LOAD = (
            FFN_A_LOAD_GATHER_RING if mode_idx == 0 else FFN_A_LOAD_GATHER_BATCH
        )
        var stage = String("GATHER_RING" if mode_idx == 0 else "GATHER_BATCH")
        for i in range(x_elems):
            out_h.unsafe_offset(i)[] = Float16(0.0)
        ctx.enqueue_copy(out_dev, out_h)
        ctx.synchronize()
        for launch in range(launches):
            ffn_mega_combine_dispatch[
                TOP_K=TOP_K,
                loss_scale_recip=1,
                B_MXFP6=B_MXFP6,
                A_LOAD=A_LOAD,
            ](
                ctx,
                x,
                w_gate_up,
                w_down,
                out_dev.unsafe_ptr().as_unsafe_any_origin(),
                partials,
                starts,
                eids,
                restore,
                router_w,
                token_expert_order,
                num_slots,
                hidden,
                moe_dim,
                MC,
                KC1,
                NC2,
                NCg,
                NCgu,
                num_tokens,
                slices * num_tokens * TOP_K,
                -1,
                NC1,
            )
            ctx.synchronize()
            if launch == 0 or launch == launches - 1:
                ctx.enqueue_copy(out_h, out_dev)
                ctx.synchronize()
                results.append(
                    _StageResult(
                        label.copy(),
                        stage + " x" + String(launch + 1),
                        _max_abs_err(out_h, permuted_out_h, x_elems),
                        0.0,
                        _count_bit_mismatches(out_h, permuted_out_h, x_elems),
                    )
                )
                _report(results[len(results) - 1])


def _fp16_ulp(x: Float16) -> Float32:
    """Distance from `|x|` to the next fp16 above it."""
    var bits = bitcast[.uint16, 1](abs(x))
    var up = bitcast[.float16, 1](bits + 1)
    return Float32(up) - Float32(abs(x))


def _combine_compare(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float16, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
    mut bits_differ: Int,
    mut max_err: Float32,
    mut tol: Float32,
):
    """The combine's gate against `moe.combine`'s output.

    `CombineRow.combine` runs whole 64-wide HVX blocks and finishes the
    `hidden % 64` tail columns with scalar fp32, whose IEEE multiply and add
    round differently in the last place from HVX's vector fp32 arithmetic.
    The crouton combine vectorizes every column, so it can match only one of
    the two: columns below `hidden // 64 * 64` must match to the bit
    (`bits_differ` counts every one that does not), tail columns are held to
    one fp16 ulp of the reference value (`tol` is the widest such ulp, 0 when
    there is no tail) and counted in `bits_differ` past that. `max_err` is
    over every column. The production `hidden = 2816` has no tail.
    """
    var vec_cols = hidden // 64 * 64
    bits_differ = 0
    max_err = 0.0
    tol = 0.0
    var shown = 0
    for t in range(num_tokens):
        for c in range(hidden):
            var i = t * hidden + c
            var g = got.unsafe_offset(i)[]
            var w = want.unsafe_offset(i)[]
            var d = abs(Float32(g) - Float32(w))
            if d > max_err:
                max_err = d
            var bad: Bool
            if c < vec_cols:
                bad = bitcast[.uint16, 1](g) != bitcast[.uint16, 1](w)
            else:
                var ulp = _fp16_ulp(w)
                if ulp > tol:
                    tol = ulp
                bad = d > ulp
            if bad:
                bits_differ += 1
                if shown < 4:
                    print(
                        "  mismatch at token",
                        t,
                        "col",
                        c,
                        "got",
                        Float32(g),
                        "want",
                        Float32(w),
                    )
                    shown += 1


def _expected_slices(
    routed_rows: Int, planes: Int, moe_dim: Int, granule: Int
) -> Int:
    """The slice count `ffn_mega_combine_dispatch` picks for `routed_rows`
    on this target's cores: `num_cores // routed_rows`, capped by the
    partials planes and the slice granules, rounded down to a power of
    two."""
    var n = min(
        max(1, DRAGONFLY_NUM_CORES // routed_rows),
        planes,
        ceildiv(moe_dim, granule),
    )
    var s = 1
    while 2 * s <= n:
        s *= 2
    return s


def _split_gate(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float16, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
    moe_dim: Int,
    slices: Int,
    label: String,
    stage: String,
) -> _StageResult:
    """The split fused combine against the unsplit reference: max abs error
    within `moe_dim * 0.001`, every element finite. Prints how many elements
    differ in any bit, which is how a run shows the split really ran."""
    var n = num_tokens * hidden
    print(
        "  ",
        label,
        "[" + stage + "] slices:",
        slices,
        "elements differing from the unsplit kernel:",
        _count_bit_mismatches(got, want, n),
        "of",
        n,
    )
    return _StageResult(
        label.copy(),
        stage,
        _max_abs_err(got, want, n),
        Float32(moe_dim) * 0.001,
        _count_non_finite(got, num_tokens, hidden),
    )


def _reference_intermediate(
    ctx: DeviceContext,
    gu_dev: DeviceBuffer[.float16],
    mid_dev: DeviceBuffer[.float16],
    total_tokens: Int,
    moe_dim: Int,
    ncg: Int,
) raises:
    """`mid = gelu(gate) * up` from the chain's `gu` `[T, 2*moe_dim]` through
    `gelu_gate_up_prod`, at the padded width.

    `_gelu_gate_up_prod_row` covers `K // 64` whole HVX vectors and no tail,
    so at `moe_dim % 64 != 0` it leaves the last columns of every row
    unwritten. The re-layout puts gate and up at row stride `2 * ncg` with
    zeros in the pad, runs the kernel at `K = ncg`, and takes the real
    `moe_dim` columns back into `mid_dev`. At `moe_dim == ncg` it is the
    identity.
    """
    var gu_elems = total_tokens * 2 * moe_dim
    var gu_pad_elems = total_tokens * 2 * ncg
    var mid_pad_elems = total_tokens * ncg
    var mid_elems = total_tokens * moe_dim
    var gu_h = List(length=gu_elems, fill=Float16(0))
    var gu_pad_h = List(length=gu_pad_elems, fill=Float16(0))
    var mid_pad_h = List(length=mid_pad_elems, fill=Float16(0))
    var mid_h = List(length=mid_elems, fill=Float16(0))
    ctx.enqueue_copy(gu_h, gu_dev)
    ctx.synchronize()
    for t in range(total_tokens):
        var src = t * 2 * moe_dim
        var dst = t * 2 * ncg
        for c in range(moe_dim):
            gu_pad_h[dst + c] = gu_h[src + c]
            gu_pad_h[dst + ncg + c] = gu_h[src + moe_dim + c]

    var gu_pad_dev = ctx.enqueue_create_buffer[.float16](gu_pad_elems)
    var mid_pad_dev = ctx.enqueue_create_buffer[.float16](mid_pad_elems)
    ctx.enqueue_copy(gu_pad_dev, gu_pad_h)
    ctx.synchronize()
    gelu_gate_up_prod[num_cores=DRAGONFLY_NUM_CORES, gelu_scale=1.0](
        mid_pad_dev.unsafe_ptr().as_unsafe_any_origin(),
        gu_pad_dev.unsafe_ptr().as_unsafe_any_origin(),
        total_tokens,
        ncg,
        ctx,
    )
    ctx.synchronize()
    ctx.enqueue_copy(mid_pad_h, mid_pad_dev)
    ctx.synchronize()
    for t in range(total_tokens):
        for c in range(moe_dim):
            mid_h[t * moe_dim + c] = mid_pad_h[t * ncg + c]
    ctx.enqueue_copy(mid_dev, mid_h)
    ctx.synchronize()
    # The kernel reaches the device buffers through pointers that don't keep
    # them alive, and the host lists' last use is an async copy; keep them all
    # alive past the sync.
    _ = gu_pad_dev^
    _ = mid_pad_dev^
    _ = gu_pad_h^
    _ = mid_h^


def _reference_intermediate_silu(
    ctx: DeviceContext,
    gu_dev: DeviceBuffer[.float16],
    mid_dev: DeviceBuffer[.float16],
    total_tokens: Int,
    moe_dim: Int,
    oai: Bool = False,
) raises:
    """`mid = silu(gate) * up`, or swigluoai with `oai`, in fp32 on the host
    from the chain's `gu`; the chain has neither kernel."""
    var gu_h = List(length=total_tokens * 2 * moe_dim, fill=Float16(0))
    var mid_h = List(length=total_tokens * moe_dim, fill=Float16(0))
    ctx.enqueue_copy(gu_h, gu_dev)
    ctx.synchronize()
    for t in range(total_tokens):
        for c in range(moe_dim):
            var g = Float64(gu_h[t * 2 * moe_dim + c])
            var u = Float64(gu_h[t * 2 * moe_dim + moe_dim + c])
            var want = g / (1.0 + exp(-g)) * u
            if oai:
                var gc = min(g, 7.0)
                var uc = min(max(u, -7.0), 7.0)
                want = gc / (1.0 + exp(-1.702 * gc)) * (uc + 1.0)
            mid_h[t * moe_dim + c] = Float16(want)
    ctx.enqueue_copy(mid_dev, mid_h)
    ctx.synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = mid_h^


def run_ffn_case[
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    HMX_STRIPS: Int = min(FFN_HMX_STRIPS, MC // 32),
    NC1: Int = -1,
    NUM_CORES: Int = DRAGONFLY_NUM_CORES,
    SILU: Bool = False,
    OAI: Bool = False,
](
    hidden: Int,
    moe_dim: Int,
    M_per_slot: List[Int],
    expert_id_list: List[Int],
    label: String,
    mut results: List[_StageResult],
) raises:
    """One routing table through the chain and through the fused kernel,
    appending the kernel's max error to `results`. `M_per_slot[e]` is slot
    `e`'s token count (0 = inactive, id -1)."""
    var num_total_experts = len(M_per_slot)
    var total_tokens = 0
    var num_weight_experts = 0
    for e in range(num_total_experts):
        total_tokens += M_per_slot[e]
        if expert_id_list[e] >= num_weight_experts:
            num_weight_experts = expert_id_list[e] + 1

    var starts_h = List(length=num_total_experts + 1, fill=UInt32(0))
    var eids_h = List(length=num_total_experts, fill=Int32(0))
    starts_h[0] = UInt32(0)
    for e in range(num_total_experts):
        starts_h[e + 1] = starts_h[e] + UInt32(M_per_slot[e])
        eids_h[e] = Int32(expert_id_list[e])

    var a_elems = total_tokens * hidden
    var gu_elems = num_weight_experts * 2 * moe_dim * hidden
    var dn_elems = num_weight_experts * hidden * moe_dim
    var mid_elems = total_tokens * moe_dim
    var A_h = List(length=a_elems, fill=Float16(0))
    var Wgu_h = List(length=gu_elems, fill=Float16(0))
    var Wdn_h = List(length=dn_elems, fill=Float16(0))
    var c_ref_h = List(length=a_elems, fill=Float16(0))
    var out_c_h = List(length=a_elems, fill=Float16(0))

    var rng = UInt32(0xC0FFEE11)
    for i in range(a_elems):
        A_h[i] = _rand_fp16(rng, 0.5)
    for i in range(gu_elems):
        Wgu_h[i] = _rand_fp16(rng, 0.05)
    for i in range(dn_elems):
        Wdn_h[i] = _rand_fp16(rng, 0.05)

    # Silu tolerance is 5e-6 per `moe_dim`: the gelu kernel misses the silu
    # reference by 15e-6 per `moe_dim`, the silu kernel by 0.13e-6.
    var tol_c = Float32(moe_dim) * Float32(0.000005 if SILU or OAI else 0.001)
    var err_fused: Float32 = 0.0

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var Wgu_dev = ctx.enqueue_create_buffer[.float16](gu_elems)
        var Wdn_dev = ctx.enqueue_create_buffer[.float16](dn_elems)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](
            num_total_experts + 1
        )
        var eids_dev = ctx.enqueue_create_buffer[.int32](num_total_experts)
        var gu_dev = ctx.enqueue_create_buffer[.float16](
            total_tokens * 2 * moe_dim
        )
        var mid_dev = ctx.enqueue_create_buffer[.float16](mid_elems)
        var c_ref_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var out_c_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(Wgu_dev, Wgu_h)
        ctx.enqueue_copy(Wdn_dev, Wdn_h)
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_dev, eids_h)
        ctx.enqueue_copy(out_c_dev, out_c_h)
        ctx.synchronize()

        var A_p = A_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wgu_p = Wgu_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wdn_p = Wdn_dev.unsafe_ptr().as_unsafe_any_origin()
        var starts_p = starts_dev.unsafe_ptr().as_unsafe_any_origin()
        var eids_p = eids_dev.unsafe_ptr().as_unsafe_any_origin()
        var gu_p = gu_dev.unsafe_ptr().as_unsafe_any_origin()
        var mid_p = mid_dev.unsafe_ptr().as_unsafe_any_origin()
        var c_ref_p = c_ref_dev.unsafe_ptr().as_unsafe_any_origin()
        var out_c_p = out_c_dev.unsafe_ptr().as_unsafe_any_origin()

        # The unfused chain.
        _grouped_transposed(
            ctx,
            A_p,
            Wgu_p,
            gu_p,
            starts_p,
            eids_p,
            num_total_experts,
            hidden,
            2 * moe_dim,
            total_tokens,
        )
        comptime if SILU or OAI:
            _reference_intermediate_silu(
                ctx, gu_dev, mid_dev, total_tokens, moe_dim, OAI
            )
        else:
            _reference_intermediate(
                ctx, gu_dev, mid_dev, total_tokens, moe_dim, NCg
            )
        _grouped_transposed(
            ctx,
            mid_p,
            Wdn_p,
            c_ref_p,
            starts_p,
            eids_p,
            num_total_experts,
            moe_dim,
            hidden,
            total_tokens,
        )
        ctx.enqueue_copy(c_ref_h, c_ref_dev)
        ctx.synchronize()

        ffn_mega_dispatch[
            loss_scale_recip=1,
            num_cores=NUM_CORES,
            act=get_ffn_activation[
                "swigluoai" if OAI else "silu" if SILU else "gelu_tanh",
                Float32(1.702 if OAI else 0.0),
                Float32(7.0 if OAI else 0.0),
            ],
        ](
            ctx,
            A_p,
            Wgu_p,
            Wdn_p,
            out_c_p,
            starts_p,
            eids_p,
            num_total_experts,
            hidden,
            moe_dim,
            total_tokens,
            MC,
            KC1,
            NC2,
            NCg,
            NCgu,
            HMX_STRIPS,
            NC1,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_c_h, out_c_dev)
        ctx.synchronize()
        err_fused = _max_abs_err(
            out_c_h.unsafe_ptr(),
            c_ref_h.unsafe_ptr(),
            a_elems,
        )
        results.append(_StageResult(label.copy(), "FUSED", err_fused, tol_c, 0))
        _report(results[len(results) - 1])

        _ = A_dev^
        _ = Wgu_dev^
        _ = Wdn_dev^
        _ = starts_dev^
        _ = eids_dev^
        _ = gu_dev^
        _ = mid_dev^
        _ = c_ref_dev^
        _ = out_c_dev^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_h^
    _ = Wgu_h^
    _ = Wdn_h^
    _ = starts_h^
    _ = eids_h^


# ===----------------------------------------------------------------------=== #
# MXFP6 arm (Phase A): fixture packer + correctness harness
# ===----------------------------------------------------------------------=== #


def _build_mxfp6_fixed_grid[
    N: Int,
    K: Int,
](
    ctx: DeviceContext,
    B_raw_h: Pointer[Float16, MutUnsafeAnyOrigin],
    num_units: Int,
    num_cores: Int,
) raises -> DeviceBuffer[.float16]:
    """Packs `num_units` independent `[N, K]` raw fp16 weights into the real
    Gemma4-checkpoint MXFP6 fixed grid `_dma_b`'s `b_mxfp6_fixed_grid`
    branch decodes: `ceildiv(N, 32)` row-tiles, each the WHOLE `K` span
    chunked every 128 elements. Adapted verbatim from
    `test_grouped_matmul_ragged_mxfp6.mojo`'s own `build_mxfp6_grouped_b`
    (same packing, `N`/`K` comptime as that function requires), generalized
    over `N`/`K` so this file can reuse it for both `w_gate_up`
    (`N = 2 * leg`) and `w_down` (`N = hidden, K = moe_dim`) at their own
    real shapes -- no new MXFP6 packing math, the same primitives.
    """
    comptime HMX_TILE: Int = 32
    comptime num_row_tiles = ceildiv(N, HMX_TILE)
    var tile_bytes = get_compressed_tensor_size(1, HMX_TILE, K)
    var per_unit_bytes = num_row_tiles * tile_bytes
    var per_unit_elems = per_unit_bytes // size_of[Float16]()

    var raw_stride = N * K
    var B_raw_dev = ctx.enqueue_create_buffer[.float16](num_units * raw_stride)
    ctx.enqueue_copy(B_raw_dev, B_raw_h)
    ctx.synchronize()

    var crouton_stride = num_row_tiles * K * HMX_TILE
    var B_crouton_dev = ctx.enqueue_create_buffer[.float16](
        num_units * crouton_stride
    )
    var b_raw_ptr = B_raw_dev.unsafe_ptr().as_unsafe_any_origin()
    var b_crouton_ptr = B_crouton_dev.unsafe_ptr().as_unsafe_any_origin()
    var N_i = Int32(N)
    var K_i = Int32(K)
    var kc_i = Int32(K)
    var nc_i = Int32(HMX_TILE)
    var num_cores_i = Int32(num_cores)
    var num_u = num_units

    @__allow_legacy_any_origin_fields
    def pack_kernel() {
        var b_raw_ptr,
        var b_crouton_ptr,
        var num_u,
        var raw_stride,
        var crouton_stride,
        var N_i,
        var K_i,
        var kc_i,
        var nc_i,
        var num_cores_i,
    }:
        for e in range(num_u):
            pre_pack_crouton_b_transposed_npu_kernel[.float16](
                b_raw_ptr.unsafe_offset(e * raw_stride),
                b_crouton_ptr.unsafe_offset(e * crouton_stride),
                N_i,
                K_i,
                kc_i,
                nc_i,
                num_cores_i,
            )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(pack_kernel)](),
        pack_kernel,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()

    var B_crouton_h = List(length=num_units * crouton_stride, fill=Float16(0))
    ctx.enqueue_copy(B_crouton_h, B_crouton_dev)
    ctx.synchronize()

    comptime num_scales_per_k_d32 = HMX_TILE * ceildiv(K, HMX_TILE)
    var B_mxfp6_h = List(length=num_units * per_unit_bytes, fill=UInt8(0))
    for e in range(num_units):
        for t in range(num_row_tiles):
            compress_fp16_d32_weights_tensor_to_mxfp6[
                1, 1, K * HMX_TILE, num_scales_per_k_d32
            ](
                B_mxfp6_h.unsafe_ptr().unsafe_offset(
                    e * per_unit_bytes + t * tile_bytes
                ),
                B_crouton_h.unsafe_ptr()
                .unsafe_offset(e * crouton_stride + t * K * HMX_TILE)
                .unsafe_bitcast[Float16](),
            )

    var B_mxfp6_dev = ctx.enqueue_create_buffer[.float16](
        num_units * per_unit_elems
    )
    ctx.enqueue_copy(
        B_mxfp6_dev, B_mxfp6_h.unsafe_ptr().unsafe_bitcast[Float16]()
    )
    ctx.synchronize()

    # The pack kernel reaches the device buffers through pointers that don't
    # keep them alive, and the host list's last use is an async copy; keep
    # them all alive past the sync.
    _ = B_mxfp6_h^
    _ = B_raw_dev^
    _ = B_crouton_dev^
    return B_mxfp6_dev^


def run_ffn_case_mxfp6[
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    hidden: Int,
    moe_dim: Int,
    SILU: Bool = False,
](
    M_per_slot: List[Int],
    expert_id_list: List[Int],
    label: String,
    mut results: List[_StageResult],
) raises:
    """MXFP6 counterpart of `run_ffn_case`: the reference is still the exact
    fp16 unfused chain (same as `run_ffn_case`'s own reference) -- this
    checks the fused MXFP6 kernel arm recovers the fp16 answer within an
    E2M3-quantization-plus-fp16-rounding tolerance, not that MXFP6 and fp16
    are bit-identical (they cannot be).

    `w_gate_up`'s real checkpoint convention pads gate and up EACH
    independently to `leg = round32(moe_dim, 32)` rows before concatenating
    (`FFNMegaMoEMxfp6Op`'s own docstring, `registrations.mojo`) -- the pad
    rows here are filled with real random noise, not an exact `0.0` (an
    all-zero D32 block has no well-defined MXFP6 scale and faults real
    hardware on decode -- see the fill loop's own comment). Their value
    never reaches the real output regardless (`_ffn_activation_gu_crouton`
    only ever reads `Ggu`'s real gate/up columns). `w_down` has no leg split
    (`K = moe_dim`, real/unpadded); its own chunk(128)-tail padding is the
    packer's already-tested ragged-K path (`test_grouped_matmul_ragged_
    mxfp6.mojo`'s own Bug 3 fix).

    Tolerance: real device measurement (Gemma4 TP4 shape, 8 active experts)
    puts the actual max error at ~0.0094 -- comfortably inside fp16's own
    ulp noise floor at these magnitudes, let alone a real E2M3 quantization
    term. This bound (`hidden * 0.02 + moe_dim * 0.02` ~= 59.8) is
    deliberately far looser than that single measurement to avoid every
    future shape/routing-table variation needing its own hand-tuned figure;
    tighten per-shape once more real measurements accumulate, per this
    file's own "measured, not assumed" discipline.
    """
    comptime leg: Int = (moe_dim + 31) // 32 * 32
    var num_total_experts = len(M_per_slot)
    var total_tokens = 0
    var num_weight_experts = 0
    for e in range(num_total_experts):
        total_tokens += M_per_slot[e]
        if expert_id_list[e] >= num_weight_experts:
            num_weight_experts = expert_id_list[e] + 1

    var starts_h = List(length=num_total_experts + 1, fill=UInt32(0))
    var eids_h = List(length=num_total_experts, fill=Int32(0))
    starts_h[0] = UInt32(0)
    for e in range(num_total_experts):
        starts_h[e + 1] = starts_h[e] + UInt32(M_per_slot[e])
        eids_h[e] = Int32(expert_id_list[e])

    var a_elems = total_tokens * hidden
    # Leg-padded gate+up raw source (packed as-is): `[E, 2*leg, hidden]`.
    var gu_pad_elems = num_weight_experts * 2 * leg * hidden
    # Tight gate+up (the exact-fp16 reference's own operand shape).
    var gu_tight_elems = num_weight_experts * 2 * moe_dim * hidden
    var dn_elems = num_weight_experts * hidden * moe_dim
    var mid_elems = total_tokens * moe_dim
    var A_h = List(length=a_elems, fill=Float16(0))
    var Wgu_pad_h = List(length=gu_pad_elems, fill=Float16(0))
    var Wgu_tight_h = List(length=gu_tight_elems, fill=Float16(0))
    var Wdn_h = List(length=dn_elems, fill=Float16(0))
    var c_ref_h = List(length=a_elems, fill=Float16(0))
    var out_c_h = List(length=a_elems, fill=Float16(0))
    var remap_h = List(length=a_elems, fill=Float16(0))

    var rng = UInt32(0xC0FFEE22)
    for i in range(a_elems):
        A_h[i] = _rand_fp16(rng, 0.5)
    # Real random noise, not an exact `0.0`: an all-zero 32-row D32 block
    # has no well-defined MXFP6 scale (the compressor's max-abs-based scale
    # pick degenerates), which faults the real device on decode ("MXFP6
    # block scale outside the range the folded grid factor covers" -- the
    # same class of issue `ffn-mega-d29`'s own memory documents for an
    # arbitrary-bit-pattern fill). These `[moe_dim, leg)`/`[leg + moe_dim,
    # 2 * leg)` rows are pure padding either way -- their VALUE never
    # reaches the real output: `_ffn_activation_gu_crouton` only ever reads
    # `Ggu`'s `[0, moe_dim)`/`[leg, leg + moe_dim)` columns (see
    # `_ffn_zero_fill_gu_gap`'s own docstring for the same row-gap layout),
    # and stage 3's own `NCg` K-pad correctness rests on `w_down`'s already-
    # tested ragged-K-tail decode (`test_grouped_matmul_ragged_mxfp6.mojo`'s
    # Bug 3 fix), not on this gate/up leg pad being zero.
    for i in range(gu_pad_elems):
        Wgu_pad_h[i] = _rand_fp16(rng, 0.05)
    for e in range(num_weight_experts):
        for r in range(moe_dim):
            for c in range(hidden):
                var v = _rand_fp16(rng, 0.05)
                Wgu_pad_h[e * 2 * leg * hidden + r * hidden + c] = v
                Wgu_tight_h[e * 2 * moe_dim * hidden + r * hidden + c] = v
        for r in range(moe_dim):
            for c in range(hidden):
                var v = _rand_fp16(rng, 0.05)
                Wgu_pad_h[e * 2 * leg * hidden + (leg + r) * hidden + c] = v
                Wgu_tight_h[
                    e * 2 * moe_dim * hidden + (moe_dim + r) * hidden + c
                ] = v
    for i in range(dn_elems):
        Wdn_h[i] = _rand_fp16(rng, 0.05)

    # E2M3 (6-bit mantissa-3) quantization noise on top of fp16 rounding,
    # through two chained quantized matmuls -- generous and unmeasured, see
    # this function's own docstring.
    var tol_c = Float32(hidden) * 0.02 + Float32(moe_dim) * 0.02
    # Silu is held to 0.02: the gelu kernel misses its reference by 0.034,
    # the silu kernel by 0.009.
    comptime if SILU:
        tol_c = Float32(0.02)
    var err_fused: Float32 = 0.0

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var Wgu_tight_dev = ctx.enqueue_create_buffer[.float16](gu_tight_elems)
        var Wdn_dev = ctx.enqueue_create_buffer[.float16](dn_elems)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](
            num_total_experts + 1
        )
        var eids_dev = ctx.enqueue_create_buffer[.int32](num_total_experts)
        var gu_dev = ctx.enqueue_create_buffer[.float16](
            total_tokens * 2 * moe_dim
        )
        var mid_dev = ctx.enqueue_create_buffer[.float16](mid_elems)
        var c_ref_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var out_c_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(Wgu_tight_dev, Wgu_tight_h)
        ctx.enqueue_copy(Wdn_dev, Wdn_h)
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_dev, eids_h)
        ctx.enqueue_copy(out_c_dev, out_c_h)
        ctx.synchronize()

        var A_p = A_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wgu_tight_p = Wgu_tight_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wdn_p = Wdn_dev.unsafe_ptr().as_unsafe_any_origin()
        var starts_p = starts_dev.unsafe_ptr().as_unsafe_any_origin()
        var eids_p = eids_dev.unsafe_ptr().as_unsafe_any_origin()
        var gu_p = gu_dev.unsafe_ptr().as_unsafe_any_origin()
        var mid_p = mid_dev.unsafe_ptr().as_unsafe_any_origin()
        var c_ref_p = c_ref_dev.unsafe_ptr().as_unsafe_any_origin()
        var out_c_p = out_c_dev.unsafe_ptr().as_unsafe_any_origin()

        # The exact-fp16 unfused chain, the same reference `run_ffn_case`
        # uses, fed the TIGHT (unpadded) gate+up/down weights.
        _grouped_transposed(
            ctx,
            A_p,
            Wgu_tight_p,
            gu_p,
            starts_p,
            eids_p,
            num_total_experts,
            hidden,
            2 * moe_dim,
            total_tokens,
        )
        comptime if SILU:
            _reference_intermediate_silu(
                ctx, gu_dev, mid_dev, total_tokens, moe_dim
            )
        else:
            _reference_intermediate(
                ctx, gu_dev, mid_dev, total_tokens, moe_dim, NCg
            )
        _grouped_transposed(
            ctx,
            mid_p,
            Wdn_p,
            c_ref_p,
            starts_p,
            eids_p,
            num_total_experts,
            moe_dim,
            hidden,
            total_tokens,
        )
        ctx.enqueue_copy(c_ref_h, c_ref_dev)
        ctx.synchronize()

        # Pack the leg-padded gate+up and the tight down weight into the
        # real MXFP6 fixed grid.
        var Wgu_mxfp6_dev = _build_mxfp6_fixed_grid[2 * leg, hidden](
            ctx,
            Wgu_pad_h.unsafe_ptr(),
            num_weight_experts,
            DRAGONFLY_NUM_CORES,
        )
        var Wdn_mxfp6_dev = _build_mxfp6_fixed_grid[hidden, moe_dim](
            ctx,
            Wdn_h.unsafe_ptr(),
            num_weight_experts,
            DRAGONFLY_NUM_CORES,
        )
        var Wgu_mxfp6_p = Wgu_mxfp6_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wdn_mxfp6_p = Wdn_mxfp6_dev.unsafe_ptr().as_unsafe_any_origin()

        ffn_mega_dispatch[
            loss_scale_recip=1,
            num_cores=DRAGONFLY_NUM_CORES,
            B_MXFP6=True,
            act=get_ffn_activation["silu" if SILU else "gelu_tanh"],
        ](
            ctx,
            A_p,
            Wgu_mxfp6_p,
            Wdn_mxfp6_p,
            out_c_p,
            starts_p,
            eids_p,
            num_total_experts,
            hidden,
            moe_dim,
            total_tokens,
            MC,
            KC1,
            NC2,
            NCg,
            NCgu,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_c_h, out_c_dev)
        ctx.synchronize()
        err_fused = _max_abs_err(
            out_c_h.unsafe_ptr(),
            c_ref_h.unsafe_ptr(),
            a_elems,
        )
        results.append(
            _StageResult(label.copy(), "FUSED_MXFP6", err_fused, tol_c, 0)
        )
        _report(results[len(results) - 1])

        # The `moe.ffn.mega.mxfp6` device entry point runs the other thread
        # layout, which must give the same bytes.
        var out_remap_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        ctx.enqueue_copy(out_remap_dev, remap_h)
        ffn_mega_dispatch[
            loss_scale_recip=1,
            num_cores=DRAGONFLY_NUM_CORES,
            B_MXFP6=True,
            act=get_ffn_activation["silu" if SILU else "gelu_tanh"],
        ](
            ctx,
            A_p,
            Wgu_mxfp6_p,
            Wdn_mxfp6_p,
            out_remap_dev.unsafe_ptr().as_unsafe_any_origin(),
            starts_p,
            eids_p,
            num_total_experts,
            hidden,
            moe_dim,
            total_tokens,
            MC,
            KC1,
            NC2,
            NCg,
            NCgu,
            remap_roles=True,
        )
        ctx.enqueue_copy(remap_h, out_remap_dev)
        ctx.synchronize()
        results.append(
            _StageResult(
                label.copy(),
                "REMAP_ROLES",
                0.0,
                0.0,
                _count_bit_mismatches(
                    remap_h.unsafe_ptr(),
                    out_c_h.unsafe_ptr(),
                    a_elems,
                ),
            )
        )
        _report(results[len(results) - 1])

        _ = out_remap_dev^
        _ = A_dev^
        _ = Wgu_tight_dev^
        _ = Wdn_dev^
        _ = starts_dev^
        _ = eids_dev^
        _ = gu_dev^
        _ = mid_dev^
        _ = c_ref_dev^
        _ = out_c_dev^
        _ = Wgu_mxfp6_dev^
        _ = Wdn_mxfp6_dev^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_h^
    _ = Wgu_tight_h^
    _ = starts_h^
    _ = eids_h^


def run_ffn_combine_case_mxfp6[
    TOP_K: Int,
    MC: Int,
    KC1: Int,
    NC2: Int,
    NCg: Int,
    NCgu: Int,
    hidden: Int,
    moe_dim: Int,
    SLICES: Int = 1,
](
    num_tokens: Int,
    num_slots: Int,
    num_active: Int,
    label: String,
    mut results: List[_StageResult],
    gemv_arm_launches: Int = 0,
) raises:
    """MXFP6 counterpart of `run_combine_case`'s level-1-vs-level-2 bit gate
    ONLY (the standalone `ffn_combine_dispatch`/`moe.combine` cross-check
    is dtype-agnostic -- it never touches `w_gate_up`/`w_down` -- so it is
    already fully covered by `run_combine_case`'s own fp16 tests and is not
    re-derived here).

    With `gemv_arm_launches > 0`, the GEMV arm (`ffn_gemv_combine_dispatch`)
    is then launched that many times through the same buffers and its last
    output held against the HMX arm's fused output: the two decode the same
    grid values but accumulate in different orders, so this is a tolerance
    gate (1% of the reference's largest magnitude), not a bit gate, and no
    output may be non-finite. The repeat count covers the cross-core
    barrier and the DMA rings as outstanding resources, as the fp16 fused
    kernel's 300-launch gate does.

    Level 1: `ffn_mega_dispatch[B_MXFP6=True]`'s expert-sorted output,
    unpermuted on the host, through `moe.combine`'s kernel. Level 2:
    `ffn_mega_combine_dispatch[B_MXFP6=True]`'s own fused output. Both sides
    run the SAME MXFP6-decoded values through the SAME combine kernel, so
    this is a bit-exact gate (like the fp16 version), not an E2M3-tolerance
    one -- it tests the combine fusion's correctness, not MXFP6's numerical
    accuracy (already covered by `run_ffn_case_mxfp6`). Level 2 is then the
    reference for both gathered loads (`_check_gather_arms`). `SLICES > 1`
    is `run_combine_case`'s split case: level 2 under `_split_gate`.
    """
    comptime leg: Int = (moe_dim + 31) // 32 * 32
    var total_tokens = num_tokens * TOP_K
    var rng = UInt32(0xBADC0DE6)

    var pos = List[Int]()
    for a in range(num_active):
        pos.append(a * num_slots // num_active)
    var route = List[Int]()
    for _ in range(num_tokens):
        var chosen = List[Int]()
        while len(chosen) < TOP_K:
            _ = _rand_fp16(rng, 1.0)
            var a = Int(rng % UInt32(num_active))
            var dup = False
            for c in chosen:
                if c == a:
                    dup = True
            if not dup:
                chosen.append(a)
        for c in chosen:
            route.append(c)
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(num_slots):
        m_per_slot.append(0)
        expert_id_list.append(-1)
    for a in range(num_active):
        expert_id_list[pos[a]] = a
    for i in range(total_tokens):
        m_per_slot[pos[route[i]]] += 1

    var starts_h = List(length=num_slots + 1, fill=UInt32(0))
    var eids_h = List(length=num_slots, fill=Int32(0))
    starts_h[0] = UInt32(0)
    for e in range(num_slots):
        starts_h[e + 1] = starts_h[e] + UInt32(m_per_slot[e])
        eids_h[e] = Int32(expert_id_list[e])
    var cursor = List[Int]()
    for e in range(num_slots):
        cursor.append(Int(starts_h[e]))
    var order = List[Int]()
    for _ in range(total_tokens):
        order.append(0)
    for i in range(total_tokens):
        var slot = pos[route[i]]
        order[cursor[slot]] = i
        cursor[slot] += 1

    var x_elems = num_tokens * hidden
    var a_elems = total_tokens * hidden
    var gu_pad_elems = num_active * 2 * leg * hidden
    var dn_elems = num_active * hidden * moe_dim
    var w_elems = total_tokens
    var X_h = List(length=x_elems, fill=Float16(0))
    var A_h = List(length=a_elems, fill=Float16(0))
    var Wgu_pad_h = List(length=gu_pad_elems, fill=Float16(0))
    var Wdn_h = List(length=dn_elems, fill=Float16(0))
    var W_h = List(length=w_elems, fill=Float16(0))
    var c_sorted_h = List(length=a_elems, fill=Float16(0))
    var expert_out_h = List(length=a_elems, fill=Float16(0))
    var ref_h = List(length=x_elems, fill=Float16(0))
    var out_h = List(length=x_elems, fill=Float16(0))
    var restore_h = List(length=total_tokens, fill=UInt32(0))
    var teo_h = List(length=total_tokens, fill=UInt32(0))
    var permuted_out_h = List(length=x_elems, fill=Float16(0))
    for p in range(total_tokens):
        restore_h[order[p]] = UInt32(p)
        teo_h[p] = UInt32(order[p])

    for i in range(x_elems):
        X_h[i] = _rand_fp16(rng, 0.5)
    # Real random noise, not `0.0` -- see `run_ffn_case_mxfp6`'s own
    # comment for why an all-zero D32 block faults MXFP6 decode on the real
    # device, and why this pad's value never reaches the real output.
    for i in range(gu_pad_elems):
        Wgu_pad_h[i] = _rand_fp16(rng, 0.05)
    for e in range(num_active):
        for r in range(moe_dim):
            for c in range(hidden):
                Wgu_pad_h[e * 2 * leg * hidden + r * hidden + c] = _rand_fp16(
                    rng, 0.05
                )
        for r in range(moe_dim):
            for c in range(hidden):
                Wgu_pad_h[
                    e * 2 * leg * hidden + (leg + r) * hidden + c
                ] = _rand_fp16(rng, 0.05)
    for i in range(dn_elems):
        Wdn_h[i] = _rand_fp16(rng, 0.05)
    for i in range(w_elems):
        W_h[i] = Float16((Float32(_rand_fp16(rng, 1.0)) + 1.0) * 0.5)
    for p in range(total_tokens):
        var t = order[p] // TOP_K
        for h in range(hidden):
            A_h[p * hidden + h] = X_h[t * hidden + h]

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](num_slots + 1)
        var eids_dev = ctx.enqueue_create_buffer[.int32](num_slots)
        var c_sorted_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var expert_out_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var W_dev = ctx.enqueue_create_buffer[.float16](w_elems)
        var ref_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        var out_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        var restore_dev = ctx.enqueue_create_buffer[.uint32](total_tokens)
        var partials_dev = ctx.enqueue_create_buffer[.float16](SLICES * a_elems)
        var X_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        var teo_dev = ctx.enqueue_create_buffer[.uint32](total_tokens)
        ctx.enqueue_copy(X_dev, X_h)
        ctx.enqueue_copy(teo_dev, teo_h)
        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_dev, eids_h)
        ctx.enqueue_copy(W_dev, W_h)
        ctx.enqueue_copy(ref_dev, ref_h)
        ctx.enqueue_copy(out_dev, out_h)
        ctx.enqueue_copy(restore_dev, restore_h)
        ctx.synchronize()

        var A_p = A_dev.unsafe_ptr().as_unsafe_any_origin()
        var starts_p = starts_dev.unsafe_ptr().as_unsafe_any_origin()
        var eids_p = eids_dev.unsafe_ptr().as_unsafe_any_origin()
        var c_sorted_p = c_sorted_dev.unsafe_ptr().as_unsafe_any_origin()
        var expert_out_p = expert_out_dev.unsafe_ptr().as_unsafe_any_origin()
        var W_p = W_dev.unsafe_ptr().as_unsafe_any_origin()
        var ref_p = ref_dev.unsafe_ptr().as_unsafe_any_origin()
        var out_p = out_dev.unsafe_ptr().as_unsafe_any_origin()
        var restore_p = restore_dev.unsafe_ptr().as_unsafe_any_origin()
        var partials_p = partials_dev.unsafe_ptr().as_unsafe_any_origin()

        var Wgu_mxfp6_dev = _build_mxfp6_fixed_grid[2 * leg, hidden](
            ctx, Wgu_pad_h.unsafe_ptr(), num_active, DRAGONFLY_NUM_CORES
        )
        var Wdn_mxfp6_dev = _build_mxfp6_fixed_grid[hidden, moe_dim](
            ctx, Wdn_h.unsafe_ptr(), num_active, DRAGONFLY_NUM_CORES
        )
        var Wgu_mxfp6_p = Wgu_mxfp6_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wdn_mxfp6_p = Wdn_mxfp6_dev.unsafe_ptr().as_unsafe_any_origin()

        comptime ref_func = combine_kernel[
            dtype=DType.float16,
            acc_dtype=DType.float32,
            num_cores=DRAGONFLY_NUM_CORES,
        ]
        var ref_compiled = ctx.compile_function[ref_func]()

        # Level 1: fused FFN (MXFP6), expert-sorted, unpermuted on the host,
        # through `moe.combine`'s kernel.
        ffn_mega_dispatch[loss_scale_recip=1, B_MXFP6=True](
            ctx,
            A_p,
            Wgu_mxfp6_p,
            Wdn_mxfp6_p,
            c_sorted_p,
            starts_p,
            eids_p,
            num_slots,
            hidden,
            moe_dim,
            total_tokens,
            MC,
            KC1,
            NC2,
            NCg,
            NCgu,
        )
        ctx.synchronize()
        ctx.enqueue_copy(c_sorted_h, c_sorted_dev)
        ctx.synchronize()
        for p in range(total_tokens):
            var dst = order[p] * hidden
            for h in range(hidden):
                expert_out_h[dst + h] = c_sorted_h[p * hidden + h]
        ctx.enqueue_copy(expert_out_dev, expert_out_h)
        ctx.synchronize()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            ref_compiled,
            expert_out_p,
            W_p,
            ref_p,
            num_tokens,
            TOP_K,
            hidden,
        )
        ctx.synchronize()
        ctx.enqueue_copy(ref_h, ref_dev)
        ctx.synchronize()

        # Level 2: the same MXFP6 kernel with the combine absorbed.
        ffn_mega_combine_dispatch[
            TOP_K=TOP_K,
            loss_scale_recip=1,
            B_MXFP6=True,
        ](
            ctx,
            A_p,
            Wgu_mxfp6_p,
            Wdn_mxfp6_p,
            out_p,
            partials_p,
            starts_p,
            eids_p,
            restore_p,
            W_p,
            restore_p,
            num_slots,
            hidden,
            moe_dim,
            MC,
            KC1,
            NC2,
            NCg,
            NCgu,
            num_tokens,
            SLICES * total_tokens,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_h, out_dev)
        ctx.synchronize()
        comptime if SLICES > 1:
            results.append(
                _split_gate(
                    out_h.unsafe_ptr(),
                    ref_h.unsafe_ptr(),
                    num_tokens,
                    hidden,
                    moe_dim,
                    _expected_slices(total_tokens, SLICES, moe_dim, 128),
                    label,
                    "FUSED_COMBINE_MXFP6",
                )
            )
        else:
            var bits = 0
            var err: Float32 = 0.0
            var tol: Float32 = 0.0
            _combine_compare(
                out_h.unsafe_ptr(),
                ref_h.unsafe_ptr(),
                num_tokens,
                hidden,
                bits,
                err,
                tol,
            )
            results.append(
                _StageResult(
                    label.copy(), "FUSED_COMBINE_MXFP6", err, tol, bits
                )
            )
        _report(results[len(results) - 1])
        for i in range(x_elems):
            permuted_out_h[i] = out_h[i]
        _check_gather_arms[TOP_K, B_MXFP6=True](
            ctx,
            X_dev.unsafe_ptr().as_unsafe_any_origin(),
            Wgu_mxfp6_p,
            Wdn_mxfp6_p,
            out_dev,
            out_h.unsafe_ptr(),
            permuted_out_h.unsafe_ptr(),
            partials_p,
            starts_p,
            eids_p,
            restore_p,
            W_p,
            teo_dev.unsafe_ptr().as_unsafe_any_origin(),
            num_slots,
            hidden,
            moe_dim,
            MC,
            KC1,
            NC2,
            NCg,
            NCgu,
            num_tokens,
            -1,
            1,
            label,
            results,
            SLICES,
        )

        if gemv_arm_launches > 0:
            assert_true(
                ffn_gemv_arm_applies(
                    DRAGONFLY_NUM_CORES,
                    num_slots,
                    total_tokens,
                    hidden,
                    moe_dim,
                ),
                label + ": the GEMV arm must apply at this shape",
            )
            var gemv_out_dev = ctx.enqueue_create_buffer[.float16](x_elems)
            var gemv_out_h = List(length=x_elems, fill=nan[DType.float16]())
            ctx.enqueue_copy(gemv_out_dev, gemv_out_h)
            ctx.synchronize()
            var gemv_out_p = gemv_out_dev.unsafe_ptr().as_unsafe_any_origin()
            for _ in range(gemv_arm_launches):
                ffn_gemv_combine_dispatch[TOP_K=TOP_K, loss_scale_recip=1](
                    ctx,
                    A_p,
                    Wgu_mxfp6_p.unsafe_bitcast[UInt8](),
                    Wdn_mxfp6_p.unsafe_bitcast[UInt8](),
                    gemv_out_p,
                    partials_p,
                    starts_p,
                    eids_p,
                    restore_p,
                    W_p,
                    num_slots,
                    hidden,
                    moe_dim,
                    num_tokens,
                )
            ctx.synchronize()
            ctx.enqueue_copy(gemv_out_h, gemv_out_dev)
            ctx.synchronize()
            var gemv_err: Float32 = 0.0
            var max_ref: Float32 = 0.0
            var non_finite = 0
            for i in range(x_elems):
                var g = Float32(gemv_out_h[i])
                var w = Float32(out_h[i])
                if not isfinite(g):
                    non_finite += 1
                    continue
                if abs(w) > max_ref:
                    max_ref = abs(w)
                var d = abs(g - w)
                if d > gemv_err:
                    gemv_err = d
            results.append(
                _StageResult(
                    label.copy(),
                    "GEMV_ARM_MXFP6",
                    gemv_err,
                    max_ref * 0.01 + 1e-3,
                    non_finite,
                )
            )
            _report(results[len(results) - 1])
            _ = gemv_out_dev^

        _ = A_dev^
        _ = starts_dev^
        _ = eids_dev^
        _ = c_sorted_dev^
        _ = expert_out_dev^
        _ = W_dev^
        _ = ref_dev^
        _ = out_dev^
        _ = restore_dev^
        _ = partials_dev^
        _ = Wgu_mxfp6_dev^
        _ = Wdn_mxfp6_dev^
        _ = X_dev^
        _ = teo_dev^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = X_h^
    _ = A_h^
    _ = W_h^
    _ = expert_out_h^
    _ = restore_h^
    _ = teo_h^
    _ = starts_h^
    _ = eids_h^


def _gemma4_table(
    active_positions: List[Int],
    active_weight_ids: List[Int],
    active_m: List[Int],
    mut m_per_slot: List[Int],
    mut expert_id_list: List[Int],
):
    """Fills the 128-slot routing table of the Gemma4 tests: every slot
    inactive except the listed positions."""
    for _ in range(128):
        m_per_slot.append(0)
        expert_id_list.append(-1)
    for i in range(len(active_positions)):
        m_per_slot[active_positions[i]] = active_m[i]
        expert_id_list[active_positions[i]] = active_weight_ids[i]


def test_small_shape_ragged(mut results: List[_StageResult]) raises:
    """A small tile point that still has every structural feature: three
    stage-1 k-tiles (fold path), the Gemma4 TP=4 padded intermediate
    (moe_dim 176 in an NCg of 192), a stage-3 N tail (hidden 384 over NC2
    256), a row block larger than MC (1100 over 1024), a 32-row-rounded unit
    (33), an M=1 unit, an inactive slot and a weight index shared by two
    slots. `NCgu = 2 * round32(moe_dim) = 384` (D21): moe_dim=176 is the
    block-REALIGNMENT case (`round32(176) = 192 != moe_dim`, so gate's own
    leg has a real 16-channel intra-leg pad), exercising the per-leg DMA
    split, the N-axis gap zero-fill, and the direct crouton-domain
    activation's main (no extra output-pad-block) path -- the sole stage-1
    path since D21 retired D15's original tight `round32(2 * moe_dim) =
    352` concatenation."""
    run_ffn_case[MC=1024, KC1=128, NC2=256, NCg=192, NCgu=384](
        hidden=384,
        moe_dim=176,
        M_per_slot=[33, 1100, 1, 0, 1024, 7],
        expert_id_list=[0, 1, 2, -1, 3, 0],
        label="small ragged hidden=384 moe_dim=176 MC=1024 KC1=128 NC2=256",
        results=results,
    )


def test_silu_small_ragged(mut results: List[_StageResult]) raises:
    """`test_small_shape_ragged`'s routing table with the silu activation."""
    run_ffn_case[MC=1024, KC1=128, NC2=256, NCg=192, NCgu=384, SILU=True](
        hidden=384,
        moe_dim=176,
        M_per_slot=[33, 1100, 1, 0, 1024, 7],
        expert_id_list=[0, 1, 2, -1, 3, 0],
        label="silu small ragged hidden=384 moe_dim=176 MC=1024 KC1=128",
        results=results,
    )


def test_swigluoai_small_ragged(mut results: List[_StageResult]) raises:
    """`test_small_shape_ragged`'s routing table with swigluoai."""
    run_ffn_case[MC=1024, KC1=128, NC2=256, NCg=192, NCgu=384, OAI=True](
        hidden=384,
        moe_dim=176,
        M_per_slot=[33, 1100, 1, 0, 1024, 7],
        expert_id_list=[0, 1, 2, -1, 3, 0],
        label="swigluoai small ragged hidden=384 moe_dim=176 MC=1024 KC1=128",
        results=results,
    )


def test_small_shape_no_pad(mut results: List[_StageResult]) raises:
    """`moe_dim == NCg`: the pad zero-fills are skipped, the stage-3 K
    window is exactly one converter block and the reference activation's
    re-layout is the identity."""
    run_ffn_case[MC=512, KC1=128, NC2=256, NCg=64, NCgu=128](
        hidden=384,
        moe_dim=64,
        M_per_slot=[33, 600, 1, 0, 512, 7],
        expert_id_list=[0, 1, 2, -1, 3, 0],
        label="small no-pad hidden=384 moe_dim=64 MC=512 KC1=128 NC2=256",
        results=results,
    )


def test_small_shape_moe96(mut results: List[_StageResult]) raises:
    """`moe_dim=96`: `round32(96) = 96` (no intra-leg pad -- each leg is
    already block-aligned), but `NCg = round64(96) = 128 > 96`, so the
    output has one whole crouton block (`[96, 128)`) past either leg's own
    width -- the direct crouton-domain activation's `[leg_blocks,
    out_blocks)` explicit-zero branch, unreached by `test_small_shape_
    ragged` above (there `leg_blocks == out_blocks`)."""
    run_ffn_case[MC=1024, KC1=128, NC2=256, NCg=128, NCgu=192](
        hidden=384,
        moe_dim=96,
        M_per_slot=[33, 600, 1, 0, 512, 7],
        expert_id_list=[0, 1, 2, -1, 3, 0],
        label="small moe96 hidden=384 moe_dim=96 MC=1024 KC1=128 NC2=256",
        results=results,
    )


def test_gemma4_tp4_prefill(mut results: List[_StageResult]) raises:
    """The large-shape menu entry (D21, deviations.md) at the Gemma4 TP=4
    per-device shape, `total_tokens = 3479` (above `FFN_TOTAL_TOKENS_MENU_
    THRESHOLD`, matching what `registrations.mojo` would dispatch here) --
    a multi-unit expert, a unit straddling a row block, tiny units, and
    `K1 = 4` k-tiles (exercises both the concurrent
    fold at k=2,3 and the final synchronous tail fold at k=3)."""
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    _gemma4_table(
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1024, 100, 1, 37, 1500, 512, 5, 300],
        m_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
    )
    run_ffn_case[
        MC=FFN_MC_LARGE,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
        label="gemma4 tp4 prefill large-shape hidden=2816 moe_dim=176 MC=768",
        results=results,
    )


def test_gemma4_tp4_prefill_hmx_strips1(mut results: List[_StageResult]) raises:
    """`HMX_STRIPS=1` (one whole-tile HMX call per
    k-tile/n3-tile instead of the default `FFN_HMX_STRIPS=4` row-strips).
    """
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    _gemma4_table(
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1024, 100, 1, 37, 1500, 512, 5, 300],
        m_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
    )
    run_ffn_case[
        MC=FFN_MC_LARGE,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        HMX_STRIPS=1,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
        label=(
            "gemma4 tp4 prefill large-shape HMX_STRIPS=1 hidden=2816"
            " moe_dim=176 MC=768"
        ),
        results=results,
    )


def test_combine_unsharded_selected_point(
    mut results: List[_StageResult],
) raises:
    """The fused combine at the unsharded point the selector picks, over the
    production slot count: 128 slots, `TOP_K = 8`, eleven n1 passes."""
    run_combine_case[
        TOP_K=8,
        NCg=704,
        MC=64,
        KC1=2816,
        NC2=352,
        NCgu=1408,
        NC1=64,
    ](
        hidden=2816,
        moe_dim=704,
        num_tokens=8,
        num_slots=128,
        num_active=64,
        launches=1,
        label=String("combine unsharded selected point 128 slots"),
        results=results,
    )


def test_unsharded_selected_point(mut results: List[_StageResult]) raises:
    """The exact point `ffn_select_tile` picks for the unsharded shape at a
    small row count: one k-tile spanning the contraction, and n1 and n2 tiles
    that divide their extents exactly so neither stage pads a pass away."""
    var M_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for e in range(8):
        M_per_slot.append(8)
        expert_id_list.append(e)
    run_ffn_case[
        MC=64, KC1=2816, NC2=352, NCg=704, NCgu=1408, NC1=64, HMX_STRIPS=1
    ](
        hidden=2816,
        moe_dim=704,
        M_per_slot=M_per_slot,
        expert_id_list=expert_id_list,
        label=String("unsharded selected point MC=64 KC1=2816 NC2=352"),
        results=results,
    )


def test_gemma4_tp4_multi_n1_pass(mut results: List[_StageResult]) raises:
    """`NC1` below the full gate|up width, so the activation is built from
    several column-slice passes instead of one."""
    var M_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for e in range(8):
        M_per_slot.append(40 + e * 8)
        expert_id_list.append(e)
    run_ffn_case[
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        NC1=32,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=M_per_slot,
        expert_id_list=expert_id_list,
        label=String("multi n1 pass NC1=32 gemma4 tp4"),
        results=results,
    )


def test_gemma4_tp4_ragged_n1_pass(mut results: List[_StageResult]) raises:
    """`NC1 = 160` does not divide the 192-wide padded leg, so the last pass
    carries only 16 real weight rows of its 160 and the rest must read as
    zero -- the shape the production selector picks at a small row count."""
    var M_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for e in range(8):
        M_per_slot.append(40 + e * 8)
        expert_id_list.append(e)
    run_ffn_case[
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        NC1=160,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=M_per_slot,
        expert_id_list=expert_id_list,
        label=String("ragged n1 pass NC1=160 gemma4 tp4"),
        results=results,
    )


def test_moe96_pad_only_n1_pass(mut results: List[_StageResult]) raises:
    """`moe_dim = 96` pads to a 128-wide `NCg` but a 96-wide leg, so the last
    n1 pass covers activation columns no weight row feeds."""
    var M_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for e in range(6):
        M_per_slot.append(24 + e * 8)
        expert_id_list.append(e)
    run_ffn_case[MC=256, KC1=128, NC2=256, NCg=128, NCgu=192, NC1=32](
        hidden=384,
        moe_dim=96,
        M_per_slot=M_per_slot,
        expert_id_list=expert_id_list,
        label=String("pad-only n1 pass moe_dim=96 NC1=32"),
        results=results,
    )


def test_qwen_tp8_pad_only_n1_pass(mut results: List[_StageResult]) raises:
    """Qwen3.8 TP8 experts (hidden 2560, moe_dim 80): a 96-wide leg in a
    128-wide `NCg`, so `NC1 = 96` takes one real pass and one pad-only pass."""
    var M_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for e in range(6):
        M_per_slot.append(24 + e * 8)
        expert_id_list.append(e)
    run_ffn_case[MC=256, KC1=128, NC2=256, NCg=128, NCgu=192, NC1=96](
        hidden=2560,
        moe_dim=80,
        M_per_slot=M_per_slot,
        expert_id_list=expert_id_list,
        label=String("pad-only n1 pass qwen tp8 hidden=2560 moe_dim=80 NC1=96"),
        results=results,
    )


def test_combine_qwen_tp8_pad_only(mut results: List[_StageResult]) raises:
    """The same shape through the fused combine, unsplit (its second pass is
    pad-only) and split `32 + 48` (a slice never takes a pad-only pass). Six
    routed rows leave cores for two slices; top_k 10 would leave none."""
    comptime for slices in [1, 2]:
        run_combine_case[
            TOP_K=2,
            NCg=128,
            MC=128,
            KC1=128,
            NC2=256,
            NCgu=192,
            NC1=96,
            SLICES=slices,
        ](
            hidden=2560,
            moe_dim=80,
            num_tokens=3,
            num_slots=16,
            num_active=6,
            launches=1,
            label=String(
                (
                    "combine qwen tp8 pad-only hidden=2560 moe_dim=80 NC1=96"
                    " slices="
                ),
                slices,
            ),
            results=results,
        )


def test_gemma4_tp4_decode_rows(mut results: List[_StageResult]) raises:
    """The small-shape menu entry (D21, deviations.md): one token per active
    expert, `total_tokens = 8` (below `FFN_TOTAL_TOKENS_MENU_THRESHOLD`) --
    every unit is a single 32-row block.
    (the menu uses it at both entries, `FFN_KC1`/`FFN_NC2` shared -- see
    `ffn_mega.mojo`'s own menu constants)."""
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    _gemma4_table(
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        m_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
    )
    run_ffn_case[
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
        label=(
            "gemma4 tp4 decode rows small-shape hidden=2816 moe_dim=176 MC=128"
        ),
        results=results,
    )


def test_gemma4_tp4_fallback_tile(mut results: List[_StageResult]) raises:
    """The safe fallback tile point (MC=512, NC2=512) on the same shape."""
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    _gemma4_table(
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[600, 16, 1, 37, 512, 64, 5, 300],
        m_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
    )
    run_ffn_case[
        MC=FFN_MC_FALLBACK,
        KC1=FFN_KC1,
        NC2=FFN_NC2_FALLBACK,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
        label="gemma4 tp4 fallback hidden=2816 moe_dim=176 MC=512 NC2=512",
        results=results,
    )


def run_combine_case[
    TOP_K: Int,
    NCg: Int,
    MC: Int = 0,
    KC1: Int = 0,
    NC2: Int = 0,
    NCgu: Int = 0,
    NC1: Int = -1,
    SLICES: Int = 1,
](
    hidden: Int,
    moe_dim: Int,
    num_tokens: Int,
    num_slots: Int,
    num_active: Int,
    launches: Int,
    label: String,
    mut results: List[_StageResult],
) raises:
    """`num_tokens` tokens each routed to `TOP_K` distinct experts out of
    `num_active` active slots (of `num_slots`), through the unfused chain in
    expert-sorted order, its down output unpermuted to token order: that is
    `moe.combine`'s `expert_out`, and its kernel on it is the reference.
    The same rows are `ffn_combine_dispatch`'s row-major partials; the two
    outputs must agree bit for bit. `launches > 1` re-launches the combine
    on the same buffers and checks the final output again.

    With a tile point (`MC > 0`) the fused kernel runs too: level 1
    (`ffn_mega_dispatch`, unpermuted on the host, through
    `moe.combine`'s kernel) is the reference for
    `ffn_mega_combine_dispatch`, bit for bit, again over `launches`, and
    the permuted load's output is in turn the reference for both gathered
    loads (`_check_gather_arms`). `SLICES > 1` gives the fused combine that
    many partials planes, so it may split each expert, and gates level 2
    by `_split_gate`."""
    var total_tokens = num_tokens * TOP_K
    var rng = UInt32(0xBADC0DE5)

    # Routing: slot `pos[a]` carries weight expert `a`; the table is sorted
    # by slot as the grouped matmul wants, `order[p]` is row p's (t, k).
    var pos = List[Int]()
    for a in range(num_active):
        pos.append(a * num_slots // num_active)
    var route = List[Int]()
    for _ in range(num_tokens):
        var chosen = List[Int]()
        while len(chosen) < TOP_K:
            _ = _rand_fp16(rng, 1.0)
            var a = Int(rng % UInt32(num_active))
            var dup = False
            for c in chosen:
                if c == a:
                    dup = True
            if not dup:
                chosen.append(a)
        for c in chosen:
            route.append(c)
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(num_slots):
        m_per_slot.append(0)
        expert_id_list.append(-1)
    for a in range(num_active):
        expert_id_list[pos[a]] = a
    for i in range(total_tokens):
        m_per_slot[pos[route[i]]] += 1

    var starts_h = List(length=num_slots + 1, fill=UInt32(0))
    var eids_h = List(length=num_slots, fill=Int32(0))
    starts_h[0] = UInt32(0)
    for e in range(num_slots):
        starts_h[e + 1] = starts_h[e] + UInt32(m_per_slot[e])
        eids_h[e] = Int32(expert_id_list[e])
    var cursor = List[Int]()
    for e in range(num_slots):
        cursor.append(Int(starts_h[e]))
    var order = List[Int]()
    for _ in range(total_tokens):
        order.append(0)
    for i in range(total_tokens):
        var slot = pos[route[i]]
        order[cursor[slot]] = i
        cursor[slot] += 1

    var x_elems = num_tokens * hidden
    var a_elems = total_tokens * hidden
    var gu_elems = num_active * 2 * moe_dim * hidden
    var dn_elems = num_active * hidden * moe_dim
    var mid_elems = total_tokens * moe_dim
    var w_elems = total_tokens
    var X_h = List(length=x_elems, fill=Float16(0))
    var A_h = List(length=a_elems, fill=Float16(0))
    var Wgu_h = List(length=gu_elems, fill=Float16(0))
    var Wdn_h = List(length=dn_elems, fill=Float16(0))
    var W_h = List(length=w_elems, fill=Float16(0))
    var c_sorted_h = List(length=a_elems, fill=Float16(0))
    var expert_out_h = List(length=a_elems, fill=Float16(0))
    var ref_h = List(length=x_elems, fill=Float16(0))
    var out_h = List(length=x_elems, fill=Float16(0))
    # `restore_token_order`: token-major slot -> expert-sorted row, the
    # inverse of `order`.
    var restore_h = List(length=total_tokens, fill=UInt32(0))
    var teo_h = List(length=total_tokens, fill=UInt32(0))
    var permuted_out_h = List(length=x_elems, fill=Float16(0))
    for p in range(total_tokens):
        restore_h[order[p]] = UInt32(p)
        teo_h[p] = UInt32(order[p])

    for i in range(x_elems):
        X_h[i] = _rand_fp16(rng, 0.5)
    for i in range(gu_elems):
        Wgu_h[i] = _rand_fp16(rng, 0.05)
    for i in range(dn_elems):
        Wdn_h[i] = _rand_fp16(rng, 0.05)
    for i in range(w_elems):
        W_h[i] = Float16((Float32(_rand_fp16(rng, 1.0)) + 1.0) * 0.5)
    for p in range(total_tokens):
        var t = order[p] // TOP_K
        for h in range(hidden):
            A_h[p * hidden + h] = X_h[t * hidden + h]

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var Wgu_dev = ctx.enqueue_create_buffer[.float16](gu_elems)
        var Wdn_dev = ctx.enqueue_create_buffer[.float16](dn_elems)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](num_slots + 1)
        var eids_dev = ctx.enqueue_create_buffer[.int32](num_slots)
        var gu_dev = ctx.enqueue_create_buffer[.float16](
            total_tokens * 2 * moe_dim
        )
        var mid_dev = ctx.enqueue_create_buffer[.float16](mid_elems)
        var c_sorted_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var expert_out_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var W_dev = ctx.enqueue_create_buffer[.float16](w_elems)
        var ref_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        var out_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        var restore_dev = ctx.enqueue_create_buffer[.uint32](total_tokens)
        var partials_dev = ctx.enqueue_create_buffer[.float16](SLICES * a_elems)
        var X_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        var teo_dev = ctx.enqueue_create_buffer[.uint32](total_tokens)
        ctx.enqueue_copy(X_dev, X_h)
        ctx.enqueue_copy(teo_dev, teo_h)
        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(Wgu_dev, Wgu_h)
        ctx.enqueue_copy(Wdn_dev, Wdn_h)
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_dev, eids_h)
        ctx.enqueue_copy(W_dev, W_h)
        ctx.enqueue_copy(ref_dev, ref_h)
        ctx.enqueue_copy(out_dev, out_h)
        ctx.enqueue_copy(restore_dev, restore_h)
        ctx.synchronize()

        var A_p = A_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wgu_p = Wgu_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wdn_p = Wdn_dev.unsafe_ptr().as_unsafe_any_origin()
        var starts_p = starts_dev.unsafe_ptr().as_unsafe_any_origin()
        var eids_p = eids_dev.unsafe_ptr().as_unsafe_any_origin()
        var gu_p = gu_dev.unsafe_ptr().as_unsafe_any_origin()
        var mid_p = mid_dev.unsafe_ptr().as_unsafe_any_origin()
        var c_sorted_p = c_sorted_dev.unsafe_ptr().as_unsafe_any_origin()
        var expert_out_p = expert_out_dev.unsafe_ptr().as_unsafe_any_origin()
        var W_p = W_dev.unsafe_ptr().as_unsafe_any_origin()
        var ref_p = ref_dev.unsafe_ptr().as_unsafe_any_origin()
        var out_p = out_dev.unsafe_ptr().as_unsafe_any_origin()
        var restore_p = restore_dev.unsafe_ptr().as_unsafe_any_origin()
        var partials_p = partials_dev.unsafe_ptr().as_unsafe_any_origin()

        # The unfused chain, expert-sorted.
        _grouped_transposed(
            ctx,
            A_p,
            Wgu_p,
            gu_p,
            starts_p,
            eids_p,
            num_slots,
            hidden,
            2 * moe_dim,
            total_tokens,
        )
        _reference_intermediate(
            ctx, gu_dev, mid_dev, total_tokens, moe_dim, NCg
        )
        _grouped_transposed(
            ctx,
            mid_p,
            Wdn_p,
            c_sorted_p,
            starts_p,
            eids_p,
            num_slots,
            moe_dim,
            hidden,
            total_tokens,
        )
        ctx.enqueue_copy(c_sorted_h, c_sorted_dev)
        ctx.synchronize()

        # The chain's unpermute (`ops.gather(down, restore_token_order)`):
        # row p lands at token-major row order[p] = t * TOP_K + k.
        for p in range(total_tokens):
            var dst = order[p] * hidden
            for h in range(hidden):
                expert_out_h[dst + h] = c_sorted_h[p * hidden + h]
        ctx.enqueue_copy(expert_out_dev, expert_out_h)
        ctx.synchronize()

        # `moe.combine`'s kernel on the row-major partials.
        comptime ref_func = combine_kernel[
            dtype=DType.float16,
            acc_dtype=DType.float32,
            num_cores=DRAGONFLY_NUM_CORES,
        ]
        var ref_compiled = ctx.compile_function[ref_func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            ref_compiled,
            expert_out_p,
            W_p,
            ref_p,
            num_tokens,
            TOP_K,
            hidden,
        )
        ctx.synchronize()
        ctx.enqueue_copy(ref_h, ref_dev)
        ctx.synchronize()

        # The standalone phase B on the expert-sorted rows, gathering.
        ffn_combine_dispatch[TOP_K=TOP_K](
            ctx, c_sorted_p, restore_p, W_p, out_p, num_tokens, hidden
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_h, out_dev)
        ctx.synchronize()
        var bits = 0
        var err: Float32 = 0.0
        var tol: Float32 = 0.0
        _combine_compare(
            out_h.unsafe_ptr(),
            ref_h.unsafe_ptr(),
            num_tokens,
            hidden,
            bits,
            err,
            tol,
        )
        results.append(_StageResult(label.copy(), "COMBINE", err, tol, bits))
        _report(results[len(results) - 1])

        if launches > 1:
            for _ in range(launches - 1):
                ffn_combine_dispatch[TOP_K=TOP_K](
                    ctx, c_sorted_p, restore_p, W_p, out_p, num_tokens, hidden
                )
                ctx.synchronize()
            ctx.enqueue_copy(out_h, out_dev)
            ctx.synchronize()
            _combine_compare(
                out_h.unsafe_ptr(),
                ref_h.unsafe_ptr(),
                num_tokens,
                hidden,
                bits,
                err,
                tol,
            )
            results.append(
                _StageResult(
                    label.copy(), "COMBINE x" + String(launches), err, tol, bits
                )
            )
            _report(results[len(results) - 1])

        comptime if MC > 0:
            # Level 1: the fused FFN, expert-sorted, unpermuted on the host,
            # through `moe.combine`'s kernel. This is the reference for
            # level 2 (the kernel is the same kernel in both, so its own fp16
            # rounding is common to both sides).
            ffn_mega_dispatch[loss_scale_recip=1,](
                ctx,
                A_p,
                Wgu_p,
                Wdn_p,
                c_sorted_p,
                starts_p,
                eids_p,
                num_slots,
                hidden,
                moe_dim,
                total_tokens,
                MC,
                KC1,
                NC2,
                NCg,
                NCgu,
                -1,
                NC1,
            )
            ctx.synchronize()
            ctx.enqueue_copy(c_sorted_h, c_sorted_dev)
            ctx.synchronize()
            for p in range(total_tokens):
                var dst = order[p] * hidden
                for h in range(hidden):
                    expert_out_h[dst + h] = c_sorted_h[p * hidden + h]
            ctx.enqueue_copy(expert_out_dev, expert_out_h)
            ctx.synchronize()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                ref_compiled,
                expert_out_p,
                W_p,
                ref_p,
                num_tokens,
                TOP_K,
                hidden,
            )
            ctx.synchronize()
            ctx.enqueue_copy(ref_h, ref_dev)
            ctx.synchronize()

            # Level 2: the same kernel with the combine absorbed.
            for i in range(x_elems):
                out_h[i] = Float16(0.0)
            ctx.enqueue_copy(out_dev, out_h)
            ctx.synchronize()
            for launch in range(launches):
                ffn_mega_combine_dispatch[
                    TOP_K=TOP_K,
                    loss_scale_recip=1,
                ](
                    ctx,
                    A_p,
                    Wgu_p,
                    Wdn_p,
                    out_p,
                    partials_p,
                    starts_p,
                    eids_p,
                    restore_p,
                    W_p,
                    restore_p,
                    num_slots,
                    hidden,
                    moe_dim,
                    MC,
                    KC1,
                    NC2,
                    NCg,
                    NCgu,
                    num_tokens,
                    SLICES * total_tokens,
                    -1,
                    NC1,
                )
                ctx.synchronize()
                if launch == 0 or launch == launches - 1:
                    ctx.enqueue_copy(out_h, out_dev)
                    ctx.synchronize()
                    var stage = "FUSED_COMBINE x" + String(launch + 1)
                    comptime if SLICES > 1:
                        results.append(
                            _split_gate(
                                out_h.unsafe_ptr(),
                                ref_h.unsafe_ptr(),
                                num_tokens,
                                hidden,
                                moe_dim,
                                _expected_slices(
                                    total_tokens, SLICES, moe_dim, 32
                                ),
                                label,
                                stage,
                            )
                        )
                    else:
                        _combine_compare(
                            out_h.unsafe_ptr(),
                            ref_h.unsafe_ptr(),
                            num_tokens,
                            hidden,
                            bits,
                            err,
                            tol,
                        )
                        results.append(
                            _StageResult(label.copy(), stage, err, tol, bits)
                        )
                    _report(results[len(results) - 1])
            for i in range(x_elems):
                permuted_out_h[i] = out_h[i]
            _check_gather_arms[TOP_K](
                ctx,
                X_dev.unsafe_ptr().as_unsafe_any_origin(),
                Wgu_p,
                Wdn_p,
                out_dev,
                out_h.unsafe_ptr(),
                permuted_out_h.unsafe_ptr(),
                partials_p,
                starts_p,
                eids_p,
                restore_p,
                W_p,
                teo_dev.unsafe_ptr().as_unsafe_any_origin(),
                num_slots,
                hidden,
                moe_dim,
                MC,
                KC1,
                NC2,
                NCg,
                NCgu,
                num_tokens,
                NC1,
                launches,
                label,
                results,
                SLICES,
            )

        _ = A_dev^
        _ = Wgu_dev^
        _ = Wdn_dev^
        _ = starts_dev^
        _ = eids_dev^
        _ = gu_dev^
        _ = mid_dev^
        _ = c_sorted_dev^
        _ = expert_out_dev^
        _ = W_dev^
        _ = ref_dev^
        _ = out_dev^
        _ = restore_dev^
        _ = partials_dev^
        _ = X_dev^
        _ = teo_dev^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = X_h^
    _ = A_h^
    _ = Wgu_h^
    _ = Wdn_h^
    _ = W_h^
    _ = expert_out_h^
    _ = restore_h^
    _ = teo_h^
    _ = starts_h^
    _ = eids_h^


def test_combine_small_ragged(mut results: List[_StageResult]) raises:
    """`TOP_K=8` at a token count that is not a multiple of the 4-token tile
    granule: the per-core ranges are ragged and cores past the range idle.
    Also the fused kernel at the small tile point of `test_small_shape_ragged`
    (three stage-1 k-tiles, an N tail, 360 expert-sorted rows over 12
    experts)."""
    run_combine_case[TOP_K=8, NCg=192, MC=1024, KC1=128, NC2=256, NCgu=384](
        hidden=384,
        moe_dim=176,
        num_tokens=45,
        num_slots=16,
        num_active=12,
        launches=1,
        label="combine small ragged hidden=384 top_k=8 tokens=45",
        results=results,
    )


def test_combine_gather_mc_not_page_aligned(
    mut results: List[_StageResult],
) raises:
    """Runs `test_combine_small_ragged`'s shape at `MC=768`, where the
    `MC * 4` byte row window is not a whole 4 KiB page, so an arena that
    placed it ahead of the A staging ring would misalign every gathered
    row's destination."""
    run_combine_case[TOP_K=8, NCg=192, MC=768, KC1=128, NC2=256, NCgu=384](
        hidden=384,
        moe_dim=176,
        num_tokens=45,
        num_slots=16,
        num_active=12,
        launches=1,
        label="combine gather MC=768 hidden=384 top_k=8 tokens=45",
        results=results,
    )


def test_combine_top_k_3_odd_width(mut results: List[_StageResult]) raises:
    """Odd `TOP_K` on a `hidden` that is not a multiple of 64: the scalar
    tail columns and the unaligned (not 128-byte) row stride. Standalone
    combine only: `hidden` is not a multiple of any legal `KC1`."""
    run_combine_case[TOP_K=3, NCg=64](
        hidden=416,
        moe_dim=64,
        num_tokens=70,
        num_slots=8,
        num_active=5,
        launches=1,
        label="combine odd hidden=416 top_k=3 tokens=70",
        results=results,
    )


def test_combine_top_k_1_narrow(mut results: List[_StageResult]) raises:
    """`TOP_K=1` (the dense specialization: a weighted copy) on a `hidden`
    that is not a multiple of 32. Standalone combine only."""
    run_combine_case[TOP_K=1, NCg=64](
        hidden=400,
        moe_dim=64,
        num_tokens=100,
        num_slots=8,
        num_active=4,
        launches=1,
        label="combine narrow hidden=400 top_k=1 tokens=100",
        results=results,
    )


def test_combine_gemma4_tp4_launches(mut results: List[_StageResult]) raises:
    """The production shape (`hidden=2816`, `top_k=8`) at a 128-token
    prefill (`total_tokens = 1024`, above `FFN_TOTAL_TOKENS_MENU_THRESHOLD`
    -- the large-shape menu entry), then 300 launches over the same
    buffers: past the launch-255 failure of a store ring one deeper than
    this launch's. The fused kernel runs at the large-shape tile point,
    level 2 against a level-1 reference that does
    NOT use the pipelined fold -- the strongest bit-exactness check that
    over the same 300 launches."""
    run_combine_case[
        TOP_K=8,
        NCg=FFN_NCG_GEMMA4_TP4,
        MC=FFN_MC_LARGE,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        num_tokens=128,
        num_slots=128,
        num_active=16,
        launches=300,
        label="combine gemma4 tp4 hidden=2816 top_k=8 tokens=128",
        results=results,
    )


def test_ffn_mxfp6_gemma4_tp4_decode_rows(
    mut results: List[_StageResult],
) raises:
    """`moe.ffn.mega.mxfp6`'s own small-shape correctness case, at the
    real Gemma4 TP4 shape (`hidden=2816, moe_dim=176`) and the D29-derived
    MXFP6 tile point (`FFN_KC1_MXFP6=1408, FFN_MC_MXFP6_LARGE=384`) --
    mirrors `test_gemma4_tp4_decode_rows`'s own routing table (one token per
    active expert) so the two are directly comparable."""
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    _gemma4_table(
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        m_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
    )
    run_ffn_case_mxfp6[
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        M_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
        label=(
            "mxfp6 gemma4 tp4 decode rows hidden=2816 moe_dim=176"
            " KC1_MXFP6=1408 MC=384"
        ),
        results=results,
    )


def test_silu_mxfp6_gemma4_tp4_decode_rows(
    mut results: List[_StageResult],
) raises:
    """`test_ffn_mxfp6_gemma4_tp4_decode_rows`'s table with silu."""
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    _gemma4_table(
        active_positions=[4, 17, 33, 51, 65, 82, 99, 115],
        active_weight_ids=[0, 1, 2, 3, 4, 5, 6, 7],
        active_m=[1, 1, 1, 1, 1, 1, 1, 1],
        m_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
    )
    run_ffn_case_mxfp6[
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
        SILU=True,
    ](
        M_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
        label="silu mxfp6 gemma4 tp4 decode rows hidden=2816 moe_dim=176",
        results=results,
    )


def test_silu_mxfp6_qwen4_exp_512_experts(
    mut results: List[_StageResult],
) raises:
    """The 512-slot routing table at qwen4_exp's real TP=8 shard geometry
    (`hidden=2560, moe_dim=80`): the expert-table staging region's own cap
    (`FFN_MAX_EXPERT_SLOTS`, `ffn_vtcm.mojo`) must hold every slot's start
    index and id -- 512 slots is exactly the lifted bound, and this case is
    the regression pin for it. Ten active experts spread over the table
    (one per top-k pick at one token), the rest inactive; silu, the
    activation qwen4_exp's gate uses."""
    var m_per_slot = List[Int]()
    var expert_id_list = List[Int]()
    for _ in range(512):
        m_per_slot.append(0)
        expert_id_list.append(-1)
    var active: Array[Int, 10] = [0, 63, 128, 191, 255, 256, 319, 384, 447, 511]
    for i in range(10):
        m_per_slot[active[i]] = 1
        expert_id_list[active[i]] = i
    run_ffn_case_mxfp6[
        MC=32,
        KC1=1280,
        NC2=1280,
        NCg=128,
        NCgu=192,
        hidden=2560,
        moe_dim=80,
        SILU=True,
    ](
        M_per_slot=m_per_slot,
        expert_id_list=expert_id_list,
        label="silu mxfp6 qwen4_exp 512-expert table hidden=2560 moe_dim=80",
        results=results,
    )


def test_ffn_combine_mxfp6_gemma4_tp4(mut results: List[_StageResult]) raises:
    """`moe.ffn.mega.combine.mxfp6`'s level-1-vs-level-2 bit gate at the
    same real Gemma4 TP4 MXFP6 tile point."""
    run_ffn_combine_case_mxfp6[
        TOP_K=8,
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        num_tokens=45,
        num_slots=16,
        num_active=12,
        label="mxfp6 combine gemma4 tp4 hidden=2816 top_k=8 tokens=45",
        results=results,
    )


def test_ffn_gemv_arm_mxfp6_gemma4_tp4_decode(
    mut results: List[_StageResult],
) raises:
    """The GEMV arm at the real Gemma4 TP4 decode launch: one token, top-8,
    eight active experts of 128, launched 300 times."""
    run_ffn_combine_case_mxfp6[
        TOP_K=8,
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        num_tokens=1,
        num_slots=128,
        num_active=8,
        label="mxfp6 gemv arm gemma4 tp4 decode tokens=1 x300",
        results=results,
        gemv_arm_launches=300,
    )


def test_ffn_gemv_arm_mxfp6_gemma4_tp4_batch8(
    mut results: List[_StageResult],
) raises:
    """The GEMV arm at its row cap (`FFN_GEMV_ARM_MAX_ROWS`): a decode batch
    of 8 at top-8 over 24 active experts, so several experts hold more than
    one routed row and several tokens share an expert."""
    run_ffn_combine_case_mxfp6[
        TOP_K=8,
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        num_tokens=8,
        num_slots=128,
        num_active=24,
        label="mxfp6 gemv arm gemma4 tp4 decode batch tokens=8",
        results=results,
        gemv_arm_launches=1,
    )


def test_ffn_gemv_arm_mxfp6_small_ragged(
    mut results: List[_StageResult],
) raises:
    """The GEMV arm off the production shape: `moe_dim` padded inside a
    single chunk (`48` -> `128`, one tile per leg), top-3 routing, a
    narrow `hidden`. The HMX reference needs `hidden % 128 == 0`, so the
    arm's ragged-`hidden` store tail has no reference here."""
    run_ffn_combine_case_mxfp6[
        TOP_K=3,
        MC=32,
        KC1=384,
        NC2=FFN_MIN_NC2,
        NCg=64,
        NCgu=128,
        hidden=384,
        moe_dim=48,
    ](
        num_tokens=5,
        num_slots=9,
        num_active=6,
        label="mxfp6 gemv arm small hidden=384 moe_dim=48 top_k=3",
        results=results,
        gemv_arm_launches=2,
    )


def test_combine_split_gemma4_tp4_decode(
    mut results: List[_StageResult],
) raises:
    """One decode token at the production shape: its eight rows go to eight
    experts, so on a 16-core part each splits into the slices `96 + 80`.
    The fused combine sums the two partial rows of every expert."""
    run_combine_case[
        TOP_K=8,
        NCg=FFN_NCG_GEMMA4_TP4,
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        SLICES=2,
    ](
        hidden=2816,
        moe_dim=176,
        num_tokens=1,
        num_slots=128,
        num_active=8,
        launches=3,
        label="combine split gemma4 tp4 decode hidden=2816 top_k=8 tokens=1",
        results=results,
    )


def test_combine_split_uneven(mut results: List[_StageResult]) raises:
    """One token's two rows, split four ways on a 16-core part (eight
    allowed, four planes given) into the uneven slices `32, 64, 32, 48` of
    `moe_dim = 176`: a slice narrower than its 64-column contraction pad,
    and one ending on the leg pad."""
    run_combine_case[
        TOP_K=2,
        NCg=192,
        MC=128,
        KC1=128,
        NC2=256,
        NCgu=384,
        SLICES=4,
    ](
        hidden=384,
        moe_dim=176,
        num_tokens=1,
        num_slots=16,
        num_active=2,
        launches=1,
        label="combine split uneven 4 slices hidden=384 top_k=2 tokens=1",
        results=results,
    )


def test_combine_split_multi_n1_pass(mut results: List[_StageResult]) raises:
    """Three tokens' six rows split into `96 + 80` at `NC1 = 64`: each slice
    takes two n1 passes, the second partly real and covering the slice's
    contraction pad."""
    run_combine_case[
        TOP_K=2,
        NCg=192,
        MC=128,
        KC1=128,
        NC2=256,
        NCgu=384,
        NC1=64,
        SLICES=2,
    ](
        hidden=384,
        moe_dim=176,
        num_tokens=3,
        num_slots=16,
        num_active=6,
        launches=1,
        label="combine split NC1=64 hidden=384 top_k=2 tokens=3",
        results=results,
    )


def test_ffn_combine_mxfp6_split_decode(
    mut results: List[_StageResult],
) raises:
    """The MXFP6 decode token: the slice boundary falls on the down weight's
    128-column quantization chunk, so the slices are `128 + 48`."""
    run_ffn_combine_case_mxfp6[
        TOP_K=8,
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
        SLICES=2,
    ](
        num_tokens=1,
        num_slots=16,
        num_active=8,
        label="mxfp6 combine split gemma4 tp4 hidden=2816 top_k=8 tokens=1",
        results=results,
    )


def test_ffn_gemv_fp16_m1(mut results: List[_StageResult]) raises:
    """`M_e == 1` cell, real Gemma4 TP4 shape -- one of the small-M_e
    slots that used to be dealt to the (now-removed) HVX/GEMV team arm;
    the surviving HMX scheduler must still process it correctly on its
    own."""
    run_ffn_case[
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=[1, 0, 1],
        expert_id_list=[0, -1, 1],
        label="fp16 m=1 gemma4 tp4 hidden=2816 moe_dim=176",
        results=results,
    )


def test_ffn_gemv_fp16_m8(mut results: List[_StageResult]) raises:
    """`M_e == 8` cell (`_GEMV_BATCH_M_MAX`, the top of the former GEMV
    arm's own batched ladder) -- same rationale as `test_ffn_gemv_fp16_m1`."""
    run_ffn_case[
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=[8],
        expert_id_list=[0],
        label="fp16 m=8 gemma4 tp4 hidden=2816 moe_dim=176",
        results=results,
    )


def test_ffn_gemv_fp16_mixed(mut results: List[_StageResult]) raises:
    """Several slots with different `M_e` (`1, 2, 3, 4, 5, 8`) plus an
    inactive slot in the same launch -- the shape mix that used to be
    dealt across several GEMV teams, now all through the single HMX
    scheduler."""
    run_ffn_case[
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=[1, 2, 0, 3, 8, 5, 4],
        expert_id_list=[0, 1, -1, 2, 3, 0, 1],
        label="fp16 mixed m in {1,2,3,4,5,8} gemma4 tp4",
        results=results,
    )


def test_ffn_gemv_fp16_m6_s3(mut results: List[_StageResult]) raises:
    """Isolates `M_e=6` -- `test_ffn_gemv_fp16_mixed` never exercised
    `M_e in {6, 7}`."""
    run_ffn_case[
        MC=FFN_MC_SMALL,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=[6],
        expert_id_list=[0],
        label="fp16 m=6 gemma4 tp4",
        results=results,
    )


def test_ffn_gemv_fp16_ragged_moe_dim_generalizes(
    mut results: List[_StageResult],
) raises:
    """A SECOND ragged `moe_dim` (220, distinct from production's 176):
    `round32(220) = 224 != 220`, the same block-realignment shape as
    moe_dim=176 (D21's own per-leg intra-leg pad), confirming the
    surviving HMX stage-1/stage-3 pad handling generalizes past the one
    production shape. Formerly an HVX/GEMV-arm `S < S_max` team-split
    case (now-removed arm); salvaged here as plain ragged-`moe_dim`
    coverage for the kernel that actually ships."""
    run_ffn_case[MC=1024, KC1=128, NC2=256, NCg=256, NCgu=448](
        hidden=384,
        moe_dim=220,
        M_per_slot=[33, 600, 1, 0, 512, 7],
        expert_id_list=[0, 1, 2, -1, 3, 0],
        label="small ragged hidden=384 moe_dim=220 MC=1024 KC1=128 NC2=256",
        results=results,
    )


def test_ffn_gemv_mxfp6_m1(mut results: List[_StageResult]) raises:
    """`M_e == 1` cell, real Gemma4 TP4 shape, MXFP6 -- one of the small-M_e
    slots that used to be dealt to the (now-removed) HVX/GEMV team arm; the
    surviving HMX scheduler must still process it correctly on its own."""
    run_ffn_case_mxfp6[
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        M_per_slot=[1, 0, 1],
        expert_id_list=[0, -1, 1],
        label="mxfp6 m=1 gemma4 tp4 hidden=2816 moe_dim=176",
        results=results,
    )


def test_ffn_gemv_mxfp6_m5(mut results: List[_StageResult]) raises:
    """`M_e == 5` cell (`_GEMV_MXFP6_BATCH_M_MAX`, the top of the former
    MXFP6 GEMV arm's own batched ladder) -- same rationale as
    `test_ffn_gemv_mxfp6_m1`."""
    run_ffn_case_mxfp6[
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        M_per_slot=[5],
        expert_id_list=[0],
        label="mxfp6 m=5 gemma4 tp4 hidden=2816 moe_dim=176",
        results=results,
    )


def test_ffn_gemv_mxfp6_mixed(mut results: List[_StageResult]) raises:
    """Several slots with different `M_e` (`1, 2, 5`) plus an inactive slot
    in the same launch -- the shape mix that used to be dealt across
    several MXFP6 GEMV teams, now all through the single HMX scheduler."""
    run_ffn_case_mxfp6[
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        M_per_slot=[1, 2, 0, 5, 3],
        expert_id_list=[0, 1, -1, 2, 0],
        label="mxfp6 mixed m in {1,2,3,5} gemma4 tp4",
        results=results,
    )


def test_ffn_router_fp16_mixed_arms(mut results: List[_StageResult]) raises:
    """A routing table mixing what used to be GEMV-eligible slots (`M_e` in
    `{1, 2, 5, 8}`) and HMX-only slots (`M_e` in `{50, 200}`) in the SAME
    launch -- the concrete mix the (now-removed) Phase C router existed to
    partition; the single surviving HMX scheduler must still process the
    whole table correctly. Checked against the same unfused reference
    chain every other fused-kernel test in this file uses."""
    run_ffn_case[
        MC=FFN_MC_LARGE,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        M_per_slot=[1, 50, 2, 200, 5, 8],
        expert_id_list=[0, 1, 2, 3, 4, 5],
        label="fp16 mixed m-bands gemma4 tp4",
        results=results,
    )


def test_ffn_router_fp16_mxfp6_mixed_arms(
    mut results: List[_StageResult],
) raises:
    """MXFP6 counterpart: a routing table mixing what used to be
    GEMV-eligible slots (`M_e` in `{1, 2, 5}`, `_GEMV_MXFP6_BATCH_M_MAX=5`)
    and HMX-only slots (`M_e` in `{50, 200}`) in the same launch."""
    run_ffn_case_mxfp6[
        MC=FFN_MC_MXFP6_LARGE,
        KC1=FFN_KC1_MXFP6,
        NC2=FFN_NC2,
        NCg=FFN_NCG_GEMMA4_TP4,
        NCgu=FFN_NCGU_GEMMA4_TP4,
        hidden=2816,
        moe_dim=176,
    ](
        M_per_slot=[1, 50, 2, 200, 5],
        expert_id_list=[0, 1, 2, 3, 4],
        label="mxfp6 mixed m-bands gemma4 tp4",
        results=results,
    )


def test_ffn_router_fp16_combine_mixed_arms(
    mut results: List[_StageResult],
) raises:
    """`FUSE_COMBINE` active, at the same mixed-`M_e` shape
    `test_ffn_router_fp16_mixed_arms` uses end-to-end (level 1, the fixed
    reference). `num_active=30` active slots out of `num_tokens * TOP_K =
    180` routed rows (mean `M_e = 6`) is chosen so real binomial spread
    across 30 slots reliably puts some slots above the former `M_e = 8`
    GEMV band and most below it, in the SAME launch.
    """
    run_combine_case[
        TOP_K=2,
        NCg=FFN_NCG_GEMMA4_TP4,
        MC=FFN_MC_LARGE,
        KC1=FFN_KC1,
        NC2=FFN_NC2,
        NCgu=FFN_NCGU_GEMMA4_TP4,
    ](
        hidden=2816,
        moe_dim=176,
        num_tokens=90,
        num_slots=30,
        num_active=30,
        launches=10,
        label="combine fp16 mixed m-bands gemma4 tp4",
        results=results,
    )


def _count_non_finite(
    p: Pointer[Float16, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
    col_lo: Int = 0,
) -> Int:
    """Non-finite elements in columns `[col_lo, hidden)` of every row. Next
    to `_combine_compare`, pass `col_lo = hidden // 64 * 64`: it already
    counts a NaN in a vector column, and its ulp bound on a tail column
    cannot see one."""
    var bad = 0
    for t in range(num_tokens):
        for c in range(col_lo, hidden):
            if not isfinite(p.unsafe_offset(t * hidden + c)[]):
                bad += 1
    return bad


def _ep_stack_elems[B_MXFP6: Bool, N: Int, K: Int]() -> Int:
    """Float16 elements per expert in a stack of `[N, K]` expert weights:
    the raw weight, or its MXFP6 packing (`_build_mxfp6_fixed_grid`)."""
    comptime if B_MXFP6:
        return (
            ceildiv(N, 32)
            * get_compressed_tensor_size(1, 32, K)
            // size_of[Float16]()
        )
    else:
        return N * K


def _ep_weight_stack[
    B_MXFP6: Bool, N: Int, K: Int
](
    ctx: DeviceContext,
    raw_h: Pointer[Float16, MutUnsafeAnyOrigin],
    num_units: Int,
) raises -> DeviceBuffer[.float16]:
    """The device stack of `num_units` `[N, K]` expert weights the expert
    kernels read: the raw fp16 weights, or their MXFP6 packing."""
    comptime if B_MXFP6:
        return _build_mxfp6_fixed_grid[N, K](
            ctx, raw_h, num_units, DRAGONFLY_NUM_CORES
        )
    else:
        var stack = ctx.enqueue_create_buffer[.float16](num_units * N * K)
        ctx.enqueue_copy(stack, raw_h)
        ctx.synchronize()
        return stack^


def _ep_fused_combine[
    TOP_K: Int, B_MXFP6: Bool
](
    ctx: DeviceContext,
    cfg: FFNTileShape,
    A: Pointer[Float16, MutUnsafeAnyOrigin],
    W_gate_up: Pointer[Float16, MutUnsafeAnyOrigin],
    W_down: Pointer[Float16, MutUnsafeAnyOrigin],
    C: Pointer[Float16, MutUnsafeAnyOrigin],
    partials: Pointer[Float16, MutUnsafeAnyOrigin],
    starts: Pointer[UInt32, MutUnsafeAnyOrigin],
    eids: Pointer[Int32, MutUnsafeAnyOrigin],
    restore: Pointer[UInt32, MutUnsafeAnyOrigin],
    router_weight: Pointer[Float16, MutUnsafeAnyOrigin],
    num_slots: Int,
    hidden: Int,
    moe_dim: Int,
    num_tokens: Int,
) raises:
    """`ffn_mega_combine_dispatch` at `cfg`, as `moe.ffn.mega.combine`
    (or its `.mxfp6` twin) drives it."""
    ffn_mega_combine_dispatch[TOP_K=TOP_K, loss_scale_recip=1, B_MXFP6=B_MXFP6](
        ctx,
        A,
        W_gate_up,
        W_down,
        C,
        partials,
        starts,
        eids,
        restore,
        router_weight,
        restore,
        num_slots,
        hidden,
        moe_dim,
        cfg.mc,
        cfg.kc1,
        cfg.nc2,
        cfg.ncg,
        cfg.ncgu,
        num_tokens,
        num_tokens * TOP_K,
        cfg.hmx_strips,
        cfg.nc1,
        cfg.arb,
        cfg.a_stages,
        cfg.bd_slots,
    )
    ctx.synchronize()


def run_ep_combine_case[
    TOP_K: Int, hidden: Int, moe_dim: Int, B_MXFP6: Bool = False
](
    num_tokens: Int,
    num_slots: Int,
    num_ranks: Int,
    label: String,
    mut results: List[_StageResult],
) raises -> Int:
    """Replicate-and-skip expert parallelism through both combine paths.

    Tokens route over all `num_slots` experts. Rank `r` owns experts
    `[lo, lo + num_slots // num_ranks)` as a local weight stack (a separate
    buffer), and its slot table maps an owned expert `e` to `e - lo` and
    every other slot to -1: the rows routed to an unowned expert are never
    written, and their router weight is 0. Unlike the other tests' -1 slots,
    these have rows, and every buffer they would be read from is pre-filled
    with NaN.

    The reference is the fused kernel with the full table and stack and the
    same masked weights, where every row is computed and finite. The fused
    EP run, and the unfused EP run (`ffn_mega_dispatch`, unpermuted on the
    host, through `moe.combine`'s kernel), must match it bit for bit.
    Runs ranks 0 and `num_ranks - 1` at the tile point the registration
    picks; returns how many of them owned no routed row, whose output must
    be exactly 0.

    With `B_MXFP6` the stacks are the MXFP6 packing of the same raw
    weights, and a rank's local stack is its experts' slice of the packed
    full stack, which is what stacking a checkpoint's per-expert packed
    weights gives.
    """
    var total_tokens = num_tokens * TOP_K
    var e_local = num_slots // num_ranks
    var rng = UInt32(0x5EED1E9)

    var route = List[Int]()
    for _ in range(num_tokens):
        var chosen = List[Int]()
        while len(chosen) < TOP_K:
            _ = _rand_fp16(rng, 1.0)
            var e = Int(rng % UInt32(num_slots))
            var dup = False
            for c in chosen:
                if c == e:
                    dup = True
            if not dup:
                chosen.append(e)
        for c in chosen:
            route.append(c)
    var m_per_slot = List[Int]()
    for _ in range(num_slots):
        m_per_slot.append(0)
    for i in range(total_tokens):
        m_per_slot[route[i]] += 1

    var starts_h = List(length=num_slots + 1, fill=UInt32(0))
    var eids_full_h = List(
        length=num_slots, fill_with=lambda (e: Int) -> Int32: Int32(e)
    )
    var eids_ep_h = List(length=num_slots, fill=Int32(0))
    starts_h[0] = UInt32(0)
    for e in range(num_slots):
        starts_h[e + 1] = starts_h[e] + UInt32(m_per_slot[e])
    var cursor = List[Int]()
    for e in range(num_slots):
        cursor.append(Int(starts_h[e]))
    var order = List[Int]()
    for _ in range(total_tokens):
        order.append(0)
    for i in range(total_tokens):
        order[cursor[route[i]]] = i
        cursor[route[i]] += 1
    var restore_h = List(length=total_tokens, fill=UInt32(0))
    for p in range(total_tokens):
        restore_h[order[p]] = UInt32(p)

    # MXFP6 stacks pad the gate rows and the up rows each to whole 32-row
    # tiles, as the checkpoint does (`FFNMegaMoEMxfp6Op`).
    comptime gu_rows = (
        2 * ((moe_dim + 31) // 32 * 32) if B_MXFP6 else 2 * moe_dim
    )
    var x_elems = num_tokens * hidden
    var a_elems = total_tokens * hidden
    var gu_raw = gu_rows * hidden
    var dn_raw = hidden * moe_dim
    var gu_per = _ep_stack_elems[B_MXFP6, gu_rows, hidden]()
    var dn_per = _ep_stack_elems[B_MXFP6, hidden, moe_dim]()
    var X_h = List(length=x_elems, fill=Float16(0))
    var A_h = List(length=a_elems, fill=Float16(0))
    var Wgu_h = List(length=num_slots * gu_raw, fill=Float16(0))
    var Wdn_h = List(length=num_slots * dn_raw, fill=Float16(0))
    # The host image of the full stacks a rank's local stack is sliced from:
    # the raw weights themselves, or their MXFP6 packing.
    var Wgu_stack_h = List[Float16]()
    var Wdn_stack_h = List[Float16]()
    comptime if B_MXFP6:
        Wgu_stack_h = List(length=num_slots * gu_per, fill=Float16(0))
        Wdn_stack_h = List(length=num_slots * dn_per, fill=Float16(0))
    var Wgu_loc_h = List(length=e_local * gu_per, fill=Float16(0))
    var Wdn_loc_h = List(length=e_local * dn_per, fill=Float16(0))
    var W_h = List(length=total_tokens, fill=Float16(0))
    var Wm_h = List(length=total_tokens, fill=Float16(0))
    var poison_h = List(length=a_elems, fill=nan[.float16]())
    var c_h = List(length=a_elems, fill=Float16(0))
    var expert_out_h = List(length=a_elems, fill=Float16(0))
    var ref_h = List(length=x_elems, fill=Float16(0))
    var out_h = List(length=x_elems, fill=Float16(0))

    for i in range(x_elems):
        X_h[i] = _rand_fp16(rng, 0.5)
    # MXFP6 also packs the padding rows, and an all-zero block has no
    # scale, so every row gets noise; the kernels never output pad rows.
    for i in range(num_slots * gu_raw):
        Wgu_h[i] = _rand_fp16(rng, 0.05)
    for i in range(num_slots * dn_raw):
        Wdn_h[i] = _rand_fp16(rng, 0.05)
    for i in range(total_tokens):
        W_h[i] = Float16((Float32(_rand_fp16(rng, 1.0)) + 1.0) * 0.5)
    for p in range(total_tokens):
        var t = order[p] // TOP_K
        for h in range(hidden):
            A_h[p * hidden + h] = X_h[t * hidden + h]

    var cfg = ffn_select_tile(hidden, moe_dim, total_tokens, B_MXFP6)
    var vec_cols = hidden // 64 * 64
    var starved = 0

    with DeviceContext.qaic() as ctx:
        var A_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var Wgu_dev = _ep_weight_stack[B_MXFP6, gu_rows, hidden](
            ctx, Wgu_h.unsafe_ptr(), num_slots
        )
        var Wdn_dev = _ep_weight_stack[B_MXFP6, hidden, moe_dim](
            ctx, Wdn_h.unsafe_ptr(), num_slots
        )
        comptime if B_MXFP6:
            ctx.enqueue_copy(Wgu_stack_h, Wgu_dev)
            ctx.enqueue_copy(Wdn_stack_h, Wdn_dev)
        else:
            Wgu_stack_h = Wgu_h^
            Wdn_stack_h = Wdn_h^
        var Wgu_loc_dev = ctx.enqueue_create_buffer[.float16](e_local * gu_per)
        var Wdn_loc_dev = ctx.enqueue_create_buffer[.float16](e_local * dn_per)
        var starts_dev = ctx.enqueue_create_buffer[.uint32](num_slots + 1)
        var eids_full_dev = ctx.enqueue_create_buffer[.int32](num_slots)
        var eids_ep_dev = ctx.enqueue_create_buffer[.int32](num_slots)
        var restore_dev = ctx.enqueue_create_buffer[.uint32](total_tokens)
        var Wm_dev = ctx.enqueue_create_buffer[.float16](total_tokens)
        var partials_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var c_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var expert_out_dev = ctx.enqueue_create_buffer[.float16](a_elems)
        var ref_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        var out_dev = ctx.enqueue_create_buffer[.float16](x_elems)
        ctx.enqueue_copy(A_dev, A_h)
        ctx.enqueue_copy(starts_dev, starts_h)
        ctx.enqueue_copy(eids_full_dev, eids_full_h)
        ctx.enqueue_copy(restore_dev, restore_h)
        ctx.synchronize()

        var A_p = A_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wgu_p = Wgu_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wdn_p = Wdn_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wgu_loc_p = Wgu_loc_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wdn_loc_p = Wdn_loc_dev.unsafe_ptr().as_unsafe_any_origin()
        var starts_p = starts_dev.unsafe_ptr().as_unsafe_any_origin()
        var eids_full_p = eids_full_dev.unsafe_ptr().as_unsafe_any_origin()
        var eids_ep_p = eids_ep_dev.unsafe_ptr().as_unsafe_any_origin()
        var restore_p = restore_dev.unsafe_ptr().as_unsafe_any_origin()
        var Wm_p = Wm_dev.unsafe_ptr().as_unsafe_any_origin()
        var partials_p = partials_dev.unsafe_ptr().as_unsafe_any_origin()
        var c_p = c_dev.unsafe_ptr().as_unsafe_any_origin()
        var expert_out_p = expert_out_dev.unsafe_ptr().as_unsafe_any_origin()
        var ref_p = ref_dev.unsafe_ptr().as_unsafe_any_origin()
        var out_p = out_dev.unsafe_ptr().as_unsafe_any_origin()

        comptime combine_func = combine_kernel[
            dtype=DType.float16,
            acc_dtype=DType.float32,
            num_cores=DRAGONFLY_NUM_CORES,
        ]
        var combine_compiled = ctx.compile_function[combine_func]()

        for r in [0, num_ranks - 1]:
            var lo = r * e_local
            var hi = lo + e_local
            var owned_rows = 0
            for i in range(total_tokens):
                if route[i] >= lo and route[i] < hi:
                    Wm_h[i] = W_h[i]
                    owned_rows += 1
                else:
                    Wm_h[i] = Float16(0.0)
            for e in range(num_slots):
                var owned = e >= lo and e < hi
                eids_ep_h[e] = Int32(e - lo if owned else -1)
            for i in range(e_local * gu_per):
                Wgu_loc_h[i] = Wgu_stack_h[lo * gu_per + i]
            for i in range(e_local * dn_per):
                Wdn_loc_h[i] = Wdn_stack_h[lo * dn_per + i]
            if owned_rows == 0:
                starved += 1
            ctx.enqueue_copy(Wm_dev, Wm_h)
            ctx.enqueue_copy(eids_ep_dev, eids_ep_h)
            ctx.enqueue_copy(Wgu_loc_dev, Wgu_loc_h)
            ctx.enqueue_copy(Wdn_loc_dev, Wdn_loc_h)
            ctx.enqueue_copy(partials_dev, poison_h)
            ctx.enqueue_copy(ref_dev, poison_h)
            ctx.synchronize()
            var rank_label = (
                label
                + " rank "
                + String(r)
                + " owned_rows "
                + String(owned_rows)
            )

            _ep_fused_combine[TOP_K, B_MXFP6](
                ctx,
                cfg,
                A_p,
                Wgu_p,
                Wdn_p,
                ref_p,
                partials_p,
                starts_p,
                eids_full_p,
                restore_p,
                Wm_p,
                num_slots,
                hidden,
                moe_dim,
                num_tokens,
            )
            ctx.enqueue_copy(ref_h, ref_dev)
            ctx.synchronize()
            var ref_bad = _count_non_finite(
                ref_h.unsafe_ptr(), num_tokens, hidden
            )
            if owned_rows == 0:
                for i in range(x_elems):
                    if bitcast[.uint16, 1](ref_h[i]) != 0:
                        ref_bad += 1
            results.append(
                _StageResult(
                    rank_label.copy(), "EP_REFERENCE", 0.0, 0.0, ref_bad
                )
            )
            _report(results[len(results) - 1])

            var bits = 0
            var err: Float32 = 0.0
            var tol: Float32 = 0.0

            ctx.enqueue_copy(partials_dev, poison_h)
            ctx.enqueue_copy(out_dev, poison_h)
            ctx.synchronize()
            _ep_fused_combine[TOP_K, B_MXFP6](
                ctx,
                cfg,
                A_p,
                Wgu_loc_p,
                Wdn_loc_p,
                out_p,
                partials_p,
                starts_p,
                eids_ep_p,
                restore_p,
                Wm_p,
                num_slots,
                hidden,
                moe_dim,
                num_tokens,
            )
            ctx.enqueue_copy(out_h, out_dev)
            ctx.synchronize()
            _combine_compare(
                out_h.unsafe_ptr(),
                ref_h.unsafe_ptr(),
                num_tokens,
                hidden,
                bits,
                err,
                tol,
            )
            bits += _count_non_finite(
                out_h.unsafe_ptr(), num_tokens, hidden, vec_cols
            )
            results.append(
                _StageResult(rank_label.copy(), "EP_FUSED", err, tol, bits)
            )
            _report(results[len(results) - 1])

            ctx.enqueue_copy(c_dev, poison_h)
            ctx.enqueue_copy(out_dev, poison_h)
            ctx.synchronize()
            ffn_mega_dispatch[loss_scale_recip=1, B_MXFP6=B_MXFP6](
                ctx,
                A_p,
                Wgu_loc_p,
                Wdn_loc_p,
                c_p,
                starts_p,
                eids_ep_p,
                num_slots,
                hidden,
                moe_dim,
                total_tokens,
                cfg.mc,
                cfg.kc1,
                cfg.nc2,
                cfg.ncg,
                cfg.ncgu,
                cfg.hmx_strips,
                cfg.nc1,
                cfg.arb,
                cfg.a_stages,
                cfg.bd_slots,
            )
            ctx.synchronize()
            ctx.enqueue_copy(c_h, c_dev)
            ctx.synchronize()
            for p in range(total_tokens):
                var dst = order[p] * hidden
                for h in range(hidden):
                    expert_out_h[dst + h] = c_h[p * hidden + h]
            ctx.enqueue_copy(expert_out_dev, expert_out_h)
            ctx.synchronize()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                combine_compiled,
                expert_out_p,
                Wm_p,
                out_p,
                num_tokens,
                TOP_K,
                hidden,
            )
            ctx.synchronize()
            ctx.enqueue_copy(out_h, out_dev)
            ctx.synchronize()
            _combine_compare(
                out_h.unsafe_ptr(),
                ref_h.unsafe_ptr(),
                num_tokens,
                hidden,
                bits,
                err,
                tol,
            )
            bits += _count_non_finite(
                out_h.unsafe_ptr(), num_tokens, hidden, vec_cols
            )
            results.append(
                _StageResult(rank_label.copy(), "EP_UNFUSED", err, tol, bits)
            )
            _report(results[len(results) - 1])

        _ = A_dev^
        _ = Wgu_dev^
        _ = Wdn_dev^
        _ = Wgu_loc_dev^
        _ = Wdn_loc_dev^
        _ = starts_dev^
        _ = eids_full_dev^
        _ = eids_ep_dev^
        _ = restore_dev^
        _ = Wm_dev^
        _ = partials_dev^
        _ = c_dev^
        _ = expert_out_dev^
        _ = ref_dev^
        _ = out_dev^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = A_h^
    _ = Wgu_loc_h^
    _ = Wdn_loc_h^
    _ = Wm_h^
    _ = poison_h^
    _ = expert_out_h^
    _ = starts_h^
    _ = eids_full_h^
    _ = eids_ep_h^
    _ = restore_h^
    return starved


def test_ep_combine_small(mut results: List[_StageResult]) raises:
    """Every checked rank owns rows, so -1 slots with rows share tiles with
    owned ones."""
    _ = run_ep_combine_case[TOP_K=8, hidden=384, moe_dim=176](
        num_tokens=45,
        num_slots=16,
        num_ranks=4,
        label="ep combine small hidden=384 top_k=8 tokens=45 ranks=4",
        results=results,
    )


def test_ep_combine_col_tail(mut results: List[_StageResult]) raises:
    """`hidden % 64 != 0`, so phase B and `moe.combine` both finish the
    row with their scalar column tails, which the other cases never reach."""
    _ = run_ep_combine_case[TOP_K=8, hidden=416, moe_dim=176](
        num_tokens=45,
        num_slots=16,
        num_ranks=4,
        label="ep combine col tail hidden=416 top_k=8 tokens=45 ranks=4",
        results=results,
    )


def test_ep_combine_starved_ranks(mut results: List[_StageResult]) raises:
    """One token over two experts: at least one checked rank owns no routed
    row, so it runs no phase-A work and must still write an exact 0."""
    var starved = run_ep_combine_case[TOP_K=2, hidden=384, moe_dim=176](
        num_tokens=1,
        num_slots=16,
        num_ranks=4,
        label="ep combine starved hidden=384 top_k=2 tokens=1 ranks=4",
        results=results,
    )
    results.append(
        _StageResult(
            "ep combine starved: a checked rank owns no routed row",
            "EP_STARVED",
            0.0,
            0.0,
            0 if starved >= 1 else 1,
        )
    )
    _report(results[len(results) - 1])


def test_ep_combine_gemma4_ep4(mut results: List[_StageResult]) raises:
    """The unsharded gemma4 expert shape, 128 experts over 4 ranks, at an
    8-token decode batch."""
    _ = run_ep_combine_case[TOP_K=8, hidden=2816, moe_dim=704](
        num_tokens=8,
        num_slots=128,
        num_ranks=4,
        label="ep combine gemma4 ep4 hidden=2816 moe_dim=704 tokens=8",
        results=results,
    )


def test_ep_combine_mxfp6_moe_dim_176(mut results: List[_StageResult]) raises:
    """The MXFP6 expert path, 128 experts over 4 ranks: each rank's packed
    stack holds only its own 32 experts. At `moe_dim=176`, the MXFP6 tile
    point the other MXFP6 cases here use; the whole-expert 704 runs in
    `test_gemma4_moe_ep`'s MXFP6 block cases."""
    _ = run_ep_combine_case[TOP_K=8, hidden=2816, moe_dim=176, B_MXFP6=True](
        num_tokens=8,
        num_slots=128,
        num_ranks=4,
        label="ep combine mxfp6 gemma4 hidden=2816 moe_dim=176 tokens=8",
        results=results,
    )


@inline(.never)
def _skip_zero_ab_body[
    TOP_K: Int, ALIGN: Int
](
    pb_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    w_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    skip_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    live_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
):
    """Core 0 stages the partials into VTCM, one lane sums every token with
    both `_ffn_combine_token_rm` paths into two VTCM rows, and the DMA thread
    stores both. The other cores idle."""
    if Int(npu_core_idx()) != 0:
        return
    var tid = UInt32(npu_thread_idx())
    var pb_bytes = num_tokens * TOP_K * hidden * 2
    var out_bytes = num_tokens * hidden * 2
    var pb_v: Pointer[
        UInt8, MutUnsafeAnyOrigin
    ] = qshim_get_base_vtcm_addr().unsafe_offset(FFN_OFFSET0_PAD)
    var skip_v = pb_v.unsafe_offset(ceildiv(pb_bytes, 128) * 128)
    var live_v = skip_v.unsafe_offset(ceildiv(out_bytes, 128) * 128)
    if tid == UInt32(FFN_DMA_TID):
        var h = DMAOps.submit_linear(
            tid, pb_ddr.unsafe_bitcast[UInt8](), UInt32(pb_bytes), pb_v, True, 0
        )
        _ = qshim_udma_wait(h)
    sync_threads(tid)
    # Thread 1 is a vector lane under both of the FFN kernels' thread models.
    if tid == 1:
        var n_vec = hidden // 64
        for t in range(num_tokens):
            var weights = Array[Scalar[_COMBINE_ACC], TOP_K](uninitialized=True)
            comptime for k in range(TOP_K):
                weights[k] = w_ddr.unsafe_offset(t * TOP_K + k)[].cast[
                    _COMBINE_ACC
                ]()
            var src = pb_v.unsafe_bitcast[Float16]().unsafe_offset(
                t * TOP_K * hidden
            )
            _ffn_combine_token_rm[.float16, TOP_K, .float16, ALIGN, True](
                src,
                weights,
                skip_v.unsafe_bitcast[Float16]().unsafe_offset(t * hidden),
                n_vec,
                n_vec * 64,
                hidden,
            )
            _ffn_combine_token_rm[.float16, TOP_K, .float16, ALIGN, False](
                src,
                weights,
                live_v.unsafe_bitcast[Float16]().unsafe_offset(t * hidden),
                n_vec,
                n_vec * 64,
                hidden,
            )
    sync_threads(tid)
    if tid == UInt32(FFN_DMA_TID):
        var h_skip = DMAOps.submit_linear(
            tid,
            skip_v,
            UInt32(out_bytes),
            skip_ddr.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        var h_live = DMAOps.submit_linear(
            tid,
            live_v,
            UInt32(out_bytes),
            live_ddr.unsafe_bitcast[UInt8](),
            True,
            0,
        )
        _ = qshim_udma_wait(h_skip)
        _ = qshim_udma_wait(h_live)


def _skip_zero_ab_kernel[
    TOP_K: Int, ALIGN: Int
](
    pb_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    w_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    skip_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    live_ddr: Pointer[Float16, MutUnsafeAnyOrigin],
    num_tokens: Int,
    hidden: Int,
):
    _skip_zero_ab_body[TOP_K, ALIGN](
        pb_ddr, w_ddr, skip_ddr, live_ddr, num_tokens, hidden
    )


def run_skip_zero_ab_case[
    TOP_K: Int
](
    hidden: Int,
    num_tokens: Int,
    label: String,
    mut results: List[_StageResult],
) raises:
    """Phase B's guarded path (`SKIP_ZERO=True`) against its all-live path
    (`False`, the loop the kernel ran before zero weights were skipped) on
    the same FINITE partials, with every third weight exactly 0 and one of
    those -0. The two must agree bit for bit in every column, tail included:
    this is what makes skipping a zero term bit-exact with multiplying by
    it, under the hardware's own vector arithmetic and not only IEEE's."""
    var pb_elems = num_tokens * TOP_K * hidden
    var out_elems = num_tokens * hidden
    var n_w = num_tokens * TOP_K
    var rng = UInt32(0xAB5EED)
    var pb_h = List(length=pb_elems, fill=Float16(0))
    var w_h = List(length=n_w, fill=Float16(0))
    var skip_h = List(length=out_elems, fill=Float16(0))
    var live_h = List(length=out_elems, fill=Float16(0))
    for i in range(pb_elems):
        pb_h[i] = _rand_fp16(rng, 1.0)
    for i in range(n_w):
        if i % 3 == 0:
            w_h[i] = Float16(0.0)
        else:
            w_h[i] = Float16((Float32(_rand_fp16(rng, 1.0)) + 1.0) * 0.5)
    w_h[3] = bitcast[.float16, 1](UInt16(0x8000))

    with DeviceContext.qaic() as ctx:
        var pb_dev = ctx.enqueue_create_buffer[.float16](pb_elems)
        var w_dev = ctx.enqueue_create_buffer[.float16](n_w)
        var skip_dev = ctx.enqueue_create_buffer[.float16](out_elems)
        var live_dev = ctx.enqueue_create_buffer[.float16](out_elems)
        ctx.enqueue_copy(pb_dev, pb_h)
        ctx.enqueue_copy(w_dev, w_h)
        ctx.synchronize()
        var pb_p = pb_dev.unsafe_ptr().as_unsafe_any_origin()
        var w_p = w_dev.unsafe_ptr().as_unsafe_any_origin()
        var skip_p = skip_dev.unsafe_ptr().as_unsafe_any_origin()
        var live_p = live_dev.unsafe_ptr().as_unsafe_any_origin()
        # The row alignment `_ffn_combine_rm` would pick for this `hidden`.
        if (hidden * 2) % 128 == 0:
            comptime func = _skip_zero_ab_kernel[TOP_K, 128]
            var compiled = ctx.compile_function[func]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=1),
                compiled,
                pb_p,
                w_p,
                skip_p,
                live_p,
                num_tokens,
                hidden,
            )
        else:
            comptime func = _skip_zero_ab_kernel[TOP_K, 2]
            var compiled = ctx.compile_function[func]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=1),
                compiled,
                pb_p,
                w_p,
                skip_p,
                live_p,
                num_tokens,
                hidden,
            )
        ctx.synchronize()
        ctx.enqueue_copy(skip_h, skip_dev)
        ctx.enqueue_copy(live_h, live_dev)
        ctx.synchronize()
        _ = pb_dev^
        _ = w_dev^
        _ = skip_dev^
        _ = live_dev^

    var bits = 0
    var max_err: Float32 = 0.0
    for i in range(out_elems):
        var s = skip_h[i]
        var l = live_h[i]
        var d = abs(Float32(s) - Float32(l))
        if d > max_err:
            max_err = d
        if bitcast[.uint16, 1](s) != bitcast[.uint16, 1](l) or not isfinite(s):
            if bits < 4:
                print(
                    "  skip/live differ at token",
                    i // hidden,
                    "col",
                    i % hidden,
                    "skip",
                    Float32(s),
                    "live",
                    Float32(l),
                )
            bits += 1
    results.append(
        _StageResult(label.copy(), "SKIP_ZERO_AB", max_err, 0.0, bits)
    )
    _report(results[len(results) - 1])
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = pb_h^
    _ = w_h^


def test_skip_zero_matches_live_path(mut results: List[_StageResult]) raises:
    """Vector columns only (384, 2816) and a scalar column tail (416). Each
    case's partials fit one linear DMA descriptor."""
    run_skip_zero_ab_case[TOP_K=8](
        hidden=384,
        num_tokens=3,
        label="skip/live ab hidden=384",
        results=results,
    )
    run_skip_zero_ab_case[TOP_K=8](
        hidden=416,
        num_tokens=3,
        label="skip/live ab hidden=416",
        results=results,
    )
    run_skip_zero_ab_case[TOP_K=8](
        hidden=2816,
        num_tokens=1,
        label="skip/live ab hidden=2816",
        results=results,
    )


def _pad_width(total: Int, tile: Int) -> Int:
    return (total + tile - 1) // tile * tile


def _check_selected_tile(
    hidden: Int, moe_dim: Int, m_rows: Int, mxfp6: Bool
) raises:
    """Assert one `ffn_select_tile` result is legal for the arena and for
    every alignment the kernel's own debug asserts require."""
    var s = ffn_select_tile(hidden, moe_dim, m_rows, mxfp6)
    var k_pad = (hidden + 31) // 32 * 32
    assert_true(FFNArena(s, hidden).fits(), "arena overflows the budget")
    assert_true(s.mc >= 32 and s.mc % 32 == 0, "mc must be a 32-multiple")
    assert_true(s.kc1 % 64 == 0, "kc1 must be a 64-multiple")
    # kc1 may round past the contraction -- the k-loop clamps the tail -- but
    # only by at most one alignment step, or the staging is wasted.
    assert_true(s.kc1 <= (k_pad + 127) // 128 * 128, "kc1 must not over-pad")
    assert_true(not mxfp6 or s.kc1 % 128 == 0, "mxfp6 kc1 must be chunked")
    assert_true(s.nc1 % 32 == 0, "nc1 must be a 32-multiple")
    assert_true(s.nc1 <= s.leg(), "nc1 must not exceed the per-leg width")
    assert_true(s.nc2 % 32 == 0, "nc2 must be a 32-multiple")
    assert_true(s.ncg == (moe_dim + 63) // 64 * 64, "ncg must be round64")
    assert_true(
        s.ncgu == 2 * ((moe_dim + 31) // 32 * 32), "ncgu must be 2*round32"
    )
    assert_true(s.mc % s.hmx_strips == 0, "strips must divide mc")
    assert_true(
        (s.mc // s.hmx_strips) % 32 == 0, "strip rows must be 32-aligned"
    )
    assert_true(
        s.bd_slots >= 1 and s.bd_slots <= FFN_MAX_BD_SLOTS, "bd_slots bound"
    )
    assert_true(
        s.a_stages >= 1 and s.a_stages <= FFN_MAX_A_STAGES, "a_stages bound"
    )
    assert_true(s.arb % 32 == 0 and s.arb <= s.mc, "arb must tile mc")
    # A smaller tile always fits wherever a larger one does, so a chosen
    # tile that a smaller one beats on padded width is strictly wasteful:
    # it buys the extra width with a pass whose output is discarded.
    var n1 = 32
    while n1 < s.nc1:
        assert_true(
            _pad_width(s.ncg, s.nc1) <= _pad_width(s.ncg, n1),
            "nc1 loses on padded stage-1 width to a smaller tile",
        )
        n1 += 32
    var n2 = FFN_MIN_NC2
    while n2 < s.nc2:
        assert_true(
            _pad_width(k_pad, s.nc2) <= _pad_width(k_pad, n2),
            "nc2 loses on padded stage-3 width to a smaller tile",
        )
        n2 += 32


def test_select_tile_invariants() raises:
    """`ffn_select_tile` is total over the shapes the ops accept, and every
    point it returns is legal for the arena the kernel builds from it."""
    _check_selected_tile(2816, 176, 32768, False)
    _check_selected_tile(2816, 176, 32768, True)
    _check_selected_tile(2816, 704, 32768, False)
    _check_selected_tile(2816, 704, 32768, True)
    _check_selected_tile(2816, 176, 8, False)
    _check_selected_tile(384, 176, 1024, False)
    _check_selected_tile(384, 64, 512, False)
    _check_selected_tile(384, 220, 1024, False)
    _check_selected_tile(1024, 512, 4096, False)
    # moe_dim wider than the HMX output tile, and a hidden that is not a
    # 32-multiple so the contraction carries a ragged tail.
    _check_selected_tile(2816, 2048, 4096, False)
    _check_selected_tile(2000, 176, 4096, False)
    # qwen4_exp's real geometries: the TP=8 shard (moe_dim 80) at decode
    # and prefill row counts, and the unsharded moe_dim 640.
    _check_selected_tile(2560, 80, 10, True)
    _check_selected_tile(2560, 80, 20430, True)
    _check_selected_tile(2560, 640, 20430, True)
    print("  select_tile invariants -> PASS")


def _print_selected_tile(
    hidden: Int, moe_dim: Int, m_rows: Int, mxfp6: Bool
) raises:
    var s = ffn_select_tile(hidden, moe_dim, m_rows, mxfp6)
    print(
        "  selected tile hidden=",
        hidden,
        " moe_dim=",
        moe_dim,
        " rows=",
        m_rows,
        " -> mc=",
        s.mc,
        " kc1=",
        s.kc1,
        " nc1=",
        s.nc1,
        " nc2=",
        s.nc2,
        " ncg=",
        s.ncg,
        " ncgu=",
        s.ncgu,
        " arb=",
        s.arb,
        " a_stages=",
        s.a_stages,
        " bd_slots=",
        s.bd_slots,
        " strips=",
        s.hmx_strips,
    )


def main() raises:
    _print_selected_tile(2560, 80, 10, True)
    _print_selected_tile(2560, 80, 20430, True)
    _print_selected_tile(2560, 640, 20430, True)
    test_select_tile_invariants()
    var results = List[_StageResult]()
    test_unsharded_selected_point(results)
    test_combine_unsharded_selected_point(results)
    test_gemma4_tp4_multi_n1_pass(results)
    test_gemma4_tp4_ragged_n1_pass(results)
    test_moe96_pad_only_n1_pass(results)
    test_qwen_tp8_pad_only_n1_pass(results)
    test_combine_qwen_tp8_pad_only(results)
    test_small_shape_ragged(results)
    test_silu_small_ragged(results)
    test_swigluoai_small_ragged(results)
    test_small_shape_no_pad(results)
    test_small_shape_moe96(results)
    test_gemma4_tp4_prefill(results)
    test_gemma4_tp4_prefill_hmx_strips1(results)
    test_gemma4_tp4_decode_rows(results)
    test_gemma4_tp4_fallback_tile(results)
    test_combine_small_ragged(results)
    test_combine_gather_mc_not_page_aligned(results)
    test_combine_top_k_3_odd_width(results)
    test_combine_top_k_1_narrow(results)
    test_combine_gemma4_tp4_launches(results)
    test_ffn_mxfp6_gemma4_tp4_decode_rows(results)
    test_silu_mxfp6_gemma4_tp4_decode_rows(results)
    test_silu_mxfp6_qwen4_exp_512_experts(results)
    test_ffn_combine_mxfp6_gemma4_tp4(results)
    test_ffn_gemv_arm_mxfp6_gemma4_tp4_decode(results)
    test_ffn_gemv_arm_mxfp6_gemma4_tp4_batch8(results)
    test_ffn_gemv_arm_mxfp6_small_ragged(results)
    test_combine_split_gemma4_tp4_decode(results)
    test_combine_split_uneven(results)
    test_combine_split_multi_n1_pass(results)
    test_ffn_combine_mxfp6_split_decode(results)
    test_ffn_gemv_fp16_m1(results)
    test_ffn_gemv_fp16_m8(results)
    test_ffn_gemv_fp16_mixed(results)
    test_ffn_gemv_fp16_m6_s3(results)
    test_ffn_gemv_fp16_ragged_moe_dim_generalizes(results)
    test_ffn_gemv_mxfp6_m1(results)
    test_ffn_gemv_mxfp6_m5(results)
    test_ffn_gemv_mxfp6_mixed(results)
    test_ffn_router_fp16_mixed_arms(results)
    test_ffn_router_fp16_mxfp6_mixed_arms(results)
    test_ffn_router_fp16_combine_mixed_arms(results)
    test_ep_combine_small(results)
    test_ep_combine_col_tail(results)
    test_ep_combine_starved_ranks(results)
    test_ep_combine_gemma4_ep4(results)
    test_ep_combine_mxfp6_moe_dim_176(results)
    test_skip_zero_matches_live_path(results)

    print("\n==== fused FFN mega kernel: max error matrix ====")
    var failures = String("")
    for r in results:
        _report(r)
        if not r.passed():
            failures += " " + r.label + " [" + r.stage + "]"
    assert_true(
        failures.byte_length() == 0,
        "fused FFN mega kernel stages over tolerance:" + failures,
    )
    print("All fused FFN mega kernel correctness tests passed.")
