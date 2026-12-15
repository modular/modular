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
"""Launched test of the fused MoE FFN's two activation leaves with `silu`
against an fp32 host oracle, plus the default's bit-exactness with `gelu_op`
and the zeroed pad and untouched poison around the output."""

from std.math import exp
from std.memory import bitcast
from std.testing import TestSuite

from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from builtin_kernels.qaic.elemwise import gelu_op
from builtin_kernels.qaic.ffn_mega_moe.ffn_activation import (
    ffn_act_type,
    get_ffn_activation,
)
from builtin_kernels.qaic.ffn_mega_moe.ffn_gemv_arm import _gemv_arm_act_row
from builtin_kernels.qaic.ffn_mega_moe.ffn_vector import (
    FFN_NUM_LANES,
    _ffn_activation_gu_crouton,
)
from builtin_kernels.qaic.utils import DMAOps
from qaic_std.qshim import qshim_get_base_vtcm_addr
from qaic_max.sync import sync_threads
from qaic_std.target import npu_thread_idx
from qaic_max.target import NPU_ALL_THREADS

comptime LANES: Int = FFN_NUM_LANES
comptime POISON: UInt16 = 0x5A5A
comptime VTCM_ALIGN: Int = 2048
comptime CR_BLOCK_W: Int = 1024
comptime silu = get_ffn_activation["silu"]
comptime OAI_ALPHA: Float32 = 1.702
comptime OAI_LIMIT: Float32 = 7.0
comptime swigluoai = get_ffn_activation["swigluoai", OAI_ALPHA, OAI_LIMIT]


@inline(.always)
def _gelu_ref[
    w: SIMDLength
](
    gate: SIMD[.float16, w], up: SIMD[.float16, w], scale: SIMD[.float16, w]
) -> SIMD[.float16, w]:
    return gelu_op(gate) * (up * scale)


def _vtcm_region(offset_bytes: Int) -> Pointer[UInt8, MutUnsafeAnyOrigin]:
    return Pointer[UInt8, MutUnsafeAnyOrigin](
        unsafe_from_address=(
            (Int(qshim_get_base_vtcm_addr()) + VTCM_ALIGN - 1)
            & ~(VTCM_ALIGN - 1)
        )
        + offset_bytes
    )


def _lane_of(thread_id: Int) -> Int:
    comptime if LANES == 4:
        return thread_id - 1
    else:
        return thread_id if thread_id < LANES else -1


def _crouton_kernel[
    loss_scale_recip: Int, use_default: Bool, act: ffn_act_type
](
    gu_in: Pointer[UInt8, MutUnsafeAnyOrigin],
    out_init: Pointer[UInt8, MutUnsafeAnyOrigin],
    readback: Pointer[UInt8, MutUnsafeAnyOrigin],
    in_bytes: Int,
    out_bytes: Int,
    mc_curr: Int,
    gu: Int,
    real_w: Int,
    out_w: Int,
    out_stride: Int,
):
    var thread_id = Int(npu_thread_idx())
    var in_vtcm = _vtcm_region(0)
    var out_vtcm = _vtcm_region((in_bytes + VTCM_ALIGN - 1) & ~(VTCM_ALIGN - 1))
    if thread_id == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), gu_in, in_bytes, in_vtcm, 0
            )
        )
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), out_init, out_bytes, out_vtcm, 0
            )
        )
    sync_threads(UInt32(thread_id))
    var lane = _lane_of(thread_id)
    if lane >= 0:
        comptime if use_default:
            _ffn_activation_gu_crouton[DType.float16, LANES, loss_scale_recip](
                in_vtcm,
                out_vtcm,
                mc_curr,
                gu,
                real_w,
                out_w,
                out_stride,
                UInt32(lane),
            )
        else:
            _ffn_activation_gu_crouton[
                DType.float16, LANES, loss_scale_recip, act
            ](
                in_vtcm,
                out_vtcm,
                mc_curr,
                gu,
                real_w,
                out_w,
                out_stride,
                UInt32(lane),
            )
    sync_threads(UInt32(thread_id))
    if thread_id == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), out_vtcm, out_bytes, readback, 0
            )
        )


def _gemv_kernel[
    gelu_scale: Float64, use_default: Bool, act: ffn_act_type
](
    gu_in: Pointer[UInt8, MutUnsafeAnyOrigin],
    out_init: Pointer[UInt8, MutUnsafeAnyOrigin],
    readback: Pointer[UInt8, MutUnsafeAnyOrigin],
    in_bytes: Int,
    out_bytes: Int,
    rows: Int,
    moe_dim: Int,
    leg: Int,
    k_padded: Int,
):
    var thread_id = Int(npu_thread_idx())
    var in_vtcm = _vtcm_region(0)
    var out_vtcm = _vtcm_region((in_bytes + VTCM_ALIGN - 1) & ~(VTCM_ALIGN - 1))
    if thread_id == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), gu_in, in_bytes, in_vtcm, 0
            )
        )
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), out_init, out_bytes, out_vtcm, 0
            )
        )
    sync_threads(UInt32(thread_id))
    if thread_id == 0:
        var gu_f16 = in_vtcm.unsafe_bitcast[Float16]()
        var out_f16 = out_vtcm.unsafe_bitcast[Float16]()
        for r in range(rows):
            comptime if use_default:
                _gemv_arm_act_row[gelu_scale](
                    out_f16.unsafe_offset(r * k_padded),
                    gu_f16.unsafe_offset(r * 2 * leg),
                    moe_dim,
                    leg,
                    k_padded,
                )
            else:
                _gemv_arm_act_row[gelu_scale, act](
                    out_f16.unsafe_offset(r * k_padded),
                    gu_f16.unsafe_offset(r * 2 * leg),
                    moe_dim,
                    leg,
                    k_padded,
                )
    sync_threads(UInt32(thread_id))
    if thread_id == 0:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                UInt32(thread_id), out_vtcm, out_bytes, readback, 0
            )
        )


struct _Rng:
    var state: UInt64
    var wide: Bool

    def __init__(out self, seed: UInt64, wide: Bool = False):
        self.state = seed
        self.wide = wide

    def next(mut self) -> Int:
        self.state = self.state * 6364136223846793005 + 1442695040888963407
        return Int(self.state >> 33)

    def gate(mut self) -> UInt16:
        """Gate in `[-8, 8]` with an `-12` tail every 31st draw, or `[-16, 16]`
        when wide."""
        var r = self.next()
        if self.wide:
            return bitcast[.uint16, 1](
                Float16(Float64(r % 4001 - 2000) / 125.0)
            )
        var g = Float16(Float64(r % 2001 - 1000) / 125.0)
        if r % 31 == 0:
            g = Float16(-12.0)
        return bitcast[.uint16, 1](g)

    def up(mut self) -> UInt16:
        """Up in `[-2, 2]`, or `[-10, 10]` when wide."""
        if self.wide:
            return bitcast[.uint16, 1](
                Float16(Float64(self.next() % 2001 - 1000) / 100.0)
            )
        return bitcast[.uint16, 1](
            Float16(Float64(self.next() % 801 - 400) / 200.0)
        )


def _half(bits: UInt16) -> Float64:
    return Float64(bitcast[.float16, 1](bits))


struct _Stats:
    var max_ratio: Float64
    var ratio_gate: Float64
    var max_abs: Float64
    var abs_gate: Float64
    var abs_up: Float64
    var count: Int
    var bit_mismatches: Int
    var oai: Bool

    def __init__(out self, oai: Bool = False):
        self.oai = oai
        self.max_ratio = 0.0
        self.ratio_gate = 0.0
        self.max_abs = 0.0
        self.abs_gate = 0.0
        self.abs_up = 0.0
        self.count = 0
        self.bit_mismatches = 0

    def check(mut self, got: UInt16, gate: UInt16, up: UInt16, scale: Float64):
        var g = _half(gate)
        var u = _half(up)
        var want = (g / (1.0 + exp(-g))) * (u * scale)
        # `1 + tanh(z)` is off by up to 2^-10 (tanh and the sum each round at
        # one fp16 ulp near 1), scaled by `0.5 * g * u * scale`; the two
        # products add 2^-10 of the result.
        var lin = 0.5 * g * u * scale
        if self.oai:
            var lim = Float64(OAI_LIMIT)
            var gc = min(g, lim)
            var uc = min(max(u, -lim), lim)
            want = (
                gc
                / (1.0 + exp(-Float64(OAI_ALPHA) * gc))
                * ((uc + 1.0) * scale)
            )
            lin = 0.5 * gc * (uc + 1.0) * scale
        var err = abs(_half(got) - want)
        # swigluoai adds the fp16-rounded `0.5 * alpha` and `uc + 1`; doubling
        # the factor leaves 2x over the worst observed ratio of 0.97.
        var k = 0.001953125 if self.oai else 0.0009765625
        var bound = abs(lin) * k + abs(want) * k + 0.00000006
        self.count += 1
        if err > self.max_abs:
            self.max_abs = err
            self.abs_gate = g
            self.abs_up = u
        if err / bound > self.max_ratio:
            self.max_ratio = err / bound
            self.ratio_gate = g

    def report(self, what: String) raises:
        print(
            what,
            "elems=",
            self.count,
            "max_abs_err=",
            self.max_abs,
            "at gate=",
            self.abs_gate,
            "up=",
            self.abs_up,
            "max_err/bound=",
            self.max_ratio,
            "at gate=",
            self.ratio_gate,
        )
        if self.max_ratio > 1.0:
            raise Error(what + ": error exceeds the fp16 bound")


def _run_crouton_case[
    loss_scale_recip: Int, OAI: Bool = False
](
    ctx: DeviceContext,
    mc_curr: Int,
    leg_cols: Int,
    real_w: Int,
    out_w: Int,
    out_stride: Int,
    mut stats: _Stats,
    seed: UInt64,
) raises:
    """One pass of `mc_curr` rows; `real_w` and `out_w` follow the kernel's
    `round32(rows)` and pad rules, `out_stride` leaves a poisoned remainder."""
    comptime scale = 1.0 / Float64(loss_scale_recip)
    var gu = 2 * leg_cols
    var gu_blocks = gu // 32
    var leg_blocks = leg_cols // 32
    var stride_blocks = out_stride // 32
    var n_yb = mc_curr // 32
    var in_elems = n_yb * gu_blocks * CR_BLOCK_W
    var out_elems = n_yb * stride_blocks * CR_BLOCK_W
    var in_h = ctx.enqueue_create_host_buffer[.uint8](2 * in_elems)
    var init_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var in_d = ctx.enqueue_create_buffer[.uint8](2 * in_elems)
    var init_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var def_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var dev_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var ref_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var def_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var dev_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var ref_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var rng = _Rng(seed, OAI)
    var gu_bits = in_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    for yb in range(n_yb):
        for blk in range(gu_blocks):
            for v in range(CR_BLOCK_W):
                var idx = (yb * gu_blocks + blk) * CR_BLOCK_W + v
                gu_bits.unsafe_offset(idx)[] = (
                    rng.gate() if blk < leg_blocks else rng.up()
                )
    var init_bits = init_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    for i in range(out_elems):
        init_bits.unsafe_offset(i)[] = POISON
    ctx.enqueue_copy(in_d, in_h)
    ctx.enqueue_copy(init_d, init_h)
    comptime act = swigluoai if OAI else silu
    comptime silu_k = _crouton_kernel[loss_scale_recip, False, act]
    comptime default_k = _crouton_kernel[loss_scale_recip, True, _gelu_ref]
    comptime gelu_k = _crouton_kernel[loss_scale_recip, False, _gelu_ref]
    ctx.enqueue_function[silu_k](
        in_d.unsafe_ptr().as_unsafe_any_origin(),
        init_d.unsafe_ptr().as_unsafe_any_origin(),
        dev_d.unsafe_ptr().as_unsafe_any_origin(),
        2 * in_elems,
        2 * out_elems,
        mc_curr,
        gu,
        real_w,
        out_w,
        out_stride,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_function[default_k](
        in_d.unsafe_ptr().as_unsafe_any_origin(),
        init_d.unsafe_ptr().as_unsafe_any_origin(),
        def_d.unsafe_ptr().as_unsafe_any_origin(),
        2 * in_elems,
        2 * out_elems,
        mc_curr,
        gu,
        real_w,
        out_w,
        out_stride,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_function[gelu_k](
        in_d.unsafe_ptr().as_unsafe_any_origin(),
        init_d.unsafe_ptr().as_unsafe_any_origin(),
        ref_d.unsafe_ptr().as_unsafe_any_origin(),
        2 * in_elems,
        2 * out_elems,
        mc_curr,
        gu,
        real_w,
        out_w,
        out_stride,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_copy(dev_h, dev_d)
    ctx.enqueue_copy(def_h, def_d)
    ctx.enqueue_copy(ref_h, ref_d)
    ctx.synchronize()
    var got = dev_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var dflt = def_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var gelu = ref_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var real_blocks = real_w // 32
    var out_blocks = out_w // 32
    var layout_errors = 0
    for yb in range(n_yb):
        for kb in range(stride_blocks):
            for v in range(CR_BLOCK_W):
                var o = (yb * stride_blocks + kb) * CR_BLOCK_W + v
                if kb < real_blocks:
                    var g = gu_bits.unsafe_offset(
                        (yb * gu_blocks + kb) * CR_BLOCK_W + v
                    )[]
                    var u = gu_bits.unsafe_offset(
                        (yb * gu_blocks + leg_blocks + kb) * CR_BLOCK_W + v
                    )[]
                    stats.check(got.unsafe_offset(o)[], g, u, scale)
                    if dflt.unsafe_offset(o)[] != gelu.unsafe_offset(o)[]:
                        stats.bit_mismatches += 1
                else:
                    var expected = UInt16(0) if kb < out_blocks else POISON
                    if got.unsafe_offset(o)[] != expected:
                        layout_errors += 1
                    if dflt.unsafe_offset(o)[] != expected:
                        layout_errors += 1
    if layout_errors != 0 or stats.bit_mismatches != 0:
        raise Error(
            "crouton leaf: pad/poison errors="
            + String(layout_errors)
            + " default-vs-gelu bit mismatches="
            + String(stats.bit_mismatches)
        )
    _ = in_h^
    _ = init_h^
    _ = in_d^
    _ = init_d^
    _ = def_d^
    _ = dev_d^
    _ = ref_d^
    _ = def_h^
    _ = dev_h^
    _ = ref_h^


def _run_gemv_case[
    gelu_scale: Float64, OAI: Bool = False
](
    ctx: DeviceContext,
    rows: Int,
    moe_dim: Int,
    leg: Int,
    k_padded: Int,
    mut stats: _Stats,
    seed: UInt64,
) raises:
    """`rows` rows of gate|up (`leg` apart) into `k_padded`-wide outputs, with
    a poisoned guard vector after the last row."""
    var in_elems = rows * 2 * leg
    var out_elems = rows * k_padded + 64
    var in_h = ctx.enqueue_create_host_buffer[.uint8](2 * in_elems)
    var init_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var in_d = ctx.enqueue_create_buffer[.uint8](2 * in_elems)
    var init_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var def_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var dev_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var ref_d = ctx.enqueue_create_buffer[.uint8](2 * out_elems)
    var def_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var dev_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var ref_h = ctx.enqueue_create_host_buffer[.uint8](2 * out_elems)
    var rng = _Rng(seed, OAI)
    var gu_bits = in_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    for r in range(rows):
        for k in range(2 * leg):
            gu_bits.unsafe_offset(r * 2 * leg + k)[] = (
                rng.gate() if k < leg else rng.up()
            )
    var init_bits = init_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    for i in range(out_elems):
        init_bits.unsafe_offset(i)[] = POISON
    ctx.enqueue_copy(in_d, in_h)
    ctx.enqueue_copy(init_d, init_h)
    comptime act = swigluoai if OAI else silu
    comptime silu_k = _gemv_kernel[gelu_scale, False, act]
    comptime default_k = _gemv_kernel[gelu_scale, True, _gelu_ref]
    comptime gelu_k = _gemv_kernel[gelu_scale, False, _gelu_ref]
    ctx.enqueue_function[silu_k](
        in_d.unsafe_ptr().as_unsafe_any_origin(),
        init_d.unsafe_ptr().as_unsafe_any_origin(),
        dev_d.unsafe_ptr().as_unsafe_any_origin(),
        2 * in_elems,
        2 * out_elems,
        rows,
        moe_dim,
        leg,
        k_padded,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_function[default_k](
        in_d.unsafe_ptr().as_unsafe_any_origin(),
        init_d.unsafe_ptr().as_unsafe_any_origin(),
        def_d.unsafe_ptr().as_unsafe_any_origin(),
        2 * in_elems,
        2 * out_elems,
        rows,
        moe_dim,
        leg,
        k_padded,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_function[gelu_k](
        in_d.unsafe_ptr().as_unsafe_any_origin(),
        init_d.unsafe_ptr().as_unsafe_any_origin(),
        ref_d.unsafe_ptr().as_unsafe_any_origin(),
        2 * in_elems,
        2 * out_elems,
        rows,
        moe_dim,
        leg,
        k_padded,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_copy(dev_h, dev_d)
    ctx.enqueue_copy(def_h, def_d)
    ctx.enqueue_copy(ref_h, ref_d)
    ctx.synchronize()
    var got = dev_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var dflt = def_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var gelu = ref_h.unsafe_ptr().unsafe_bitcast[UInt16]()
    var layout_errors = 0
    for r in range(rows):
        for k in range(k_padded):
            var o = r * k_padded + k
            if k < moe_dim:
                stats.check(
                    got.unsafe_offset(o)[],
                    gu_bits.unsafe_offset(r * 2 * leg + k)[],
                    gu_bits.unsafe_offset(r * 2 * leg + leg + k)[],
                    gelu_scale,
                )
                if dflt.unsafe_offset(o)[] != gelu.unsafe_offset(o)[]:
                    stats.bit_mismatches += 1
            else:
                if got.unsafe_offset(o)[] != 0 or dflt.unsafe_offset(o)[] != 0:
                    layout_errors += 1
    for i in range(rows * k_padded, out_elems):
        if (
            got.unsafe_offset(i)[] != POISON
            or dflt.unsafe_offset(i)[] != POISON
        ):
            layout_errors += 1
    if layout_errors != 0 or stats.bit_mismatches != 0:
        raise Error(
            "gemv leaf moe_dim="
            + String(moe_dim)
            + ": pad/poison errors="
            + String(layout_errors)
            + " default-vs-gelu bit mismatches="
            + String(stats.bit_mismatches)
        )
    _ = in_h^
    _ = init_h^
    _ = in_d^
    _ = init_d^
    _ = def_d^
    _ = dev_d^
    _ = ref_d^
    _ = def_h^
    _ = dev_h^
    _ = ref_h^


def test_crouton_leaf() raises:
    """Ragged `moe_dim` 48, 100 and 640 as `real_w` 64, 128 and 640, with
    pad columns, a poisoned stride remainder, and scale 1 and 1/4."""
    var ctx = DeviceContext.qaic()
    var stats = _Stats()
    _run_crouton_case[1](ctx, 64, 128, 64, 128, 128, stats, 1)
    _run_crouton_case[4](ctx, 64, 128, 64, 128, 192, stats, 2)
    _run_crouton_case[4](ctx, 128, 128, 128, 128, 160, stats, 3)
    _run_crouton_case[4](ctx, 128, 640, 640, 640, 704, stats, 4)
    _run_crouton_case[4](ctx, 32, 192, 64, 160, 192, stats, 5)
    stats.report("crouton leaf silu")


def test_gemv_leaf() raises:
    """Ragged `moe_dim` below, at and above one vector, whole and shifted-tail
    vectors, with scale 1 and 1/4."""
    var ctx = DeviceContext.qaic()
    var stats = _Stats()
    _run_gemv_case[1.0](ctx, 3, 48, 128, 128, stats, 11)
    _run_gemv_case[0.25](ctx, 3, 64, 128, 128, stats, 12)
    _run_gemv_case[0.25](ctx, 3, 100, 128, 128, stats, 13)
    _run_gemv_case[0.25](ctx, 5, 640, 640, 640, stats, 14)
    _run_gemv_case[0.25](ctx, 2, 100, 128, 256, stats, 15)
    stats.report("gemv leaf silu")


def test_crouton_leaf_swigluoai() raises:
    """Gate past the limit and a negative tail, up past `-limit`, at the
    shapes of `test_crouton_leaf`."""
    var ctx = DeviceContext.qaic()
    var stats = _Stats(oai=True)
    _run_crouton_case[1, True](ctx, 64, 128, 64, 128, 128, stats, 1)
    _run_crouton_case[4, True](ctx, 64, 128, 64, 128, 192, stats, 2)
    _run_crouton_case[4, True](ctx, 128, 128, 128, 128, 160, stats, 3)
    _run_crouton_case[4, True](ctx, 128, 640, 640, 640, 704, stats, 4)
    _run_crouton_case[4, True](ctx, 32, 192, 64, 160, 192, stats, 5)
    stats.report("crouton leaf swigluoai")


def test_gemv_leaf_swigluoai() raises:
    """The shapes of `test_gemv_leaf` with `swigluoai`."""
    var ctx = DeviceContext.qaic()
    var stats = _Stats(oai=True)
    _run_gemv_case[1.0, True](ctx, 3, 48, 128, 128, stats, 11)
    _run_gemv_case[0.25, True](ctx, 3, 64, 128, 128, stats, 12)
    _run_gemv_case[0.25, True](ctx, 3, 100, 128, 128, stats, 13)
    _run_gemv_case[0.25, True](ctx, 5, 640, 640, 640, stats, 14)
    _run_gemv_case[0.25, True](ctx, 2, 100, 128, 256, stats, 15)
    stats.report("gemv leaf swigluoai")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
