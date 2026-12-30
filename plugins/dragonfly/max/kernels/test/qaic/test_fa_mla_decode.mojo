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

# Correctness gate for MLA absorbed decode on the QAIC ragged-paged FA decode
# kernel versions (`kv_pair_dim=1`, `head_dim=576`, `out_dim=512`).
#
# The absorbed-MLA cache holds ONE 576-wide latent row per token (the 512
# `kv_lora_rank` columns followed by the 64 decoupled-rope columns) in a rank-6
# paged block `[num_blocks, 1, num_layers, page_size, 1, 576]`, and the
# absorbed query is 576 wide too. Every query head attends that same row as
# both K and V; only the leading 512 columns of the PV row are kept (the rope
# columns are dropped, and the `w_uv` up-projection runs on the 512-wide output
# outside the kernel). The fp32 reference below is exactly that definition over
# the paged layout: per (batch, head), `softmax_c(q_h . row_c * scale)`, then
# `sum_c p_c * row_c[:512]`. The softmax scale is the model's
# `1 / sqrt(qk_head_dim = 192)`, passed through the kernel's `scale` operand.
#
# The geometry table `MLA_GEOMS` below is the evidence that ONE code path
# covers the dense-MLA family: per-device head count x cache row x kept width
# for DeepSeek-V3, Kimi-K2.5 and GLM-5.3-Flash at the TP degrees we run. The
# rope tail is `head_dim - out_dim`, zero on the NoPE rows.
# Every case is a decode step over a non-empty prior cache
# (`cache_lengths[b] = kv_len_b - 1`) except the kv=1 boundary case. Each case
# runs twice and the two outputs must be bit-identical.

from max.gpu.host import DeviceBuffer, DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit
from std.sys.defines import get_defined_int

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    FA_DECODE_LOAD_THREAD_ID,
    FA_DECODE_NUM_HVX,
    FA_DECODE_THREAD_MASK,
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    MLA_DECODE_HVX,
    MLA_DECODE_HMX_1D,
    flash_attention_ragged_paged,
    mla_decode_select_kernel,
)
from builtin_kernels.qaic.rope_split_store import mxint8_block
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

# kv_lora_rank (512) + qk_rope_head_dim (64); the kept output width; and the
# `qk_head_dim` (128 nope + 64 rope) whose inverse square root is the softmax
# scale in the absorbed formulation.
comptime MLA_QK_HEAD_DIM: Int = 192
comptime PAGE: Int = 128

# The two decode kernel versions under test: the HVX GEMV decode kernel, and the
# split-barrier HMX body's heads-as-rows M-tile + key-range-split kernel
# version.
comptime VERSION_HVX: Int = 0
# Split-barrier HMX kernel, core partition chosen by the kernel (2-D key x head
# groups above one M-tile).
comptime VERSION_HMX: Int = 1
# Same kernel version forced to one head group: every core streams its key slice
# once and runs all head blocks against it. Distinct from VERSION_HMX only above
# one M-tile (H > 32).
comptime VERSION_HMX_HG1: Int = 2
# The two split-barrier kernel versions over an MXINT8 per-block int8 latent row
# (block
# `mxint8_block[row]()`, 64 on the 576-wide row): the test quantises the fp16
# rows on the host and references the DEQUANTISED values, so the tolerance is
# the fp16 kernel versions' and quantisation error is not folded into the
# kernel's.
comptime VERSION_HMX_I8: Int = 3
comptime VERSION_HMX_HG1_I8: Int = 4
# The int8 kernel versions through the one-read shared-row builder (the kernel's
# default under `kv_shared`); `VERSION_HMX_I8` / `VERSION_HMX_HG1_I8` force the
# two separate fused builders, so both convert paths run end to end.
comptime VERSION_HMX_I8_SHARED: Int = 5
comptime VERSION_HMX_HG1_I8_SHARED: Int = 6
# The op-level selector (`mla_decode_select_kernel`, the rule
# `mla_decode_ragged_paged_dispatch` launches by) over the kernel versions
# above, fp16 and int8: every case goes through whichever kernel version it
# picks.
comptime VERSION_DISPATCH: Int = 7
comptime VERSION_DISPATCH_I8: Int = 8


@inline(.always)
def _version_is_int8[version: Int]() -> Bool:
    return version >= VERSION_HMX_I8 and version != VERSION_DISPATCH


@inline(.always)
def _version_is_dispatch[version: Int]() -> Bool:
    return version == VERSION_DISPATCH or version == VERSION_DISPATCH_I8


@inline(.always)
def _version_head_groups[version: Int]() -> Int:
    return 1 if (
        version == VERSION_HMX_HG1
        or version == VERSION_HMX_HG1_I8
        or version == VERSION_HMX_HG1_I8_SHARED
    ) else 0


@inline(.always)
def _version_shared[version: Int]() -> Bool:
    return (
        version == VERSION_HMX_I8_SHARED or version == VERSION_HMX_HG1_I8_SHARED
    )


def _version_name[version: Int]() -> StaticString:
    comptime if version == VERSION_HVX:
        return "hvx"
    elif version == VERSION_HMX:
        return "hmx"
    elif version == VERSION_HMX_HG1:
        return "hmxhg1"
    elif version == VERSION_HMX_I8:
        return "hmxi8"
    elif version == VERSION_HMX_HG1_I8:
        return "hmxhg1i8"
    elif version == VERSION_HMX_I8_SHARED:
        return "hmxi8-shared"
    elif version == VERSION_HMX_HG1_I8_SHARED:
        return "hmxhg1i8-shared"
    elif version == VERSION_DISPATCH:
        return "dispatch"
    else:
        return "dispatch-i8"


@fieldwise_init
struct MlaGeom(TrivialRegisterPassable):
    """One per-device MLA decode geometry: `heads` query heads attending one
    `row`-wide latent row, `out` leading columns kept. `full` selects the long
    kv/batch sweep (the host fp32 reference is O(B * heads * kv * row))."""

    var model: StaticString
    var heads: Int
    var row: Int
    var out: Int
    var full: Bool


# kv_lora_rank + qk_rope_head_dim -> kv_lora_rank. DeepSeek-V3: 128 heads, 61
# layers, 512 + 64 (`deepseekV3_modulev3/model_config.py` defaults). Kimi-K2.5:
# 64 heads, 61 layers, 512 + 64 (`amd__kimi_k2_5_mxfp4_config.json`).
# GLM-5.3-Flash: NoPE, 512 + 0 (`glm5_next/model_config.py` asserts
# `qk_rope_head_dim == 0`); its per-device head count is not in the tree, so
# the NoPE row is covered at the same four head counts as the roped row.
comptime MLA_GEOMS: List[MlaGeom] = [
    MlaGeom("dsv3-tp8/kimi-tp4", 16, 576, 512, True),
    MlaGeom("dsv3-tp4/kimi-tp2", 32, 576, 512, False),
    MlaGeom("dsv3-tp2/kimi-tp1", 64, 576, 512, False),
    MlaGeom("dsv3-tp1", 128, 576, 512, False),
    MlaGeom("glm53flash-nope-16h", 16, 512, 512, False),
    MlaGeom("glm53flash-nope-32h", 32, 512, 512, False),
    MlaGeom("glm53flash-nope-64h", 64, 512, 512, False),
    MlaGeom("glm53flash-nope-128h", 128, 512, 512, False),
]
comptime NUM_GEOMS: Int = len(MLA_GEOMS)


# The full case list runs past the 900s `size = "large"` timeout, so BUILD
# builds this file once per shard with `-D MLA_SHARD=i -D MLA_NUM_SHARDS=n`.
# The geometries are partitioned across the shards, so their union is exactly
# the unsharded case list and no case runs twice. Without the defines (a plain
# local run) one shard holds every geometry.
comptime MLA_SHARD: Int = get_defined_int["MLA_SHARD", 0]()
comptime MLA_NUM_SHARDS: Int = get_defined_int["MLA_NUM_SHARDS", 1]()


def _geom_cost(heads: Int, row: Int, full: Bool) -> Int:
    """Relative wall clock of one geometry. The host fp32 reference is
    O(B * heads * kv * row) and is recomputed per case, so the cost tracks
    cases x code paths x heads x row. This only balances the shards; coverage
    does not depend on it, so it may drift from the sweep without breaking the
    split."""
    var cases = 15 if full else 11
    var paths = 9 if heads > 32 else 6
    return paths * cases * heads * row


def _shard_plan(total_shards: Int) -> List[Int]:
    """Maps each `MLA_GEOMS` entry to the shard that runs it, heaviest
    geometry first into the lightest shard. Every entry lands in exactly one
    shard."""
    var cost = List[Int]()
    comptime for gi in range(len(MLA_GEOMS)):
        comptime g = MLA_GEOMS[gi]
        cost.append(_geom_cost(g.heads, g.row, g.full))
    var plan = List[Int]()
    for _ in range(len(cost)):
        plan.append(-1)
    var load = List[Int]()
    for _ in range(total_shards):
        load.append(0)
    for _ in range(len(cost)):
        var pick = 0
        var have = False
        for i in range(len(cost)):
            if plan[i] != -1:
                continue
            if not have or cost[i] > cost[pick]:
                pick = i
                have = True
        var target = 0
        for sh in range(1, total_shards):
            if load[sh] < load[target]:
                target = sh
        plan[pick] = target
        load[target] += cost[pick]
    return plan^


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def mla_decode_hvx_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    _ = kv_scales
    fa_decode_hvx_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        num_hvx_threads=FA_DECODE_NUM_HVX,
        load_thread_id=FA_DECODE_LOAD_THREAD_ID,
        kv_pair_dim=1,
        out_dim=out_dim,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
    )


def mla_decode_hmx_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
    hmx_dec_head_groups: Int = 0,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=out_dim,
        hmx_dec_head_groups=hmx_dec_head_groups,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


def mla_decode_hmx_int8_kernel[
    num_cores: Int,
    n_heads: Int,
    head_dim: Int,
    out_dim: Int,
    page_size: Int,
    hmx_dec_head_groups: Int = 0,
    sc_prefetch: Bool = True,
    sc_hoist: Bool = True,
    aligned_loads: Bool = True,
    fused: Bool = True,
    own_pack: Bool = False,
    shared_builder: Bool = True,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    kv_lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch_size: Int,
    scale: Float16,
    kv_scales: Pointer[Float16, MutUnsafeAnyOrigin],
):
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=1,
        page_size=page_size,
        kv_is_int8=True,
        mx_block=mxint8_block[head_dim](),
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=out_dim,
        hmx_dec_head_groups=hmx_dec_head_groups,
        kv_scale_prefetch=sc_prefetch,
        int8_sc_hoist=sc_hoist,
        int8_aligned_loads=aligned_loads,
        int8_fused=fused,
        int8_own_pack=own_pack,
        int8_shared_builder=shared_builder,
    ](
        q,
        kv_blocks,
        output,
        q_offsets,
        cache_lengths,
        kv_lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch_size,
        scale,
        kv_scales,
    )


def mla_absorbed_ref_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    o_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    q_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    n_heads: Int,
    page_size: Int,
    num_layers: Int,
    layer_idx: Int,
    batch_size: Int,
    max_pages_per_seq: Int,
    scale: Float32,
    MLA_D: Int,
    MLA_OUT: Int,
):
    """Absorbed-MLA decode in fp32 over the paged `[blocks, 1, L, page, 1, D]`
    cache: K and V are the same `MLA_D`-wide row, the output keeps the leading
    `MLA_OUT` columns."""
    var layer_stride = page_size * MLA_D
    var block_stride = num_layers * layer_stride
    var layer_off = layer_idx * layer_stride
    for b in range(batch_size):
        var q_row = Int(q_offsets.unsafe_offset(b)[])
        var kv_len = Int(cache_lengths.unsafe_offset(b)[]) + 1
        var scores = List(length=kv_len, fill=Float32(0))
        for h in range(n_heads):
            var q_base = (q_row * n_heads + h) * MLA_D
            var m = Float32(-1.0e30)
            for c in range(kv_len):
                var block_id = Int(
                    lut.unsafe_offset(b * max_pages_per_seq + c // page_size)[]
                )
                var row = (
                    block_id * block_stride
                    + layer_off
                    + (c % page_size) * MLA_D
                )
                var acc = Float32(0)
                for d in range(MLA_D):
                    acc += (
                        q.unsafe_offset(q_base + d)[].cast[.float32]()
                        * kv_blocks.unsafe_offset(row + d)[].cast[.float32]()
                    )
                scores[c] = acc * scale
                if scores[c] > m:
                    m = scores[c]
            var l = Float32(0)
            for c in range(kv_len):
                scores[c] = std_exp(scores[c] - m)
                l += scores[c]
            var inv_l = Float32(1) / l
            var o_base = (q_row * n_heads + h) * MLA_OUT
            for d in range(MLA_OUT):
                o_ref.unsafe_offset(o_base + d)[] = Float32(0)
            for c in range(kv_len):
                var p = scores[c] * inv_l
                var block_id = Int(
                    lut.unsafe_offset(b * max_pages_per_seq + c // page_size)[]
                )
                var row = (
                    block_id * block_stride
                    + layer_off
                    + (c % page_size) * MLA_D
                )
                for d in range(MLA_OUT):
                    o_ref.unsafe_offset(o_base + d)[] += (
                        p * kv_blocks.unsafe_offset(row + d)[].cast[.float32]()
                    )


def run_case[
    num_cores: Int,
    version: Int,
    H: Int,
    D: Int,
    OUT: Int,
](
    ctx: DeviceContext,
    kv_lens: List[Int],
    seed: UInt32,
    label: String,
) raises -> Bool:
    """One decode step: `kv_lens[b]` keys per sequence (this step's token
    included), sequential block ids per sequence, kernel vs the fp32 reference,
    then a second launch for bit-identity."""
    var batch_size = len(kv_lens)
    var num_layers = 1
    var max_pages_per_seq = 0
    var total_blocks = 0
    for b in range(batch_size):
        var pages_b = (kv_lens[b] + PAGE - 1) // PAGE
        total_blocks += pages_b
        if pages_b > max_pages_per_seq:
            max_pages_per_seq = pages_b
    var q_elems = batch_size * H * D
    var kv_elems = total_blocks * num_layers * PAGE * D
    var o_elems = batch_size * H * OUT
    comptime int8 = _version_is_int8[version]()
    comptime MXB = mxint8_block[D]()
    comptime SB = D // MXB
    var sc_elems = total_blocks * num_layers * PAGE * SB

    var q_host = List(length=q_elems, fill=Float16(0))
    var kv_host = List(length=kv_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var o_host_2 = List(length=o_elems, fill=Float16(0))
    var o_ref = List(length=o_elems, fill=Float32(0))
    var qoff_host = List(length=batch_size + 1, fill=UInt32(0))
    var clen_host = List(length=batch_size, fill=UInt32(0))
    var lut_host = List(length=batch_size * max_pages_per_seq, fill=UInt32(0))

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() - 0.5)
    for i in range(kv_elems):
        kv_host[i] = Float16(rng.next_unit() - 0.5)
    # int8: per-(row, MXB-block) absmax quantisation of the fp16 rows; the
    # reference then attends the dequantised rows the kernel widens.
    var kv_i8_host = List(length=kv_elems if int8 else 1, fill=UInt8(0))
    var sc_host = List(length=sc_elems if int8 else 1, fill=Float16(0))
    comptime if int8:
        for r in range(kv_elems // D):
            for blk in range(SB):
                var base = r * D + blk * MXB
                var amax = Float32(0)
                for d in range(MXB):
                    var v = abs(kv_host[base + d].cast[.float32]())
                    if v > amax:
                        amax = v
                var sc = Float16(amax / Float32(127)) if amax > 0 else Float16(
                    1
                )
                sc_host[r * SB + blk] = sc
                for d in range(MXB):
                    var x = kv_host[base + d].cast[.float32]()
                    var qf = x / sc.cast[.float32]()
                    var half = Float32(0.5) if qf >= 0 else Float32(-0.5)
                    var qi = Int(qf + half)
                    if qi > 127:
                        qi = 127
                    if qi < -127:
                        qi = -127
                    kv_i8_host[base + d] = UInt8(qi & 0xFF)
                    kv_host[base + d] = (
                        Float32(qi) * sc.cast[.float32]()
                    ).cast[.float16]()
    var next_block = 0
    for b in range(batch_size):
        qoff_host[b + 1] = UInt32(b + 1)
        clen_host[b] = UInt32(kv_lens[b] - 1)
        var pages_b = (kv_lens[b] + PAGE - 1) // PAGE
        for p in range(pages_b):
            lut_host[b * max_pages_per_seq + p] = UInt32(next_block)
            next_block += 1

    var scale = Float32(1) / std_sqrt(Float32(MLA_QK_HEAD_DIM))
    mla_absorbed_ref_fp32(
        q_host.unsafe_ptr(),
        kv_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        lut_host.unsafe_ptr(),
        clen_host.unsafe_ptr(),
        qoff_host.unsafe_ptr(),
        H,
        PAGE,
        num_layers,
        0,
        batch_size,
        max_pages_per_seq,
        scale,
        D,
        OUT,
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var kv_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var kv_i8_dev = ctx.enqueue_create_buffer[.float16](
        kv_elems // 2 if int8 else 1
    )
    var sc_dev = ctx.enqueue_create_buffer[.float16](sc_elems if int8 else 1)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    var o_dev_2 = ctx.enqueue_create_buffer[.float16](o_elems)
    var qoff_dev = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_dev = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_dev = ctx.enqueue_create_buffer[.uint32](
        batch_size * max_pages_per_seq
    )
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(kv_dev, kv_host)
    comptime if int8:
        ctx.enqueue_copy(
            kv_i8_dev, kv_i8_host.unsafe_ptr().unsafe_bitcast[Float16]()
        )
        ctx.enqueue_copy(sc_dev, sc_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.enqueue_copy(o_dev_2, o_host_2)
    ctx.enqueue_copy(qoff_dev, qoff_host)
    ctx.enqueue_copy(clen_dev, clen_host)
    ctx.enqueue_copy(lut_dev, lut_host)
    ctx.synchronize()

    comptime assert (
        version >= VERSION_HVX and version <= VERSION_DISPATCH_I8
    ), "unknown MLA decode version"
    comptime disp = _version_is_dispatch[version]()
    comptime k_hvx = mla_decode_hvx_kernel[
        num_cores=num_cores, n_heads=H, head_dim=D, out_dim=OUT, page_size=PAGE
    ]
    comptime k_hmx = mla_decode_hmx_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=_version_head_groups[version](),
    ]
    comptime k_hmx_1d = mla_decode_hmx_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=1,
    ]
    comptime k_i8 = mla_decode_hmx_int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=_version_head_groups[version](),
        shared_builder=_version_shared[version](),
    ]
    comptime k_i8_1d = mla_decode_hmx_int8_kernel[
        num_cores=num_cores,
        n_heads=H,
        head_dim=D,
        out_dim=OUT,
        page_size=PAGE,
        hmx_dec_head_groups=1,
    ]
    # The kernel version's own kernel; a dispatch kernel version's is the 2-D
    # HMX one and its other candidates (`c_hvx`, `c_1d`) are compiled alongside.
    # Non-dispatch kernel versions alias those to `kernel`, so nothing extra is
    # compiled.
    comptime kernel = (
        k_hvx if version == VERSION_HVX else k_i8 if int8 else k_hmx
    )
    comptime kernel_hvx = k_hvx if (disp and not int8) else kernel
    comptime kernel_1d = (k_i8_1d if int8 else k_hmx_1d) if (
        disp and H > 32
    ) else kernel
    comptime mask = Int(
        FA_DECODE_THREAD_MASK
    ) if version == VERSION_HVX else Int(
        fa_ragged_paged_thread_mask[n_kv_heads=1]()
    )
    comptime hmx_dec_mask = Int(fa_ragged_paged_thread_mask[n_kv_heads=1]())
    var c_hvx = ctx.compile_function[kernel_hvx]()
    var c_1d = ctx.compile_function[kernel_1d]()
    var compiled = ctx.compile_function[kernel]()
    var scale_h = Float16(scale)

    var kv_arg = kv_i8_dev if int8 else kv_dev

    @__allow_legacy_any_origin_fields
    def launch(out_buf: DeviceBuffer[.float16]) raises {imm}:
        comptime if _version_is_dispatch[version]():
            var sel = mla_decode_select_kernel[H, int8](
                batch_size, max_pages_per_seq * PAGE
            )
            if sel == MLA_DECODE_HVX:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                    ),
                    c_hvx,
                    q_dev,
                    kv_arg,
                    out_buf,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    scale_h,
                    sc_dev,
                )
            elif sel == MLA_DECODE_HMX_1D:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(hmx_dec_mask),
                    ),
                    c_1d,
                    q_dev,
                    kv_arg,
                    out_buf,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    scale_h,
                    sc_dev,
                )
            else:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(hmx_dec_mask),
                    ),
                    compiled,
                    q_dev,
                    kv_arg,
                    out_buf,
                    qoff_dev,
                    clen_dev,
                    lut_dev,
                    max_pages_per_seq,
                    num_layers,
                    UInt32(0),
                    batch_size,
                    scale_h,
                    sc_dev,
                )
        else:
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=num_cores, core_thread_mask=UInt32(mask)
                ),
                compiled,
                q_dev,
                kv_arg,
                out_buf,
                qoff_dev,
                clen_dev,
                lut_dev,
                max_pages_per_seq,
                num_layers,
                UInt32(0),
                batch_size,
                scale_h,
                sc_dev,
            )

    launch(o_dev)
    ctx.synchronize()
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()
    launch(o_dev_2)
    ctx.synchronize()
    ctx.enqueue_copy(o_host_2, o_dev_2)
    ctx.synchronize()

    var err = Float32(0)
    var ref_max = Float32(0)
    var det_ok = True
    for i in range(o_elems):
        var got = o_host[i].cast[.float32]()
        var expected = o_ref[i]
        var e = abs(got - expected)
        if e > err:
            err = e
        if abs(expected) > ref_max:
            ref_max = abs(expected)
        if got != o_host_2[i].cast[.float32]():
            det_ok = False
    # The suite's absolute decode tolerance, plus a relative gate so a
    # near-zero output cannot pass against the small averaged-V magnitudes at
    # deep kv.
    var passed = err <= Float32(1.0e-2) and err <= Float32(0.1) * ref_max
    passed = passed and det_ok

    print(
        "  ",
        label,
        " version=",
        _version_name[version](),
        " H=",
        H,
        " D=",
        D,
        " out=",
        OUT,
        " B=",
        batch_size,
        " blocks=",
        total_blocks,
        " max_abs_err=",
        err,
        " ref_max=",
        ref_max,
        " det=",
        "yes" if det_ok else "no",
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = kv_host^
    _ = kv_i8_host^
    _ = sc_host^
    _ = qoff_host^
    _ = clen_host^
    _ = lut_host^
    return passed


def _uniform(kv: Int, batch: Int) -> List[Int]:
    var out = List[Int]()
    for _ in range(batch):
        out.append(kv)
    return out^


def run_version[
    num_cores: Int,
    version: Int,
    H: Int,
    D: Int,
    OUT: Int,
    # Full sweep (the bring-up geometry) or the shorter per-config sweep: the
    # fp32 reference is O(B * H * kv * D) on the host.
    full: Bool,
](ctx: DeviceContext, tag: String) raises -> Bool:
    var ok = True
    var kvs = List[Int]()
    kvs.append(128)
    comptime if full:
        kvs.append(1024)
    kvs.append(4096)
    kvs.append(32768)
    # 128k context = 1024 pages, the `max_lut_pages_per_seq` cap.
    kvs.append(65536)
    kvs.append(131072)
    var seed_base = UInt32(0x31A00000 + H * 0x1000 + D)
    for i in range(len(kvs)):
        ok = (
            run_case[num_cores=num_cores, version=version, H=H, D=D, OUT=OUT](
                ctx,
                _uniform(kvs[i], 1),
                seed_base + UInt32(0x100 + i),
                tag + String(" kv=") + String(kvs[i]) + String(" B=1"),
            )
            and ok
        )
    var kvs8 = List[Int]()
    comptime if full:
        kvs8.append(128)
        kvs8.append(1024)
        kvs8.append(4096)
        kvs8.append(32768)
    else:
        kvs8.append(1024)
    for i in range(len(kvs8)):
        ok = (
            run_case[num_cores=num_cores, version=version, H=H, D=D, OUT=OUT](
                ctx,
                _uniform(kvs8[i], 8),
                seed_base + UInt32(0x200 + i),
                tag + String(" kv=") + String(kvs8[i]) + String(" B=8"),
            )
            and ok
        )
    # `max_batch` is 32; batch is the axis that moves the HVX / HMX crossover.
    var kvs16 = List[Int]()
    kvs16.append(1024)
    for i in range(len(kvs16)):
        ok = (
            run_case[num_cores=num_cores, version=version, H=H, D=D, OUT=OUT](
                ctx,
                _uniform(kvs16[i], 16),
                seed_base + UInt32(0x500 + i),
                tag + String(" kv=") + String(kvs16[i]) + String(" B=16"),
            )
            and ok
        )
    var kvs32 = List[Int]()
    kvs32.append(128)
    kvs32.append(1024)
    for i in range(len(kvs32)):
        ok = (
            run_case[num_cores=num_cores, version=version, H=H, D=D, OUT=OUT](
                ctx,
                _uniform(kvs32[i], 32),
                seed_base + UInt32(0x600 + i),
                tag + String(" kv=") + String(kvs32[i]) + String(" B=32"),
            )
            and ok
        )
    var ragged = List[Int]()
    ragged.append(129)
    ragged.append(1000)
    ragged.append(2047)
    ragged.append(5000)
    ragged.append(20001)
    ok = (
        run_case[num_cores=num_cores, version=version, H=H, D=D, OUT=OUT](
            ctx, ragged, seed_base + UInt32(0x300), tag + String(" ragged B=5")
        )
        and ok
    )
    ok = (
        run_case[num_cores=num_cores, version=version, H=H, D=D, OUT=OUT](
            ctx, _uniform(1, 2), seed_base + UInt32(0x400), tag + " kv=1 B=2"
        )
        and ok
    )
    return ok


def run_geometry[
    num_cores: Int, H: Int, D: Int, OUT: Int, full: Bool
](ctx: DeviceContext, tag: String) raises -> Bool:
    print("")
    print("== ", tag, " H=", H, " D=", D, " out=", OUT, " ==")
    var ok_hvx = run_version[
        num_cores=num_cores, version=VERSION_HVX, H=H, D=D, OUT=OUT, full=full
    ](ctx, tag)
    var ok_hmx = run_version[
        num_cores=num_cores, version=VERSION_HMX, H=H, D=D, OUT=OUT, full=full
    ](ctx, tag)
    var ok_hg1 = True
    var ok_hg1_i8 = True
    comptime if H > 32:
        ok_hg1 = run_version[
            num_cores=num_cores,
            version=VERSION_HMX_HG1,
            H=H,
            D=D,
            OUT=OUT,
            full=full,
        ](ctx, tag)
        ok_hg1_i8 = run_version[
            num_cores=num_cores,
            version=VERSION_HMX_HG1_I8,
            H=H,
            D=D,
            OUT=OUT,
            full=full,
        ](ctx, tag)
    var ok_i8 = run_version[
        num_cores=num_cores,
        version=VERSION_HMX_I8,
        H=H,
        D=D,
        OUT=OUT,
        full=full,
    ](ctx, tag)
    var ok_i8s = run_version[
        num_cores=num_cores,
        version=VERSION_HMX_I8_SHARED,
        H=H,
        D=D,
        OUT=OUT,
        full=full,
    ](ctx, tag)
    var ok_disp = run_version[
        num_cores=num_cores,
        version=VERSION_DISPATCH,
        H=H,
        D=D,
        OUT=OUT,
        full=full,
    ](ctx, tag)
    var ok_disp_i8 = run_version[
        num_cores=num_cores,
        version=VERSION_DISPATCH_I8,
        H=H,
        D=D,
        OUT=OUT,
        full=full,
    ](ctx, tag)
    var ok_hg1_i8s = True
    comptime if H > 32:
        ok_hg1_i8s = run_version[
            num_cores=num_cores,
            version=VERSION_HMX_HG1_I8_SHARED,
            H=H,
            D=D,
            OUT=OUT,
            full=full,
        ](ctx, tag)
    print(
        "  ",
        tag,
        " -> hvx ",
        "PASS" if ok_hvx else "FAIL",
        " hmx ",
        "PASS" if ok_hmx else "FAIL",
        " hmxhg1 ",
        "PASS" if ok_hg1 else "FAIL",
        " hmxi8 ",
        "PASS" if ok_i8 else "FAIL",
        " hmxhg1i8 ",
        "PASS" if ok_hg1_i8 else "FAIL",
        " shared ",
        "PASS" if (ok_i8s and ok_hg1_i8s) else "FAIL",
        " dispatch ",
        "PASS" if (ok_disp and ok_disp_i8) else "FAIL",
    )
    return (
        ok_hvx
        and ok_hmx
        and ok_hg1
        and ok_i8
        and ok_hg1_i8
        and ok_i8s
        and ok_hg1_i8s
        and ok_disp
        and ok_disp_i8
    )


def main() raises:
    print("== test_fa_mla_decode: dense MLA absorbed decode, one code path ==")
    comptime assert (
        MLA_NUM_SHARDS >= 1 and 0 <= MLA_SHARD < MLA_NUM_SHARDS
    ), "MLA_SHARD must lie in [0, MLA_NUM_SHARDS)"
    comptime plan = _shard_plan(MLA_NUM_SHARDS)
    print("  shard ", MLA_SHARD, " of ", MLA_NUM_SHARDS)
    comptime num_cores = DRAGONFLY_NUM_CORES
    with DeviceContext.qaic() as ctx:
        var ok = True
        var geoms_run = 0
        comptime for gi in range(len(MLA_GEOMS)):
            comptime g = MLA_GEOMS[gi]
            comptime if plan[gi] == MLA_SHARD:
                geoms_run += 1
                ok = (
                    run_geometry[
                        num_cores=num_cores,
                        H=g.heads,
                        D=g.row,
                        OUT=g.out,
                        full=g.full,
                    ](ctx, String(g.model))
                    and ok
                )
        print("")
        print("==== summary ====")
        print(
            "  geometries in this shard  : ",
            geoms_run,
            " of ",
            NUM_GEOMS,
        )
        print("  all geometries x all versions : ", "PASS" if ok else "FAIL")
        if not ok:
            exit(1)
