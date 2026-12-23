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

# Correctness: the Gemma 4 MoE whole-layer ops in deferred-KV mode vs pointer
# mode, through the launches the ops' host wrappers make.
#
# Every case runs the SAME inputs through the pointer mode (the launch-mapped
# cache) and the deferred mode (the cache as a `DeferredBuffer` the launch maps
# none of), each into its own set of mutable buffers, and requires
# bit-identical outputs and identical KV bytes after the store. The pointer
# mode is the shipped path, so a deferred launch that wrote nothing cannot
# pass. A single-token step takes the one fused launch (`_layer_launch` /
# `_layer_launch_deferred`, and the group's over a group mixing sliding and
# full layers); a prefill chunk and a batched decode step take the unfused
# chain (`_layer_unfused`), on sliding and full layers, at a nonzero layer
# index.

from std.math import abs, ceildiv, max
from std.os import getenv
from std.sys import exit
from std.memory import bitcast
from std.utils import StaticTuple

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray

# `DeviceContext.qaic()` is a `qaic_max` extension.
from qaic_max._qaic_target_info import default_qaic_accelerator
from qaic_max import NPUExecutionConfiguration

from qaic_max.mapping import DeferredBuffer

from builtin_kernels.qaic.ffn_mega_moe.gemma4_moe_layer import (
    _layer_fusable,
    _layer_launch,
    _layer_launch_deferred,
    _layer_unfused,
)
from builtin_kernels.qaic.ffn_mega_moe.gemma4_moe_layer_group import (
    _layer_group_launch,
    _layer_group_launch_deferred,
)
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_SLOTS_OFFSET,
    _qshmem_allreduce_state_for_rank,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.host.qshmem import qshmem_copy, QAIC_COPY_TO_DEVICE
from qshmem_test_utils import qshmem_test_has_devices

comptime NUM_RANKS: Int = 4
comptime ARM_POINTER: Int = 0
comptime ARM_DEFERRED: Int = 1


@fieldwise_init
struct _LayerOut(Movable):
    """One arm's layer-case outputs, copied back to host."""

    var nn: List[Float16]
    var rn: List[Float16]
    var c: List[Float16]
    var idx: List[Int32]
    var kv: List[UInt8]


@fieldwise_init
struct _GroupOut(Movable):
    """One arm's group-case outputs, copied back to host."""

    var nn: List[Float16]
    var rn: List[Float16]
    var c: List[Float16]
    var idx: List[Int32]
    var kvl: List[UInt8]
    var kvg: List[UInt8]


comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 110
comptime SCALE_HI: Int = 118
comptime PAGE_SIZE: Int = 128
comptime EPS: Float32 = 1.0e-6
# The MoE dims of the tiny route-layer case: small enough to keep the expert
# grids cheap, and inside the fused launch's budgets at one row.
comptime E: Int = 8
comptime TOP_K: Int = 2
comptime HIDDEN: Int = 256
comptime INTER: Int = 128
comptime MOE_DIM: Int = 64
comptime LEG_S: Int = ceildiv(INTER, TILE_ROWS) * TILE_ROWS
comptime LEG_E: Int = ceildiv(MOE_DIM, TILE_ROWS) * TILE_ROWS


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _fill(
    mut rng: UInt32,
    p: MutPointer[Float16, _],
    n: Int,
    scale: Float64,
    offset: Float64 = 0.0,
):
    for i in range(n):
        p[unsafe_offset=i] = Float16(
            (Float64(Int(_next_rand(rng) & 0xFFFF)) / 65536.0 - 0.5) * scale
            + offset
        )


def _grid_bytes(N: Int, K: Int) -> Int:
    return ceildiv(N, TILE_ROWS) * ceildiv(K, CHUNK_K) * CHUNK_BYTES


def _build_grid(mut rng: UInt32, grid: MutPointer[UInt8, _], N: Int, K: Int):
    var T = ceildiv(N, TILE_ROWS)
    var CPT = ceildiv(K, CHUNK_K)
    var tile_bytes = CPT * CHUNK_BYTES
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for t in range(T):
        for ci in range(CPT):
            var base = t * tile_bytes + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid[unsafe_offset=base + s] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = UInt8(_next_rand(rng) & 63) << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(), grid.unsafe_offset(base + CHUNK_SCALES)
            )


def _diff_f16(
    got: ImmPointer[Float16, _],
    want: ImmPointer[Float16, _],
    n: Int,
) -> Int:
    var bad = 0
    for i in range(n):
        if bitcast[.uint16, 1](got[unsafe_offset=i]) != bitcast[.uint16, 1](
            want[unsafe_offset=i]
        ):
            bad += 1
    return bad


def _diff_u8(
    got: ImmPointer[UInt8, _], want: ImmPointer[UInt8, _], n: Int
) -> Int:
    var bad = 0
    for i in range(n):
        if got[unsafe_offset=i] != want[unsafe_offset=i]:
            bad += 1
    return bad


def _diff_i32(
    got: ImmPointer[Int32, _], want: ImmPointer[Int32, _], n: Int
) -> Int:
    var bad = 0
    for i in range(n):
        if got[unsafe_offset=i] != want[unsafe_offset=i]:
            bad += 1
    return bad


def run_layer_case[
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
    scatter_lut: Bool = False,
    subview_roff: Bool = False,
](
    ctx: DeviceContext,
    seed: UInt32,
    batch_size: Int,
    q_len: Int,
    cache_len: Int,
    num_layers: Int,
    layer_idx: Int,
    fused: Bool,
    arm: Int,
    rank_id: Int = 0,
    num_ranks: Int = 0,
) raises -> _LayerOut:
    """One whole-layer shape, one arm (`ARM_POINTER` or `ARM_DEFERRED`),
    its outputs copied back to host.

    `batch_size` sequences of `q_len` new tokens each, after `cache_len`
    cached ones, run through the one fused launch when `fused` (a
    single-token step) or the unfused chain otherwise. With `num_ranks > 1`
    the arm runs as this rank's launch with the collective inside; with
    `scatter_lut` the page table is reversed, so the deferred read maps a
    run past the first `KVPageMap` run.
    """
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    comptime QKV_BYTES = _grid_bytes(combined, HIDDEN)
    comptime O_BYTES = _grid_bytes(HIDDEN, q_dim)
    comptime SGU_BYTES = _grid_bytes(2 * LEG_S, HIDDEN)
    comptime SDN_BYTES = _grid_bytes(HIDDEN, INTER)
    comptime EGU_UNIT = _grid_bytes(2 * LEG_E, HIDDEN)
    comptime EDN_UNIT = _grid_bytes(HIDDEN, MOE_DIM)

    var pages_per_seq = ceildiv(cache_len + q_len, PAGE_SIZE)
    var num_blocks = batch_size * pages_per_seq
    var cache_elems = (
        num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * head_dim
    )

    var cache_h = List(length=cache_elems * 2, fill=UInt8(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))

    var total_seq_len = batch_size * q_len
    var num_rows = total_seq_len
    var max_pos = cache_len + q_len
    var n = num_rows * HIDDEN
    var total = num_rows * TOP_K
    var root = Float16(Float64(HIDDEN) ** -0.5)

    var rng = seed
    _fill(rng, cache_h.unsafe_ptr().unsafe_bitcast[Float16](), cache_elems, 0.5)
    _build_grid(rng, qkv_grid.unsafe_ptr(), combined, HIDDEN)
    var normed_h = List(length=n, fill=Float16(0))
    var res_h = List(length=n, fill=Float16(0))
    var freqs_h = List(length=max_pos * head_dim, fill=Float16(0))
    var qg_h = List(length=head_dim, fill=Float16(0))
    var kg_h = List(length=head_dim, fill=Float16(0))
    var g_post = List(length=HIDDEN, fill=Float16(0))
    var g_ffn = List(length=HIDDEN, fill=Float16(0))
    var g_exp = List(length=HIDDEN, fill=Float16(0))
    var r_scale = List(length=HIDDEN, fill=Float16(0))
    var r_w = List(length=E * HIDDEN, fill=Float16(0))
    var pes = List(length=E, fill=Float16(0))
    var g_mlp = List(length=HIDDEN, fill=Float16(0))
    var g_moe = List(length=HIDDEN, fill=Float16(0))
    var g_pffn = List(length=HIDDEN, fill=Float16(0))
    var g_next = List(length=HIDDEN, fill=Float16(0))
    var ls = List(length=1, fill=Float16(0))
    var g_in = List(length=HIDDEN, fill=Float16(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    var sgu_h = List(length=SGU_BYTES, fill=UInt8(0))
    var sdn_h = List(length=SDN_BYTES, fill=UInt8(0))
    var egu_h = List(length=E * EGU_UNIT, fill=UInt8(0))
    var edn_h = List(length=E * EDN_UNIT, fill=UInt8(0))
    var roff_h = List(length=batch_size + 1, fill=UInt32(0))
    var clen_h = List(length=batch_size, fill=UInt32(cache_len))
    var lut_h = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    if scatter_lut:
        # A reversed page table: no two consecutive pages of a sequence
        # share a run, so the deferred read maps each block as its own run.
        for b in range(batch_size):
            for pg in range(pages_per_seq):
                lut_h[b * pages_per_seq + pg] = UInt32(
                    b * pages_per_seq + (pages_per_seq - 1 - pg)
                )
    _fill(rng, normed_h.unsafe_ptr(), n, 1.0)
    _fill(rng, res_h.unsafe_ptr(), n, 1.0)
    _fill(rng, freqs_h.unsafe_ptr(), max_pos * head_dim, 0.5)
    _fill(rng, qg_h.unsafe_ptr(), head_dim, 0.1, 1.0)
    _fill(rng, kg_h.unsafe_ptr(), head_dim, 0.1, 1.0)
    _fill(rng, g_post.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_ffn.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_exp.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, r_scale.unsafe_ptr(), HIDDEN, 2.0)
    _fill(rng, r_w.unsafe_ptr(), E * HIDDEN, 0.2)
    _fill(rng, pes.unsafe_ptr(), E, 0.5, 1.0)
    _fill(rng, g_mlp.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_moe.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_pffn.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_next.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    ls[0] = Float16(1.0)
    _fill(rng, g_in.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _build_grid(rng, o_grid.unsafe_ptr(), HIDDEN, q_dim)
    _build_grid(rng, sgu_h.unsafe_ptr(), 2 * LEG_S, HIDDEN)
    _build_grid(rng, sdn_h.unsafe_ptr(), HIDDEN, INTER)
    for e in range(E):
        _build_grid(
            rng,
            egu_h.unsafe_ptr().unsafe_offset(e * EGU_UNIT),
            2 * LEG_E,
            HIDDEN,
        )
        _build_grid(
            rng, edn_h.unsafe_ptr().unsafe_offset(e * EDN_UNIT), HIDDEN, MOE_DIM
        )
    for b in range(batch_size):
        roff_h[b + 1] = UInt32((b + 1) * q_len)

    var normed_d = ctx.enqueue_create_buffer[.float16](n)
    var res_d = ctx.enqueue_create_buffer[.float16](n)
    var freqs_d = ctx.enqueue_create_buffer[.float16](max_pos * head_dim)
    var qg_d = ctx.enqueue_create_buffer[.float16](head_dim)
    var kg_d = ctx.enqueue_create_buffer[.float16](head_dim)
    var g_post_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_ffn_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_exp_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var rs_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var rw_d = ctx.enqueue_create_buffer[.float16](E * HIDDEN)
    var pes_d = ctx.enqueue_create_buffer[.float16](E)
    var g_mlp_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_moe_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_pffn_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_next_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var ls_d = ctx.enqueue_create_buffer[.float16](1)
    var g_in_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var o_w_d = ctx.enqueue_create_buffer[.uint8](O_BYTES)
    var sgu_d = ctx.enqueue_create_buffer[.uint8](SGU_BYTES)
    var sdn_d = ctx.enqueue_create_buffer[.uint8](SDN_BYTES)
    var egu_d = ctx.enqueue_create_buffer[.uint8](E * EGU_UNIT)
    var edn_d = ctx.enqueue_create_buffer[.uint8](E * EDN_UNIT)
    # The row offsets ride 64 elements into a larger buffer in the
    # sub-view case, so the no-ranks stand-in's `_tensor_desc` maps a view
    # at a nonzero offset.
    comptime _ROFF_SKEW = 64
    var roff_buf = ctx.enqueue_create_buffer[.uint32](
        batch_size + 1 + (_ROFF_SKEW if subview_roff else 0)
    )
    var roff_d = roff_buf.unsafe_ptr()
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](batch_size * pages_per_seq)
    ctx.enqueue_copy(normed_d, normed_h)
    ctx.enqueue_copy(res_d, res_h)
    ctx.enqueue_copy(freqs_d, freqs_h)
    ctx.enqueue_copy(qg_d, qg_h)
    ctx.enqueue_copy(kg_d, kg_h)
    ctx.enqueue_copy(g_post_d, g_post)
    ctx.enqueue_copy(g_ffn_d, g_ffn)
    ctx.enqueue_copy(g_exp_d, g_exp)
    ctx.enqueue_copy(rs_d, r_scale)
    ctx.enqueue_copy(rw_d, r_w)
    ctx.enqueue_copy(pes_d, pes)
    ctx.enqueue_copy(g_mlp_d, g_mlp)
    ctx.enqueue_copy(g_moe_d, g_moe)
    ctx.enqueue_copy(g_pffn_d, g_pffn)
    ctx.enqueue_copy(g_next_d, g_next)
    ctx.enqueue_copy(ls_d, ls)
    ctx.enqueue_copy(g_in_d, g_in)
    ctx.enqueue_copy(o_w_d, o_grid)
    ctx.enqueue_copy(sgu_d, sgu_h)
    ctx.enqueue_copy(sdn_d, sdn_h)
    ctx.enqueue_copy(egu_d, egu_h)
    ctx.enqueue_copy(edn_d, edn_h)
    if subview_roff:
        var roff_skew_h = List(
            length=batch_size + 1 + _ROFF_SKEW, fill=UInt32(0)
        )
        for i in range(batch_size + 1):
            roff_skew_h[_ROFF_SKEW + i] = roff_h[i]
        ctx.enqueue_copy(roff_buf, roff_skew_h)
        _ = roff_skew_h^
    else:
        ctx.enqueue_copy(roff_buf, roff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.synchronize()

    var qkv_w_d = ctx.enqueue_create_buffer[.uint8](QKV_BYTES)
    ctx.enqueue_copy(qkv_w_d, qkv_grid)
    ctx.synchronize()

    var kv_d = List[DeviceBuffer[DType.uint8]]()
    var attn_d = List[DeviceBuffer[DType.float16]]()
    var qkv_d = List[DeviceBuffer[DType.float16]]()
    var xq_d = List[DeviceBuffer[DType.float16]]()
    var ho_d = List[DeviceBuffer[DType.float16]]()
    var c_d = List[DeviceBuffer[DType.float16]]()
    var ro_d = List[DeviceBuffer[DType.float16]]()
    var mi_d = List[DeviceBuffer[DType.float16]]()
    var ei_d = List[DeviceBuffer[DType.float16]]()
    var ridx_d = List[DeviceBuffer[DType.int32]]()
    var rw_out_d = List[DeviceBuffer[DType.float16]]()
    var esi_d = List[DeviceBuffer[DType.uint32]]()
    var eid_d = List[DeviceBuffer[DType.int32]]()
    var usage_d = List[DeviceBuffer[DType.uint32]]()
    var restore_d = List[DeviceBuffer[DType.uint32]]()
    var teo_d = List[DeviceBuffer[DType.uint32]]()
    var ex_d = List[DeviceBuffer[DType.float16]]()
    var rin_d = List[DeviceBuffer[DType.float16]]()
    var sc_d = List[DeviceBuffer[DType.float16]]()
    var gus_d = List[DeviceBuffer[DType.float16]]()
    var gue_d = List[DeviceBuffer[DType.float16]]()
    var nn_d = List[DeviceBuffer[DType.float16]]()
    var rn_d = List[DeviceBuffer[DType.float16]]()
    for arr in range(2):
        kv_d.append(ctx.enqueue_create_buffer[.uint8](cache_elems * 2))
        attn_d.append(ctx.enqueue_create_buffer[.float16](n))
        qkv_d.append(ctx.enqueue_create_buffer[.float16](num_rows * combined))
        xq_d.append(ctx.enqueue_create_buffer[.float16](num_rows * q_dim))
        ho_d.append(ctx.enqueue_create_buffer[.float16](num_rows * q_dim))
        c_d.append(ctx.enqueue_create_buffer[.float16](num_rows * 2 * HIDDEN))
        ro_d.append(ctx.enqueue_create_buffer[.float16](n))
        mi_d.append(ctx.enqueue_create_buffer[.float16](n))
        ei_d.append(ctx.enqueue_create_buffer[.float16](total * HIDDEN))
        ridx_d.append(ctx.enqueue_create_buffer[.int32](total))
        rw_out_d.append(ctx.enqueue_create_buffer[.float16](total))
        esi_d.append(ctx.enqueue_create_buffer[.uint32](E + 1))
        eid_d.append(ctx.enqueue_create_buffer[.int32](E))
        usage_d.append(ctx.enqueue_create_buffer[.uint32](2))
        restore_d.append(ctx.enqueue_create_buffer[.uint32](total))
        teo_d.append(ctx.enqueue_create_buffer[.uint32](total))
        ex_d.append(ctx.enqueue_create_buffer[.float16](n))
        rin_d.append(ctx.enqueue_create_buffer[.float16](n))
        sc_d.append(ctx.enqueue_create_buffer[.float16](num_rows * E))
        gus_d.append(ctx.enqueue_create_buffer[.float16](num_rows * 2 * LEG_S))
        gue_d.append(ctx.enqueue_create_buffer[.float16](total * 2 * LEG_E))
        nn_d.append(ctx.enqueue_create_buffer[.float16](n))
        rn_d.append(ctx.enqueue_create_buffer[.float16](n))
        ctx.enqueue_copy(kv_d[arr], cache_h)
    ctx.synchronize()

    var lut_p = lut_d.unsafe_ptr().as_unsafe_any_origin()
    var kv_ptr = (
        kv_d[0]
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[DType.float16]]()
        .as_unsafe_any_origin()
    )
    var kv_def = DeferredBuffer[DType.float16](
        unsafe_device_ptr=kv_d[1]
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[DType.float16]](),
        count=cache_elems,
    )
    var ints = StaticTuple[Int, 9](
        HIDDEN,
        batch_size,
        num_layers,
        pages_per_seq,
        layer_idx,
        num_rows,
        HIDDEN,
        INTER,
        MOE_DIM,
    )
    var f32s = StaticTuple[Float32, 10](
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
    )
    var f16s = StaticTuple[Float16, 2](Float16(1.0), root)

    # The layer kernel's 50 pointer arguments, in signature order. The KV
    # slot holds the arrangement's pool in pointer mode and the never-read
    # lookup table in deferred mode (the `DeferredBuffer` travels
    # separately); the fp16 `kv_scales` slot holds the lookup table, a
    # live never-read stand-in.

    var ptrs_ptr = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_offset(_ROFF_SKEW if subview_roff else 0)
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        kv_ptr.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )
    var ptrs_def = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_offset(_ROFF_SKEW if subview_roff else 0)
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        lut_p.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )

    if fused:
        if arm == ARM_POINTER:
            _layer_launch[
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
                E=E,
                TOP_K=TOP_K,
                gelu_scale_s=1.0,
                gelu_scale_e=1.0,
                next_norm=True,
                pre_norm=False,
            ](
                ctx,
                ptrs_ptr,
                ints,
                f32s,
                f16s,
                UInt32(rank_id),
                UInt32(num_ranks),
            )
        else:
            _layer_launch_deferred[
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
                E=E,
                TOP_K=TOP_K,
                gelu_scale_s=1.0,
                gelu_scale_e=1.0,
                next_norm=True,
                pre_norm=False,
            ](
                ctx,
                ptrs_def,
                kv_def,
                ints,
                f32s,
                f16s,
                UInt32(rank_id),
                UInt32(num_ranks),
            )
    else:
        if arm == ARM_POINTER:
            _layer_unfused[
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
                E=E,
                TOP_K=TOP_K,
                loss_scale_recip_shared=1,
                loss_scale_recip_moe=1,
                next_norm=True,
                pre_norm=False,
                deferred_kv=False,
            ](ctx, ptrs_ptr, ints, f32s, f16s, rank_id, num_ranks, kv_ptr)
        else:
            _layer_unfused[
                n_heads=n_heads,
                head_dim=head_dim,
                n_kv_heads=n_kv_heads,
                page_size=PAGE_SIZE,
                local_window=local_window,
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=False,
                E=E,
                TOP_K=TOP_K,
                loss_scale_recip_shared=1,
                loss_scale_recip_moe=1,
                next_norm=True,
                pre_norm=False,
                deferred_kv=True,
            ](ctx, ptrs_def, ints, f32s, f16s, rank_id, num_ranks, kv_def)
    ctx.synchronize()

    var out_nn = List(length=n, fill=Float16(0))
    var out_rn = List(length=n, fill=Float16(0))
    var out_c = List(length=num_rows * 2 * HIDDEN, fill=Float16(0))
    var out_idx = List(length=total, fill=Int32(0))
    var out_kv = List(length=cache_elems * 2, fill=UInt8(0))
    ctx.enqueue_copy(out_nn, nn_d[arm])
    ctx.enqueue_copy(out_rn, rn_d[arm])
    ctx.enqueue_copy(out_c, c_d[arm])
    ctx.enqueue_copy(out_idx, ridx_d[arm])
    ctx.enqueue_copy(out_kv, kv_d[arm])
    ctx.synchronize()

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = normed_h^
    _ = res_h^
    _ = freqs_h^
    _ = qg_h^
    _ = kg_h^
    _ = g_post^
    _ = g_ffn^
    _ = g_exp^
    _ = r_scale^
    _ = r_w^
    _ = pes^
    _ = g_mlp^
    _ = g_moe^
    _ = g_pffn^
    _ = g_next^
    _ = ls^
    _ = g_in^
    _ = o_grid^
    _ = sgu_h^
    _ = sdn_h^
    _ = egu_h^
    _ = edn_h^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^
    _ = cache_h^
    _ = qkv_grid^
    return _LayerOut(out_nn^, out_rn^, out_c^, out_idx^, out_kv^)


def _tolcount16(
    a: ImmPointer[Float16, _], b: ImmPointer[Float16, _], n: Int
) -> Int:
    """How many fp16 values differ by more than a small relative
    tolerance, for surfaces two launches compute through different
    reductions."""
    var bad = 0
    for i in range(n):
        var x = Float32(a[unsafe_offset=i])
        var y = Float32(b[unsafe_offset=i])
        if abs(x - y) > 0.01 * max(abs(x), abs(y)) + 0.01:
            bad += 1
    return bad


def _layer_case_check[
    n_kv_heads: Int, head_dim: Int
](
    label: String,
    batch_size: Int,
    q_len: Int,
    cache_len: Int,
    num_layers: Int,
    want: ImmPointer[_LayerOut, _],
    got: ImmPointer[_LayerOut, _],
) -> Bool:
    """Bit-compares the two arms' copied-back outputs, printing the counts."""
    var num_rows = batch_size * q_len
    var pages_per_seq = ceildiv(cache_len + q_len, PAGE_SIZE)
    var num_blocks = batch_size * pages_per_seq
    var cache_elems = (
        num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * head_dim
    )
    var n = num_rows * HIDDEN
    var total = num_rows * TOP_K
    var bad_nn = _diff_f16(got[].nn.unsafe_ptr(), want[].nn.unsafe_ptr(), n)
    var bad_rn = _diff_f16(got[].rn.unsafe_ptr(), want[].rn.unsafe_ptr(), n)
    var bad_c = _diff_f16(
        got[].c.unsafe_ptr(), want[].c.unsafe_ptr(), num_rows * 2 * HIDDEN
    )
    var bad_idx = _diff_i32(
        got[].idx.unsafe_ptr(), want[].idx.unsafe_ptr(), total
    )
    var bad_kv = _diff_u8(
        got[].kv.unsafe_ptr(), want[].kv.unsafe_ptr(), cache_elems * 2
    )
    var ok = (
        bad_nn == 0
        and bad_rn == 0
        and bad_c == 0
        and bad_idx == 0
        and bad_kv == 0
    )
    print(
        "  ",
        label,
        " B=",
        batch_size,
        " q=",
        q_len,
        " prior=",
        cache_len,
        " bits_differ: nn ",
        bad_nn,
        " rn ",
        bad_rn,
        " ffn ",
        bad_c,
        " idx ",
        bad_idx,
        " kv_bytes ",
        bad_kv,
        " PASS" if ok else " FAIL",
    )
    return ok


def run_group_case(
    ctx: DeviceContext,
    seed: UInt32,
    batch_size: Int,
    q_len: Int,
    cache_len: Int,
    arm: Int,
    scatter_lut: Bool = False,
    rank_id: Int = 0,
    num_ranks: Int = 0,
) raises -> _GroupOut:
    """A three-layer group mixing kinds, one arm, outputs copied back.

    Layer 0 is a full-attention layer (V reuses K) and layers 1 and 2 are
    sliding, so the one group launch reads both pools; `kinds` bit 0 set.
    With `num_ranks > 1` the arm runs as this rank's launch with the
    collective inside; with `scatter_lut` the page table is reversed, so
    the deferred read maps a run past the first `KVPageMap` run.
    """
    comptime n_heads = 4
    comptime head_dim = 128
    comptime n_kv_heads = 2
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined_l = q_dim + 2 * kv_dim
    comptime combined_g = q_dim + kv_dim
    comptime QKV_L_BYTES = _grid_bytes(combined_l, HIDDEN)
    comptime QKV_G_BYTES = _grid_bytes(combined_g, HIDDEN)
    comptime O_BYTES = _grid_bytes(HIDDEN, q_dim)
    comptime SGU_BYTES = _grid_bytes(2 * LEG_S, HIDDEN)
    comptime SDN_BYTES = _grid_bytes(HIDDEN, INTER)
    comptime EGU_UNIT = _grid_bytes(2 * LEG_E, HIDDEN)
    comptime EDN_UNIT = _grid_bytes(HIDDEN, MOE_DIM)

    var pages_per_seq = ceildiv(cache_len + q_len, PAGE_SIZE)
    var num_blocks = batch_size * pages_per_seq
    # The sliding pool holds layers 1 and 2; the global pool layer 0.
    var num_layers_l = 2
    var num_layers_g = 1
    var cache_elems_l = (
        num_blocks * 2 * num_layers_l * PAGE_SIZE * n_kv_heads * head_dim
    )
    var cache_elems_g = (
        num_blocks * 2 * num_layers_g * PAGE_SIZE * n_kv_heads * head_dim
    )

    var cache_l_h = List(length=cache_elems_l * 2, fill=UInt8(0))
    var cache_g_h = List(length=cache_elems_g * 2, fill=UInt8(0))
    var qkv_l_grid = List(length=QKV_L_BYTES, fill=UInt8(0))
    var qkv_g_grid = List(length=QKV_G_BYTES, fill=UInt8(0))

    var total_seq_len = batch_size * q_len
    var num_rows = total_seq_len
    var max_pos = cache_len + q_len
    var n = num_rows * HIDDEN
    var total = num_rows * TOP_K
    var root = Float16(Float64(HIDDEN) ** -0.5)

    var rng = seed
    _fill(
        rng,
        cache_l_h.unsafe_ptr().unsafe_bitcast[Float16](),
        cache_elems_l,
        0.5,
    )
    _fill(
        rng,
        cache_g_h.unsafe_ptr().unsafe_bitcast[Float16](),
        cache_elems_g,
        0.5,
    )
    _build_grid(rng, qkv_l_grid.unsafe_ptr(), combined_l, HIDDEN)
    _build_grid(rng, qkv_g_grid.unsafe_ptr(), combined_g, HIDDEN)
    var normed_h = List(length=n, fill=Float16(0))
    var res_h = List(length=n, fill=Float16(0))
    var freqs_h = List(length=max_pos * head_dim, fill=Float16(0))
    var qg_h = List(length=head_dim, fill=Float16(0))
    var kg_h = List(length=head_dim, fill=Float16(0))
    var g_post = List(length=HIDDEN, fill=Float16(0))
    var g_ffn = List(length=HIDDEN, fill=Float16(0))
    var g_exp = List(length=HIDDEN, fill=Float16(0))
    var r_scale = List(length=HIDDEN, fill=Float16(0))
    var r_w = List(length=E * HIDDEN, fill=Float16(0))
    var pes = List(length=E, fill=Float16(0))
    var g_mlp = List(length=HIDDEN, fill=Float16(0))
    var g_moe = List(length=HIDDEN, fill=Float16(0))
    var g_pffn = List(length=HIDDEN, fill=Float16(0))
    var g_next = List(length=HIDDEN, fill=Float16(0))
    var ls = List(length=1, fill=Float16(0))
    var g_in = List(length=HIDDEN, fill=Float16(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))
    var sgu_h = List(length=SGU_BYTES, fill=UInt8(0))
    var sdn_h = List(length=SDN_BYTES, fill=UInt8(0))
    var egu_h = List(length=E * EGU_UNIT, fill=UInt8(0))
    var edn_h = List(length=E * EDN_UNIT, fill=UInt8(0))
    var roff_h = List(length=batch_size + 1, fill=UInt32(0))
    var clen_h = List(length=batch_size, fill=UInt32(cache_len))
    var lut_h = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    if scatter_lut:
        # A reversed page table: no two consecutive pages of a sequence
        # share a run, so the deferred read maps each block as its own run.
        for b in range(batch_size):
            for pg in range(pages_per_seq):
                lut_h[b * pages_per_seq + pg] = UInt32(
                    b * pages_per_seq + (pages_per_seq - 1 - pg)
                )
    _fill(rng, normed_h.unsafe_ptr(), n, 1.0)
    _fill(rng, res_h.unsafe_ptr(), n, 1.0)
    _fill(rng, freqs_h.unsafe_ptr(), max_pos * head_dim, 0.5)
    _fill(rng, qg_h.unsafe_ptr(), head_dim, 0.1, 1.0)
    _fill(rng, kg_h.unsafe_ptr(), head_dim, 0.1, 1.0)
    _fill(rng, g_post.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_ffn.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_exp.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, r_scale.unsafe_ptr(), HIDDEN, 2.0)
    _fill(rng, r_w.unsafe_ptr(), E * HIDDEN, 0.2)
    _fill(rng, pes.unsafe_ptr(), E, 0.5, 1.0)
    _fill(rng, g_mlp.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_moe.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_pffn.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _fill(rng, g_next.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    ls[0] = Float16(1.0)
    _fill(rng, g_in.unsafe_ptr(), HIDDEN, 0.5, 1.0)
    _build_grid(rng, o_grid.unsafe_ptr(), HIDDEN, q_dim)
    _build_grid(rng, sgu_h.unsafe_ptr(), 2 * LEG_S, HIDDEN)
    _build_grid(rng, sdn_h.unsafe_ptr(), HIDDEN, INTER)
    for e in range(E):
        _build_grid(
            rng,
            egu_h.unsafe_ptr().unsafe_offset(e * EGU_UNIT),
            2 * LEG_E,
            HIDDEN,
        )
        _build_grid(
            rng, edn_h.unsafe_ptr().unsafe_offset(e * EDN_UNIT), HIDDEN, MOE_DIM
        )
    for b in range(batch_size):
        roff_h[b + 1] = UInt32((b + 1) * q_len)

    var normed_d = ctx.enqueue_create_buffer[.float16](n)
    var res_d = ctx.enqueue_create_buffer[.float16](n)
    var freqs_d = ctx.enqueue_create_buffer[.float16](max_pos * head_dim)
    var qg_d = ctx.enqueue_create_buffer[.float16](head_dim)
    var kg_d = ctx.enqueue_create_buffer[.float16](head_dim)
    var g_post_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_ffn_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_exp_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var rs_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var rw_d = ctx.enqueue_create_buffer[.float16](E * HIDDEN)
    var pes_d = ctx.enqueue_create_buffer[.float16](E)
    var g_mlp_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_moe_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_pffn_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var g_next_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var ls_d = ctx.enqueue_create_buffer[.float16](1)
    var g_in_d = ctx.enqueue_create_buffer[.float16](HIDDEN)
    var o_w_d = ctx.enqueue_create_buffer[.uint8](O_BYTES)
    var sgu_d = ctx.enqueue_create_buffer[.uint8](SGU_BYTES)
    var sdn_d = ctx.enqueue_create_buffer[.uint8](SDN_BYTES)
    var egu_d = ctx.enqueue_create_buffer[.uint8](E * EGU_UNIT)
    var edn_d = ctx.enqueue_create_buffer[.uint8](E * EDN_UNIT)
    var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
    var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
    var lut_d = ctx.enqueue_create_buffer[.uint32](batch_size * pages_per_seq)
    ctx.enqueue_copy(normed_d, normed_h)
    ctx.enqueue_copy(res_d, res_h)
    ctx.enqueue_copy(freqs_d, freqs_h)
    ctx.enqueue_copy(qg_d, qg_h)
    ctx.enqueue_copy(kg_d, kg_h)
    ctx.enqueue_copy(g_post_d, g_post)
    ctx.enqueue_copy(g_ffn_d, g_ffn)
    ctx.enqueue_copy(g_exp_d, g_exp)
    ctx.enqueue_copy(rs_d, r_scale)
    ctx.enqueue_copy(rw_d, r_w)
    ctx.enqueue_copy(pes_d, pes)
    ctx.enqueue_copy(g_mlp_d, g_mlp)
    ctx.enqueue_copy(g_moe_d, g_moe)
    ctx.enqueue_copy(g_pffn_d, g_pffn)
    ctx.enqueue_copy(g_next_d, g_next)
    ctx.enqueue_copy(ls_d, ls)
    ctx.enqueue_copy(g_in_d, g_in)
    ctx.enqueue_copy(o_w_d, o_grid)
    ctx.enqueue_copy(sgu_d, sgu_h)
    ctx.enqueue_copy(sdn_d, sdn_h)
    ctx.enqueue_copy(egu_d, egu_h)
    ctx.enqueue_copy(edn_d, edn_h)
    ctx.enqueue_copy(roff_d, roff_h)
    ctx.enqueue_copy(clen_d, clen_h)
    ctx.enqueue_copy(lut_d, lut_h)
    ctx.synchronize()

    var qkv_w_l_d = ctx.enqueue_create_buffer[.uint8](QKV_L_BYTES)
    var qkv_w_g_d = ctx.enqueue_create_buffer[.uint8](QKV_G_BYTES)
    ctx.enqueue_copy(qkv_w_l_d, qkv_l_grid)
    ctx.enqueue_copy(qkv_w_g_d, qkv_g_grid)
    ctx.synchronize()

    var kv_d = List[DeviceBuffer[DType.uint8]]()
    var kv_g_d = List[DeviceBuffer[DType.uint8]]()
    var attn_d = List[DeviceBuffer[DType.float16]]()
    var qkv_d = List[DeviceBuffer[DType.float16]]()
    var xq_d = List[DeviceBuffer[DType.float16]]()
    var ho_d = List[DeviceBuffer[DType.float16]]()
    var c_d = List[DeviceBuffer[DType.float16]]()
    var ro_d = List[DeviceBuffer[DType.float16]]()
    var mi_d = List[DeviceBuffer[DType.float16]]()
    var ei_d = List[DeviceBuffer[DType.float16]]()
    var ridx_d = List[List[DeviceBuffer[DType.int32]]]()
    var rw_out_d = List[DeviceBuffer[DType.float16]]()
    var esi_d = List[DeviceBuffer[DType.uint32]]()
    var eid_d = List[DeviceBuffer[DType.int32]]()
    var usage_d = List[DeviceBuffer[DType.uint32]]()
    var restore_d = List[DeviceBuffer[DType.uint32]]()
    var teo_d = List[DeviceBuffer[DType.uint32]]()
    var ex_d = List[DeviceBuffer[DType.float16]]()
    var rin_d = List[DeviceBuffer[DType.float16]]()
    var sc_d = List[DeviceBuffer[DType.float16]]()
    var gus_d = List[DeviceBuffer[DType.float16]]()
    var gue_d = List[DeviceBuffer[DType.float16]]()
    var nn_d = List[DeviceBuffer[DType.float16]]()
    var rn_d = List[DeviceBuffer[DType.float16]]()
    for arr in range(2):
        kv_d.append(ctx.enqueue_create_buffer[.uint8](cache_elems_l * 2))
        kv_g_d.append(ctx.enqueue_create_buffer[.uint8](cache_elems_g * 2))
        attn_d.append(ctx.enqueue_create_buffer[.float16](n))
        qkv_d.append(ctx.enqueue_create_buffer[.float16](num_rows * combined_l))
        xq_d.append(ctx.enqueue_create_buffer[.float16](num_rows * q_dim))
        ho_d.append(ctx.enqueue_create_buffer[.float16](num_rows * q_dim))
        c_d.append(ctx.enqueue_create_buffer[.float16](num_rows * 2 * HIDDEN))
        ro_d.append(ctx.enqueue_create_buffer[.float16](n))
        mi_d.append(ctx.enqueue_create_buffer[.float16](n))
        ei_d.append(ctx.enqueue_create_buffer[.float16](total * HIDDEN))
        var per_layer_idx = List[DeviceBuffer[DType.int32]]()
        for _ in range(3):
            per_layer_idx.append(ctx.enqueue_create_buffer[.int32](total))
        ridx_d.append(per_layer_idx^)
        rw_out_d.append(ctx.enqueue_create_buffer[.float16](total))
        esi_d.append(ctx.enqueue_create_buffer[.uint32](E + 1))
        eid_d.append(ctx.enqueue_create_buffer[.int32](E))
        usage_d.append(ctx.enqueue_create_buffer[.uint32](2))
        restore_d.append(ctx.enqueue_create_buffer[.uint32](total))
        teo_d.append(ctx.enqueue_create_buffer[.uint32](total))
        ex_d.append(ctx.enqueue_create_buffer[.float16](n))
        rin_d.append(ctx.enqueue_create_buffer[.float16](n))
        sc_d.append(ctx.enqueue_create_buffer[.float16](num_rows * E))
        gus_d.append(ctx.enqueue_create_buffer[.float16](num_rows * 2 * LEG_S))
        gue_d.append(ctx.enqueue_create_buffer[.float16](total * 2 * LEG_E))
        nn_d.append(ctx.enqueue_create_buffer[.float16](n))
        rn_d.append(ctx.enqueue_create_buffer[.float16](n))
        ctx.enqueue_copy(kv_d[arr], cache_l_h)
        ctx.enqueue_copy(kv_g_d[arr], cache_g_h)
    ctx.synchronize()

    var lut_p = lut_d.unsafe_ptr().as_unsafe_any_origin()
    var kv_l_ptr = (
        kv_d[0]
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[DType.float16]]()
        .as_unsafe_any_origin()
    )
    var kv_g_ptr = (
        kv_g_d[0]
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[DType.float16]]()
        .as_unsafe_any_origin()
    )
    var kv_l_def = DeferredBuffer[DType.float16](
        unsafe_device_ptr=kv_d[1]
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[DType.float16]](),
        count=cache_elems_l,
    )
    var kv_g_def = DeferredBuffer[DType.float16](
        unsafe_device_ptr=kv_g_d[1]
        .unsafe_ptr()
        .unsafe_bitcast[Scalar[DType.float16]](),
        count=cache_elems_g,
    )

    # Each layer's 50 pointer arguments, in signature order: layer 0 takes
    # the global kind's operands, layers 1 and 2 the sliding kind's. The
    # KV slot holds the arrangement's pool in pointer mode and the
    # never-read lookup table in deferred mode (the `DeferredBuffer`s
    # travel separately).

    var ptrs0_0 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_g_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        kv_g_ptr.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[0][0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )
    var ptrs1_0 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_l_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        kv_l_ptr.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[0][1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )
    var ptrs2_0 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_l_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        kv_l_ptr.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[0][2]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )
    var ptrs0_1 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_g_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        lut_p.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[1][0]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )
    var ptrs1_1 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_l_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        lut_p.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[1][1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )
    var ptrs2_1 = StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50](
        attn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 0 attn_out
        normed_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 1 normed
        qkv_w_l_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 2 qkv_w
        o_w_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 3 o_w
        freqs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 4 freqs
        roff_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 5 row_offsets
        clen_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 6 cache_lengths
        lut_p.unsafe_bitcast[NoneType](),  # 7 kv_blocks
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 8 lookup_table
        qg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 9 q_gamma
        kg_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 10 k_gamma
        lut_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 11 kv_scales stand-in
        qkv_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 12 qkv
        xq_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 13 xq
        ho_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 14 heads
        c_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 15 c
        ro_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 16 residual_out
        mi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 17 mlp_in
        ei_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 18 expert_in
        ridx_d[1][2]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 19 router_idx
        rw_out_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 20 router_weight
        esi_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 21 expert_start_indices
        eid_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 22 expert_ids
        usage_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 23 expert_usage_stats
        restore_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 24 restore_token_order
        teo_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 25 token_expert_order
        ex_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 26 expert_x
        rin_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 27 router_in
        sc_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 28 scores
        gus_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 29 gu_s
        gue_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 30 gu_e
        res_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 31 residual
        g_post_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 32 gamma_post
        g_ffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 33 gamma_ffn
        g_exp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 34 gamma_exp
        rs_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 35 router_scale
        rw_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 36 router_w
        pes_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 37 per_expert_scale
        sgu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 38 W_sgu
        sdn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 39 W_sdn
        egu_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 40 W_egu
        edn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 41 W_edn
        nn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 42 normed_next
        rn_d[1]
        .unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 43 residual_next
        g_mlp_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 44 gamma_mlp
        g_moe_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 45 gamma_moe
        g_pffn_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 46 gamma_post_ffn
        g_next_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 47 gamma_next
        ls_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 48 layer_scalar
        g_in_d.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_bitcast[NoneType](),  # 49 gamma_in,
    )

    var ptrs_ptr = StaticTuple[
        StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50], 3
    ](ptrs0_0, ptrs1_0, ptrs2_0)
    var ptrs_def = StaticTuple[
        StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], 50], 3
    ](ptrs0_1, ptrs1_1, ptrs2_1)
    # `_layer_launch`'s `ints` per layer: (e, batch_size, num_layers,
    # max_pages_per_seq, layer_idx, num_rows, hidden, inter, moe_dim).
    var ints0 = StaticTuple[Int, 9](
        HIDDEN,
        batch_size,
        num_layers_g,
        pages_per_seq,
        0,
        num_rows,
        HIDDEN,
        INTER,
        MOE_DIM,
    )
    var ints1 = StaticTuple[Int, 9](
        HIDDEN,
        batch_size,
        num_layers_l,
        pages_per_seq,
        0,
        num_rows,
        HIDDEN,
        INTER,
        MOE_DIM,
    )
    var ints2 = StaticTuple[Int, 9](
        HIDDEN,
        batch_size,
        num_layers_l,
        pages_per_seq,
        1,
        num_rows,
        HIDDEN,
        INTER,
        MOE_DIM,
    )
    var ints = StaticTuple[StaticTuple[Int, 9], 3](ints0, ints1, ints2)
    var eps_t = StaticTuple[Float32, 10](
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
        EPS,
    )
    var f32s = StaticTuple[StaticTuple[Float32, 10], 3](eps_t, eps_t, eps_t)
    var f16_t = StaticTuple[Float16, 2](Float16(1.0), root)
    var f16s = StaticTuple[StaticTuple[Float16, 2], 3](f16_t, f16_t, f16_t)

    if arm == ARM_POINTER:
        _layer_group_launch[
            kinds=1,
            local_n_heads=n_heads,
            local_head_dim=head_dim,
            local_n_kv_heads=n_kv_heads,
            local_window=1024,
            local_interleaved=False,
            local_k_eq_v=False,
            global_n_heads=n_heads,
            global_head_dim=head_dim,
            global_n_kv_heads=n_kv_heads,
            global_window=0,
            global_interleaved=False,
            global_k_eq_v=True,
            page_size=PAGE_SIZE,
            cache_is_int8=False,
            E=E,
            TOP_K=TOP_K,
            gelu_scale_s=1.0,
            gelu_scale_e=1.0,
            next_norm=True,
            pre_norm=False,
        ](
            ctx,
            ptrs_ptr,
            ints,
            f32s,
            f16s,
            UInt32(rank_id),
            UInt32(num_ranks),
        )
    else:
        _layer_group_launch_deferred[
            kinds=1,
            local_n_heads=n_heads,
            local_head_dim=head_dim,
            local_n_kv_heads=n_kv_heads,
            local_window=1024,
            local_interleaved=False,
            local_k_eq_v=False,
            global_n_heads=n_heads,
            global_head_dim=head_dim,
            global_n_kv_heads=n_kv_heads,
            global_window=0,
            global_interleaved=False,
            global_k_eq_v=True,
            page_size=PAGE_SIZE,
            cache_is_int8=False,
            E=E,
            TOP_K=TOP_K,
            gelu_scale_s=1.0,
            gelu_scale_e=1.0,
            next_norm=True,
            pre_norm=False,
        ](
            ctx,
            ptrs_def,
            kv_l_def,
            kv_g_def,
            ints,
            f32s,
            f16s,
            UInt32(rank_id),
            UInt32(num_ranks),
        )
    ctx.synchronize()

    var out_nn = List(length=n, fill=Float16(0))
    var out_rn = List(length=n, fill=Float16(0))
    var out_c = List(length=num_rows * 2 * HIDDEN, fill=Float16(0))
    var out_idx = List(length=3 * total, fill=Int32(0))
    var out_kvl = List(length=cache_elems_l * 2, fill=UInt8(0))
    var out_kvg = List(length=cache_elems_g * 2, fill=UInt8(0))
    ctx.enqueue_copy(out_nn, nn_d[arm])
    ctx.enqueue_copy(out_rn, rn_d[arm])
    ctx.enqueue_copy(out_c, c_d[arm])
    ctx.enqueue_copy(out_kvl, kv_d[arm])
    ctx.enqueue_copy(out_kvg, kv_g_d[arm])
    for j in range(3):
        ctx.enqueue_copy(
            out_idx.unsafe_ptr().unsafe_offset(j * total), ridx_d[arm][j]
        )
    ctx.synchronize()

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = normed_h^
    _ = res_h^
    _ = freqs_h^
    _ = qg_h^
    _ = kg_h^
    _ = g_post^
    _ = g_ffn^
    _ = g_exp^
    _ = r_scale^
    _ = r_w^
    _ = pes^
    _ = g_mlp^
    _ = g_moe^
    _ = g_pffn^
    _ = g_next^
    _ = ls^
    _ = g_in^
    _ = o_grid^
    _ = sgu_h^
    _ = sdn_h^
    _ = egu_h^
    _ = edn_h^
    _ = roff_h^
    _ = clen_h^
    _ = lut_h^

    _ = cache_l_h^
    _ = cache_g_h^
    _ = qkv_l_grid^
    _ = qkv_g_grid^
    return _GroupOut(out_nn^, out_rn^, out_c^, out_idx^, out_kvl^, out_kvg^)


def _group_case_check(
    label: String,
    batch_size: Int,
    q_len: Int,
    cache_len: Int,
    want: ImmPointer[_GroupOut, _],
    got: ImmPointer[_GroupOut, _],
) -> Bool:
    """Bit-compares the two arms' copied-back outputs, printing the counts."""
    var num_rows = batch_size * q_len
    var pages_per_seq = ceildiv(cache_len + q_len, PAGE_SIZE)
    var num_blocks = batch_size * pages_per_seq
    # The sliding pool holds layers 1 and 2; the global pool layer 0.
    var cache_elems_l = num_blocks * 2 * 2 * PAGE_SIZE * 2 * 128
    var cache_elems_g = num_blocks * 2 * 1 * PAGE_SIZE * 2 * 128
    var n = num_rows * HIDDEN
    var total = num_rows * TOP_K
    var bad_nn = _diff_f16(got[].nn.unsafe_ptr(), want[].nn.unsafe_ptr(), n)
    var bad_rn = _diff_f16(got[].rn.unsafe_ptr(), want[].rn.unsafe_ptr(), n)
    var bad_c = _diff_f16(
        got[].c.unsafe_ptr(), want[].c.unsafe_ptr(), num_rows * 2 * HIDDEN
    )
    var bad_idx = _diff_i32(
        got[].idx.unsafe_ptr(), want[].idx.unsafe_ptr(), 3 * total
    )
    var bad_kvl = _diff_u8(
        got[].kvl.unsafe_ptr(), want[].kvl.unsafe_ptr(), cache_elems_l * 2
    )
    var bad_kvg = _diff_u8(
        got[].kvg.unsafe_ptr(), want[].kvg.unsafe_ptr(), cache_elems_g * 2
    )
    var ok = (
        bad_nn == 0
        and bad_rn == 0
        and bad_c == 0
        and bad_idx == 0
        and bad_kvl == 0
        and bad_kvg == 0
    )
    print(
        "  ",
        label,
        " B=",
        batch_size,
        " q=",
        q_len,
        " bits_differ: nn ",
        bad_nn,
        " rn ",
        bad_rn,
        " ffn ",
        bad_c,
        " idx ",
        bad_idx,
        " kv_l_bytes ",
        bad_kvl,
        " kv_g_bytes ",
        bad_kvg,
        " PASS" if ok else " FAIL",
    )
    return ok


def _tp4_zero_ar_slots(dev_ctxs: DeviceContextArray) raises:
    """Zero every rank's DATA contribution slots, leaving the header (the
    call counter and payload size live there), so one arm cannot read the
    other arm's bytes. A `_launch_per_device` phase: the first call builds
    the shared set, which is a rendezvous every rank enters."""

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def zero[index: Int]() raises {imm dev_ctxs}:
        var set = _qshmem_allreduce_state_for_rank(
            dev_ctxs[index], UInt32(index), UInt32(NUM_RANKS)
        )
        var zeros = List[UInt8](
            length=Int(_AR_DATA_BUF_BYTES - _AR_SLOTS_OFFSET), fill=UInt8(0)
        )
        qshmem_copy(
            dev_ctxs[index],
            set[].data_bufs[index],
            zeros.unsafe_ptr(),
            _AR_DATA_BUF_BYTES - _AR_SLOTS_OFFSET,
            QAIC_COPY_TO_DEVICE,
            offset=_AR_SLOTS_OFFSET,
        )
        # The copy is host-synchronous; the list must outlive it.
        _ = zeros^

    _launch_per_device[NUM_RANKS](zero, dev_ctxs, "zero_ar_slots")


def _run_layer_tp4(dev_ctxs: DeviceContextArray) raises:
    """The fused layer launch with the collective inside, at `NUM_RANKS`
    ranks: the deferred arm first, then the pointer arm, each over zeroed
    DATA slots and per-rank seeds; the arms must agree bit for bit per
    rank."""
    var got = Array[_LayerOut, NUM_RANKS](
        fill_with=lambda (i: Int) {imm}: _LayerOut(
            List[Float16](),
            List[Float16](),
            List[Float16](),
            List[Int32](),
            List[UInt8](),
        )
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_deferred[index: Int]() raises {mut got, imm dev_ctxs}:
        got.unsafe_ptr().unsafe_offset(index).unsafe_write(
            run_layer_case[
                n_heads=4,
                head_dim=128,
                n_kv_heads=2,
                k_eq_v=False,
                local_window=1024,
            ](
                dev_ctxs[index],
                UInt32(0x5EED0301) + UInt32(index),
                1,
                1,
                128,
                2,
                1,
                True,
                ARM_DEFERRED,
                index,
                NUM_RANKS,
            )
        )

    _tp4_zero_ar_slots(dev_ctxs)
    _launch_per_device[NUM_RANKS](run_deferred, dev_ctxs, "layer_tp4_deferred")

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_pointer[index: Int]() raises {mut got, imm dev_ctxs}:
        var res = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](
            dev_ctxs[index],
            UInt32(0x5EED0301) + UInt32(index),
            1,
            1,
            128,
            2,
            1,
            True,
            ARM_POINTER,
            index,
            NUM_RANKS,
        )
        if not _layer_case_check[2, 128](
            String("layer fused, tp4"),
            1,
            1,
            128,
            2,
            Pointer(to=res),
            got.unsafe_ptr().unsafe_offset(index),
        ):
            raise Error("layer fused tp4: rank ", index, " differs")
        # The check reads `res` through the pointer; keep it alive past it.
        _ = res^

    _tp4_zero_ar_slots(dev_ctxs)
    _launch_per_device[NUM_RANKS](run_pointer, dev_ctxs, "layer_tp4_pointer")


def _run_layer_tp4_b2(dev_ctxs: DeviceContextArray) raises:
    """The two-row batched decode at `NUM_RANKS` ranks: the deferred arm
    runs the unfused chain, the pointer arm the fused batch launch, so the
    outputs compare within a tolerance rather than bit for bit."""
    var got = Array[_LayerOut, NUM_RANKS](
        fill_with=lambda (i: Int) {imm}: _LayerOut(
            List[Float16](),
            List[Float16](),
            List[Float16](),
            List[Int32](),
            List[UInt8](),
        )
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_deferred[index: Int]() raises {mut got, imm dev_ctxs}:
        got.unsafe_ptr().unsafe_offset(index).unsafe_write(
            run_layer_case[
                n_heads=4,
                head_dim=128,
                n_kv_heads=2,
                k_eq_v=False,
                local_window=1024,
            ](
                dev_ctxs[index],
                UInt32(0x5EED0303) + UInt32(index),
                2,
                1,
                128,
                2,
                1,
                False,
                ARM_DEFERRED,
                index,
                NUM_RANKS,
            )
        )

    _tp4_zero_ar_slots(dev_ctxs)
    _launch_per_device[NUM_RANKS](run_deferred, dev_ctxs, "layer_b2_deferred")

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_pointer[index: Int]() raises {mut got, imm dev_ctxs}:
        var res = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](
            dev_ctxs[index],
            UInt32(0x5EED0303) + UInt32(index),
            2,
            1,
            128,
            2,
            1,
            False,
            ARM_POINTER,
            index,
            NUM_RANKS,
        )
        # The arms take different launches, so the block output compares
        # within a tolerance.
        var bad = _tolcount16(
            res.nn.unsafe_ptr(),
            got.unsafe_ptr().unsafe_offset(index)[].nn.unsafe_ptr(),
            2 * HIDDEN,
        )
        if bad != 0:
            raise Error("layer b2 tp4: rank ", index, " differs: ", bad)
        # The check reads `res` through the pointer; keep it alive past it.
        _ = res^

    _tp4_zero_ar_slots(dev_ctxs)
    _launch_per_device[NUM_RANKS](run_pointer, dev_ctxs, "layer_b2_pointer")


def _run_group_tp4(dev_ctxs: DeviceContextArray) raises:
    """The fused three-layer group launch with the collective inside, at
    `NUM_RANKS` ranks: the deferred arm first, then the pointer arm, each
    over zeroed DATA slots and per-rank seeds."""
    var got = Array[_GroupOut, NUM_RANKS](
        fill_with=lambda (i: Int) {imm}: _GroupOut(
            List[Float16](),
            List[Float16](),
            List[Float16](),
            List[Int32](),
            List[UInt8](),
            List[UInt8](),
        )
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_deferred[index: Int]() raises {mut got, imm dev_ctxs}:
        got.unsafe_ptr().unsafe_offset(index).unsafe_write(
            run_group_case(
                dev_ctxs[index],
                UInt32(0x5EED0302) + UInt32(index),
                1,
                1,
                128,
                ARM_DEFERRED,
                False,
                index,
                NUM_RANKS,
            )
        )

    _tp4_zero_ar_slots(dev_ctxs)
    _launch_per_device[NUM_RANKS](run_deferred, dev_ctxs, "group_tp4_deferred")

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def run_pointer[index: Int]() raises {mut got, imm dev_ctxs}:
        var res = run_group_case(
            dev_ctxs[index],
            UInt32(0x5EED0302) + UInt32(index),
            1,
            1,
            128,
            ARM_POINTER,
            False,
            index,
            NUM_RANKS,
        )
        if not _group_case_check(
            String("group mixed kinds, tp4"),
            1,
            1,
            128,
            Pointer(to=res),
            got.unsafe_ptr().unsafe_offset(index),
        ):
            raise Error("group fused tp4: rank ", index, " differs")
        # The check reads `res` through the pointer; keep it alive past it.
        _ = res^

    _tp4_zero_ar_slots(dev_ctxs)
    _launch_per_device[NUM_RANKS](run_pointer, dev_ctxs, "group_tp4_pointer")


def main() raises:
    var tp4 = getenv("DRAGONFLY_DEFERRED_TP4").strip().lower()
    if tp4:
        # The four-rank cases: the fused launches with the collective
        # inside, deferred vs pointer on the same ranks.
        if not qshmem_test_has_devices(
            "test_gemma4_moe_layer_deferred_tp4", NUM_RANKS
        ):
            print("\nALL CASES PASS")
            return
        if not _layer_fusable(1, E, TOP_K, HIDDEN, INTER, MOE_DIM):
            print("FAIL: the tiny decode shape is not layer-fusable")
            exit(1)
        var dev_ctxs = DeviceContextArray[
            NUM_RANKS, default_qaic_accelerator()
        ](
            DeviceContext.qaic(0),
            DeviceContext.qaic(1),
            DeviceContext.qaic(2),
            DeviceContext.qaic(3),
        )
        if tp4 == "layer":
            _run_layer_tp4(dev_ctxs)
        elif tp4 == "group":
            _run_group_tp4(dev_ctxs)
        elif tp4 == "layer_b2":
            _run_layer_tp4_b2(dev_ctxs)
        else:
            raise Error("unknown DRAGONFLY_DEFERRED_TP4 case: ", tp4)
        print("\nALL CASES PASS")
        return
    print("== test_gemma4_moe_layer_deferred: deferred vs pointer ==")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        # The fused launch needs a one-row step inside the launch's budgets.
        if not _layer_fusable(1, E, TOP_K, HIDDEN, INTER, MOE_DIM):
            print("FAIL: the tiny decode shape is not layer-fusable")
            exit(1)

        # One case: the pointer arm, then the deferred arm over the same
        # seed, bit-compared. Single-token decode is the one fused launch:
        # a sliding layer at a nonzero layer index, then a full layer (V
        # reuses K).
        var want = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](ctx, UInt32(0x5EED0101), 1, 1, 128, 2, 1, True, ARM_POINTER)
        var got = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](ctx, UInt32(0x5EED0101), 1, 1, 128, 2, 1, True, ARM_DEFERRED)
        all_ok = all_ok and _layer_case_check[2, 128](
            String("decode sliding, fused launch"),
            1,
            1,
            128,
            2,
            Pointer(to=want),
            Pointer(to=got),
        )
        _ = want^
        _ = got^

        want = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=True,
            local_window=0,
        ](ctx, UInt32(0x5EED0102), 1, 1, 200, 1, 0, True, ARM_POINTER)
        got = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=True,
            local_window=0,
        ](ctx, UInt32(0x5EED0102), 1, 1, 200, 1, 0, True, ARM_DEFERRED)
        all_ok = all_ok and _layer_case_check[2, 128](
            String("decode full, fused launch"),
            1,
            1,
            200,
            1,
            Pointer(to=want),
            Pointer(to=got),
        )
        _ = want^
        _ = got^

        # A prefill chunk and a 2-row batched decode step: the unfused
        # chain.
        want = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](ctx, UInt32(0x5EED0103), 1, 96, 0, 2, 1, False, ARM_POINTER)
        got = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
        ](ctx, UInt32(0x5EED0103), 1, 96, 0, 2, 1, False, ARM_DEFERRED)
        all_ok = all_ok and _layer_case_check[2, 128](
            String("prefill chunk, unfused chain"),
            1,
            96,
            0,
            2,
            Pointer(to=want),
            Pointer(to=got),
        )
        _ = want^
        _ = got^

        want = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=True,
            local_window=0,
        ](ctx, UInt32(0x5EED0104), 2, 1, 64, 2, 1, False, ARM_POINTER)
        got = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=True,
            local_window=0,
        ](ctx, UInt32(0x5EED0104), 2, 1, 64, 2, 1, False, ARM_DEFERRED)
        all_ok = all_ok and _layer_case_check[2, 128](
            String("batched decode, unfused chain"),
            2,
            1,
            64,
            2,
            Pointer(to=want),
            Pointer(to=got),
        )
        _ = want^
        _ = got^

        # The group op: three layers as one launch, mixing kinds.
        var gwant = run_group_case(
            ctx, UInt32(0x5EED0105), 1, 1, 128, ARM_POINTER
        )
        var ggot = run_group_case(
            ctx, UInt32(0x5EED0105), 1, 1, 128, ARM_DEFERRED
        )
        all_ok = all_ok and _group_case_check(
            String("group mixed kinds, fused launch"),
            1,
            1,
            128,
            Pointer(to=gwant),
            Pointer(to=ggot),
        )
        _ = gwant^
        _ = ggot^

        # A scattered page table over four blocks per sequence, the fused
        # launch: no two consecutive pages share a run, so the deferred
        # read maps a run past the first `KVPageMap` run.
        want = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
            scatter_lut=True,
        ](ctx, UInt32(0x5EED0106), 1, 1, 400, 2, 1, True, ARM_POINTER)
        got = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
            scatter_lut=True,
        ](ctx, UInt32(0x5EED0106), 1, 1, 400, 2, 1, True, ARM_DEFERRED)
        all_ok = all_ok and _layer_case_check[2, 128](
            String("decode scattered pages, fused launch"),
            1,
            1,
            400,
            2,
            Pointer(to=want),
            Pointer(to=got),
        )
        _ = want^
        _ = got^

        # The group op over the same scattered page table.
        gwant = run_group_case(
            ctx, UInt32(0x5EED0107), 1, 1, 400, ARM_POINTER, True
        )
        ggot = run_group_case(
            ctx, UInt32(0x5EED0107), 1, 1, 400, ARM_DEFERRED, True
        )
        all_ok = all_ok and _group_case_check(
            String("group mixed kinds, scattered pages"),
            1,
            1,
            400,
            Pointer(to=gwant),
            Pointer(to=ggot),
        )
        _ = gwant^
        _ = ggot^

        # The row offsets as a sub-view at a nonzero offset of a larger
        # buffer: the no-ranks stand-in's `_tensor_desc` must map the view,
        # not the whole allocation.
        want = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
            subview_roff=True,
        ](ctx, UInt32(0x5EED0105), 1, 1, 128, 2, 1, True, ARM_POINTER)
        got = run_layer_case[
            n_heads=4,
            head_dim=128,
            n_kv_heads=2,
            k_eq_v=False,
            local_window=1024,
            subview_roff=True,
        ](ctx, UInt32(0x5EED0105), 1, 1, 128, 2, 1, True, ARM_DEFERRED)
        all_ok = all_ok and _layer_case_check[2, 128](
            String("decode sliding, sub-view row offsets"),
            1,
            1,
            128,
            2,
            Pointer(to=want),
            Pointer(to=got),
        )
        _ = want^
        _ = got^

    if not all_ok:
        print("FAIL")
        exit(1)
    print("PASS")
