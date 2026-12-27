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
"""Fused vs unfused decode attention block, at the real per-device shapes.

Runs the same work two ways -- as one fused launch and as the four (or five,
with the layer-boundary norm pair) separate launches the graph emits today --
on separate copies of the same buffers in the same process, and reports host
wall time for each.

The unfused arrangement drives the SHIPPED code paths, not re-implementations:
the qkv and output projections go through `gemv_mxfp6_kernel`, the norm + RoPE +
paged KV store through `rope_norm_split_store_paged_ragged_npu` (the
`elementwise` launcher behind `kv_cache.rope_split_store.ragged.paged.with_qk_norm`),
and the attention through `fa_decode_hvx_ragged_paged`. So the equivalence check
gates the fused kernel against what the model runs.

Correctness is a bit-exactness check before any number is printed, over three
surfaces: the block output, the roped Q, and the WHOLE paged K/V cache (the two
arrangements write to separate cache buffers, so the store is compared, not just
overwritten). A mismatch marks the line `[INVALID]` and fails the test.

  bazel test --config=local-ai100 \
    --test_env=QAIC_VISIBLE_DEVICES=4 \
    //plugins/dragonfly/max/kernels/test/qaic:bench_fused_attn_mxfp6.mojo.test
"""

from std.math import ceildiv
from std.sys.defines import get_defined_bool
from std.testing import assert_equal
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration
from qaic_max.host._qaic_profiling import (
    qaic_start_profiling,
    qaic_stop_profiling,
    QAIC_PROFILING_INFERENCE_TRACE_TYPE,
)

from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged import (
    fa_decode_hvx_ragged_paged,
)
from builtin_kernels.qaic.attention.fa_decode_hvx_ragged_paged_quantised import (
    fa_decode_hvx_ragged_paged_fp8,
)
from builtin_kernels.qaic.fused_attn_mxfp6 import (
    fused_attn_mxfp6_decode_kernel,
    fused_norm_attn_mxfp6_decode_kernel,
)
from builtin_kernels.qaic.gemv_mxfp6 import gemv_mxfp6_kernel
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.rms_norm import (
    rms_norm_fused_residual_scale_norm_kernel,
)
from builtin_kernels.qaic.rope_split_store import (
    mxint8_block,
    rope_norm_split_store_paged_ragged_npu,
)

comptime NUM_CORES: Int = 16
comptime TILE_ROWS: Int = 32
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime SCALE_LO: Int = 112
comptime SCALE_HI: Int = 125
comptime WIN_CHUNKS: Int = 6
comptime PAGE_SIZE: Int = 128
comptime EPS: Float32 = 1.0e-6

# `-D CHECK_ONLY=1` keeps the bit-exactness check and reduces timing to one
# launch with no profiling. The `_check` target runs this; the bench target runs
# the full timing.
comptime CHECK_ONLY = get_defined_bool["CHECK_ONLY", False]()
comptime WARMUP = 0 if CHECK_ONLY else 3
# Five launches per unfused call; keep the queue under the command-buffer depth.
comptime OUTER = 1 if CHECK_ONLY else 20
comptime PROFILE = not CHECK_ONLY
comptime PROFILE_DIR = "/tmp/w10_attn_profiling"


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _fill_grid(
    grid: MutPointer[UInt8, _],
    K: Int,
    N: Int,
    mut rng: UInt32,
):
    """Fills one fixed MXFP6 grid with representative codes and scales."""
    var cpt = ceildiv(K, CHUNK_K)
    var tile_bytes = cpt * CHUNK_BYTES
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for t in range(ceildiv(N, TILE_ROWS)):
        for ci in range(cpt):
            var base = t * tile_bytes + ci * CHUNK_BYTES
            for s in range(CHUNK_SCALES):
                grid.unsafe_offset(base + s)[] = UInt8(
                    SCALE_LO
                    + Int(_next_rand(rng) % UInt32(SCALE_HI - SCALE_LO + 1))
                )
            for p in range(CHUNK_ELEMS):
                e2m3[p] = UInt8((_next_rand(rng) & 63) << 2)
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_offset(base).unsafe_offset(CHUNK_SCALES),
            )


def _small_f16(mut rng: UInt32) -> Float16:
    return Float16(Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 - 0.5)


def _bench[
    e: Int,
    n_heads: Int,
    head_dim: Int,
    n_kv_heads: Int,
    k_eq_v: Bool,
    local_window: Int,
    cache_is_int8: Bool,
](name: String, cache_len: Int) raises:
    comptime q_dim = n_heads * head_dim
    comptime kv_dim = n_kv_heads * head_dim
    comptime combined = q_dim + kv_dim if k_eq_v else q_dim + 2 * kv_dim
    comptime QKV_BYTES = ceildiv(combined, TILE_ROWS) * ceildiv(
        e, CHUNK_K
    ) * CHUNK_BYTES
    comptime O_BYTES = ceildiv(e, TILE_ROWS) * ceildiv(
        q_dim, CHUNK_K
    ) * CHUNK_BYTES
    comptime WEIGHT_MB = Float64(QKV_BYTES + O_BYTES) / 1.0e6

    var batch_size = 1
    var num_layers = 1
    var layer_idx = 0
    var pos = cache_len  # one new token per sequence
    var pages_per_seq = (pos + 1 + PAGE_SIZE - 1) // PAGE_SIZE
    var num_blocks = pages_per_seq * batch_size
    var cache_elems = (
        num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * head_dim
    )
    # Per-block absmax scales, the `kv_blocks` layout with the head dim replaced
    # by the per-head block count. Allocated on both paths; only int8 reads it.
    comptime SB = head_dim // mxint8_block[head_dim]()
    var scale_elems = num_blocks * 2 * num_layers * PAGE_SIZE * n_kv_heads * SB
    var max_pos = pos + 1
    var scale = Float16(1.0)

    # --- host buffers ---
    var rng = UInt32(0x5EED1234)
    var x_host = List(length=e, fill=Float16(0))
    var res_host = List(length=e, fill=Float16(0))
    var g1_host = List(length=e, fill=Float16(0))
    var g2_host = List(length=e, fill=Float16(0))
    var ls_host: List[Float16] = [Float16(1.25)]
    var qg_host = List(length=head_dim, fill=Float16(0))
    var kg_host = List(length=head_dim, fill=Float16(0))
    var freqs_host = List(length=max_pos * head_dim, fill=Float16(0))
    var cache_host = List(length=cache_elems, fill=Float16(0))
    var qkv_grid = List(length=QKV_BYTES, fill=UInt8(0))
    var o_grid = List(length=O_BYTES, fill=UInt8(0))

    for k in range(e):
        x_host[k] = _small_f16(rng)
        res_host[k] = _small_f16(rng)
        g1_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        g2_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    for k in range(head_dim):
        qg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
        kg_host[k] = Float16(1.0) + _small_f16(rng) * Float16(0.1)
    for k in range(max_pos * head_dim):
        freqs_host[k] = _small_f16(rng)
    # Cached history the attention reads back; identical in both arrangements.
    for k in range(cache_elems):
        cache_host[k] = _small_f16(rng)
    _fill_grid(qkv_grid.unsafe_ptr(), e, combined, rng)
    _fill_grid(o_grid.unsafe_ptr(), q_dim, e, rng)

    var roff_host = List(length=batch_size + 1, fill=UInt32(0))
    var clen_host = List(length=batch_size, fill=UInt32(cache_len))
    var lut_host = List(
        length=batch_size * pages_per_seq,
        fill_with=lambda (i: Int) -> UInt32: UInt32(i),
    )
    roff_host[0] = 0
    for b in range(batch_size):
        roff_host[b + 1] = roff_host[b] + UInt32(1)

    var got_f = List(length=e, fill=Float16(0))
    var got_u = List(length=e, fill=Float16(0))
    var res_f = List(length=e, fill=Float16(0))
    var res_u = List(length=e, fill=Float16(0))
    var xq_f = List(length=q_dim, fill=Float16(0))
    var xq_u = List(length=q_dim, fill=Float16(0))
    var kv_f = List(length=cache_elems, fill=Float16(0))
    var kv_u = List(length=cache_elems, fill=Float16(0))
    var sc_f = List(length=scale_elems, fill=Float16(0))
    var sc_u = List(length=scale_elems, fill=Float16(0))
    var scale_host = List(length=scale_elems, fill=Float16(0))
    var mismatches: Int

    with DeviceContext.qaic() as ctx:
        var x_d = ctx.enqueue_create_buffer[.float16](e)
        var res_in_d = ctx.enqueue_create_buffer[.float16](e)
        var g1_d = ctx.enqueue_create_buffer[.float16](e)
        var g2_d = ctx.enqueue_create_buffer[.float16](e)
        var ls_d = ctx.enqueue_create_buffer[.float16](1)
        var qg_d = ctx.enqueue_create_buffer[.float16](head_dim)
        var kg_d = ctx.enqueue_create_buffer[.float16](head_dim)
        var freqs_d = ctx.enqueue_create_buffer[.float16](max_pos * head_dim)
        var qkv_w_d = ctx.enqueue_create_buffer[.uint8](QKV_BYTES)
        var o_w_d = ctx.enqueue_create_buffer[.uint8](O_BYTES)
        var roff_d = ctx.enqueue_create_buffer[.uint32](batch_size + 1)
        var clen_d = ctx.enqueue_create_buffer[.uint32](batch_size)
        var lut_d = ctx.enqueue_create_buffer[.uint32](
            batch_size * pages_per_seq
        )

        # Per-arrangement state: separate KV caches so the paged store is
        # compared rather than idempotently overwritten.
        var kvf_d = ctx.enqueue_create_buffer[.float16](cache_elems)
        var kvu_d = ctx.enqueue_create_buffer[.float16](cache_elems)
        var scf_d = ctx.enqueue_create_buffer[.float16](scale_elems)
        var scu_d = ctx.enqueue_create_buffer[.float16](scale_elems)
        var normed_f_d = ctx.enqueue_create_buffer[.float16](e)
        var normed_u_d = ctx.enqueue_create_buffer[.float16](e)
        var resout_f_d = ctx.enqueue_create_buffer[.float16](e)
        var resout_u_d = ctx.enqueue_create_buffer[.float16](e)
        var qkv_f_d = ctx.enqueue_create_buffer[.float16](combined)
        var qkv_u_d = ctx.enqueue_create_buffer[.float16](combined)
        var xq_f_d = ctx.enqueue_create_buffer[.float16](q_dim)
        var xq_u_d = ctx.enqueue_create_buffer[.float16](q_dim)
        var ho_f_d = ctx.enqueue_create_buffer[.float16](q_dim)
        var ho_u_d = ctx.enqueue_create_buffer[.float16](q_dim)
        var out_f_d = ctx.enqueue_create_buffer[.float16](e)
        var out_u_d = ctx.enqueue_create_buffer[.float16](e)

        ctx.enqueue_copy(x_d, x_host)
        ctx.enqueue_copy(res_in_d, res_host)
        ctx.enqueue_copy(g1_d, g1_host)
        ctx.enqueue_copy(g2_d, g2_host)
        ctx.enqueue_copy(ls_d, ls_host)
        ctx.enqueue_copy(qg_d, qg_host)
        ctx.enqueue_copy(kg_d, kg_host)
        ctx.enqueue_copy(freqs_d, freqs_host)
        ctx.enqueue_copy(qkv_w_d, qkv_grid)
        ctx.enqueue_copy(o_w_d, o_grid)
        ctx.enqueue_copy(roff_d, roff_host)
        ctx.enqueue_copy(clen_d, clen_host)
        ctx.enqueue_copy(lut_d, lut_host)
        ctx.enqueue_copy(kvf_d, cache_host)
        ctx.enqueue_copy(kvu_d, cache_host)
        ctx.enqueue_copy(scf_d, scale_host)
        ctx.enqueue_copy(scu_d, scale_host)
        ctx.synchronize()

        var qg_p = qg_d.unsafe_ptr().as_unsafe_any_origin()
        var kg_p = kg_d.unsafe_ptr().as_unsafe_any_origin()
        var freqs_p = freqs_d.unsafe_ptr().as_unsafe_any_origin()
        var roff_p = roff_d.unsafe_ptr().as_unsafe_any_origin()
        var clen_p = clen_d.unsafe_ptr().as_unsafe_any_origin()
        var lut_p = lut_d.unsafe_ptr().as_unsafe_any_origin()
        var kvf_p = kvf_d.unsafe_ptr().as_unsafe_any_origin()
        var kvu_p = kvu_d.unsafe_ptr().as_unsafe_any_origin()
        var scf_p = scf_d.unsafe_ptr().as_unsafe_any_origin()
        var scu_p = scu_d.unsafe_ptr().as_unsafe_any_origin()

        comptime gemv_fn = gemv_mxfp6_kernel[
            num_cores=NUM_CORES, win_chunks=WIN_CHUNKS
        ]
        comptime fa_fn = fa_decode_hvx_ragged_paged[
            dtype=DType.float16,
            num_cores=NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
        ]
        comptime fa_i8_fn = fa_decode_hvx_ragged_paged_fp8[
            dtype=DType.float16,
            num_cores=NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            kv_is_mxint8=True,
            mx_block=mxint8_block[head_dim](),
        ]
        comptime norm_fn = rms_norm_fused_residual_scale_norm_kernel[
            dtype=DType.float16, num_cores=NUM_CORES
        ]
        comptime fused_fn = fused_attn_mxfp6_decode_kernel[
            num_cores=NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            interleaved=False,
            k_eq_v=k_eq_v,
            cache_is_int8=cache_is_int8,
            mx_block=mxint8_block[head_dim](),
            win_chunks=WIN_CHUNKS,
        ]
        comptime fused5_fn = fused_norm_attn_mxfp6_decode_kernel[
            num_cores=NUM_CORES,
            n_heads=n_heads,
            head_dim=head_dim,
            n_kv_heads=n_kv_heads,
            page_size=PAGE_SIZE,
            local_window=local_window,
            interleaved=False,
            k_eq_v=k_eq_v,
            cache_is_int8=cache_is_int8,
            mx_block=mxint8_block[head_dim](),
            win_chunks=WIN_CHUNKS,
        ]
        var c_gemv = ctx.compile_function[gemv_fn]()
        var c_norm = ctx.compile_function[norm_fn]()
        var c_fused = ctx.compile_function[fused_fn]()
        var c_fused5 = ctx.compile_function[fused5_fn]()

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_norm() raises {
            mut g1_d,
            mut g2_d,
            mut ls_d,
            mut normed_u_d,
            mut res_in_d,
            mut resout_u_d,
            mut x_d,
            imm,
        }:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                c_norm,
                normed_u_d.unsafe_ptr().as_unsafe_any_origin(),
                resout_u_d.unsafe_ptr().as_unsafe_any_origin(),
                x_d.unsafe_ptr().as_unsafe_any_origin(),
                res_in_d.unsafe_ptr().as_unsafe_any_origin(),
                g1_d.unsafe_ptr().as_unsafe_any_origin(),
                g2_d.unsafe_ptr().as_unsafe_any_origin(),
                ls_d.unsafe_ptr().as_unsafe_any_origin(),
                batch_size,
                e,
                EPS,
                EPS,
                Float16(0),
                Float16(0),
            )

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_qkv() raises {mut normed_u_d, mut qkv_u_d, mut qkv_w_d, imm}:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                c_gemv,
                qkv_u_d.unsafe_ptr().as_unsafe_any_origin(),
                normed_u_d.unsafe_ptr().as_unsafe_any_origin(),
                qkv_w_d.unsafe_ptr().as_unsafe_any_origin(),
                e,
                combined,
            )

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_rope() raises {mut qkv_u_d, mut xq_u_d, imm}:
            # `kv_scales` / `perhead_scale` are never read on the fp16 path but
            # must be live device pointers (the JIT buffer map rejects a
            # dangling operand), so the cache pointer stands in.
            rope_norm_split_store_paged_ragged_npu[
                interleaved=False,
                k_eq_v=k_eq_v,
                cache_is_int8=cache_is_int8,
                mx_block=mxint8_block[head_dim]() if cache_is_int8 else 0,
            ](
                qkv_u_d.unsafe_ptr().as_unsafe_any_origin(),
                freqs_p,
                xq_u_d.unsafe_ptr().as_unsafe_any_origin(),
                roff_p,
                clen_p,
                kvu_p,
                lut_p,
                qg_p,
                kg_p,
                scu_p,
                lut_p,
                scu_p,
                batch_size,
                batch_size,
                q_dim,
                combined,
                head_dim,
                n_kv_heads,
                num_layers,
                PAGE_SIZE,
                pages_per_seq,
                layer_idx,
                EPS,
                ctx,
            )

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_fa() raises {mut ho_u_d, mut kvu_d, mut xq_u_d, imm}:
            comptime if cache_is_int8:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=NUM_CORES),
                    ctx.compile_function[fa_i8_fn](),
                    xq_u_d.unsafe_ptr().as_unsafe_any_origin(),
                    kvu_d.unsafe_ptr()
                    .unsafe_bitcast[UInt8]()
                    .as_unsafe_any_origin(),
                    ho_u_d.unsafe_ptr().as_unsafe_any_origin(),
                    roff_p,
                    clen_p,
                    lut_p,
                    pages_per_seq,
                    num_layers,
                    UInt32(layer_idx),
                    batch_size,
                    scale,
                    kvu_p,
                    Float32(1.0),
                    Float32(1.0),
                    scu_p,
                    Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                    0,
                )
            else:
                ctx.enqueue_function(
                    NPUExecutionConfiguration(num_cores=NUM_CORES),
                    ctx.compile_function[fa_fn](),
                    xq_u_d.unsafe_ptr().as_unsafe_any_origin(),
                    kvu_p,
                    ho_u_d.unsafe_ptr().as_unsafe_any_origin(),
                    roff_p,
                    clen_p,
                    lut_p,
                    pages_per_seq,
                    num_layers,
                    UInt32(layer_idx),
                    batch_size,
                    scale,
                    Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[UInt64, MutUnsafeAnyOrigin].unsafe_dangling(),
                    Pointer[Int32, MutUnsafeAnyOrigin].unsafe_dangling(),
                    0,
                )

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_oproj() raises {mut ho_u_d, mut o_w_d, mut out_u_d, imm}:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                c_gemv,
                out_u_d.unsafe_ptr().as_unsafe_any_origin(),
                ho_u_d.unsafe_ptr().as_unsafe_any_origin(),
                o_w_d.unsafe_ptr().as_unsafe_any_origin(),
                q_dim,
                e,
            )

        @inline(.always)
        def launch_unfused4() raises {imm}:
            launch_qkv()
            launch_rope()
            launch_fa()
            launch_oproj()

        @inline(.always)
        def launch_unfused5() raises {imm}:
            launch_norm()
            launch_unfused4()

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_fused4() raises {
            mut ho_f_d,
            mut normed_f_d,
            mut o_w_d,
            mut out_f_d,
            mut qkv_f_d,
            mut qkv_w_d,
            mut xq_f_d,
            imm,
        }:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                c_fused,
                out_f_d.unsafe_ptr().as_unsafe_any_origin(),
                normed_f_d.unsafe_ptr().as_unsafe_any_origin(),
                qkv_w_d.unsafe_ptr().as_unsafe_any_origin(),
                o_w_d.unsafe_ptr().as_unsafe_any_origin(),
                freqs_p,
                roff_p,
                clen_p,
                kvf_p,
                lut_p,
                qg_p,
                kg_p,
                scf_p,
                qkv_f_d.unsafe_ptr().as_unsafe_any_origin(),
                xq_f_d.unsafe_ptr().as_unsafe_any_origin(),
                ho_f_d.unsafe_ptr().as_unsafe_any_origin(),
                e,
                batch_size,
                num_layers,
                pages_per_seq,
                layer_idx,
                EPS,
                scale,
            )

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def launch_fused5() raises {
            mut g1_d,
            mut g2_d,
            mut ho_f_d,
            mut ls_d,
            mut normed_f_d,
            mut o_w_d,
            mut out_f_d,
            mut qkv_f_d,
            mut qkv_w_d,
            mut res_in_d,
            mut resout_f_d,
            mut x_d,
            mut xq_f_d,
            imm,
        }:
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=NUM_CORES),
                c_fused5,
                out_f_d.unsafe_ptr().as_unsafe_any_origin(),
                resout_f_d.unsafe_ptr().as_unsafe_any_origin(),
                x_d.unsafe_ptr().as_unsafe_any_origin(),
                res_in_d.unsafe_ptr().as_unsafe_any_origin(),
                g1_d.unsafe_ptr().as_unsafe_any_origin(),
                g2_d.unsafe_ptr().as_unsafe_any_origin(),
                ls_d.unsafe_ptr().as_unsafe_any_origin(),
                qkv_w_d.unsafe_ptr().as_unsafe_any_origin(),
                o_w_d.unsafe_ptr().as_unsafe_any_origin(),
                freqs_p,
                roff_p,
                clen_p,
                kvf_p,
                lut_p,
                qg_p,
                kg_p,
                scf_p,
                normed_f_d.unsafe_ptr().as_unsafe_any_origin(),
                qkv_f_d.unsafe_ptr().as_unsafe_any_origin(),
                xq_f_d.unsafe_ptr().as_unsafe_any_origin(),
                ho_f_d.unsafe_ptr().as_unsafe_any_origin(),
                e,
                batch_size,
                num_layers,
                pages_per_seq,
                layer_idx,
                EPS,
                EPS,
                EPS,
                Float16(0),
                Float16(0),
                scale,
            )

        # Correctness gate, five-dispatch arrangement against the fused launch.
        # Both caches start from the same history, so a differing store shows up
        # as a cache mismatch rather than being masked by the other's write.
        launch_fused5()
        ctx.synchronize()
        launch_unfused5()
        ctx.synchronize()
        ctx.enqueue_copy(got_f, out_f_d)
        ctx.enqueue_copy(got_u, out_u_d)
        ctx.enqueue_copy(res_f, resout_f_d)
        ctx.enqueue_copy(res_u, resout_u_d)
        ctx.enqueue_copy(xq_f, xq_f_d)
        ctx.enqueue_copy(xq_u, xq_u_d)
        ctx.enqueue_copy(kv_f, kvf_d)
        ctx.enqueue_copy(kv_u, kvu_d)
        ctx.enqueue_copy(sc_f, scf_d)
        ctx.enqueue_copy(sc_u, scu_d)
        ctx.synchronize()

        # Compare BIT PATTERNS, not fp16 values. `!=` on fp16 is true for any
        # pair of NaNs, and an int8 KV cache read through a Float16 view is a
        # few percent NaN by construction, so a value compare reports a
        # mismatch on identical bytes.
        @inline(.always)
        def _bitdiff(
            a: ImmPointer[Float16, _],
            b: ImmPointer[Float16, _],
            n: Int,
        ) -> Int:
            var pa = a.unsafe_bitcast[UInt16]()
            var pb = b.unsafe_bitcast[UInt16]()
            var bad = 0
            for i in range(n):
                if pa.unsafe_offset(i)[] != pb.unsafe_offset(i)[]:
                    bad += 1
            return bad

        var bad_out = _bitdiff(got_f.unsafe_ptr(), got_u.unsafe_ptr(), e)
        var bad_res = _bitdiff(res_f.unsafe_ptr(), res_u.unsafe_ptr(), e)
        var bad_xq = _bitdiff(xq_f.unsafe_ptr(), xq_u.unsafe_ptr(), q_dim)
        # The int8 cache occupies the first `cache_elems` BYTES of the buffer.
        var bad_kv = _bitdiff(
            kv_f.unsafe_ptr(),
            kv_u.unsafe_ptr(),
            cache_elems // 2 if cache_is_int8 else cache_elems,
        )
        var bad_sc = _bitdiff(
            sc_f.unsafe_ptr(), sc_u.unsafe_ptr(), scale_elems
        ) if cache_is_int8 else 0
        mismatches = bad_out + bad_res + bad_xq + bad_kv + bad_sc

        comptime if PROFILE:
            qaic_start_profiling(
                ctx,
                profiling_level=1,
                profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
                file_name_prefix=String("unfused_") + name,
                profiling_dir=PROFILE_DIR,
            )
            launch_unfused5()
            ctx.synchronize()
            qaic_stop_profiling(ctx)
            qaic_start_profiling(
                ctx,
                profiling_level=1,
                profiling_type=QAIC_PROFILING_INFERENCE_TRACE_TYPE,
                file_name_prefix=String("fused_") + name,
                profiling_dir=PROFILE_DIR,
            )
            launch_fused5()
            ctx.synchronize()
            qaic_stop_profiling(ctx)

        @inline(.always)
        def timed[
            FuncType: def() raises -> None
        ](f: FuncType, reps: Int) raises {imm} -> Float64:
            for _ in range(WARMUP):
                f()
            ctx.synchronize()
            var t0 = perf_counter_ns()
            for _ in range(reps):
                f()
            ctx.synchronize()
            var t1 = perf_counter_ns()
            return Float64(t1 - t0) * 1e-3 / Float64(reps)

        var us_qkv = timed(launch_qkv, OUTER)
        var us_rope = timed(launch_rope, OUTER)
        var us_fa = timed(launch_fa, OUTER)
        var us_oproj = timed(launch_oproj, OUTER)
        var us_norm = timed(launch_norm, OUTER)
        var us_u4 = timed(launch_unfused4, OUTER)
        var us_f4 = timed(launch_fused4, OUTER)
        var us_u5 = timed(launch_unfused5, OUTER)
        var us_f5 = timed(launch_fused5, OUTER)

        print(
            "[VERIFIED]" if mismatches == 0 else "[INVALID]",
            name,
            " e=",
            e,
            " H=",
            n_heads,
            " D=",
            head_dim,
            " Hkv=",
            n_kv_heads,
            " kv=",
            "int8" if cache_is_int8 else "fp16",
            " cache_len=",
            cache_len,
            " weights=",
            WEIGHT_MB,
            "MB",
        )
        if mismatches != 0:
            print(
                "    mismatches: out=",
                bad_out,
                " residual=",
                bad_res,
                " xq=",
                bad_xq,
                " kv_cache=",
                bad_kv,
                " kv_scales=",
                bad_sc,
            )
        print(
            "    attn only : unfused (4 launches) = ",
            us_u4,
            " us | fused (1 launch) = ",
            us_f4,
            " us | saved = ",
            us_u4 - us_f4,
            " us over 3 removed dispatches",
        )
        print(
            "    +norm pair: unfused (5 launches) = ",
            us_u5,
            " us | fused (1 launch) = ",
            us_f5,
            " us | saved = ",
            us_u5 - us_f5,
            " us over 4 removed dispatches",
        )
        print(
            "    per-step solo: norm= ",
            us_norm,
            " qkv= ",
            us_qkv,
            " rope= ",
            us_rope,
            " fa= ",
            us_fa,
            " o_proj= ",
            us_oproj,
            " sum= ",
            us_norm + us_qkv + us_rope + us_fa + us_oproj,
        )

        _ = x_d^
        _ = res_in_d^
        _ = g1_d^
        _ = g2_d^
        _ = ls_d^
        _ = qg_d^
        _ = kg_d^
        _ = freqs_d^
        _ = qkv_w_d^
        _ = o_w_d^
        _ = roff_d^
        _ = clen_d^
        _ = lut_d^
        _ = kvf_d^
        _ = kvu_d^
        _ = scf_d^
        _ = scu_d^
        _ = normed_f_d^
        _ = normed_u_d^
        _ = resout_f_d^
        _ = resout_u_d^
        _ = qkv_f_d^
        _ = qkv_u_d^
        _ = xq_f_d^
        _ = xq_u_d^
        _ = ho_f_d^
        _ = ho_u_d^
        _ = out_f_d^
        _ = out_u_d^

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = x_host^
    _ = res_host^
    _ = g1_host^
    _ = g2_host^
    _ = ls_host^
    _ = qg_host^
    _ = kg_host^
    _ = freqs_host^
    _ = cache_host^
    _ = qkv_grid^
    _ = o_grid^
    _ = roff_host^
    _ = clen_host^
    _ = lut_host^
    _ = scale_host^

    assert_equal(
        mismatches,
        0,
        "fused attention differs from the unfused chain at the real shapes",
    )


def main() raises:
    # Gemma4-31B decode, per device at TP=4: hidden 5376, 8 query heads.
    # Sliding layers (50 of 60) are head_dim 256 / 4 KV heads with a 1024
    # window; global layers (10 of 60) are head_dim 512 / 1 KV head, V sharing
    # the K projection.
    #
    # Both KV formats: the timing harness defaults to the fp16 cache and
    # serving defaults to int8, so covering only one measures a configuration
    # the other never runs.
    _bench[5376, 8, 256, 4, False, 1024, False]("sliding_tp4", 128)
    _bench[5376, 8, 512, 1, True, 0, False]("global_tp4", 128)
    _bench[5376, 8, 256, 4, False, 1024, True]("sliding_tp4", 128)
    _bench[5376, 8, 512, 1, True, 0, True]("global_tp4", 128)
