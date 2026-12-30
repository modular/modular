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
"""Dragonfly whole-transformer-layer fusion for GPT-2-style decoder blocks.

`fused_transformer_layer` runs an entire GPT-2 block — LN1, the full
multi-head attention (QKV projection, per-head SDPA, output projection),
residual 1, LN2, MLP, residual 2 — as a **single device kernel launch**,
collapsing a 12-layer forward down to ~1 launch per layer.

It is KV-cached: the QKV projection writes the new tokens' rows into a
persistent `(seq_len, 3E)` cache at `current_t` and attention reads K/V from
the whole cache, so decode is one token per step over the cached history.
Prefill is the same op with `current_t = 0`, `kv_len = q_len`. See the
`FusedTransformerLayer` registration for the cache/window inputs.

It is pure composition of already-validated qaic device functions, run in
sequence and separated by `global_barrier` (which fences both intra-core
threads and across cores):

1. `layer_norm_impl`        — LN1: hidden -> normed
2. `convd_kernel`           — QKV projection (c_attn): normed -> qkv [S, 3E]
3. `flash_attention`        — reads Q/K/V from interleaved qkv via 2D strided
                              DMA (offsets 0/E/2E, stride 3E); writes attn_out
4. `convd_kernel`           — output projection (c_proj): attn_out -> mha_out
5. `fused_post_mha_kernel`  — (hidden + mha_out) + MLP(LN2(hidden + mha_out))

Every composed step is `@inline(.never)` (a separate device function call), NOT
inlined into this top kernel. That is load-bearing: inlining the whole matmul
chain into one kernel hangs on this target (the rule documented in
`fused_post_mha.mojo`). With `@inline(.never)` boundaries the whole-layer kernel
runs and matches the hand-written launch count (~17 cmd-buffers/forward, vs 15
for `main.mojo`). Each block is one `fused_transformer_layer` launch.

`E`, `H`, `I` must be compile-time constants: the runtime-dim variant of this
composed kernel has been observed to hang on Dragonfly, while the comptime-
specialized variant runs (see `mlp.mojo`). To cover the GPT-2 family, the
`FusedTransformerLayer` registration switches on the runtime hidden dim and
calls a comptime-specialized instantiation per size (768/1024/1280/1600), so the
kernel body still sees comptime dims. head_dim is 64 and the MLP inner is 4*e
across the family, so `h = e/64` and `i = 4*e`.

The registered op takes pre-transposed weights (`[in, out]` row-major), exactly
like `fused_post_mha`, since `Linear.weight` stores `[out, in]`.
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from max.gpu.host import DeviceContext
from std.math import sqrt

from qaic_max import NPUExecutionConfiguration

from ._device import DRAGONFLY
from .fused_post_mha import GPT2_LAYER_NORM_EPSILON, fused_post_mha_kernel
from .layer_norm import layer_norm_impl
from .linear import convd_kernel
from .matmul.device_adapter import matmul_scratch_sizes
from .attention.fa_decode_hvx import fa_decode_hvx
from .attention.mha import flash_attention
from .utils import global_barrier, DRAGONFLY_NUM_CORES


# ===-----------------------------------------------------------------------===#
# Device-side whole-layer kernel
# ===-----------------------------------------------------------------------===#


@inline(.never)
def fused_transformer_layer_kernel[
    dtype: DType, //, num_cores: Int, e: Int, h: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hidden: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    # persistent (seq_len, 3e) QKV cache; new rows written at current_t:
    kv_cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    # scratch buffers (all device DDR, sized in the host wrapper):
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    attn_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    post_xb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    post_hb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    current_t: Int,
    kv_len: Int,
):
    comptime D = e // h

    # Scale passed inline as a scalar to flash_attention (broadcast on-device).
    var scale = Scalar[dtype](Float64(1.0) / sqrt(Float64(D)))

    # New QKV rows live in the cache at [current_t : current_t + q_len].
    var qkv = kv_cache.unsafe_offset(current_t * 3 * e)

    # 1) LN1: hidden -> normed.
    layer_norm_impl[num_cores](
        hidden, normed, ln1_w, ln1_b, q_len, e, GPT2_LAYER_NORM_EPSILON
    )
    global_barrier[num_cores]()

    # 2) QKV projection (c_attn): normed [q_len, e] -> qkv [q_len, 3e].
    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        qkv,
        normed,
        qkv_w,
        qkv_b,
        q_len,
        e,
        3 * e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
    global_barrier[num_cores]()

    # 3) FA: Q from the new cache rows (stride 3e), K/V from the whole cache
    #    (offsets e/2e, stride 3e), S_kv = kv_len, current_t drives the mask.
    flash_attention[
        num_cores=num_cores,
        n_heads=h,
        head_dim=D,
        seq_len=128,
        n_kv_heads=h,
        q_row_stride_elems=3 * e,
        kv_row_stride_elems=3 * e,
        o_row_stride_elems=e,
    ](
        qkv,
        kv_cache.unsafe_offset(e),
        kv_cache.unsafe_offset(2 * e),
        attn_out,
        q_len,
        kv_len,
        current_t,
        scale,
    )
    global_barrier[num_cores]()

    # 6) Output projection (c_proj): attn_out [q_len, e] -> mha_out [q_len, e].
    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        mha_out,
        attn_out,
        aproj_w,
        aproj_b,
        q_len,
        e,
        e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
    global_barrier[num_cores]()

    # 7) Post-MHA tail: output = (hidden + mha_out) + MLP(LN2(hidden + mha_out)).
    fused_post_mha_kernel[num_cores, e=e, i=i](
        output,
        hidden,
        mha_out,
        ln2_w,
        ln2_b,
        fc_w,
        fc_b,
        mproj_w,
        mproj_b,
        post_xb,
        post_hb,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
        q_len,
    )


# ===-----------------------------------------------------------------------===#
# Host wrapper
# ===-----------------------------------------------------------------------===#


def fused_transformer_layer[
    dtype: DType, //, num_cores: Int, e: Int, h: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hidden: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    current_t: Int,
    kv_len: Int,
    ctx: DeviceContext,
) raises:
    """Host wrapper: allocate scratch, compile + enqueue the whole-layer kernel
    in a single `enqueue_function`. `kv_cache` is the persistent (seq_len, 3e)
    QKV buffer; the new q_len rows are written at current_t."""
    comptime D = e // h

    var normed = ctx.enqueue_create_buffer[dtype](q_len * e)
    var attn_out = ctx.enqueue_create_buffer[dtype](q_len * e)
    var mha_out = ctx.enqueue_create_buffer[dtype](q_len * e)
    var post_xb = ctx.enqueue_create_buffer[dtype](q_len * e)
    var post_hb = ctx.enqueue_create_buffer[dtype](q_len * i)

    # Matmul a/b/c_packed scratch, shared across every matmul in the layer
    # (c_attn, the per-head SDPA matmuls, c_proj, and both MLP matmuls run
    # sequentially behind barriers, so one set of buffers is reused). Size for
    # the worst case across all shapes; `matmul_scratch_sizes` accounts for the
    # swap-AB role swap at small M.
    var a_elems = 0
    var b_elems = 0
    var c_elems = 0

    def _accumulate(M: Int, K: Int, N: Int) {mut}:
        var s = matmul_scratch_sizes[dtype](M, K, N, num_cores)
        if s[0] > a_elems:
            a_elems = s[0]
        if s[1] > b_elems:
            b_elems = s[1]
        if s[2] > c_elems:
            c_elems = s[2]

    _accumulate(q_len, e, 3 * e)  # c_attn
    _accumulate(q_len, e, e)  # c_proj
    _accumulate(q_len, e, i)  # MLP up
    _accumulate(q_len, i, e)  # MLP down

    var matmul_a_scratch = ctx.enqueue_create_buffer[dtype](a_elems)
    var matmul_b_scratch = ctx.enqueue_create_buffer[dtype](b_elems)
    var matmul_c_packed = ctx.enqueue_create_buffer[dtype](c_elems)

    comptime func = fused_transformer_layer_kernel[
        dtype=dtype, num_cores, e=e, h=h, i=i
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        hidden,
        ln1_w,
        ln1_b,
        qkv_w,
        qkv_b,
        aproj_w,
        aproj_b,
        ln2_w,
        ln2_b,
        fc_w,
        fc_b,
        mproj_w,
        mproj_b,
        kv_cache,
        normed.unsafe_ptr(),
        attn_out.unsafe_ptr(),
        mha_out.unsafe_ptr(),
        post_xb.unsafe_ptr(),
        post_hb.unsafe_ptr(),
        matmul_a_scratch.unsafe_ptr(),
        matmul_b_scratch.unsafe_ptr(),
        matmul_c_packed.unsafe_ptr(),
        q_len,
        current_t,
        kv_len,
    )

    # Keep scratch alive until the enqueue is recorded.
    _ = normed
    _ = attn_out
    _ = mha_out
    _ = post_xb
    _ = post_hb
    _ = matmul_a_scratch
    _ = matmul_b_scratch
    _ = matmul_c_packed


# ===-----------------------------------------------------------------------===#
# Decode-variant whole-layer kernel (q_len == 1): replaces the HMX FA prefill
# body with fa_decode_hvx. Mirrors mha_ragged_paged.mojo's host-side prefill /
# decode split (and B200's attention.mha.ragged.paged dispatcher).
# ===-----------------------------------------------------------------------===#


@inline(.never)
def fused_transformer_layer_decode_kernel[
    dtype: DType, //, num_cores: Int, e: Int, h: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hidden: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    attn_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    post_xb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    post_hb: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    current_t: Int,
    kv_len: Int,
):
    comptime D = e // h
    comptime q_len: Int = 1
    var scale = Scalar[dtype](Float64(1.0) / sqrt(Float64(D)))

    var qkv = kv_cache.unsafe_offset(current_t * 3 * e)

    layer_norm_impl[num_cores](
        hidden, normed, ln1_w, ln1_b, q_len, e, GPT2_LAYER_NORM_EPSILON
    )
    global_barrier[num_cores]()

    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        qkv,
        normed,
        qkv_w,
        qkv_b,
        q_len,
        e,
        3 * e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
    global_barrier[num_cores]()

    fa_decode_hvx[
        num_cores=num_cores,
        n_heads=h,
        head_dim=D,
        n_kv_heads=h,
        q_row_stride_elems=3 * e,
        kv_row_stride_elems=3 * e,
        o_row_stride_elems=e,
    ](
        qkv,
        kv_cache.unsafe_offset(e),
        kv_cache.unsafe_offset(2 * e),
        attn_out,
        kv_len,
        scale,
    )
    global_barrier[num_cores]()

    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        mha_out,
        attn_out,
        aproj_w,
        aproj_b,
        q_len,
        e,
        e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
    global_barrier[num_cores]()

    fused_post_mha_kernel[num_cores, e=e, i=i](
        output,
        hidden,
        mha_out,
        ln2_w,
        ln2_b,
        fc_w,
        fc_b,
        mproj_w,
        mproj_b,
        post_xb,
        post_hb,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
        q_len,
    )


def fused_transformer_layer_decode[
    dtype: DType, //, num_cores: Int, e: Int, h: Int, i: Int
](
    output: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    hidden: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln1_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ln2_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    fc_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    mproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    kv_cache: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    current_t: Int,
    kv_len: Int,
    ctx: DeviceContext,
) raises:
    """Decode host wrapper: q_len == 1 specialisation."""
    comptime q_len: Int = 1

    var normed = ctx.enqueue_create_buffer[dtype](q_len * e)
    var attn_out = ctx.enqueue_create_buffer[dtype](q_len * e)
    var mha_out = ctx.enqueue_create_buffer[dtype](q_len * e)
    var post_xb = ctx.enqueue_create_buffer[dtype](q_len * e)
    var post_hb = ctx.enqueue_create_buffer[dtype](q_len * i)

    var a_elems = 0
    var b_elems = 0
    var c_elems = 0

    def _accumulate(M: Int, K: Int, N: Int) {mut}:
        var s = matmul_scratch_sizes[dtype](M, K, N, num_cores)
        if s[0] > a_elems:
            a_elems = s[0]
        if s[1] > b_elems:
            b_elems = s[1]
        if s[2] > c_elems:
            c_elems = s[2]

    _accumulate(q_len, e, 3 * e)
    _accumulate(q_len, e, e)
    _accumulate(q_len, e, i)
    _accumulate(q_len, i, e)

    var matmul_a_scratch = ctx.enqueue_create_buffer[dtype](a_elems)
    var matmul_b_scratch = ctx.enqueue_create_buffer[dtype](b_elems)
    var matmul_c_packed = ctx.enqueue_create_buffer[dtype](c_elems)

    comptime func = fused_transformer_layer_decode_kernel[
        dtype=dtype, num_cores, e=e, h=h, i=i
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        output,
        hidden,
        ln1_w,
        ln1_b,
        qkv_w,
        qkv_b,
        aproj_w,
        aproj_b,
        ln2_w,
        ln2_b,
        fc_w,
        fc_b,
        mproj_w,
        mproj_b,
        kv_cache,
        normed.unsafe_ptr(),
        attn_out.unsafe_ptr(),
        mha_out.unsafe_ptr(),
        post_xb.unsafe_ptr(),
        post_hb.unsafe_ptr(),
        matmul_a_scratch.unsafe_ptr(),
        matmul_b_scratch.unsafe_ptr(),
        matmul_c_packed.unsafe_ptr(),
        current_t,
        kv_len,
    )

    _ = normed
    _ = attn_out
    _ = mha_out
    _ = post_xb
    _ = post_hb
    _ = matmul_a_scratch
    _ = matmul_b_scratch
    _ = matmul_c_packed


# ===-----------------------------------------------------------------------===#
# MAX op registration
# ===-----------------------------------------------------------------------===#


# ===-----------------------------------------------------------------------===#
# Smaller alternative: fuse only the attention block (c_attn + SDPA + c_proj).
# Keeps LN1 and the post-MHA tail as separate ops/launches. Probes whether a
# single custom op can hold the attention composition when the whole-layer
# kernel does not.
# ===-----------------------------------------------------------------------===#


@inline(.never)
def fused_attention_kernel[
    dtype: DType, //, num_cores: Int, e: Int, h: Int
](
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    attn_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
):
    """`mha_out = c_proj(FA(split(c_attn(normed))))` in one launch.

    `normed` is the (already LayerNorm'd) attention input. Mirrors steps 2-6 of
    `fused_transformer_layer_kernel` without LN1 or the MLP tail."""
    comptime D = e // h

    # Scale passed inline as a scalar to flash_attention (broadcast on-device).
    var scale = Scalar[dtype](Float64(1.0) / sqrt(Float64(D)))

    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        qkv,
        normed,
        qkv_w,
        qkv_b,
        q_len,
        e,
        3 * e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
    global_barrier[num_cores]()

    # FA reads Q/K/V strided from qkv at offsets 0/e/2e, stride 3e.
    flash_attention[
        num_cores=num_cores,
        n_heads=h,
        head_dim=D,
        seq_len=128,
        n_kv_heads=h,
        q_row_stride_elems=3 * e,
        kv_row_stride_elems=3 * e,
        o_row_stride_elems=e,
    ](
        qkv,
        qkv.unsafe_offset(e),
        qkv.unsafe_offset(2 * e),
        attn_out,
        q_len,
        q_len,
        0,
        scale,
    )
    global_barrier[num_cores]()

    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        mha_out,
        attn_out,
        aproj_w,
        aproj_b,
        q_len,
        e,
        e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )


def fused_attention[
    dtype: DType, //, num_cores: Int, e: Int, h: Int
](
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    q_len: Int,
    ctx: DeviceContext,
) raises:
    """Host wrapper for the attention-only fused op."""
    comptime D = e // h

    var qkv = ctx.enqueue_create_buffer[dtype](q_len * 3 * e)
    var attn_out = ctx.enqueue_create_buffer[dtype](q_len * e)

    var a_elems = 0
    var b_elems = 0
    var c_elems = 0

    def _accumulate(M: Int, K: Int, N: Int) {mut}:
        var s = matmul_scratch_sizes[dtype](M, K, N, num_cores)
        if s[0] > a_elems:
            a_elems = s[0]
        if s[1] > b_elems:
            b_elems = s[1]
        if s[2] > c_elems:
            c_elems = s[2]

    _accumulate(q_len, e, 3 * e)  # c_attn
    _accumulate(q_len, e, e)  # c_proj

    var matmul_a_scratch = ctx.enqueue_create_buffer[dtype](a_elems)
    var matmul_b_scratch = ctx.enqueue_create_buffer[dtype](b_elems)
    var matmul_c_packed = ctx.enqueue_create_buffer[dtype](c_elems)

    comptime func = fused_attention_kernel[dtype=dtype, num_cores, e=e, h=h]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        mha_out,
        normed,
        qkv_w,
        qkv_b,
        aproj_w,
        aproj_b,
        qkv.unsafe_ptr(),
        attn_out.unsafe_ptr(),
        matmul_a_scratch.unsafe_ptr(),
        matmul_b_scratch.unsafe_ptr(),
        matmul_c_packed.unsafe_ptr(),
        q_len,
    )

    _ = qkv
    _ = attn_out
    _ = matmul_a_scratch
    _ = matmul_b_scratch
    _ = matmul_c_packed


# Decode-variant attention-only kernel (q_len == 1): replaces flash_attention
# with fa_decode_hvx. Same prefill / decode split as the whole-layer pair above
# and as mha_ragged_paged.mojo.
@inline(.never)
def fused_attention_decode_kernel[
    dtype: DType, //, num_cores: Int, e: Int, h: Int
](
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    attn_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_a_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_b_scratch: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    matmul_c_packed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
):
    comptime D = e // h
    comptime q_len: Int = 1
    var scale = Scalar[dtype](Float64(1.0) / sqrt(Float64(D)))

    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        qkv,
        normed,
        qkv_w,
        qkv_b,
        q_len,
        e,
        3 * e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )
    global_barrier[num_cores]()

    fa_decode_hvx[
        num_cores=num_cores,
        n_heads=h,
        head_dim=D,
        n_kv_heads=h,
        q_row_stride_elems=3 * e,
        kv_row_stride_elems=3 * e,
        o_row_stride_elems=e,
    ](
        qkv,
        qkv.unsafe_offset(e),
        qkv.unsafe_offset(2 * e),
        attn_out,
        q_len,
        scale,
    )
    global_barrier[num_cores]()

    convd_kernel[num_cores, tile_mode=1, b_transposed=True](
        mha_out,
        attn_out,
        aproj_w,
        aproj_b,
        q_len,
        e,
        e,
        matmul_a_scratch,
        matmul_b_scratch,
        matmul_c_packed,
    )


def fused_attention_decode[
    dtype: DType, //, num_cores: Int, e: Int, h: Int
](
    mha_out: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    normed: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    qkv_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_w: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    aproj_b: Pointer[Scalar[dtype], MutUnsafeAnyOrigin],
    ctx: DeviceContext,
) raises:
    """Decode host wrapper: q_len == 1 specialisation."""
    comptime q_len: Int = 1

    var qkv = ctx.enqueue_create_buffer[dtype](q_len * 3 * e)
    var attn_out = ctx.enqueue_create_buffer[dtype](q_len * e)

    var a_elems = 0
    var b_elems = 0
    var c_elems = 0

    def _accumulate(M: Int, K: Int, N: Int) {mut}:
        var s = matmul_scratch_sizes[dtype](M, K, N, num_cores)
        if s[0] > a_elems:
            a_elems = s[0]
        if s[1] > b_elems:
            b_elems = s[1]
        if s[2] > c_elems:
            c_elems = s[2]

    _accumulate(q_len, e, 3 * e)
    _accumulate(q_len, e, e)

    var matmul_a_scratch = ctx.enqueue_create_buffer[dtype](a_elems)
    var matmul_b_scratch = ctx.enqueue_create_buffer[dtype](b_elems)
    var matmul_c_packed = ctx.enqueue_create_buffer[dtype](c_elems)

    comptime func = fused_attention_decode_kernel[
        dtype=dtype, num_cores, e=e, h=h
    ]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        mha_out,
        normed,
        qkv_w,
        qkv_b,
        aproj_w,
        aproj_b,
        qkv.unsafe_ptr(),
        attn_out.unsafe_ptr(),
        matmul_a_scratch.unsafe_ptr(),
        matmul_b_scratch.unsafe_ptr(),
        matmul_c_packed.unsafe_ptr(),
    )

    _ = qkv
    _ = attn_out
    _ = matmul_a_scratch
    _ = matmul_b_scratch
    _ = matmul_c_packed


@extensibility.register("fused_attention", DRAGONFLY)
struct FusedAttention:
    """Attention block (c_attn + per-head SDPA + c_proj) as one launch.

    Inputs (fp16, B=1):
      normed:   (B, S, E)  the LayerNorm'd attention input
      qkv_w:    (E, 3E)    == c_attn.weight.T
      qkv_b:    (3E,)
      aproj_w:  (E, E)     == c_proj.weight.T
      aproj_b:  (E,)
      mha_out:  (B, S, E)
    """

    @staticmethod
    def execute(
        mha_out: Some[Output & Tensor],
        normed: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        qkv_b: Some[Input & Tensor],
        aproj_w: Some[Input & Tensor],
        aproj_b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(mha_out).dtype
        comptime assert conforms_to(type_of(mha_out), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(qkv_b), TileTensorable)
        comptime assert conforms_to(type_of(aproj_w), TileTensorable)
        comptime assert conforms_to(type_of(aproj_b), TileTensorable)
        comptime assert type_of(mha_out).rank == 3
        comptime assert type_of(normed).rank == 3
        comptime assert type_of(normed).dtype == dtype
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(qkv_w).dtype == dtype
        comptime assert type_of(qkv_b).rank == 1
        comptime assert type_of(qkv_b).dtype == dtype
        comptime assert type_of(aproj_w).rank == 2
        comptime assert type_of(aproj_w).dtype == dtype
        comptime assert type_of(aproj_b).rank == 1
        comptime assert type_of(aproj_b).dtype == dtype
        comptime assert dtype == .float16, "fused_attention: fp16 only"
        var B = Int(normed.shape()[0].value())
        var S = Int(normed.shape()[1].value())
        if B != 1:
            raise Error("fused_attention: batch > 1 not yet supported")

        comptime E_CT: Int = 768
        comptime H_CT: Int = 12

        # Host-side prefill / decode split: q_len == 1 compiles
        # fused_attention_decode_kernel (fa_decode_hvx inside); else compiles
        # fused_attention_kernel (flash_attention inside). Separate ELFs per
        # path, mirroring mha_ragged_paged.mojo and B200 attention.mha.ragged.paged.
        if S == 1:
            fused_attention_decode[
                dtype=dtype,
                num_cores=DRAGONFLY_NUM_CORES,
                e=E_CT,
                h=H_CT,
            ](
                mha_out.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
                normed.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                qkv_w.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                qkv_b.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                aproj_w.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                aproj_b.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                ctx,
            )
        else:
            fused_attention[
                dtype=dtype,
                num_cores=DRAGONFLY_NUM_CORES,
                e=E_CT,
                h=H_CT,
            ](
                mha_out.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
                normed.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                qkv_w.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                qkv_b.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                aproj_w.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                aproj_b.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                S,
                ctx,
            )


@extensibility.register("fused_transformer_layer", DRAGONFLY)
struct FusedTransformerLayer:
    """Whole KV-cached GPT-2 transformer block as one Dragonfly kernel launch.

    The QKV projection writes the new rows into `kv_cache` at the current
    position and attention reads K/V from the whole cache, so decode is one
    token per step over the cached history. Prefill is the same op with
    `current_t = 0`, `kv_len = q_len`.

    Layout contract (all fp16, B must be 1):
      hidden, output:  (B, S, E) rank-3 row-major
      ln1_w, ln1_b:    (E,)
      qkv_w:           (E, 3E)   == c_attn.weight.T  ([in, out])
      qkv_b:           (3E,)
      aproj_w:         (E, E)    == c_proj.weight.T
      aproj_b:         (E,)
      ln2_w, ln2_b:    (E,)
      fc_w:            (E, I)    == mlp.c_fc.weight.T
      fc_b:            (I,)
      mproj_w:         (I, E)    == mlp.c_proj.weight.T
      mproj_b:         (E,)
      kv_cache:        (seq_len, 3E) mutable buffer, the persistent QKV history.
      kv_window:       (kv_len,) input whose length conveys the runtime kv_len
                       (= current_t + q_len); contents are unused.
    """

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        hidden: Some[Input & Tensor],
        ln1_w: Some[Input & Tensor],
        ln1_b: Some[Input & Tensor],
        qkv_w: Some[Input & Tensor],
        qkv_b: Some[Input & Tensor],
        aproj_w: Some[Input & Tensor],
        aproj_b: Some[Input & Tensor],
        ln2_w: Some[Input & Tensor],
        ln2_b: Some[Input & Tensor],
        fc_w: Some[Input & Tensor],
        fc_b: Some[Input & Tensor],
        mproj_w: Some[Input & Tensor],
        mproj_b: Some[Input & Tensor],
        kv_cache: Some[MutableInput & Tensor],
        kv_window: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(output).dtype
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(hidden), TileTensorable)
        comptime assert conforms_to(type_of(ln1_w), TileTensorable)
        comptime assert conforms_to(type_of(ln1_b), TileTensorable)
        comptime assert conforms_to(type_of(qkv_w), TileTensorable)
        comptime assert conforms_to(type_of(qkv_b), TileTensorable)
        comptime assert conforms_to(type_of(aproj_w), TileTensorable)
        comptime assert conforms_to(type_of(aproj_b), TileTensorable)
        comptime assert conforms_to(type_of(ln2_w), TileTensorable)
        comptime assert conforms_to(type_of(ln2_b), TileTensorable)
        comptime assert conforms_to(type_of(fc_w), TileTensorable)
        comptime assert conforms_to(type_of(fc_b), TileTensorable)
        comptime assert conforms_to(type_of(mproj_w), TileTensorable)
        comptime assert conforms_to(type_of(mproj_b), TileTensorable)
        comptime assert conforms_to(type_of(kv_cache), TileTensorable)
        comptime assert conforms_to(type_of(kv_window), TileTensorable)
        comptime assert type_of(output).rank == 3
        comptime assert type_of(hidden).rank == 3
        comptime assert type_of(hidden).dtype == dtype
        comptime assert type_of(ln1_w).rank == 1
        comptime assert type_of(ln1_w).dtype == dtype
        comptime assert type_of(ln1_b).rank == 1
        comptime assert type_of(ln1_b).dtype == dtype
        comptime assert type_of(qkv_w).rank == 2
        comptime assert type_of(qkv_w).dtype == dtype
        comptime assert type_of(qkv_b).rank == 1
        comptime assert type_of(qkv_b).dtype == dtype
        comptime assert type_of(aproj_w).rank == 2
        comptime assert type_of(aproj_w).dtype == dtype
        comptime assert type_of(aproj_b).rank == 1
        comptime assert type_of(aproj_b).dtype == dtype
        comptime assert type_of(ln2_w).rank == 1
        comptime assert type_of(ln2_w).dtype == dtype
        comptime assert type_of(ln2_b).rank == 1
        comptime assert type_of(ln2_b).dtype == dtype
        comptime assert type_of(fc_w).rank == 2
        comptime assert type_of(fc_w).dtype == dtype
        comptime assert type_of(fc_b).rank == 1
        comptime assert type_of(fc_b).dtype == dtype
        comptime assert type_of(mproj_w).rank == 2
        comptime assert type_of(mproj_w).dtype == dtype
        comptime assert type_of(mproj_b).rank == 1
        comptime assert type_of(mproj_b).dtype == dtype
        comptime assert type_of(kv_cache).rank == 2
        comptime assert type_of(kv_cache).dtype == dtype
        comptime assert type_of(kv_window).rank == 1
        comptime assert type_of(kv_window).dtype == DType.int32
        comptime assert dtype == .float16, "fused_transformer_layer: fp16 only"

        var B = Int(hidden.shape()[0].value())
        var q_len = Int(hidden.shape()[1].value())
        if B != 1:
            raise Error("fused_transformer_layer: batch > 1 not yet supported")

        # Runtime cache extent: kv_len is conveyed by kv_window's length;
        # current_t is how many positions were already cached.
        var kv_len = Int(kv_window.shape()[0].value())
        var current_t = kv_len - q_len

        # The kernel specializes on e/h/i at compile time (they drive VTCM
        # layout, tiling, and unrolling), but the actual size is only known from
        # the runtime hidden dim. Dispatch that dim onto the GPT-2 family. Across
        # the family head_dim is always 64 and the MLP inner is always 4*e, so
        # h = e // 64 and i = 4 * e; one comptime parameter (e) covers a size.
        var e_rt = Int(hidden.shape()[2].value())

        # Host-side prefill / decode split per (e, q_len). q_len == 1 binds the
        # decode kernel (fa_decode_hvx inside); else binds the prefill kernel
        # (flash_attention inside). Separate compiled ELFs per path, mirroring
        # mha_ragged_paged.mojo and B200 attention.mha.ragged.paged.
        def _emit[e: Int]() raises {imm}:
            if q_len == 1:
                fused_transformer_layer_decode[
                    dtype=dtype,
                    num_cores=DRAGONFLY_NUM_CORES,
                    e=e,
                    h=e // 64,
                    i=4 * e,
                ](
                    output.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
                    hidden.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln1_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln1_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    qkv_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    qkv_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    aproj_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    aproj_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln2_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln2_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    fc_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    fc_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    mproj_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    mproj_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    kv_cache.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr(),
                    current_t,
                    kv_len,
                    ctx,
                )
            else:
                fused_transformer_layer[
                    dtype=dtype,
                    num_cores=DRAGONFLY_NUM_CORES,
                    e=e,
                    h=e // 64,
                    i=4 * e,
                ](
                    output.to_tile_tensor().as_unsafe_any_origin().unsafe_ptr(),
                    hidden.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln1_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln1_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    qkv_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    qkv_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    aproj_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    aproj_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln2_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    ln2_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    fc_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    fc_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    mproj_w.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    mproj_b.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                    .unsafe_mut_cast[True](),
                    kv_cache.to_tile_tensor[dtype]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr(),
                    q_len,
                    current_t,
                    kv_len,
                    ctx,
                )

        if e_rt == 768:  # GPT-2 small
            _emit[768]()
        elif e_rt == 1024:  # medium
            _emit[1024]()
        elif e_rt == 1280:  # large
            _emit[1280]()
        elif e_rt == 1600:  # XL
            _emit[1600]()
        else:
            raise Error(
                "fused_transformer_layer: unsupported hidden dim; expected a"
                " GPT-2 size (768/1024/1280/1600)"
            )
