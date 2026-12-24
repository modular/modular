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
"""`attention.glm53.mla.store_latent`, `attention.glm53.mla.decode` and
`attention.glm53.mla.sparse`: GLM-5.3-Flash's MLA on the paged 512-wide latent
cache, dense and over the k-pooled indexer's selection.

Target: AI100 (aic100).

GLM-5.3-Flash runs MLA absorbed for prefill and decode alike: its GPU layer
(`glm5_next/layers/sparse_mla.py`) builds the shared block with
`graph_mode="decode"`, and at a context of at most 2048 tokens the k-pool
selection keeps every token, so the sparse kernel is dense attention. The GPU
op `attention.mla.graph.decode.paged` does, per layer:

```text
latent  = fp16(fp16(kv * rsqrt(mean(kv^2) + 1e-6)) * kv_a_layernorm.weight)
          stored at each new token's cache position
q_lat   = q_nope @ w_uk                                [T, H, 512]
out_lat = softmax_c(scale * q_lat . latent_c) @ latent  causal, scale = 1/16
out     = out_lat @ w_uv                               [T, H, 256]
```

`qk_rope_head_dim` is 0, so there is no rope and the latent row is exactly
`kv_lora_rank` = 512 wide (the GPU pads to 576 with zeros, which changes
nothing). These two ops are the paged parts: the store, and the attention
from `q_lat` to `out_lat`. The `w_uk` / `w_uv` batched matmuls stay in the
graph.

The attention reuses the QAIC absorbed-MLA kernels already on this base
(`attention/mha_ragged_paged.mojo`). Their dispatcher,
`mla_decode_ragged_paged_dispatch`, is fitted for 16 to 128 heads and caps a
sequence at `MLA_DECODE_MAX_SEQ_LEN` = 8 query rows, so this op launches the
same entry points itself: decode batches (one row per sequence) take the HVX
or HMX kernel version by that dispatcher's measured rule at 16 heads (the
nearest measured head count; 8 heads per SoC is unmeasured for speed, measured
correct), and anything with more rows takes the HMX kernel version
instantiated with `draft_len = GLM53_MLA_MAX_PROMPT`. That version already
handles ragged rows up to `draft_len` per sequence, each row causal at
`cache_length + row`, in as many passes over the keys as its rows need; only
the instantiation is new, and no existing caller's launch changes.

`attention.glm53.mla.sparse` is the decode HMX kernel with one change, its key load:
each query row, decode or prefill, is a unit that gathers only the latent rows
its selection names, in the indexer's order (each selected pool's 4 adjacent
rows of one page are one descriptor). Its `selection_width` and `rope_dim`
parameters also serve a token-level indexer's top-k over a latent row with a
rope tail: Mistral Large 4 (2048, with a 64-wide rope tail on its rope
layers and none on its NoPE layers).
"""

import extensibility
from extensibility import Input, MutableInput, Output, Tensor, TileTensorable

from std.bit import log2_floor
from std.math import ceildiv
from std.memory import bitcast
from std.sys.intrinsics import llvm_intrinsic

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    is_aic200,
    npu_core_idx,
    npu_thread_idx,
)
from qaic_max.vtcm import VTCMAllocator

from .._device import DRAGONFLY
from ..attention._mha_per_tile import KV_RING_STAGES
from ..attention._mha_per_tile_split_barrier import _fa_bar_sb
from ..attention.fa_decode_hvx_ragged_paged import FA_DECODE_THREAD_MASK
from ..attention.mha_ragged_paged import (
    MLA_DECODE_HVX,
    _FA_PAGED_MAX_BATCH,
    _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
    _mla_decode_hmx_launch,
    _mla_decode_hvx_entry,
    _token_pack_split,
    fa_ragged_paged_thread_mask,
    flash_attention_ragged_paged,
    mla_decode_select_kernel,
    sparse_decode_cores_per_unit,
)
from ..rope_split_store import _rms_inv, rope_rows
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps
from .common import (
    DMA_THREAD,
    NUM_COMPUTE_THREADS,
    split_range,
)

comptime GLM53_MLA_LATENT_DIM: Int = 512
"""`kv_lora_rank`; with no rope it is the whole latent row."""

comptime GLM53_MLA_PAGE: Int = 128
"""Tokens per page of the latent cache, the QAIC paged-attention page size."""

comptime GLM53_MLA_MAX_PROMPT: Int = 2048
"""Longest query run per sequence one launch serves: breath of life's context
ceiling, below which GLM's DSA selection keeps every token."""

comptime GLM53_MLA_SELECTION_WIDTH: Int = 2051
"""Token positions per query row of the k-pooled indexer's selection:
`index_topk` = 2048 (512 pools of `index_kpool` = 4) plus the up-to-3-token
tail no complete pool covers yet (`Indexer.selection_width`)."""

comptime _MLA_RESIDENT_BYTES: Int = DRAGONFLY_VTCM_BYTES // 2
"""VTCM that holds a request's latent rows for the prefill rows with a sparse
selection: 4096 rows on aic100, 8192 on aic200; the crouton ring takes what is
left."""

comptime GLM53_MLA_LAZY_RESCALE: Float32 = 5.5
"""Default lazy rescale threshold of the sparse attention,
`flash_attention_ragged_paged`'s own. A held max over-scales a key tile's P by
up to exp(threshold) (245x at 5.5), and the HMX P.V tile lands in fp16, so a
64-key tile stays finite only while 64 x exp(threshold) x |V| is below 65504.
A model with large latent values passes a lower threshold (Mistral Large 4:
2.0, for |V| up to 138)."""

comptime _MAX_TILE_TOKENS: Int = 256
comptime _F16_BYTES: Int = 2
comptime _F16_LANES: Int = HVX_VECTOR_SIZE // _F16_BYTES
comptime _F32_LANES: Int = _F16_LANES // 2


# ===----------------------------------------------------------------------=== #
# Store.
# ===----------------------------------------------------------------------=== #


# Not inlined: inlined, the compiler hoists its vector constants above the
# `is_compute` test, where the HMX and DMA threads run them too. Where those
# threads have no vector unit of their own, they then wait for one that the
# HVX threads hold while they wait at the barrier, and the core deadlocks.
@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _normalize_rows(
    in_v: Pointer[Float16, MutUnsafeAnyOrigin],
    out_v: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma_v: Pointer[Float16, MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
    dim: Int,
    epsilon: Float32,
):
    """Rows `first..last` of `in_v`, RMS-normalized and scaled by `gamma_v`,
    into `out_v`. HVX threads only."""
    for t in range(first, last):
        var row = in_v.unsafe_offset(t * dim)
        var inv_rms = _rms_inv(in_v, t * dim, dim, epsilon)
        for d in range(dim):
            var normed = (
                row.unsafe_load(d).cast[DType.float32]() * inv_rms
            ).cast[DType.float16]()
            out_v.unsafe_store(
                t * dim + d,
                (
                    normed.cast[DType.float32]()
                    * gamma_v.unsafe_load(d).cast[DType.float32]()
                ).cast[DType.float16](),
            )


@always_inline
def _load_freqs_rows(
    tid: UInt32,
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs_v: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    t0: Int,
    n: Int,
    rope_dim: Int,
):
    """Copies the `freqs` rows of tokens `t0..t0 + n` into `freqs_v`, one copy
    per run of tokens of one sequence (consecutive positions from
    `cache_lengths[b] + i`). The DMA thread's; every copy is waited."""
    var b = 0
    var t = 0
    while t < n:
        var token = t0 + t
        while Int(row_offsets.unsafe_load(b + 1)) <= token:
            b += 1
        var seq_start = Int(row_offsets.unsafe_load(b))
        var seq_end = Int(row_offsets.unsafe_load(b + 1))
        var pos = Int(cache_lengths.unsafe_load(b)) + (token - seq_start)
        var run = min(n - t, seq_end - token)
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                freqs.unsafe_offset(pos * rope_dim).unsafe_bitcast[UInt8](),
                run * rope_dim * _F16_BYTES,
                freqs_v.unsafe_offset(t * rope_dim).unsafe_bitcast[UInt8](),
                0,
            )
        )
        t += run


@always_inline
def _normalize_qfloat(
    x: SIMD[DType.float16, _F16_LANES],
    inv_rms: Float32,
    gamma: SIMD[DType.float16, _F16_LANES],
) -> SIMD[DType.float16, _F16_LANES]:
    """`fp16(fp16(x * inv_rms) * gamma)` for one vector, rounded as the
    scalar form rounds it, where the vector float ops run in qfloat.

    There the generic casts lose fp16 subnormal results: the compiler
    narrows the gamma product to an fp16 multiply, which becomes a qf16 one.
    LLVM expands each IEEE intrinsic below to a qfloat sequence with the
    IEEE result: the widening is exact, the fp32 product and the narrowing
    each round once to nearest even, and the qf32 product of two fp16 values
    is exact, as in fp32, before its one rounding to fp16. The fp32 product
    needs normal inputs, which holds for every finite `x` and the positive
    normal `inv_rms` from `_rms_inv`. The widening puts the even lanes in
    the low vector and the odd lanes in the high one, and the narrowing
    interleaves them back.
    """
    var wide = llvm_intrinsic[
        "llvm.hexagon.V6.vcvt.sf.hf.128B",
        SIMD[DType.int32, _F16_LANES],
        has_side_effect=False,
    ](bitcast[DType.int32, _F32_LANES](x))
    var scale = bitcast[DType.int32, _F32_LANES](
        SIMD[DType.float32, _F32_LANES](inv_rms)
    )
    var even = llvm_intrinsic[
        "llvm.hexagon.V6.vmpy.sf.sf.128B",
        SIMD[DType.int32, _F32_LANES],
        has_side_effect=False,
    ](wide.slice[_F32_LANES](), scale)
    var odd = llvm_intrinsic[
        "llvm.hexagon.V6.vmpy.sf.sf.128B",
        SIMD[DType.int32, _F32_LANES],
        has_side_effect=False,
    ](wide.slice[_F32_LANES, offset=_F32_LANES](), scale)
    var normed = llvm_intrinsic[
        "llvm.hexagon.V6.vcvt.hf.sf.128B",
        SIMD[DType.int32, _F32_LANES],
        has_side_effect=False,
    ](even, odd)
    return bitcast[DType.float16, _F16_LANES](
        llvm_intrinsic[
            "llvm.hexagon.V6.vmpy.hf.hf.128B",
            SIMD[DType.int32, _F32_LANES],
            has_side_effect=False,
        ](normed, bitcast[DType.int32, _F32_LANES](gamma))
    )


@inline(.never)
@__llvm_metadata(`llvm.hexagon_hvx`)
def _normalize_latent_rows(
    src: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    dst: Pointer[Float16, MutUnsafeAnyOrigin],
    first: Int,
    last: Int,
    dim: Int,
    epsilon: Float32,
):
    """Normalizes VTCM rows `[first, last)` of `src` into `dst` on HVX, as the
    decode store (`dsa_decode_core._store_row`) does: each fp32 to fp16 cast
    is a vector convert, which rounds to nearest even. Rows are `dim` wide,
    a multiple of `_F16_LANES`."""
    for t in range(first, last):
        var off = t * dim
        var inv_rms = _rms_inv(src, off, dim, epsilon)
        for d in range(0, dim, _F16_LANES):
            comptime if is_aic200():
                dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
                    off + d,
                    _normalize_qfloat(
                        src.unsafe_load[
                            width=_F16_LANES, alignment=HVX_VECTOR_SIZE
                        ](off + d),
                        inv_rms,
                        gamma.unsafe_load[
                            width=_F16_LANES, alignment=HVX_VECTOR_SIZE
                        ](d),
                    ),
                )
            else:
                var normed = (
                    src.unsafe_load[
                        width=_F16_LANES, alignment=HVX_VECTOR_SIZE
                    ](off + d).cast[DType.float32]()
                    * inv_rms
                ).cast[DType.float16]()
                dst.unsafe_store[alignment=HVX_VECTOR_SIZE](
                    off + d,
                    (
                        normed.cast[DType.float32]()
                        * gamma.unsafe_load[
                            width=_F16_LANES, alignment=HVX_VECTOR_SIZE
                        ](d).cast[DType.float32]()
                    ).cast[DType.float16](),
                )


@inline(.never)
def mla_store_latent_body[
    num_cores: Int
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_tokens: Int,
    dim: Int,
    epsilon: Float32,
):
    """Normalizes one NSP's run of tokens and writes each to its cache row.

    Token `i` of sequence `b` lands at position `cache_lengths[b] + i`: page
    `lookup_table[b, pos // PAGE]`, row `pos % PAGE` of layer `layer_idx` in
    the `[blocks, 1, layers, PAGE, 1, dim]` pool.

    A device body: it runs on the threads of the launch it is called from
    (every thread meets its barriers), over a runtime `total_tokens`, with
    cores from `num_cores`. It allocates VTCM from the base, so a caller must
    not hold VTCM across it, and it moves every operand by DMA.
    """
    _mla_store_latent[num_cores, 0](
        kv,
        gamma,
        kv_blocks,
        row_offsets,
        cache_lengths,
        lookup_table,
        lut_stride,
        num_layers,
        layer_idx,
        batch,
        total_tokens,
        dim,
        epsilon,
        Pointer[Float16, MutUnsafeAnyOrigin].unsafe_dangling(),
    )


@inline(.never)
def mla_store_latent_rope_body[
    num_cores: Int, rope_dim: Int
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_tokens: Int,
    dim: Int,
    epsilon: Float32,
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """`mla_store_latent_body` for a latent row with a rope part: `kv` rows
    and cache rows are `dim + rope_dim` wide, the leading `dim` columns
    RMS-normalized as there and the last `rope_dim` (the key's rope part,
    not normalized) rotated at the token's position by interleaved RoPE.
    `freqs` is `[positions, rope_dim]`, `rope_dim / 2` cos/sin pairs a row."""
    _mla_store_latent[num_cores, rope_dim](
        kv,
        gamma,
        kv_blocks,
        row_offsets,
        cache_lengths,
        lookup_table,
        lut_stride,
        num_layers,
        layer_idx,
        batch,
        total_tokens,
        dim,
        epsilon,
        freqs,
    )


@always_inline
def _mla_store_latent[
    num_cores: Int, rope_dim: Int
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_tokens: Int,
    dim: Int,
    epsilon: Float32,
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
):
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var tokens = split_range(core, total_tokens, num_cores)
    if tokens[1] <= tokens[0]:
        return
    # A cache row: the normalized latent, then the rope part.
    var width = dim + rope_dim
    var row_bytes = width * _F16_BYTES

    var vtcm = VTCMAllocator()
    var gamma_v = vtcm.alloc[Float16](dim)
    var budget = vtcm.remaining() - 2 * HVX_VECTOR_SIZE
    var tile = min(
        _MAX_TILE_TOKENS, budget // (2 * row_bytes + rope_dim * _F16_BYTES)
    )
    var in_v = vtcm.alloc[Float16](tile * width)
    var out_v = vtcm.alloc[Float16](tile * width)
    # The tile's `freqs` rows, past `out_v` (within the budget above).
    var freqs_v = out_v.unsafe_offset(tile * width)

    if tid == DMA_THREAD:
        _ = DMAOps.wait(
            DMAOps.submit_linear_copy(
                tid,
                gamma.unsafe_bitcast[UInt8](),
                dim * _F16_BYTES,
                gamma_v.unsafe_bitcast[UInt8](),
                0,
            )
        )

    var t0 = tokens[0]
    while t0 < tokens[1]:
        var n = min(tile, tokens[1] - t0)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_linear_copy(
                    tid,
                    kv.unsafe_offset(t0 * width).unsafe_bitcast[UInt8](),
                    n * row_bytes,
                    in_v.unsafe_bitcast[UInt8](),
                    0,
                )
            )
            comptime if rope_dim > 0:
                _load_freqs_rows(
                    tid,
                    freqs,
                    freqs_v,
                    row_offsets,
                    cache_lengths,
                    t0,
                    n,
                    rope_dim,
                )
        sync_threads(tid)

        # The GPU's order (`_rms_norm_warp_tiling_subkernel` with
        # `multiply_before_cast=False`): normalize in fp32, round, then scale
        # by gamma in the cache dtype.
        if is_compute:
            var mine = split_range(Int(tid), n, NUM_COMPUTE_THREADS)
            comptime if rope_dim == 0:
                _normalize_latent_rows(
                    in_v, gamma_v, out_v, mine[0], mine[1], dim, epsilon
                )
            else:
                for t in range(mine[0], mine[1]):
                    _normalize_rows(
                        in_v.unsafe_offset(t * width),
                        out_v.unsafe_offset(t * width),
                        gamma_v,
                        0,
                        1,
                        dim,
                        epsilon,
                    )
                rope_rows[True](
                    in_v,
                    out_v,
                    freqs_v,
                    mine[0],
                    mine[1],
                    1,
                    rope_dim,
                    width,
                    width,
                    dim,
                    dim,
                )
        sync_threads(tid)

        # One copy per run of tokens that share a sequence and a page.
        if tid == DMA_THREAD:
            var b = 0
            var t = 0
            while t < n:
                var token = t0 + t
                while Int(row_offsets.unsafe_load(b + 1)) <= token:
                    b += 1
                var seq_start = Int(row_offsets.unsafe_load(b))
                var seq_end = Int(row_offsets.unsafe_load(b + 1))
                var pos = Int(cache_lengths.unsafe_load(b)) + (
                    token - seq_start
                )
                var run = min(
                    n - t,
                    seq_end - token,
                    GLM53_MLA_PAGE - pos % GLM53_MLA_PAGE,
                )
                var block = Int(
                    lookup_table.unsafe_load(
                        b * lut_stride + pos // GLM53_MLA_PAGE
                    )
                )
                var dst = (
                    (block * num_layers + layer_idx) * GLM53_MLA_PAGE
                    + pos % GLM53_MLA_PAGE
                ) * width
                _ = DMAOps.wait(
                    DMAOps.submit_linear_copy(
                        tid,
                        out_v.unsafe_offset(t * width).unsafe_bitcast[UInt8](),
                        run * row_bytes,
                        kv_blocks.unsafe_offset(dst).unsafe_bitcast[UInt8](),
                        0,
                    )
                )
                t += run
        sync_threads(tid)
        t0 += n


@inline(.never)
def mla_rope_q_body[
    num_cores: Int, rope_dim: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    q_latent: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_tokens: Int,
    heads: Int,
    qk: Int,
    latent: Int,
):
    """The query's rope part into the absorbed query: for each token and
    head, the last `rope_dim` of the `qk`-wide `q` row (`[T, heads, qk]`),
    rotated by interleaved RoPE at the token's position (`cache_lengths[b] +
    i`), go to the last `rope_dim` columns of its `q_latent` row
    (`[T, heads, latent + rope_dim]`), beside the absorbed nope part.

    A device body as `mla_store_latent_body` is: every thread meets its
    barriers, a core with no tokens returns before the first, and every
    operand moves by DMA (one 2-D transfer each way per tile of tokens)."""
    var core = Int(npu_core_idx())
    var tid = UInt32(npu_thread_idx())
    var is_compute = Int(tid) < NUM_COMPUTE_THREADS

    var tokens = split_range(core, total_tokens, num_cores)
    if tokens[1] <= tokens[0]:
        return
    var head_bytes = rope_dim * _F16_BYTES

    var vtcm = VTCMAllocator()
    var budget = vtcm.remaining() - 2 * HVX_VECTOR_SIZE
    var tile = min(_MAX_TILE_TOKENS, budget // ((2 * heads + 1) * head_bytes))
    var in_v = vtcm.alloc[Float16](tile * heads * rope_dim)
    var out_v = vtcm.alloc[Float16](tile * heads * rope_dim)
    var freqs_v = vtcm.alloc[Float16](tile * rope_dim)

    var t0 = tokens[0]
    while t0 < tokens[1]:
        var n = min(tile, tokens[1] - t0)
        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_2d_unsafe(
                    tid,
                    q.unsafe_offset(
                        t0 * heads * qk + qk - rope_dim
                    ).unsafe_bitcast[UInt8](),
                    in_v.unsafe_bitcast[UInt8](),
                    UInt32(n * heads),
                    UInt32(head_bytes),
                    UInt32(head_bytes),
                    UInt32(qk * _F16_BYTES),
                    True,
                    0,
                )
            )
            _load_freqs_rows(
                tid, freqs, freqs_v, row_offsets, cache_lengths, t0, n, rope_dim
            )
        sync_threads(tid)

        if is_compute:
            var mine = split_range(Int(tid), n * heads, NUM_COMPUTE_THREADS)
            rope_rows[True](
                in_v,
                out_v,
                freqs_v,
                mine[0],
                mine[1],
                heads,
                rope_dim,
                rope_dim,
                rope_dim,
                0,
                0,
            )
        sync_threads(tid)

        if tid == DMA_THREAD:
            _ = DMAOps.wait(
                DMAOps.submit_2d_unsafe(
                    tid,
                    out_v.unsafe_bitcast[UInt8](),
                    q_latent.unsafe_offset(
                        t0 * heads * (latent + rope_dim) + latent
                    ).unsafe_bitcast[UInt8](),
                    UInt32(n * heads),
                    UInt32(head_bytes),
                    UInt32((latent + rope_dim) * _F16_BYTES),
                    UInt32(head_bytes),
                    True,
                    0,
                )
            )
        sync_threads(tid)
        t0 += n


def mla_store_latent_kernel[
    num_cores: Int
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_tokens: Int,
    dim: Int,
    epsilon: Float32,
):
    """Launches `mla_store_latent_body`."""
    mla_store_latent_body[num_cores](
        kv,
        gamma,
        kv_blocks,
        row_offsets,
        cache_lengths,
        lookup_table,
        lut_stride,
        num_layers,
        layer_idx,
        batch,
        total_tokens,
        dim,
        epsilon,
    )


def mla_store_latent[
    num_cores: Int = DRAGONFLY_NUM_CORES
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_tokens: Int,
    dim: Int,
    epsilon: Float32,
    ctx: DeviceContext,
) raises:
    """Launches `mla_store_latent_kernel` over `num_cores` NSPs."""
    comptime func = mla_store_latent_kernel[num_cores]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        kv,
        gamma,
        kv_blocks,
        row_offsets,
        cache_lengths,
        lookup_table,
        lut_stride,
        num_layers,
        layer_idx,
        batch,
        total_tokens,
        dim,
        epsilon,
    )


def mla_store_latent_rope_kernel[
    num_cores: Int, rope_dim: Int
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_tokens: Int,
    dim: Int,
    epsilon: Float32,
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
):
    """Launches `mla_store_latent_rope_body`."""
    mla_store_latent_rope_body[num_cores, rope_dim](
        kv,
        gamma,
        kv_blocks,
        row_offsets,
        cache_lengths,
        lookup_table,
        lut_stride,
        num_layers,
        layer_idx,
        batch,
        total_tokens,
        dim,
        epsilon,
        freqs,
    )


def mla_store_latent_rope[
    rope_dim: Int, num_cores: Int = DRAGONFLY_NUM_CORES
](
    kv: Pointer[Float16, MutUnsafeAnyOrigin],
    gamma: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    lut_stride: Int,
    num_layers: Int,
    layer_idx: Int,
    batch: Int,
    total_tokens: Int,
    dim: Int,
    epsilon: Float32,
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    ctx: DeviceContext,
) raises:
    """Launches `mla_store_latent_rope_kernel` over `num_cores` NSPs."""
    comptime func = mla_store_latent_rope_kernel[num_cores, rope_dim]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        kv,
        gamma,
        kv_blocks,
        row_offsets,
        cache_lengths,
        lookup_table,
        lut_stride,
        num_layers,
        layer_idx,
        batch,
        total_tokens,
        dim,
        epsilon,
        freqs,
    )


def mla_rope_q_kernel[
    num_cores: Int, rope_dim: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    q_latent: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_tokens: Int,
    heads: Int,
    qk: Int,
    latent: Int,
):
    """Launches `mla_rope_q_body`."""
    mla_rope_q_body[num_cores, rope_dim](
        q,
        q_latent,
        freqs,
        row_offsets,
        cache_lengths,
        total_tokens,
        heads,
        qk,
        latent,
    )


def mla_rope_q[
    rope_dim: Int, num_cores: Int = DRAGONFLY_NUM_CORES
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    q_latent: Pointer[Float16, MutUnsafeAnyOrigin],
    freqs: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    total_tokens: Int,
    heads: Int,
    qk: Int,
    latent: Int,
    ctx: DeviceContext,
) raises:
    """Launches `mla_rope_q_kernel` over `num_cores` NSPs."""
    if total_tokens == 0:
        return
    comptime func = mla_rope_q_kernel[num_cores, rope_dim]
    var compiled = ctx.compile_function[func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q,
        q_latent,
        freqs,
        row_offsets,
        cache_lengths,
        total_tokens,
        heads,
        qk,
        latent,
    )


# ===----------------------------------------------------------------------=== #
# Attention.
# ===----------------------------------------------------------------------=== #


def mla_attention[
    num_heads: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
](
    ctx: DeviceContext,
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    max_prompt_len: Int,
    scale: Float16,
) raises:
    """Absorbed MLA over the paged latent cache, causal, any rows up to
    `GLM53_MLA_MAX_PROMPT` per sequence; see the module docstring.

    `cache_lengths` counts each sequence's tokens before this step; its new
    rows' latents must already be in the cache.
    """
    comptime D = GLM53_MLA_LATENT_DIM
    comptime selector_heads = 16 if num_heads < 16 else num_heads
    if max_prompt_len > GLM53_MLA_MAX_PROMPT:
        raise Error(
            "attention.glm53.mla.decode: a sequence has more than ",
            GLM53_MLA_MAX_PROMPT,
            " query rows",
        )
    if max_prompt_len <= 1:
        var version = mla_decode_select_kernel[selector_heads](
            batch, max_pages_per_seq * GLM53_MLA_PAGE, 1
        )
        if version == MLA_DECODE_HVX:
            comptime hvx_kernel = _mla_decode_hvx_entry[
                num_cores=num_cores,
                n_heads=num_heads,
                head_dim=D,
                out_dim=D,
                page_size=GLM53_MLA_PAGE,
            ]
            var compiled = ctx.compile_function[hvx_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(
                    num_cores=num_cores,
                    core_thread_mask=UInt32(FA_DECODE_THREAD_MASK),
                ),
                compiled,
                q,
                kv_blocks,
                output,
                row_offsets,
                cache_lengths,
                lookup_table,
                max_pages_per_seq,
                num_layers,
                layer_idx,
                batch,
                scale,
            )
            return
        _mla_decode_hmx_launch[
            num_cores,
            num_heads,
            D,
            D,
            GLM53_MLA_PAGE,
            False,
            hmx_dec_head_groups=0,
        ](
            ctx,
            q,
            kv_blocks,
            output,
            row_offsets,
            cache_lengths,
            lookup_table,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch,
            scale,
            # No scales on an fp16 cache, but the launch maps every pointer
            # argument to a device buffer, so it gets the pool's.
            kv_blocks,
        )
        return
    _mla_decode_hmx_launch[
        num_cores,
        num_heads,
        D,
        D,
        GLM53_MLA_PAGE,
        False,
        hmx_dec_head_groups=0,
        draft_len=GLM53_MLA_MAX_PROMPT,
    ](
        ctx,
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
        kv_blocks,
    )


# ===----------------------------------------------------------------------=== #
# Sparse attention.
# ===----------------------------------------------------------------------=== #


@inline(.never)
def mla_sparse_body[
    num_cores: Int,
    num_heads: Int,
    unit_cores: Int,
    attn_ring: Int = KV_RING_STAGES,
    pack: Int = 1,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    scale: Float16,
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """The HMX MLA kernel the dense op launches, with the token-sparse key
    load, over a runtime row count (`row_offsets[batch]`).

    A device body: it runs on the launch's threads (the launch must use
    `fa_ragged_paged_thread_mask[n_kv_heads=1]()`), sizes its VTCM from the
    base, and every operand moves by DMA.

    Parameters:
        num_cores: NSPs the launch spans.
        num_heads: MLA heads on this device.
        unit_cores: Cores per query-row unit (0 is every core on one unit),
            as `sparse_decode_cores_per_unit` picks it for the row count.
        attn_ring: K/V ring slots. A kernel that wraps this body besides
            `attention.glm53.mla.sparse` must take a count no other kernel of its
            module uses: two kernels around one specialization of the
            attention body fail to offload from one module (the module
            splitter keeps them in one LLVM module and only one kernel id
            survives). Slots beyond the default move no data.
        pack: Above 1 (`unit_cores` 1 only), the rows whose selection is
            every position they see share passes of up to `pack` tokens,
            each key tile loaded once per pass (the attention kernel's
            `draft_len`); the result is the same, bit for bit. The other
            rows then run as a second walk that keeps the request's latent
            rows in VTCM (`_MLA_RESIDENT_BYTES`), so a key tile is copied
            on the core rather than gathered from DDR one pool at a time.
    """
    _mla_sparse_attend[
        num_cores,
        num_heads,
        unit_cores,
        attn_ring,
        pack,
        0,
        GLM53_MLA_SELECTION_WIDTH,
    ](
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
        selection,
    )


@inline(.never)
def mla_sparse_rope_body[
    num_cores: Int,
    num_heads: Int,
    unit_cores: Int,
    attn_ring: Int,
    pack: Int,
    rope_dim: Int,
    width: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    scale: Float16,
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """`mla_sparse_body` on a latent row with a rope part and a selection of
    `width` physical cache rows a row: `q` and the cache rows are
    `GLM53_MLA_LATENT_DIM + rope_dim` wide (the key is the whole row, the
    value its latent part), the output `GLM53_MLA_LATENT_DIM` wide.

    The selection holds each key's physical latent-cache row, `block_id *
    GLM53_MLA_PAGE + offset` (-1 past the last), as B200's sparse MLA reads
    the indexer's rows with `physical_indices`: the key load reads no page
    table, so `max_pages_per_seq` has no cap here. A row names a page and an
    offset, not a layer, so every layer of the cache (one page table) reads
    the same selection."""
    _mla_sparse_attend[
        num_cores,
        num_heads,
        unit_cores,
        attn_ring,
        pack,
        rope_dim,
        width,
        physical=True,
    ](
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
        selection,
    )


@always_inline
def _mla_sparse_attend[
    num_cores: Int,
    num_heads: Int,
    unit_cores: Int,
    attn_ring: Int,
    pack: Int,
    rope_dim: Int,
    width: Int,
    physical: Bool = False,
    lazy_rescale_threshold: Float32 = GLM53_MLA_LAZY_RESCALE,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    scale: Float16,
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
):
    # A layer kernel launches more threads than the attention's barriers
    # count; the others skip it.
    comptime mask = Int(fa_ragged_paged_thread_mask[n_kv_heads=1]())
    if (mask >> Int(npu_thread_idx())) & 1 == 0:
        return
    flash_attention_ragged_paged[
        num_cores=num_cores,
        n_heads=num_heads,
        head_dim=GLM53_MLA_LATENT_DIM + rope_dim,
        n_kv_heads=1,
        page_size=GLM53_MLA_PAGE,
        lazy_rescale_threshold=lazy_rescale_threshold,
        hmx_dec_ring=attn_ring,
        fa_decode_hmx_kv_split=True,
        kv_pair_dim=1,
        out_dim=GLM53_MLA_LATENT_DIM,
        hmx_dec_head_groups=0,
        hmx_dec_unit_cores=unit_cores,
        draft_len=pack,
        selected_token_count=width,
        selected_tokens_physical=physical,
        token_walk_listed=pack == 1 or physical,
    ](
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
        selected_tokens=selection,
    )
    # The resident copy reads the page table, which physical rows skip: they
    # take every row in the one walk above.
    comptime if pack > 1 and not physical:
        var listed = False
        for b in range(batch):
            var q_len = Int(row_offsets.unsafe_offset(b + 1)[]) - Int(
                row_offsets.unsafe_offset(b)[]
            )
            listed = (
                listed
                or _token_pack_split[False](
                    q_len, Int(cache_lengths.unsafe_offset(b)[]), width, 1
                )[0]
                < q_len
            )
        if not listed:
            return
        # The second walk lays its VTCM out anew.
        _fa_bar_sb(UInt32(npu_thread_idx()))
        flash_attention_ragged_paged[
            num_cores=num_cores,
            n_heads=num_heads,
            head_dim=GLM53_MLA_LATENT_DIM + rope_dim,
            n_kv_heads=1,
            page_size=GLM53_MLA_PAGE,
            lazy_rescale_threshold=lazy_rescale_threshold,
            hmx_dec_ring=attn_ring,
            fa_decode_hmx_kv_split=True,
            kv_pair_dim=1,
            out_dim=GLM53_MLA_LATENT_DIM,
            hmx_dec_head_groups=0,
            hmx_dec_unit_cores=unit_cores,
            selected_token_count=width,
            token_walk_dense=False,
            sparse_resident_bytes=_MLA_RESIDENT_BYTES,
        ](
            q,
            kv_blocks,
            output,
            row_offsets,
            cache_lengths,
            lookup_table,
            max_pages_per_seq,
            num_layers,
            layer_idx,
            batch,
            scale,
            selected_tokens=selection,
        )


def _mla_sparse_hmx_entry[
    num_cores: Int,
    num_heads: Int,
    unit_cores: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    scale: Float16,
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """Monomorphic entry for `compile_function`: `mla_sparse_body`."""
    mla_sparse_body[num_cores, num_heads, unit_cores](
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
        selection,
    )


def _mla_sparse_width_entry[
    num_cores: Int,
    num_heads: Int,
    unit_cores: Int,
    rope_dim: Int,
    width: Int,
    lazy_rescale_threshold: Float32,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    scale: Float16,
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
):
    """Monomorphic entry for `compile_function`: the sparse attention at the
    default ring, one token per pass, over a selection of token positions
    (`mla_sparse_rope_body` reads physical cache rows instead)."""
    _mla_sparse_attend[
        num_cores,
        num_heads,
        unit_cores,
        KV_RING_STAGES,
        1,
        rope_dim,
        width,
        lazy_rescale_threshold=lazy_rescale_threshold,
    ](
        q,
        kv_blocks,
        output,
        row_offsets,
        cache_lengths,
        lookup_table,
        max_pages_per_seq,
        num_layers,
        layer_idx,
        batch,
        scale,
        selection,
    )


def mla_sparse_attention[
    num_heads: Int,
    num_cores: Int = DRAGONFLY_NUM_CORES,
    selection_width: Int = GLM53_MLA_SELECTION_WIDTH,
    rope_dim: Int = 0,
    lazy_rescale_threshold: Float32 = GLM53_MLA_LAZY_RESCALE,
](
    ctx: DeviceContext,
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_blocks: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    lookup_table: Pointer[UInt32, MutUnsafeAnyOrigin],
    selection: Pointer[Int32, MutUnsafeAnyOrigin],
    max_pages_per_seq: Int,
    num_layers: Int,
    layer_idx: UInt32,
    batch: Int,
    total_rows: Int,
    scale: Float16,
) raises:
    """Absorbed MLA over the keys GLM's k-pooled indexer selects, prefill and
    decode.

    `selection` is `[total_rows, selection_width]` int32 token positions
    local to each row's sequence. At the default width (2051) it is the
    k-pooled indexer's packed layout (`mla_kpool_expand_topk`): the selected
    pools in score order, each expanded to its 4 tokens, then the tail, then
    -1. Another width is a token-level indexer's top-k (Mistral Large 4:
    2048), valid entries first, then -1. With `rope_dim` above 0, `q` rows
    and cache rows are `GLM53_MLA_LATENT_DIM + rope_dim` wide (the key is the
    whole row, the value its latent part; `mla_sparse_rope_body`), the output
    `GLM53_MLA_LATENT_DIM` wide. Row `i` of sequence `b`
    attends the positions its row names that it can see (at most
    `cache_lengths[b] + i`), each latent row as both K and V. A selection
    that names every visible position is the dense op's attention.

    The kernel is the one `mla_attention` launches for decode (HMX, key
    split, heads as the rows of one M tile); only its key load changes (see
    `selected_token_count` in `flash_attention_ragged_paged`). Every query
    row is a unit, so a prefill row walks its own selection as a decode row
    does. Cores per unit come from the block-sparse decode's fitted rule
    (`sparse_decode_cores_per_unit`), the walk counted in 128-key blocks.
    `lazy_rescale_threshold` is the attention's (`GLM53_MLA_LAZY_RESCALE`).
    """
    comptime assert num_cores.is_power_of_two(), "unit sizes are powers of two"
    if total_rows == 0:
        return
    if batch <= 0 or batch > _FA_PAGED_MAX_BATCH:
        raise Error(
            "attention.glm53.mla.sparse: batch ",
            batch,
            " is outside 1..",
            _FA_PAGED_MAX_BATCH,
        )
    if (
        max_pages_per_seq <= 0
        or max_pages_per_seq > _FA_PAGED_MAX_LUT_PAGES_PER_SEQ
    ):
        raise Error(
            "attention.glm53.mla.sparse: max_pages_per_seq ",
            max_pages_per_seq,
            " is outside 1..",
            _FA_PAGED_MAX_LUT_PAGES_PER_SEQ,
        )
    var live_blocks = min(
        ceildiv(selection_width, GLM53_MLA_PAGE), max_pages_per_seq
    )
    var unit = sparse_decode_cores_per_unit(
        total_rows, 1, live_blocks, num_cores, True
    )
    comptime for e in range(log2_floor(num_cores) + 1):
        comptime g = 1 << e
        if unit == g:
            # All cores on one unit is the kernel's default distribution (0).
            comptime unit_cores = 0 if g == num_cores else g
            comptime if (
                selection_width == GLM53_MLA_SELECTION_WIDTH
                and rope_dim == 0
                and lazy_rescale_threshold == GLM53_MLA_LAZY_RESCALE
            ):
                comptime kernel = _mla_sparse_hmx_entry[
                    num_cores=num_cores,
                    num_heads=num_heads,
                    unit_cores=unit_cores,
                ]
                var compiled = ctx.compile_function[kernel]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(
                            fa_ragged_paged_thread_mask[n_kv_heads=1]()
                        ),
                    ),
                    compiled,
                    q,
                    kv_blocks,
                    output,
                    row_offsets,
                    cache_lengths,
                    lookup_table,
                    max_pages_per_seq,
                    num_layers,
                    layer_idx,
                    batch,
                    scale,
                    selection,
                )
            else:
                comptime kernel = _mla_sparse_width_entry[
                    num_cores=num_cores,
                    num_heads=num_heads,
                    unit_cores=unit_cores,
                    rope_dim=rope_dim,
                    width=selection_width,
                    lazy_rescale_threshold=lazy_rescale_threshold,
                ]
                var compiled = ctx.compile_function[kernel]()
                ctx.enqueue_function(
                    NPUExecutionConfiguration(
                        num_cores=num_cores,
                        core_thread_mask=UInt32(
                            fa_ragged_paged_thread_mask[n_kv_heads=1]()
                        ),
                    ),
                    compiled,
                    q,
                    kv_blocks,
                    output,
                    row_offsets,
                    cache_lengths,
                    lookup_table,
                    max_pages_per_seq,
                    num_layers,
                    layer_idx,
                    batch,
                    scale,
                    selection,
                )
            return


# ===----------------------------------------------------------------------=== #
# Registrations.
# ===----------------------------------------------------------------------=== #


@extensibility.register("attention.glm53.mla.store_latent", DRAGONFLY)
struct Glm53MlaStoreLatent:
    """RMS-normalizes the new tokens' latents and writes them to the cache.

    Values: `kv [T, 512]` fp16 (the `kv_a_proj_with_mqa` output),
    `gamma [512]` fp16 (`kv_a_layernorm.weight`), `kv_blocks
    [blocks, 1, layers, PAGE, 1, 512]` fp16 (mutated), `input_row_offsets
    [B + 1]`, `cache_lengths [B]` (tokens before this step), `kv_lookup_table
    [B, pages]`, all uint32, then the `layer_idx` scalar. Parameter `epsilon`,
    1e-6 as the GPU passes it. No output.
    """

    @staticmethod
    def execute[
        epsilon: Float32 = 1e-6,
    ](
        kv: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert type_of(kv).dtype == .float16
        comptime assert type_of(gamma).dtype == .float16
        comptime assert type_of(kv_blocks).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime name = "attention.glm53.mla.store_latent"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var dim = Int(kv.shape()[1].value())
        var batch = Int(cache_lengths.shape()[0].value())
        if (
            Int(kv_blocks.shape()[1].value()) != 1
            or Int(kv_blocks.shape()[3].value()) != GLM53_MLA_PAGE
            or Int(kv_blocks.shape()[4].value()) != 1
            or Int(kv_blocks.shape()[5].value()) != dim
        ):
            raise Error(
                name, ": kv_blocks must be [blocks, 1, layers, 128, 1, dim]"
            )
        if Int(gamma.shape()[0].value()) != dim:
            raise Error(name, ": gamma must be [dim]")
        if dim % _F16_LANES != 0:
            raise Error(name, ": dim must be a multiple of ", _F16_LANES)
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(kv_lookup_table.shape()[0].value()) != batch:
            raise Error(name, ": kv_lookup_table must be [batch, pages]")
        var kv_ptr = (
            kv.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var gamma_ptr = (
            gamma.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_blocks_ptr = (
            kv_blocks.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_lookup_table_ptr = (
            kv_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        mla_store_latent(
            kv_ptr,
            gamma_ptr,
            kv_blocks_ptr,
            input_row_offsets_ptr,
            cache_lengths_ptr,
            kv_lookup_table_ptr,
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            Int(layer_idx),
            batch,
            Int(kv.shape()[0].value()),
            dim,
            epsilon,
            ctx,
        )


@extensibility.register("attention.glm53.mla.store_latent_rope", DRAGONFLY)
struct Glm53MlaStoreLatentRope:
    """`attention.glm53.mla.store_latent` for a latent row with a rope tail
    (Mistral Large 4's rope layers): `kv [T, 512 + rope_dim]` fp16, the
    leading 512 RMS-normalized as there and the tail rotated by interleaved
    RoPE at the token's position (`cache_lengths[b] + i`), stored to
    `kv_blocks [blocks, 1, layers, PAGE, 1, 512 + rope_dim]`. Values as
    `attention.glm53.mla.store_latent`, then `freqs [positions, rope_dim]`
    fp16 (`rope_dim / 2` interleaved cos/sin pairs a position) before the
    `layer_idx` scalar. Parameters `rope_dim` (64) and `epsilon`. No output.
    """

    @staticmethod
    def execute[
        rope_dim: Int,
        epsilon: Float32 = 1e-6,
    ](
        kv: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        freqs: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(kv), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert type_of(kv).dtype == .float16
        comptime assert type_of(gamma).dtype == .float16
        comptime assert type_of(kv_blocks).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(freqs).dtype == .float16
        comptime assert type_of(kv).rank == 2
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(freqs).rank == 2
        comptime assert rope_dim > 0 and rope_dim % 2 == 0
        comptime name = "attention.glm53.mla.store_latent_rope"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var width = Int(kv.shape()[1].value())
        var dim = width - rope_dim
        var batch = Int(cache_lengths.shape()[0].value())
        if (
            Int(kv_blocks.shape()[1].value()) != 1
            or Int(kv_blocks.shape()[3].value()) != GLM53_MLA_PAGE
            or Int(kv_blocks.shape()[4].value()) != 1
            or Int(kv_blocks.shape()[5].value()) != width
        ):
            raise Error(
                name,
                ": kv_blocks must be [blocks, 1, layers, 128, 1, ",
                width,
                "]",
            )
        if Int(gamma.shape()[0].value()) != dim:
            raise Error(name, ": gamma must be [kv width - rope_dim]")
        if dim % _F16_LANES != 0:
            raise Error(
                name, ": the latent width must be a multiple of ", _F16_LANES
            )
        if Int(freqs.shape()[1].value()) != rope_dim:
            raise Error(name, ": freqs must be [positions, rope_dim]")
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(kv_lookup_table.shape()[0].value()) != batch:
            raise Error(name, ": kv_lookup_table must be [batch, pages]")
        mla_store_latent_rope[rope_dim](
            kv.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_blocks.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            kv_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            Int(layer_idx),
            batch,
            Int(kv.shape()[0].value()),
            dim,
            epsilon,
            freqs.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            ctx,
        )


@extensibility.register("attention.glm53.mla.rope_q", DRAGONFLY)
struct Glm53MlaRopeQ:
    """The query's rope tail into the absorbed query (Mistral Large 4's rope
    layers): for each token and head, the last `rope_dim` channels of the
    `qk`-wide `q [T, H, qk]` row, rotated by interleaved RoPE at the token's
    position (`cache_lengths[b] + i`), go to the last `rope_dim` columns of
    its `q_latent [T, H, latent + rope_dim]` row (mutated; its leading
    `latent` columns, the absorbed query, are left as they are). Values: `q`,
    `q_latent`, `freqs [positions, rope_dim]` fp16, `input_row_offsets
    [B + 1]` and `cache_lengths [B]` uint32. Parameter `rope_dim` (64).
    """

    @staticmethod
    def execute[
        rope_dim: Int,
    ](
        q: Some[Input & Tensor],
        q_latent: Some[MutableInput & Tensor],
        freqs: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        cache_lengths: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(q_latent), TileTensorable)
        comptime assert conforms_to(type_of(freqs), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert type_of(q).dtype == .float16
        comptime assert type_of(q_latent).dtype == .float16
        comptime assert type_of(freqs).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(q).rank == 3
        comptime assert type_of(q_latent).rank == 3
        comptime assert type_of(freqs).rank == 2
        comptime assert rope_dim > 0 and rope_dim % 2 == 0
        comptime name = "attention.glm53.mla.rope_q"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        var tokens = Int(q.shape()[0].value())
        var heads = Int(q.shape()[1].value())
        var qk = Int(q.shape()[2].value())
        var latent = Int(q_latent.shape()[2].value()) - rope_dim
        if (
            Int(q_latent.shape()[0].value()) != tokens
            or Int(q_latent.shape()[1].value()) != heads
            or latent <= 0
            or qk < rope_dim
        ):
            raise Error(name, ": q_latent must be [T, H, latent + rope_dim]")
        if Int(freqs.shape()[1].value()) != rope_dim:
            raise Error(name, ": freqs must be [positions, rope_dim]")
        mla_rope_q[rope_dim](
            q.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            q_latent.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            freqs.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            tokens,
            heads,
            qk,
            latent,
            ctx,
        )


@extensibility.register("attention.glm53.mla.decode", DRAGONFLY)
struct Glm53MlaDecode:
    """Absorbed MLA attention over the paged latent cache, prefill and decode.

    Output `[T, H, 512]` fp16 (`out_lat`, before `w_uv`). Values: `q
    [T, H, 512]` fp16 (`q_nope @ w_uk`), `input_row_offsets [B + 1]`,
    `kv_blocks [blocks, 1, layers, PAGE, 1, 512]` fp16 (read only),
    `cache_lengths [B]` (tokens before this step), `kv_lookup_table
    [B, pages]`, all uint32, `max_prompt_length [1]` uint32 on the host, then
    the `layer_idx` scalar. Parameters: `num_heads` (H, comptime: it sizes the
    kernel) and `scale` (1/16 for GLM-5.3-Flash).
    """

    @staticmethod
    def execute[
        num_heads: Int,
        scale: Float32,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        max_prompt_length: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(max_prompt_length), TileTensorable)
        comptime assert type_of(output).dtype == .float16
        comptime assert type_of(q).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(kv_blocks).dtype == .float16
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(max_prompt_length).dtype == .uint32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(max_prompt_length).rank == 1
        comptime name = "attention.glm53.mla.decode"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime D = GLM53_MLA_LATENT_DIM
        var batch = Int(cache_lengths.shape()[0].value())
        if (
            Int(q.shape()[1].value()) != num_heads
            or Int(q.shape()[2].value()) != D
        ):
            raise Error(name, ": q must be [T, num_heads, 512]")
        comptime for i in range(3):
            if Int(output.shape()[i].value()) != Int(q.shape()[i].value()):
                raise Error(name, ": output must match q")
        if (
            Int(kv_blocks.shape()[1].value()) != 1
            or Int(kv_blocks.shape()[3].value()) != GLM53_MLA_PAGE
            or Int(kv_blocks.shape()[4].value()) != 1
            or Int(kv_blocks.shape()[5].value()) != D
        ):
            raise Error(
                name, ": kv_blocks must be [blocks, 1, layers, 128, 1, 512]"
            )
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(kv_lookup_table.shape()[0].value()) != batch:
            raise Error(name, ": kv_lookup_table must be [batch, pages]")
        var q_ptr = (
            q.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_blocks_ptr = (
            kv_blocks.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var output_ptr = (
            output.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_lookup_table_ptr = (
            kv_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var max_prompt_length_ptr = (
            max_prompt_length.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        mla_attention[num_heads](
            ctx,
            q_ptr,
            kv_blocks_ptr,
            output_ptr,
            input_row_offsets_ptr,
            cache_lengths_ptr,
            kv_lookup_table_ptr,
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            layer_idx,
            batch,
            Int(max_prompt_length_ptr.unsafe_load(0)),
            scale.cast[DType.float16](),
        )


@extensibility.register("attention.glm53.mla.sparse", DRAGONFLY)
struct Glm53MlaSparse:
    """Absorbed MLA attention over the keys the k-pooled indexer selects,
    prefill and decode.

    `attention.glm53.mla.decode` with the selection added and `max_prompt_length`
    dropped (every query row is its own unit, so no row count bounds a
    launch). Output `[T, H, 512]` fp16 (`out_lat`, before `w_uv`). Values: `q
    [T, H, R]` fp16, `input_row_offsets [B + 1]`, `kv_blocks [blocks, 1,
    layers, PAGE, 1, R]` fp16 (read only), `cache_lengths [B]` (tokens
    before this step), `kv_lookup_table [B, pages]`, all uint32, `selection
    [T, selection_width]` int32 (token positions local to each row's
    sequence, -1 unused), then the `layer_idx` scalar, with `R = 512 +
    rope_dim`. Parameters: `num_heads` and `scale`, as on the dense op;
    `selection_width`, 2051 for GLM's k-pooled selection or a token-level
    indexer's top-k; `rope_dim`, the rope tail of the key and query rows (the
    value is the leading 512); `lazy_rescale_threshold`, the attention's
    (`GLM53_MLA_LAZY_RESCALE`). Mistral Large 4: `selection_width` 2048,
    `rope_dim` 64 on its rope layers and 0 on its NoPE layers, scale 128^-0.5,
    `lazy_rescale_threshold` 2.0.
    """

    @staticmethod
    def execute[
        num_heads: Int,
        scale: Float32,
        selection_width: Int = GLM53_MLA_SELECTION_WIDTH,
        rope_dim: Int = 0,
        lazy_rescale_threshold: Float32 = GLM53_MLA_LAZY_RESCALE,
    ](
        output: Some[Output & Tensor],
        q: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        kv_blocks: Some[MutableInput & Tensor],
        cache_lengths: Some[Input & Tensor],
        kv_lookup_table: Some[Input & Tensor],
        selection: Some[Input & Tensor],
        layer_idx: UInt32,
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q), TileTensorable)
        comptime assert conforms_to(type_of(kv_blocks), TileTensorable)
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(cache_lengths), TileTensorable)
        comptime assert conforms_to(type_of(kv_lookup_table), TileTensorable)
        comptime assert conforms_to(type_of(selection), TileTensorable)
        comptime assert type_of(output).dtype == .float16
        comptime assert type_of(q).dtype == .float16
        comptime assert type_of(input_row_offsets).dtype == .uint32
        comptime assert type_of(kv_blocks).dtype == .float16
        comptime assert type_of(cache_lengths).dtype == .uint32
        comptime assert type_of(kv_lookup_table).dtype == .uint32
        comptime assert type_of(selection).dtype == .int32
        comptime assert type_of(output).rank == 3
        comptime assert type_of(q).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(kv_blocks).rank == 6
        comptime assert type_of(cache_lengths).rank == 1
        comptime assert type_of(kv_lookup_table).rank == 2
        comptime assert type_of(selection).rank == 2
        comptime name = "attention.glm53.mla.sparse"
        comptime if not ctx.target.is_accelerator():
            raise Error(
                name, ": unsupported target ", ctx.target.device_kind_label()
            )
        comptime D = GLM53_MLA_LATENT_DIM
        comptime R = D + rope_dim
        var batch = Int(cache_lengths.shape()[0].value())
        var total_rows = Int(q.shape()[0].value())
        if (
            Int(q.shape()[1].value()) != num_heads
            or Int(q.shape()[2].value()) != R
        ):
            raise Error(name, ": q must be [T, num_heads, ", R, "]")
        if (
            Int(output.shape()[0].value()) != total_rows
            or Int(output.shape()[1].value()) != num_heads
            or Int(output.shape()[2].value()) != D
        ):
            raise Error(name, ": output must be [T, num_heads, 512]")
        if (
            Int(kv_blocks.shape()[1].value()) != 1
            or Int(kv_blocks.shape()[3].value()) != GLM53_MLA_PAGE
            or Int(kv_blocks.shape()[4].value()) != 1
            or Int(kv_blocks.shape()[5].value()) != R
        ):
            raise Error(
                name, ": kv_blocks must be [blocks, 1, layers, 128, 1, ", R, "]"
            )
        if Int(input_row_offsets.shape()[0].value()) != batch + 1:
            raise Error(name, ": input_row_offsets must be [batch + 1]")
        if Int(kv_lookup_table.shape()[0].value()) != batch:
            raise Error(name, ": kv_lookup_table must be [batch, pages]")
        if (
            Int(selection.shape()[0].value()) != total_rows
            or Int(selection.shape()[1].value()) != selection_width
        ):
            raise Error(name, ": selection must be [T, ", selection_width, "]")
        var q_ptr = (
            q.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_blocks_ptr = (
            kv_blocks.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var output_ptr = (
            output.to_tile_tensor[.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var input_row_offsets_ptr = (
            input_row_offsets.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var cache_lengths_ptr = (
            cache_lengths.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var kv_lookup_table_ptr = (
            kv_lookup_table.to_tile_tensor[.uint32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var selection_ptr = (
            selection.to_tile_tensor[.int32]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        mla_sparse_attention[
            num_heads,
            selection_width=selection_width,
            rope_dim=rope_dim,
            lazy_rescale_threshold=lazy_rescale_threshold,
        ](
            ctx,
            q_ptr,
            kv_blocks_ptr,
            output_ptr,
            input_row_offsets_ptr,
            cache_lengths_ptr,
            kv_lookup_table_ptr,
            selection_ptr,
            Int(kv_lookup_table.shape()[1].value()),
            Int(kv_blocks.shape()[2].value()),
            layer_idx,
            batch,
            total_rows,
            scale.cast[DType.float16](),
        )
