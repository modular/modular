# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Decode context parallelism slice test for the sparse MLA decode.

Under decode context parallelism each rank attends over the selected rows it
owns, compacted to the front of each token's index row with a per-token valid
length (`topk_lengths` under `skip_masked_tiles`), and returns the attention LSE in
base 2 (`lse_out`) so the ranks can be merged.

Each case builds a random paged latent cache and a full selection of `topk`
distinct cached positions per query token. The reference is the group of one:
one rank over the whole cache, run the same launch configuration. Then, for a
group of `dcp` ranks at
`interleave` consecutive positions per rank, every rank builds a cache holding
only the positions `ContextParallelLayout` gives it, at that rank's local
slots, with every other row poisoned; compacts its share of each token's
selection (its owned rows moved to the front of the index row, the tail
holding `-1`); runs the backend's graph decode branch; and the ranks merge on
the host:

    m = max_r lse_r;  w_r = 2^(lse_r - m);  O = sum_r w_r O_r / sum_r w_r

The merged O must match the reference output and the merged LSE the
reference's. A rank that owns none of a token's rows must return LSE `-inf`
and write zero output; `interleave=128` over a 200-key cache leaves ranks 2 to
7 holding no key at all, so every group shape exercises that. Each split runs
with the backend's default split-K, with split-K sized from a tight
`split_len_bound`, and, where a case asks for it, with a caller-chosen
partition count as well.

Every case runs the backend under test: gfx950 reaches the graph's AMD sparse
arm, whose in-place and gather sub-arms each write `lse_out` for S=1 rows,
SM10x the `.cp` op's own kernels. `AMDMLA.decode_dispatch` refuses `sparse`
and `skip_masked_tiles`, so the AMD sparse path is the graph branch and not
the bare decode entry.

Covers an FP8 latent cache with FP8 weights and a BF16 one with BF16 weights
(`latent_output`), at 24 heads per rank and at DCP8's 96 heads over
K3.1-Pro's 2048-wide selection.

`run_cp_case` is the SM100-only case: it runs the sparse decode over
ragged 1-3 token rows through `flare_mla_decoding` with `SM100MLA`, which the
AMD sparse arm does not reach (it treats every `q` row as its own S=1
sequence).

`run_fused_cp_store` runs the fused FP8 branch the `.cp` op calls with a
decode context-parallel group: each rank must store exactly the new tokens it
owns, at `local_slot(pos)` and with the bytes a group of one stores, leave the
rest of its cache untouched, and return a finite LSE (`-inf` for a token with
no keys).

`run_bf16_cp_store` checks the same store through the BF16 branch the
`attention.mla.graph.decode.paged.sparse{,.cp}` ops call,
`run_bf16_cp_owned_rows` that branch on compacted owned rows with per-token
lengths below the top-k and an empty token (LSE `-inf`, O zero), merged
against a group of one, and
`run_bf16_branch_modes` the BF16 `.cp` op's two other modes against its
default: `latent_output` returns the attention's 512-wide latent output,
which `w_uv` projects to the default output with the same LSE, and
`q_absorbed` takes a pre-absorbed query `[q_nope @ w_uk, q_rope]` and attends
as the default does.

`run_nvfp4_cp_store` and `run_nvfp4_cp_owned_rows` run the same BF16 branch
over a packed NVFP4 latent cache, as the `.sparse.nvfp4.cp` op does: 256 bytes
of e2m1 pairs and 64 FP8 rope bytes per row, one E4M3 scale per 16 latent
elements in a scale pool paged apart from the values (its own lookup table, a
permutation of the values'). Each index row is the
selected value rows, then their scale-pool rows, each half compacted the same
way, with a per-token length counting either half. The store must write each
owned new token's packed row and its scales at the rank's local slot, both
exactly as a group of one writes them at the token's position, and leave every
other value and scale byte as it was; the ranks' outputs over their compacted
owned rows must merge to a group of one's over the whole selection.
"""

from std.math import ceildiv, exp, exp2, gcd, log, log2
from std.random import randn, seed

from max.gpu import *
from max.gpu.host import DeviceBuffer, DeviceContext
from max.gpu.host.info import _is_sm10x_gpu
from internal_utils.fp8_utils import cast_saturating
from kv_cache.context_parallel import ContextParallelLayout
from kv_cache.types import KVCacheStaticParams, PagedKVCacheCollection
from nn.kv_cache import KVCollectionT
from layout import (
    ComptimeInt,
    Coord,
    Idx,
    RowMajorLayout,
    TileTensor,
    row_major,
)
from nn.attention.mha_mask import CausalMask
from nn.attention.mha_utils import MHAConfig, NonNullPointer
from nn.attention.gpu.mla import AMDMLA, SM100MLA, flare_mla_decoding
from nn.attention.gpu.mla_graph import (
    AMDMLAGraph,
    MLAGraphKernels,
    SM100MLAGraph,
    mla_decode_branch_bf16,
    mla_decode_branch_fp8,
)
from nn.attention.gpu.nvidia.sm100.mla_decode_dispatch import (
    MLADispatchScalarArgs,
    compute_mla_dispatch_scalars,
)
from kv_cache.mixed_step_split import (
    MIXED_STEP_SPLIT_SIZE,
    MixedSplit,
    read_mixed_split,
)
from std.testing import assert_almost_equal, assert_true
from std.memory import bitcast
from std.utils.numerics import isinf, isnan, min_or_neg_inf

comptime Q_DEPTH = 576  # 512 latent + 64 rope
comptime V_DEPTH = 512
comptime PAGE_SIZE = 128
comptime NUM_LAYERS = 1
comptime NUM_HEADS = 64
comptime SCALE = Float32(0.125)
comptime LOG2E = 1.4426950408889634


struct _Lcg:
    """A deterministic generator so a failing case reproduces."""

    var state: UInt64

    def __init__(out self, seed: UInt64):
        self.state = seed

    def next(mut self) -> UInt32:
        self.state = self.state * 6364136223846793005 + 1442695040888963407
        return UInt32(self.state >> 33)

    def unit(mut self) -> Float64:
        return Float64(self.next()) / 2147483648.0


def _coprime_multiplier(n: Int) -> Int:
    for m in [7, 11, 13, 17, 19, 23, 29, 31]:
        if gcd(m, n) == 1:
            return m
    return 1


def _phys_row(lut: List[Int], pages_per_batch: Int, b: Int, pos: Int) -> Int:
    """Returns the physical cache row of batch entry `b`'s position `pos`."""
    var page, off = divmod(pos, PAGE_SIZE)
    return lut[b * pages_per_batch + page] * PAGE_SIZE + off


def _owner(mut rng: _Lcg, token: Int, dcp: Int) -> Int:
    """Picks the rank that owns one selected row: skewed toward low ranks.

    The first token never picks rank `dcp - 1`, so that shard is empty.
    """
    var u = rng.unit()
    var ranks = dcp - 1 if token == 0 else dcp
    return min(Int(Float64(ranks) * u * u), ranks - 1)


def _mixed_record(
    seq_lens: List[Int], cache_len: Int
) -> Array[UInt32, MIXED_STEP_SPLIT_SIZE]:
    """The record for a decode row ahead of one wide prefill row."""
    var record = Array[UInt32, MIXED_STEP_SPLIT_SIZE](fill=0)
    record[0] = UInt32(1)
    record[1] = UInt32(seq_lens[0])
    record[2] = UInt32(seq_lens[0])
    record[3] = UInt32(cache_len + seq_lens[0])
    record[4] = UInt32(seq_lens[1])
    record[5] = UInt32(cache_len + seq_lens[1])
    record[6] = UInt32(cache_len + seq_lens[1])
    return record^


def _mixed_split(
    ctx: DeviceContext,
    seq_lens: List[Int],
    cache_len: Int,
) raises -> MixedSplit:
    """The split `read_mixed_split` returns for `_mixed_record`'s batch."""
    var record = _mixed_record(seq_lens, cache_len)
    var record_host = ctx.enqueue_create_host_buffer[DType.uint32](
        MIXED_STEP_SPLIT_SIZE
    )
    for i in range(MIXED_STEP_SPLIT_SIZE):
        record_host[i] = record[i]
    var q_max = 0
    var total = 0
    for s in seq_lens:
        q_max = max(q_max, s)
        total += s
    var split = read_mixed_split(
        TileTensor(
            record_host.unsafe_ptr(), row_major(Idx[MIXED_STEP_SPLIT_SIZE])
        ),
        len(seq_lens),
        total,
        q_max,
        cache_len + q_max,
    )
    if not split:
        raise Error("the test record must split")
    return split.value()


def _cp_scalar_args[
    num_heads: Int, is_fp8_kv: Bool
](
    ctx: DeviceContext,
    seq_lens: List[Int],
    cache_len: Int,
    decode_rows: Int = 1,
) raises -> Tuple[
    TileTensor[DType.int64, RowMajorLayout[ComptimeInt[6]], MutAnyOrigin],
    DeviceBuffer[DType.int64],
]:
    """The six-wide dispatch buffer the `.cp` op receives: the batch's
    triple, then the decode view's (`decode_rows` 0 fills the batch's)."""
    var q_max = 0
    for s in seq_lens:
        q_max = max(q_max, s)
    comptime sm_count = ctx.default_device_info.sm_count
    var batch_scalars = compute_mla_dispatch_scalars[
        num_heads=num_heads, is_fp8_kv=is_fp8_kv, half_sms=sm_count // 2
    ](len(seq_lens), cache_len, q_max, sm_count)
    var host = ctx.enqueue_create_host_buffer[DType.int64](6)
    host[0] = Int64(batch_scalars[0])
    host[1] = Int64(batch_scalars[1])
    host[2] = Int64(batch_scalars[2])
    if decode_rows > 0:
        var decode_scalars = compute_mla_dispatch_scalars[
            num_heads=num_heads, is_fp8_kv=is_fp8_kv, half_sms=sm_count // 2
        ](decode_rows, cache_len, seq_lens[0], sm_count)
        host[3] = Int64(decode_scalars[0])
        host[4] = Int64(decode_scalars[1])
        host[5] = Int64(decode_scalars[2])
    var dev = ctx.enqueue_create_buffer[DType.int64](6)
    ctx.enqueue_copy(dev, host)
    return (
        TileTensor(
            rebind[MutPointer[Int64, MutAnyOrigin]](dev.unsafe_ptr()),
            row_major(Idx[6]),
        ),
        dev^,
    )


def run_cp_case[
    q_type: DType, kv_type: DType
](
    name: StringLiteral,
    ctx: DeviceContext,
    seq_lens: List[Int],
    cache_len: Int,
    topk: Int,
) raises:
    comptime out_type = DType.bfloat16
    var batch_size = len(seq_lens)
    var q_max_seq_len = 0
    var total_tokens = 0
    for s in seq_lens:
        q_max_seq_len = max(q_max_seq_len, s)
        total_tokens += s
    print(
        t"case {name}: q={q_type} kv={kv_type} batch={batch_size}"
        t" tokens={total_tokens} cache_len={cache_len} topk={topk}"
    )

    # ---------------------------------------------------------------------
    # Paged cache with a shuffled page table.
    # ---------------------------------------------------------------------
    comptime kv_params = KVCacheStaticParams(
        num_heads=1, head_size=Q_DEPTH, is_mla=True
    )
    var max_keys = cache_len + q_max_seq_len
    var pages_per_batch = ceildiv(max_keys, PAGE_SIZE)
    var total_pages = batch_size * pages_per_batch
    var page_elems = PAGE_SIZE * Q_DEPTH
    var block_elems = total_pages * page_elems

    var lut_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size * pages_per_batch
    )
    var mult_p = _coprime_multiplier(pages_per_batch)
    for b in range(batch_size):
        for p in range(pages_per_batch):
            lut_host[b * pages_per_batch + p] = UInt32(
                b * pages_per_batch + (p * mult_p + 1) % pages_per_batch
            )

    var lut = List[Int](length=batch_size * pages_per_batch, fill=0)
    for i in range(batch_size * pages_per_batch):
        lut[i] = Int(lut_host[i])

    var blocks_host = ctx.enqueue_create_host_buffer[kv_type](block_elems)
    var k_src = ctx.enqueue_create_host_buffer[DType.bfloat16](block_elems)
    randn(k_src.as_span(), mean=0.0, standard_deviation=0.5)
    # The reference reads back the cache's own (possibly FP8) values.
    var k_ref = List[Float32](length=block_elems, fill=0)
    for i in range(block_elems):
        blocks_host[i] = k_src[i].cast[kv_type]()
        k_ref[i] = blocks_host[i].cast[DType.float32]()

    var q_elems = total_tokens * NUM_HEADS * Q_DEPTH
    var q_src = ctx.enqueue_create_host_buffer[DType.bfloat16](q_elems)
    randn(q_src.as_span(), mean=0.0, standard_deviation=0.5)
    var q_host = ctx.enqueue_create_host_buffer[q_type](q_elems)
    var q_ref = List[Float32](length=q_elems, fill=0)
    for i in range(q_elems):
        q_host[i] = q_src[i].cast[q_type]()
        q_ref[i] = q_host[i].cast[DType.float32]()

    var row_offsets_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size + 1
    )
    var cache_lengths_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size
    )
    var token_batch = List[Int](length=total_tokens, fill=0)
    var token_local = List[Int](length=total_tokens, fill=0)
    row_offsets_host[0] = 0
    for b in range(batch_size):
        cache_lengths_host[b] = UInt32(cache_len)
        var start = Int(row_offsets_host[b])
        for s in range(seq_lens[b]):
            token_batch[start + s] = b
            token_local[start + s] = s
        row_offsets_host[b + 1] = UInt32(start + seq_lens[b])

    # ---------------------------------------------------------------------
    # Full selection: `topk` distinct causally visible positions per token,
    # in a scrambled order (the kernel never relies on order).
    # ---------------------------------------------------------------------
    var sel = List[Int](length=total_tokens * topk, fill=0)
    for t in range(total_tokens):
        var visible = cache_len + token_local[t] + 1
        if topk > visible:
            raise Error("topk must not exceed the visible keys")
        var m = _coprime_multiplier(visible)
        for i in range(topk):
            sel[t * topk + i] = (i * m + 3 * t + 1) % visible

    # Host LSE of the full selection, base 2, in float64.
    var lse_ref = List[Float64](length=total_tokens * NUM_HEADS, fill=0)
    var scores = List[Float64](length=topk, fill=0)
    for t in range(total_tokens):
        var b = token_batch[t]
        for h in range(NUM_HEADS):
            var q_base = (t * NUM_HEADS + h) * Q_DEPTH
            var mx = Float64(-1e300)
            for i in range(topk):
                var k_base = (
                    _phys_row(lut, pages_per_batch, b, sel[t * topk + i])
                    * Q_DEPTH
                )
                var dot = Float32(0)
                for d in range(Q_DEPTH):
                    dot += q_ref[q_base + d] * k_ref[k_base + d]
                scores[i] = Float64(dot) * Float64(SCALE)
                mx = max(mx, scores[i])
            var acc = Float64(0)
            for i in range(topk):
                acc += exp(scores[i] - mx)
            lse_ref[t * NUM_HEADS + h] = (mx + log(acc)) * LOG2E

    # ---------------------------------------------------------------------
    # Device buffers.
    # ---------------------------------------------------------------------
    var blocks_dev = ctx.enqueue_create_buffer[kv_type](block_elems)
    ctx.enqueue_copy(blocks_dev, blocks_host)
    var lut_dev = ctx.enqueue_create_buffer[DType.uint32](
        batch_size * pages_per_batch
    )
    ctx.enqueue_copy(lut_dev, lut_host)
    var cache_lengths_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    ctx.enqueue_copy(cache_lengths_dev, cache_lengths_host)
    var row_offsets_dev = ctx.enqueue_create_buffer[DType.uint32](
        batch_size + 1
    )
    ctx.enqueue_copy(row_offsets_dev, row_offsets_host)
    var q_dev = ctx.enqueue_create_buffer[q_type](q_elems)
    ctx.enqueue_copy(q_dev, q_host)

    comptime Collection = PagedKVCacheCollection[
        kv_type,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](
            TileTensor(
                blocks_dev,
                row_major(
                    Int64(total_pages),
                    Idx[1],
                    Int64(NUM_LAYERS),
                    Idx[PAGE_SIZE],
                    Idx[1],
                    Idx[Q_DEPTH],
                ),
            ).as_unsafe_any_origin()
        ),
        TileTensor(cache_lengths_dev, row_major(Int64(batch_size)))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(
            lut_dev, row_major(Int64(batch_size), Int64(pages_per_batch))
        )
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(q_max_seq_len),
        UInt32(cache_len),
    )
    var kv_cache = kv_collection.get_key_cache(0)
    var row_offsets_tt = TileTensor(row_offsets_dev, row_major(batch_size + 1))
    var q_tt = TileTensor(
        q_dev, row_major(total_tokens, Idx[NUM_HEADS], Idx[Q_DEPTH])
    )
    var mla_args = MLADispatchScalarArgs[
        num_heads=NUM_HEADS,
        is_fp8_kv=(kv_type == DType.float8_e4m3fn),
    ](batch_size, cache_len, q_max_seq_len, ctx)

    var out_elems = total_tokens * NUM_HEADS * V_DEPTH
    var lse_elems = total_tokens * NUM_HEADS

    # ---------------------------------------------------------------------
    # Reference: the existing sparse decode over the full selection.
    # ---------------------------------------------------------------------
    var idx_full_host = ctx.enqueue_create_host_buffer[DType.int32](
        total_tokens * topk
    )
    for t in range(total_tokens):
        for i in range(topk):
            idx_full_host[t * topk + i] = Int32(
                _phys_row(
                    lut, pages_per_batch, token_batch[t], sel[t * topk + i]
                )
            )
    var idx_full_dev = ctx.enqueue_create_buffer[DType.int32](
        total_tokens * topk
    )
    ctx.enqueue_copy(idx_full_dev, idx_full_host)
    var out_ref_dev = ctx.enqueue_create_buffer[out_type](out_elems)
    flare_mla_decoding[
        rank=3,
        config=MHAConfig[q_type](NUM_HEADS, Q_DEPTH),
        ragged=True,
        sparse=True,
        kernels=SM100MLA,
    ](
        TileTensor(
            out_ref_dev, row_major(total_tokens, Idx[NUM_HEADS], Idx[V_DEPTH])
        ),
        q_tt,
        kv_cache,
        CausalMask(),
        row_offsets_tt,
        SCALE,
        ctx,
        mla_args.gpu_tile_tensor(),
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
            idx_full_dev.unsafe_ptr()
        ),
        indices_stride=topk,
    )
    var out_ref = ctx.enqueue_create_host_buffer[out_type](out_elems)
    ctx.enqueue_copy(out_ref, out_ref_dev)
    ctx.synchronize()

    # Rank buffers, reused across every split.
    var idx_rank_host = ctx.enqueue_create_host_buffer[DType.int32](
        total_tokens * topk
    )
    var len_rank_host = ctx.enqueue_create_host_buffer[DType.int32](
        total_tokens
    )
    var idx_rank_dev = ctx.enqueue_create_buffer[DType.int32](
        total_tokens * topk
    )
    var len_rank_dev = ctx.enqueue_create_buffer[DType.int32](total_tokens)
    var out_rank_dev = ctx.enqueue_create_buffer[out_type](out_elems)
    var lse_rank_dev = ctx.enqueue_create_buffer[DType.float32](lse_elems)
    var out_rank = ctx.enqueue_create_host_buffer[out_type](out_elems)
    var lse_rank = ctx.enqueue_create_host_buffer[DType.float32](lse_elems)

    var rng = _Lcg(UInt64(topk * 131 + cache_len))
    var owner = List[Int](length=total_tokens * topk, fill=0)
    var merged_o = List[Float64](length=out_elems, fill=0)
    var merged_m = List[Float64](length=lse_elems, fill=0)
    var merged_w = List[Float64](length=lse_elems, fill=0)

    for dcp in [1, 2, 4, 8]:
        for t in range(total_tokens):
            for i in range(topk):
                owner[t * topk + i] = 0 if dcp == 1 else _owner(rng, t, dcp)
        var bound = ceildiv(topk, dcp) + 16
        # (num_partitions, split_len_bound): unsplit, split-K, heuristic.
        for mode in range(3):
            var num_partitions = 1 if mode == 0 else (4 if mode == 1 else 0)
            var split_len_bound = bound if mode == 2 else 0
            for i in range(lse_elems):
                merged_m[i] = Float64(-1e300)
                merged_w[i] = 0
            for i in range(out_elems):
                merged_o[i] = 0
            var empty_shards = 0
            for r in range(dcp):
                # Compact this rank's rows; pad with -1 or rows it must not
                # read (another rank's).
                for t in range(total_tokens):
                    var n = 0
                    for i in range(topk):
                        if owner[t * topk + i] == r:
                            idx_rank_host[t * topk + n] = idx_full_host[
                                t * topk + i
                            ]
                            n += 1
                    len_rank_host[t] = Int32(n)
                    for j in range(n, topk):
                        idx_rank_host[t * topk + j] = (
                            Int32(-1) if j % 2
                            == 0 else idx_full_host[t * topk + (j * 5) % topk]
                        )
                ctx.enqueue_copy(idx_rank_dev, idx_rank_host)
                ctx.enqueue_copy(len_rank_dev, len_rank_host)
                # Garbage in O and the LSE, so a slot the kernel skips
                # shows up.
                ctx.enqueue_memset(out_rank_dev, Scalar[out_type](7.0))
                ctx.enqueue_memset(lse_rank_dev, Float32(123.0))
                var np_in = Optional[Int](
                    num_partitions
                ) if num_partitions > 0 else Optional[Int](None)
                flare_mla_decoding[
                    rank=3,
                    config=MHAConfig[q_type](NUM_HEADS, Q_DEPTH),
                    ragged=True,
                    sparse=True,
                    skip_masked_tiles=not ctx.target.is_amd_gpu(),
                    kernels=AMDMLA if ctx.target.is_amd_gpu() else SM100MLA,
                ](
                    TileTensor(
                        out_rank_dev,
                        row_major(total_tokens, Idx[NUM_HEADS], Idx[V_DEPTH]),
                    ),
                    q_tt,
                    kv_cache,
                    CausalMask(),
                    row_offsets_tt,
                    SCALE,
                    ctx,
                    mla_args.gpu_tile_tensor(),
                    d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](
                        idx_rank_dev.unsafe_ptr()
                    ),
                    indices_stride=topk,
                    topk_lengths=NonNullPointer[DType.int32](
                        len_rank_dev.unsafe_ptr()
                        .as_imm()
                        .as_unsafe_any_origin()
                    ),
                    num_partitions_in=np_in,
                    lse_out=NonNullPointer[DType.float32](lse_rank_dev),
                    split_len_bound=split_len_bound,
                )
                ctx.enqueue_copy(out_rank, out_rank_dev)
                ctx.enqueue_copy(lse_rank, lse_rank_dev)
                ctx.synchronize()

                for t in range(total_tokens):
                    for h in range(NUM_HEADS):
                        var lse = Float64(lse_rank[t * NUM_HEADS + h])
                        var o_base = (t * NUM_HEADS + h) * V_DEPTH
                        if len_rank_host[t] == 0:
                            # An empty shard: -inf LSE and zero O.
                            assert_true(
                                isinf(lse) and lse < 0,
                                String(t"empty shard LSE {lse}"),
                            )
                            for d in range(V_DEPTH):
                                assert_true(
                                    out_rank[o_base + d].cast[DType.float32]()
                                    == 0,
                                    "empty shard O is not zero",
                                )
                            if h == 0:
                                empty_shards += 1
                            continue
                        assert_true(not isnan(lse) and not isinf(lse))
                        # Online base-2 merge of this rank into the running
                        # (max, weight, weighted O).
                        var i = t * NUM_HEADS + h
                        var m_new = max(merged_m[i], lse)
                        var c_old = exp2(merged_m[i] - m_new)
                        var c_new = exp2(lse - m_new)
                        merged_w[i] = merged_w[i] * c_old + c_new
                        for d in range(V_DEPTH):
                            merged_o[o_base + d] = merged_o[
                                o_base + d
                            ] * c_old + c_new * Float64(
                                out_rank[o_base + d].cast[DType.float32]()
                            )
                        merged_m[i] = m_new

            if dcp > 1:
                assert_true(empty_shards > 0, "the split has no empty shard")
            var max_o_err = Float64(0)
            var max_lse_err = Float64(0)
            for i in range(lse_elems):
                var lse = merged_m[i] + log2(merged_w[i])
                max_lse_err = max(max_lse_err, abs(lse - lse_ref[i]))
                assert_almost_equal(lse, lse_ref[i], atol=1e-4, rtol=0)
                for d in range(V_DEPTH):
                    var got = merged_o[i * V_DEPTH + d] / merged_w[i]
                    var want = Float64(
                        out_ref[i * V_DEPTH + d].cast[DType.float32]()
                    )
                    max_o_err = max(max_o_err, abs(got - want))
                    assert_almost_equal(got, want, atol=5e-2, rtol=1e-2)
            print(
                t"  dcp={dcp} np={num_partitions} bound={split_len_bound}"
                t" empty_shards={empty_shards} max_o_err={max_o_err}"
                t" max_lse_err={max_lse_err}"
            )

    _ = blocks_dev^
    _ = lut_dev^
    _ = cache_lengths_dev^
    _ = row_offsets_dev^
    _ = q_dev^
    _ = idx_full_dev^
    _ = out_ref_dev^
    _ = idx_rank_dev^
    _ = len_rank_dev^
    _ = out_rank_dev^
    _ = lse_rank_dev^
    _ = mla_args^


# ===-----------------------------------------------------------------------===#
# The fused `.cp` branch: CP latent store + per-token lengths + LSE output.
# ===-----------------------------------------------------------------------===#

comptime F_HEADS = 8
comptime F_NOPE = 128
comptime F_Q_DEPTH = F_NOPE + 64
comptime F_M_GRAN = 1
comptime F_N_GRAN = 128
comptime F_K_GRAN = 128


# ===-----------------------------------------------------------------------===#
# The merge property: one cache split across a decode context-parallel group.
# ===-----------------------------------------------------------------------===#

comptime CP_ROPE = 64
comptime CP_NOPE = Q_DEPTH - CP_ROPE
comptime CP_GRAN = 128
comptime CP_SN = V_DEPTH // CP_GRAN  # `w_uk`/`w_uv` N-direction scale blocks
comptime CP_SK = CP_NOPE // CP_GRAN  # `w_uk` K-direction scale blocks
comptime CP_VK = V_DEPTH // CP_GRAN  # `w_uv` K-direction scale blocks


def _cp_cast[dt: DType](x: Float32) -> Scalar[dt]:
    """Casts a host value into a cache or weight element type."""
    return cast_saturating[dt](x)


def _cp_weight_dev[
    dt: DType
](ctx: DeviceContext, elems: Int, step: Int) raises -> DeviceBuffer[dt]:
    """Builds a weight buffer of `elems` elements of the CP arms' pattern.

    `step` picks the pattern: `5` for `w_uk`, `3` for `w_uv`.
    """
    var host = ctx.enqueue_create_host_buffer[dt](elems)
    for i in range(elems):
        host[i] = _cp_cast[dt](Float32(Int(i * step & 63) - 32) * 0.015)
    var dev = ctx.enqueue_create_buffer[dt](elems)
    ctx.enqueue_copy(dev, host)
    return dev^


def _cp_arm_fp8[
    num_heads: Int,
    collection_t: KVCollectionT & Deinitable,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[.bfloat16, width],
    kernels: MLAGraphKernels,
    dcp: Int,
    il: Int,
](
    ctx: DeviceContext,
    kv_collection: collection_t,
    q: TileTensor[.bfloat16, address_space=.generic, ...],
    row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs: TileTensor[.float32, address_space=.generic, ...],
    gamma: TileTensor[.bfloat16, address_space=.generic, ...],
    scalar_args: TileTensor[.int64, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    indices: MutPointer[Int32, MutAnyOrigin],
    lengths: NonNullPointer[.int32],
    output: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    lse: NonNullPointer[.float32],
    topk: Int,
    num_partitions: Int,
    split_len_bound: Int,
    dcp_rank: Int,
) raises:
    """Runs one rank of a DCP group through the FP8 latent-cache arm.

    Its weights are built here rather than passed in: an FP8 cache arm and a
    BF16 one take differently typed weight tensors.
    """
    comptime w_uk_elems = num_heads * V_DEPTH * CP_NOPE
    comptime w_uv_elems = num_heads * V_DEPTH * V_DEPTH
    var w_uk_dev = _cp_weight_dev[.float8_e4m3fn](ctx, w_uk_elems, 5)
    var w_uv_dev = _cp_weight_dev[.float8_e4m3fn](ctx, w_uv_elems, 3)
    var w_uk_scale = ctx.enqueue_create_buffer[.float32](
        num_heads * CP_SN * CP_SK
    )
    w_uk_scale.enqueue_fill(Float32(0.0125))
    var w_uv_scale = ctx.enqueue_create_buffer[.float32](
        num_heads * CP_SN * CP_VK
    )
    w_uv_scale.enqueue_fill(Float32(0.0125))
    mla_decode_branch_fp8[
        dtype=.bfloat16,
        fp8_dtype=.float8_e4m3fn,
        fp8_scale_dtype=.float32,
        m_scale_granularity=1,
        n_scale_granularity=CP_GRAN,
        k_scale_granularity=CP_GRAN,
        mask_str="causal",
        sparse_mla=True,
        fp8_q=True,
        skip_masked_tiles=True,
        dcp_size=dcp,
        dcp_interleave=il,
        kernels=kernels,
    ](
        output,
        q,
        row_offsets,
        freqs,
        gamma,
        kv_collection,
        UInt32(0),
        SCALE,
        Float32(1e-6),
        TileTensor(
            w_uk_dev, row_major((Idx[num_heads], Idx[V_DEPTH], Idx[CP_NOPE]))
        ),
        TileTensor(
            w_uk_scale, row_major((Idx[num_heads], Idx[CP_SN], Idx[CP_SK]))
        ),
        TileTensor(
            w_uv_dev, row_major((Idx[num_heads], Idx[V_DEPTH], Idx[V_DEPTH]))
        ),
        TileTensor(
            w_uv_scale, row_major((Idx[num_heads], Idx[CP_SN], Idx[CP_VK]))
        ),
        scalar_args,
        kv_input_fn,
        ctx,
        indices,
        topk,
        lengths,
        num_partitions_in=(
            Optional[Int](num_partitions) if num_partitions
            > 0 else Optional[Int](None)
        ),
        lse_out=lse,
        split_len_bound=split_len_bound,
        dcp_rank=dcp_rank,
    )


def _cp_arm_bf16[
    num_heads: Int,
    collection_t: KVCollectionT & Deinitable,
    KVInputFnType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int](Coord[Int, Int]) -> SIMD[.bfloat16, width],
    kernels: MLAGraphKernels,
    dcp: Int,
    il: Int,
](
    ctx: DeviceContext,
    kv_collection: collection_t,
    q: TileTensor[.bfloat16, address_space=.generic, ...],
    row_offsets: TileTensor[.uint32, address_space=.generic, ...],
    freqs: TileTensor[.float32, address_space=.generic, ...],
    gamma: TileTensor[.bfloat16, address_space=.generic, ...],
    scalar_args: TileTensor[.int64, address_space=.generic, ...],
    kv_input_fn: KVInputFnType,
    indices: MutPointer[Int32, MutAnyOrigin],
    lengths: NonNullPointer[.int32],
    output: TileTensor[mut=True, .bfloat16, address_space=.generic, ...],
    lse: NonNullPointer[.float32],
    topk: Int,
    num_partitions: Int,
    split_len_bound: Int,
    dcp_rank: Int,
) raises:
    """Runs one rank of a DCP group through the BF16 latent-cache arm.

    `latent_output` returns the attention's own 512-wide output, so the merge
    compares attention values without a `w_uv` projection's quantization.
    """
    comptime w_uk_elems = num_heads * V_DEPTH * CP_NOPE
    comptime w_uv_elems = num_heads * V_DEPTH * V_DEPTH
    var w_uk_dev = _cp_weight_dev[.bfloat16](ctx, w_uk_elems, 5)
    var w_uv_dev = _cp_weight_dev[.bfloat16](ctx, w_uv_elems, 3)
    mla_decode_branch_bf16[
        mask_str="causal",
        sparse_mla=True,
        skip_masked_tiles=True,
        latent_output=True,
        dcp_size=dcp,
        dcp_interleave=il,
        kernels=kernels,
    ](
        output,
        q,
        row_offsets,
        freqs,
        gamma,
        kv_collection,
        UInt32(0),
        SCALE,
        Float32(1e-6),
        TileTensor(
            w_uk_dev, row_major((Idx[num_heads], Idx[V_DEPTH], Idx[CP_NOPE]))
        ),
        TileTensor(
            w_uv_dev, row_major((Idx[num_heads], Idx[V_DEPTH], Idx[V_DEPTH]))
        ),
        scalar_args,
        kv_input_fn,
        ctx,
        indices,
        topk,
        lengths,
        num_partitions_in=(
            Optional[Int](num_partitions) if num_partitions
            > 0 else Optional[Int](None)
        ),
        lse_out=lse,
        split_len_bound=split_len_bound,
        dcp_rank=dcp_rank,
    )


def _cp_phys_row(lut: List[Int], pages: Int, entry: Int, slot: Int) -> Int:
    """Returns the physical row of a rank-local slot; see `_phys_row`."""
    var page, off = divmod(slot, PAGE_SIZE)
    return lut[entry * pages + page] * PAGE_SIZE + off


def _cp_compare(
    mode: Int,
    merged_o: List[Float64],
    merged_m: List[Float64],
    merged_w: List[Float64],
    out_ref: List[Float32],
    lse_ref: List[Float32],
    total_tokens: Int,
    num_heads: Int,
    lse_atol: Float64,
) raises:
    """Merges nothing: compares an already-merged group to the ref.

    `merged_m`/`merged_w`/`merged_o` hold the online merge
    `m = max_r lse_r`, `w_r = 2^(lse_r - m)`, so the merged LSE is
    `m + log2(sum_r w_r)` and the merged output is `sum_r w_r O_r / sum_r w_r`.
    """
    # Every mode of a case has its own group-of-one reference, `mode *
    # <elems>` apart in the flat lists.
    var lse_base = mode * total_tokens * num_heads
    var out_base = lse_base * V_DEPTH
    for i in range(total_tokens * num_heads):
        var lse = merged_m[i] + log2(merged_w[i])
        # Lemma: the merge is exact in exact arithmetic, so the LSE error
        # is the shard's own LSE error (an FP32 store) only.
        assert_almost_equal(
            lse, Float64(lse_ref[lse_base + i]), atol=lse_atol, rtol=0
        )
    # Output: every value within the tolerance the SM100 op-level CP test
    # uses (atol 5e-2, rtol 1e-2); the output also carries the FP8 `w_uv`
    # projection's quantization, which two partitionings of the same rows
    # already differ by.
    for i in range(total_tokens * num_heads):
        for d in range(V_DEPTH):
            var got = merged_o[i * V_DEPTH + d] / merged_w[i]
            var want = Float64(out_ref[out_base + i * V_DEPTH + d])
            assert_almost_equal(
                got, want, atol=Float64(5e-2), rtol=Float64(1e-2)
            )


comptime CP_SPLITS = [1, 1, 2, 1, 8, 128]
"""Every (dcp, interleave) group shape `_cp_merge_case` can run, as flat
pairs; the group of one comes first, as the reference every split reproduces.
"""


comptime CP_SHAPE_IDS = [0, 2, 4]
"""`CP_SPLITS`' pair indices: the shapes `_cp_merge_case` dispatches on."""


def _cp_all_splits() -> List[Int]:
    """`CP_SPLITS` as the runtime list `_cp_merge_case`'s `splits` takes."""
    var arr = materialize[CP_SPLITS]()
    var splits = List[Int]()
    for pair in arr:
        splits.append(pair)
    return splits^


def _cp_merge_case[
    kv_type: DType,
    num_heads: Int,
    kernels: MLAGraphKernels,
](
    name: StringLiteral,
    ctx: DeviceContext,
    cache_lens: List[Int],
    topk: Int,
    splits: List[Int],
    modes: Int = 2,
) raises:
    """Checks that a DCP group's shards merge to the group of one they split.

    Each entry of `cache_lens` is one S=1 decode sequence, so a verify step is
    covered as S=1 rows whose global cache lengths differ. A shard holding
    none of a token's rows must return LSE `-inf` and write zero output.

    `modes` runs 0: the backend default, 1: split-K sized from the tight
    per-token bound (`split_len_bound`), 2: also a caller-chosen partition
    count (the in-place arm). Each mode is compared against its own group of
    one, because the modes run different kernels over the same rows.
    """
    comptime out_type = DType.bfloat16
    comptime cp_kv_params = KVCacheStaticParams(
        num_heads=1, head_size=Q_DEPTH, is_mla=True
    )
    comptime Collection = PagedKVCacheCollection[
        kv_type,
        cp_kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
    ]
    var entries = len(cache_lens)
    var total_tokens = entries
    var max_cache_len = 0
    for b in range(entries):
        max_cache_len = max(max_cache_len, cache_lens[b])
    for b in range(entries):
        if topk > cache_lens[b]:
            raise Error("topk must not exceed the smallest cached key count")
    var out_elems = total_tokens * num_heads * V_DEPTH
    var lse_elems = total_tokens * num_heads
    print(
        t"case {name}: kv={kv_type} heads={num_heads}"
        t" entries={entries} cache_len<={max_cache_len} topk={topk}"
    )

    # ---------------------------------------------------------------------
    # Latent values: one row per (entry, global position), read by every
    # rank's copy of the cache.
    # ---------------------------------------------------------------------
    var k_src = ctx.enqueue_create_host_buffer[.bfloat16](
        entries * max_cache_len * Q_DEPTH
    )
    randn(k_src.as_span(), mean=0.0, standard_deviation=0.5)

    var q_elems = total_tokens * num_heads * Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[.bfloat16](q_elems)
    randn(q_host.as_span(), mean=0.0, standard_deviation=0.5)
    var q_dev = ctx.enqueue_create_buffer[.bfloat16](q_elems)
    ctx.enqueue_copy(q_dev, q_host)
    var q_tt = TileTensor(
        q_dev, row_major(total_tokens, Idx[num_heads], Idx[Q_DEPTH])
    )

    # The new token of each entry, and the prologue's host inputs.
    var kv_in_host = ctx.enqueue_create_host_buffer[.bfloat16](
        total_tokens * Q_DEPTH
    )
    randn(kv_in_host.as_span(), mean=0.0, standard_deviation=0.5)
    var kv_in_dev = ctx.enqueue_create_buffer[.bfloat16](total_tokens * Q_DEPTH)
    ctx.enqueue_copy(kv_in_dev, kv_in_host)
    var kv_in_tt = TileTensor(kv_in_dev, row_major(total_tokens, Idx[Q_DEPTH]))

    @inline(.always)
    def kv_input_fn[
        width: Int
    ](coords: Coord[Int, Int]) {var kv_in_tt} -> SIMD[.bfloat16, width]:
        comptime assert type_of(kv_in_tt).flat_rank == 2
        return kv_in_tt.load[width=width](coords)

    var freqs_host = ctx.enqueue_create_host_buffer[.float32](
        (max_cache_len + 1) * CP_ROPE
    )
    for i in range((max_cache_len + 1) * CP_ROPE):
        freqs_host[i] = Float32(Float64((i * 37) % 101) * 0.0025)
    var freqs_dev = ctx.enqueue_create_buffer[.float32](
        (max_cache_len + 1) * CP_ROPE
    )
    ctx.enqueue_copy(freqs_dev, freqs_host)
    var freqs_tt = TileTensor(
        freqs_dev, row_major(max_cache_len + 1, Idx[CP_ROPE])
    )
    var gamma_dev = ctx.enqueue_create_buffer[.bfloat16](CP_NOPE)
    gamma_dev.enqueue_fill(BFloat16(1.0))
    var gamma_tt = TileTensor(gamma_dev, row_major(Idx[CP_NOPE]))
    var row_offsets_host = ctx.enqueue_create_host_buffer[.uint32](entries + 1)
    for b in range(entries + 1):
        row_offsets_host[b] = UInt32(b)
    var row_offsets_dev = ctx.enqueue_create_buffer[.uint32](entries + 1)
    ctx.enqueue_copy(row_offsets_dev, row_offsets_host)
    var row_offsets_tt = TileTensor(row_offsets_dev, row_major(entries + 1))
    var cache_lengths_host = ctx.enqueue_create_host_buffer[.uint32](entries)
    for b in range(entries):
        cache_lengths_host[b] = UInt32(cache_lens[b])
    var scalar_args = MLADispatchScalarArgs[
        num_heads=num_heads,
        is_fp8_kv=(kv_type == .float8_e4m3fn),
    ](entries, max_cache_len, 1, ctx)

    # Per-launch buffers, reused by every rank of every split.
    var out_dev = ctx.enqueue_create_buffer[out_type](out_elems)
    var out_tt = TileTensor(
        out_dev, row_major(total_tokens, Idx[num_heads], Idx[V_DEPTH])
    )
    var lse_dev = ctx.enqueue_create_buffer[.float32](lse_elems)
    var idx_host = ctx.enqueue_create_host_buffer[.int32](total_tokens * topk)
    var len_host = ctx.enqueue_create_host_buffer[.int32](total_tokens)
    var idx_dev = ctx.enqueue_create_buffer[.int32](total_tokens * topk)
    var len_dev = ctx.enqueue_create_buffer[.int32](total_tokens)
    var out_host = ctx.enqueue_create_host_buffer[out_type](out_elems)
    var lse_host = ctx.enqueue_create_host_buffer[.float32](lse_elems)

    # The reference and the merge accumulators. Each launch mode gets its own
    # group-of-one reference (flat, `mode * <elems>` apart), because the
    # modes pick different kernels whose outputs differ at FP8 rounding.
    var out_ref = List[Float32](length=modes * out_elems, fill=0)
    var lse_ref = List[Float32](length=modes * lse_elems, fill=0)
    var have_ref = List[Bool](length=modes, fill=False)
    var merged_o = List[Float64](length=out_elems, fill=0)
    var merged_m = List[Float64](length=lse_elems, fill=0)
    var merged_w = List[Float64](length=lse_elems, fill=0)

    # The full selection: `topk` distinct cached positions per token, in a
    # scrambled order (the kernel never relies on order).
    var sel = List[Int](length=total_tokens * topk, fill=0)
    for t in range(total_tokens):
        var m = _coprime_multiplier(cache_lens[t])
        for i in range(topk):
            sel[t * topk + i] = (i * m + 3 * t + 1) % cache_lens[t]

    var all_shapes = _cp_all_splits()
    for s in range(0, len(splits), 2):
        var want_dcp = splits[s]
        var want_il = splits[s + 1]
        # `ContextParallelLayout`'s group shape is comptime, and so are the
        # store kernel's `dcp_size`/`dcp_interleave`; pick this split's shape
        # here so one body serves every split. A shape the comptime table does
        # not carry would run nothing and pass, so refuse it, and count the
        # dispatches so a table entry outside `CP_SHAPE_IDS` cannot make a
        # split vacuous either.
        var shape_known = False
        for k in range(0, len(all_shapes), 2):
            if want_dcp == all_shapes[k] and want_il == all_shapes[k + 1]:
                shape_known = True
        assert_true(
            shape_known,
            String(
                t"dcp={want_dcp} interleave={want_il} is not one of the group"
                t" shapes, so nothing would run"
            ),
        )
        var dispatched = 0
        comptime for s_c in CP_SHAPE_IDS:
            comptime dcp = CP_SPLITS[s_c]
            comptime il = CP_SPLITS[s_c + 1]
            if want_dcp == dcp and want_il == il:
                dispatched += 1
                comptime layout_static = ContextParallelLayout[
                    size=dcp, interleave=il
                ]
                var local_rows = layout_static.max_local_len(max_cache_len) + 1
                var pages = ceildiv(local_rows, PAGE_SIZE)
                # The cache is a whole number of pages: the blocks tensor
                # below declares `pages * PAGE_SIZE` slots per entry, so the
                # buffer must cover them or the last entry's rows land
                # outside it (index rows point at `page * PAGE_SIZE + slot`).
                var slots_per_entry = pages * PAGE_SIZE
                for mode in range(modes):
                    for i in range(lse_elems):
                        merged_m[i] = Float64(-1e300)
                        merged_w[i] = 0
                    for i in range(out_elems):
                        merged_o[i] = 0
                    var bound = 0
                    for r in range(dcp):
                        # ---- this rank's cache: its owned positions ----
                        var layout = layout_static(r)
                        var blocks_host = ctx.enqueue_create_host_buffer[
                            kv_type
                        ](entries * slots_per_entry * Q_DEPTH)
                        var lut_host = ctx.enqueue_create_host_buffer[.uint32](
                            entries * pages
                        )
                        var mult_p = _coprime_multiplier(pages)
                        for b in range(entries):
                            for p in range(pages):
                                lut_host[b * pages + p] = UInt32(
                                    b * pages + (p * mult_p + 1 + r) % pages
                                )
                        var lut = List[Int](length=entries * pages, fill=0)
                        for i in range(entries * pages):
                            lut[i] = Int(lut_host[i])
                        for b in range(entries):
                            var owned = layout.local_len(cache_lens[b])
                            for slot in range(slots_per_entry):
                                var dst = (
                                    _cp_phys_row(lut, pages, b, slot) * Q_DEPTH
                                )
                                if slot < owned:
                                    var src = (
                                        b * max_cache_len
                                        + layout.global_pos(slot)
                                    ) * Q_DEPTH
                                    for d in range(Q_DEPTH):
                                        blocks_host[dst + d] = _cp_cast[
                                            kv_type
                                        ](k_src[src + d].cast[.float32]())
                                else:
                                    # A slot no position owns: a wrong row
                                    # read lands far outside tolerance.
                                    for d in range(Q_DEPTH):
                                        blocks_host[dst + d] = _cp_cast[
                                            kv_type
                                        ](Float32(0.75))
                        var blocks_dev = ctx.enqueue_create_buffer[kv_type](
                            entries * slots_per_entry * Q_DEPTH
                        )
                        ctx.enqueue_copy(blocks_dev, blocks_host)
                        var lut_dev = ctx.enqueue_create_buffer[.uint32](
                            entries * pages
                        )
                        ctx.enqueue_copy(lut_dev, lut_host)
                        var cache_lengths_dev = ctx.enqueue_create_buffer[
                            .uint32
                        ](entries)
                        ctx.enqueue_copy(cache_lengths_dev, cache_lengths_host)
                        var kv_collection = Collection(
                            rebind[Collection.blocks_tt_type](
                                TileTensor(
                                    blocks_dev,
                                    row_major(
                                        Int64(entries * pages),
                                        Idx[1],
                                        Int64(NUM_LAYERS),
                                        Idx[PAGE_SIZE],
                                        Idx[1],
                                        Idx[Q_DEPTH],
                                    ),
                                ).as_unsafe_any_origin()
                            ),
                            TileTensor(
                                cache_lengths_dev, row_major(Int64(entries))
                            )
                            .as_imm()
                            .as_unsafe_any_origin(),
                            TileTensor(
                                lut_dev,
                                row_major(Int64(entries), Int64(pages)),
                            )
                            .as_imm()
                            .as_unsafe_any_origin(),
                            UInt32(1),
                            UInt32(max_cache_len),
                        )

                        # ---- this rank's share of every selection ----
                        var max_count = 0
                        for t in range(total_tokens):
                            var n = 0
                            for i in range(topk):
                                var pos = sel[t * topk + i]
                                if not layout.owns(pos):
                                    continue
                                idx_host[t * topk + n] = Int32(
                                    _cp_phys_row(
                                        lut, pages, t, layout.local_slot(pos)
                                    )
                                )
                                n += 1
                            for i in range(n, topk):
                                idx_host[t * topk + i] = -1
                            len_host[t] = Int32(n)
                            max_count = max(max_count, n)
                        if mode >= 1:
                            bound = max(bound, max_count)
                        ctx.enqueue_copy(idx_dev, idx_host)
                        ctx.enqueue_copy(len_dev, len_host)
                        # Poison what the kernel must overwrite: an empty
                        # shard stores a zero row and an `-inf` LSE, so a
                        # stale value here proves a store was skipped.
                        ctx.enqueue_memset(out_dev, Scalar[out_type](7.0))
                        ctx.enqueue_memset(lse_dev, Float32(123.0))
                        # The FP8 and BF16 arms take differently typed weight
                        # tensors, so the cache's dtype picks the arm here.
                        comptime if kv_type == .float8_e4m3fn:
                            _cp_arm_fp8[
                                num_heads,
                                Collection,
                                type_of(kv_input_fn),
                                kernels,
                                dcp,
                                il,
                            ](
                                ctx,
                                kv_collection,
                                q_tt,
                                row_offsets_tt,
                                freqs_tt,
                                gamma_tt,
                                scalar_args.gpu_tile_tensor(),
                                kv_input_fn,
                                rebind[MutPointer[Int32, MutAnyOrigin]](
                                    idx_dev.unsafe_ptr()
                                ),
                                NonNullPointer[.int32](len_dev),
                                out_tt,
                                NonNullPointer[.float32](lse_dev),
                                topk,
                                4 if mode == 2 else 0,
                                bound if mode >= 1 else 0,
                                r,
                            )
                        else:
                            _cp_arm_bf16[
                                num_heads,
                                Collection,
                                type_of(kv_input_fn),
                                kernels,
                                dcp,
                                il,
                            ](
                                ctx,
                                kv_collection,
                                q_tt,
                                row_offsets_tt,
                                freqs_tt,
                                gamma_tt,
                                scalar_args.gpu_tile_tensor(),
                                kv_input_fn,
                                rebind[MutPointer[Int32, MutAnyOrigin]](
                                    idx_dev.unsafe_ptr()
                                ),
                                NonNullPointer[.int32](len_dev),
                                out_tt,
                                NonNullPointer[.float32](lse_dev),
                                topk,
                                4 if mode == 2 else 0,
                                bound if mode >= 1 else 0,
                                r,
                            )
                        ctx.enqueue_copy(out_host, out_dev)
                        ctx.enqueue_copy(lse_host, lse_dev)
                        ctx.synchronize()

                        # ---- stream the merge ----
                        for t in range(total_tokens):
                            var n = Int(len_host[t])
                            for h in range(num_heads):
                                var i = t * num_heads + h
                                var lse = Float64(lse_host[i])
                                var base = i * V_DEPTH
                                if n == 0:
                                    assert_true(
                                        isinf(lse) and lse < 0,
                                        String(
                                            t"token {t} head {h} rank {r} of"
                                            t" {dcp} holds no key, so its LSE"
                                            t" must be -inf, got {lse}"
                                        ),
                                    )
                                    for d in range(V_DEPTH):
                                        assert_true(
                                            out_host[base + d] == 0,
                                            (
                                                "an empty shard must write a"
                                                " zero output"
                                            ),
                                        )
                                    continue
                                assert_true(
                                    not isinf(lse) and not isnan(lse),
                                    String(
                                        t"token {t} head {h} rank {r} holds"
                                        t" keys but its LSE {lse} is not"
                                        t" finite"
                                    ),
                                )
                                if lse > merged_m[i]:
                                    # Rescale what the higher-LSE rank
                                    # supersedes: 2^(m_old - m_new).
                                    var scale = exp2(merged_m[i] - lse)
                                    merged_w[i] *= scale
                                    for d in range(V_DEPTH):
                                        merged_o[base + d] *= scale
                                    merged_m[i] = lse
                                var w = exp2(lse - merged_m[i])
                                merged_w[i] += w
                                for d in range(V_DEPTH):
                                    merged_o[base + d] += (
                                        Float64(out_host[base + d]) * w
                                    )
                        _ = blocks_dev^
                        _ = lut_dev^
                        _ = cache_lengths_dev^

                    if dcp == 1 and il == 1:
                        # The group of one over the whole cache, run this
                        # mode's way, is the reference every split of the
                        # same mode reproduces.
                        for i in range(lse_elems):
                            lse_ref[mode * lse_elems + i] = Float32(
                                merged_m[i] + log2(merged_w[i])
                            )
                        for i in range(out_elems):
                            out_ref[mode * out_elems + i] = Float32(
                                merged_o[i] / merged_w[i // V_DEPTH]
                            )
                        have_ref[mode] = True
                        print(
                            t"  dcp=1 interleave=1 mode={mode} reference:"
                            t" lse[0]={lse_ref[mode * lse_elems]}"
                            t" out[0]={out_ref[mode * out_elems]}"
                        )
                    else:
                        assert_true(
                            have_ref[mode],
                            "every mode needs a dcp=1 interleave=1 reference",
                        )
                        _cp_compare(
                            mode,
                            merged_o,
                            merged_m,
                            merged_w,
                            out_ref,
                            lse_ref,
                            total_tokens,
                            num_heads,
                            lse_atol=Float64(4e-3),
                        )
        assert_true(
            dispatched == 1,
            "a split shape must match exactly one `CP_SPLITS` pair",
        )


def _cp_cases[kernels: MLAGraphKernels](ctx: DeviceContext) raises:
    """Runs the DCP merge cases on the backend under test.

    One FP8 and one BF16 case cover the arms' code paths; the 96-head,
    2048-wide case guards the head-count and selection-width dispatch.
    """
    # Three decode rows over a 200-key cache: every group shape, including
    # page-interleaved groups where ranks 2 to 7 own no key at all.
    _cp_merge_case[.float8_e4m3fn, 24, kernels](
        "fp8_h24_decode",
        ctx,
        [200, 200, 200],
        64,
        [1, 1, 2, 1, 8, 128],
        modes=3,
    )
    _cp_merge_case[.bfloat16, 24, kernels](
        "bf16_h24_decode", ctx, [257, 257], 48, [1, 1, 2, 1], modes=1
    )
    # DCP8 serves K3.1-Pro's 2048-wide selection with no tensor split, so
    # one rank runs all 96 heads: the widest per-device head count any
    # registered model dispatches, and the production selection width.
    _cp_merge_case[.float8_e4m3fn, 96, kernels](
        "fp8_h96_k2048",
        ctx,
        [2100, 2100],
        2048,
        [1, 1, 8, 128],
        modes=3,
    )


def _cache_pattern(i: Int) -> Scalar[DType.float8_e4m3fn]:
    return cast_saturating[DType.float8_e4m3fn](Float32((i % 37) - 18) * 0.125)


def _run_fused_cp[
    dcp_size: Int,
    dcp_interleave: Int,
](
    ctx: DeviceContext,
    seq_lens: List[Int],
    cache_len: Int,
    rank: Int,
    mut blocks_out: List[UInt8],
    mut out_out: List[Float32],
    mut lse_out: List[Float32],
    mut lengths_out: List[Int],
    mixed_split: Optional[MixedSplit] = None,
    first_token: Int = 0,
    first_row: Int = 0,
) raises:
    """Runs `mla_decode_branch_fp8`, as the `.cp` op does, for one rank.

    The cache starts as `_cache_pattern`. Each token attends over the first
    rows its rank holds (none for the first token), and the branch stores the
    new tokens the rank owns. Returns the cache bytes, the output rows, the
    LSE and the lengths.
    """
    comptime fp8 = DType.float8_e4m3fn
    comptime bf16 = DType.bfloat16
    comptime topk = 16
    comptime kv_params = KVCacheStaticParams(
        num_heads=1, head_size=Q_DEPTH, is_mla=True
    )
    var layout = ContextParallelLayout[dcp_size, dcp_interleave](rank)
    var batch_size = len(seq_lens)
    var q_max = 0
    var total = 0
    for s in seq_lens:
        q_max = max(q_max, s)
        total += s
    var num_keys = cache_len + q_max
    var pages = ceildiv(num_keys, PAGE_SIZE)
    var block_elems = batch_size * pages * PAGE_SIZE * Q_DEPTH

    var blocks_host = ctx.enqueue_create_host_buffer[fp8](block_elems)
    for i in range(block_elems):
        blocks_host[i] = _cache_pattern(
            first_row * pages * PAGE_SIZE * Q_DEPTH + i
        )
    var blocks_dev = ctx.enqueue_create_buffer[fp8](block_elems)
    ctx.enqueue_copy(blocks_dev, blocks_host)
    var lut_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size * pages
    )
    for i in range(batch_size * pages):
        lut_host[i] = UInt32(i)
    var lut_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size * pages)
    ctx.enqueue_copy(lut_dev, lut_host)
    var cl_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size)
    var ro_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size + 1)
    ro_host[0] = 0
    for b in range(batch_size):
        cl_host[b] = UInt32(cache_len)
        ro_host[b + 1] = ro_host[b] + UInt32(seq_lens[b])
    var cl_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    ctx.enqueue_copy(cl_dev, cl_host)
    var ro_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)
    ctx.enqueue_copy(ro_dev, ro_host)

    # Rows this rank already holds, compacted: its first local slots.
    var held = layout.local_len(cache_len)
    var idx_host = ctx.enqueue_create_host_buffer[DType.int32](total * topk)
    var len_host = ctx.enqueue_create_host_buffer[DType.int32](total)
    for b in range(batch_size):
        for s in range(seq_lens[b]):
            var t = Int(ro_host[b]) + s
            var n = 0 if t + first_token == 0 else min(topk, held)
            len_host[t] = Int32(n)
            for i in range(topk):
                idx_host[t * topk + i] = Int32(
                    (b * pages * PAGE_SIZE + i) if i < n else -1
                )
    var idx_dev = ctx.enqueue_create_buffer[DType.int32](total * topk)
    ctx.enqueue_copy(idx_dev, idx_host)
    var len_dev = ctx.enqueue_create_buffer[DType.int32](total)
    ctx.enqueue_copy(len_dev, len_host)

    # Deterministic activations and weights, identical on every rank.
    var q_n = total * F_HEADS * F_Q_DEPTH
    var q_host = ctx.enqueue_create_host_buffer[bf16](q_n)
    for i in range(q_n):
        q_host[i] = Scalar[bf16](
            Float32(((first_token * F_HEADS * F_Q_DEPTH + i) % 97) - 48) * 0.05
        )
    var q_dev = ctx.enqueue_create_buffer[bf16](q_n)
    ctx.enqueue_copy(q_dev, q_host)
    var kv_n = total * Q_DEPTH
    var kv_host = ctx.enqueue_create_host_buffer[bf16](kv_n)
    for i in range(kv_n):
        kv_host[i] = Scalar[bf16](
            Float32(((first_token * Q_DEPTH + i) % 61) - 30) * 0.03
        )
    var kv_dev = ctx.enqueue_create_buffer[bf16](kv_n)
    ctx.enqueue_copy(kv_dev, kv_host)
    var wuk_n = F_HEADS * V_DEPTH * F_NOPE
    var wuk_host = ctx.enqueue_create_host_buffer[fp8](wuk_n)
    for i in range(wuk_n):
        wuk_host[i] = cast_saturating[fp8](Float32((i % 29) - 14) * 0.25)
    var wuk_dev = ctx.enqueue_create_buffer[fp8](wuk_n)
    ctx.enqueue_copy(wuk_dev, wuk_host)
    var wuv_n = F_HEADS * V_DEPTH * V_DEPTH
    var wuv_host = ctx.enqueue_create_host_buffer[fp8](wuv_n)
    for i in range(wuv_n):
        wuv_host[i] = cast_saturating[fp8](Float32((i % 23) - 11) * 0.25)
    var wuv_dev = ctx.enqueue_create_buffer[fp8](wuv_n)
    ctx.enqueue_copy(wuv_dev, wuv_host)
    comptime uk_sn = V_DEPTH // F_N_GRAN
    comptime uk_sk = ceildiv(F_NOPE, F_K_GRAN)
    comptime uv_sn = V_DEPTH // F_N_GRAN
    comptime uv_sk = V_DEPTH // F_K_GRAN
    var uks_dev = ctx.enqueue_create_buffer[DType.float32](
        F_HEADS * uk_sn * uk_sk
    )
    ctx.enqueue_memset(uks_dev, Float32(0.0125))
    var uvs_dev = ctx.enqueue_create_buffer[DType.float32](
        F_HEADS * uv_sn * uv_sk
    )
    ctx.enqueue_memset(uvs_dev, Float32(0.0125))
    var freqs_n = num_keys * 64
    var freqs_host = ctx.enqueue_create_host_buffer[DType.float32](freqs_n)
    for i in range(freqs_n):
        freqs_host[i] = Float32(0.5) if i % 2 == 0 else Float32(0.25)
    var freqs_dev = ctx.enqueue_create_buffer[DType.float32](freqs_n)
    ctx.enqueue_copy(freqs_dev, freqs_host)
    var gamma_dev = ctx.enqueue_create_buffer[bf16](V_DEPTH)
    ctx.enqueue_memset(gamma_dev, Scalar[bf16](1.0))
    var out_n = total * F_HEADS * V_DEPTH
    var out_dev = ctx.enqueue_create_buffer[bf16](out_n)
    var lse_dev = ctx.enqueue_create_buffer[DType.float32](total * F_HEADS)
    ctx.enqueue_memset(lse_dev, Float32(123.0))
    ctx.synchronize()

    var kv_collection = PagedKVCacheCollection[
        fp8, kv_params, PAGE_SIZE, scales_origin=MutAnyOrigin
    ](
        TileTensor(
            blocks_dev,
            row_major(
                Int64(batch_size * pages),
                Idx[1],
                Int64(NUM_LAYERS),
                Idx[PAGE_SIZE],
                Idx[1],
                Idx[Q_DEPTH],
            ),
        ).as_unsafe_any_origin(),
        TileTensor(cl_dev, row_major(batch_size))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(batch_size, pages))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(q_max),
        UInt32(cache_len),
    )
    var kv_in_tt = TileTensor(
        kv_dev.unsafe_ptr(), row_major((total, Idx[Q_DEPTH]))
    )

    @inline(.always)
    def kv_input_fn[
        width: Int
    ](coords: Coord[Int, Int]) {var kv_in_tt} -> SIMD[bf16, width]:
        return kv_in_tt.load[width=width](coords)

    var decode_rows = 0
    if mixed_split:
        decode_rows = 1
    var scalar_args, scalar_args_buf = _cp_scalar_args[F_HEADS, True](
        ctx, seq_lens, cache_len, decode_rows
    )
    mla_decode_branch_fp8[
        m_scale_granularity=F_M_GRAN,
        n_scale_granularity=F_N_GRAN,
        k_scale_granularity=F_K_GRAN,
        mask_str="causal",
        sparse_mla=True,
        skip_masked_tiles=True,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        kernels=SM100MLAGraph,
    ](
        TileTensor(
            out_dev.unsafe_ptr(),
            row_major((total, Idx[F_HEADS], Idx[V_DEPTH])),
        ),
        TileTensor(
            q_dev.unsafe_ptr(), row_major((total, Idx[F_HEADS], Idx[F_Q_DEPTH]))
        ),
        TileTensor(ro_dev.unsafe_ptr(), row_major(batch_size + 1)),
        TileTensor(freqs_dev.unsafe_ptr(), row_major((num_keys, Idx[64]))),
        TileTensor(gamma_dev.unsafe_ptr(), row_major(Idx[V_DEPTH])),
        kv_collection,
        UInt32(0),
        SCALE,
        Float32(1e-6),
        TileTensor(
            wuk_dev.unsafe_ptr(),
            row_major((Idx[F_HEADS], Idx[V_DEPTH], Idx[F_NOPE])),
        ),
        TileTensor(
            uks_dev.unsafe_ptr(),
            row_major((Idx[F_HEADS], Idx[uk_sn], Idx[uk_sk])),
        ),
        TileTensor(
            wuv_dev.unsafe_ptr(),
            row_major((Idx[F_HEADS], Idx[V_DEPTH], Idx[V_DEPTH])),
        ),
        TileTensor(
            uvs_dev.unsafe_ptr(),
            row_major((Idx[F_HEADS], Idx[uv_sn], Idx[uv_sk])),
        ),
        scalar_args,
        kv_input_fn,
        ctx,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](idx_dev.unsafe_ptr()),
        indices_stride=topk,
        topk_lengths=NonNullPointer[DType.int32](
            len_dev.unsafe_ptr().as_imm().as_unsafe_any_origin()
        ),
        lse_out=NonNullPointer[DType.float32](lse_dev),
        split_len_bound=topk,
        dcp_rank=rank,
        mixed_split=mixed_split,
    )
    ctx.enqueue_copy(blocks_host, blocks_dev)
    var out_host = ctx.enqueue_create_host_buffer[bf16](out_n)
    ctx.enqueue_copy(out_host, out_dev)
    var lse_host = ctx.enqueue_create_host_buffer[DType.float32](
        total * F_HEADS
    )
    ctx.enqueue_copy(lse_host, lse_dev)
    ctx.synchronize()

    blocks_out = List[UInt8](length=block_elems, fill=0)
    for i in range(block_elems):
        blocks_out[i] = bitcast[DType.uint8](blocks_host[i])
    out_out = List[Float32](length=out_n, fill=0)
    for i in range(out_n):
        out_out[i] = out_host[i].cast[DType.float32]()
    lse_out = List[Float32](length=total * F_HEADS, fill=0)
    for i in range(total * F_HEADS):
        lse_out[i] = lse_host[i]
    lengths_out = List[Int](length=total, fill=0)
    for t in range(total):
        lengths_out[t] = Int(len_host[t])

    _ = blocks_dev^
    _ = lut_dev^
    _ = cl_dev^
    _ = ro_dev^
    _ = idx_dev^
    _ = len_dev^
    _ = q_dev^
    _ = kv_dev^
    _ = wuk_dev^
    _ = wuv_dev^
    _ = uks_dev^
    _ = uvs_dev^
    _ = freqs_dev^
    _ = gamma_dev^
    _ = out_dev^
    _ = lse_dev^
    _ = scalar_args_buf^


def run_fused_cp_store[
    dcp_size: Int, dcp_interleave: Int
](ctx: DeviceContext, seq_lens: List[Int], cache_len: Int) raises:
    """Checks the CP latent store and the LSE of the fused `.cp` branch.

    The group of one stores every new token at its position. Each rank of a
    larger group must store exactly the new tokens it owns, at
    `local_slot(pos)`, with the same bytes, and leave every other byte of its
    cache as it was. Tokens with keys get a finite LSE and the empty one
    `-inf`.
    """
    print(
        t"fused_cp_store: dcp={dcp_size} interleave={dcp_interleave}"
        t" cache_len={cache_len}"
    )
    var ref_bytes = List[UInt8]()
    var ref_out = List[Float32]()
    var lse = List[Float32]()
    var lengths = List[Int]()
    _run_fused_cp[1, 1](
        ctx, seq_lens, cache_len, 0, ref_bytes, ref_out, lse, lengths
    )
    var num_keys = cache_len
    var q_max = 0
    for s in seq_lens:
        q_max = max(q_max, s)
    num_keys += q_max
    var pages = ceildiv(num_keys, PAGE_SIZE)
    for r in range(dcp_size):
        var got = List[UInt8]()
        var got_out = List[Float32]()
        _run_fused_cp[dcp_size, dcp_interleave](
            ctx, seq_lens, cache_len, r, got, got_out, lse, lengths
        )
        var layout = ContextParallelLayout[dcp_size, dcp_interleave](r)
        var want = List[UInt8](length=len(ref_bytes), fill=0)
        for i in range(len(want)):
            want[i] = bitcast[DType.uint8](_cache_pattern(i))
        var stored = 0
        for b in range(len(seq_lens)):
            for s in range(seq_lens[b]):
                var pos = cache_len + s
                if not layout.owns(pos):
                    continue
                var slot = layout.local_slot(pos)
                var src = (b * pages * PAGE_SIZE + pos) * Q_DEPTH
                var dst = (b * pages * PAGE_SIZE + slot) * Q_DEPTH
                for d in range(Q_DEPTH):
                    want[dst + d] = ref_bytes[src + d]
                stored += 1
        var bad = 0
        for i in range(len(want)):
            if got[i] != want[i]:
                bad += 1
        print(t"  rank={r} stored={stored} mismatched_bytes={bad}")
        assert_true(bad == 0, "the CP store differs from the expected image")
        for t in range(len(lengths)):
            for h in range(F_HEADS):
                var v = lse[t * F_HEADS + h]
                if lengths[t] == 0:
                    assert_true(isinf(v) and v < 0, "empty token LSE")
                else:
                    assert_true(
                        not isnan(v) and not isinf(v), "token LSE not finite"
                    )


# ===-----------------------------------------------------------------------===#
# The BF16 branch: CP latent store, latent output and absorbed query.
# ===-----------------------------------------------------------------------===#

comptime B_HEADS = 64
comptime B_NOPE = 128
comptime B_ROPE = Q_DEPTH - V_DEPTH
comptime B_Q_DEPTH = B_NOPE + B_ROPE
comptime B_V = 128
comptime B_TOPK = 32


def _bf16_cache_pattern(i: Int) -> Scalar[DType.bfloat16]:
    return Scalar[DType.bfloat16](Float32((i % 37) - 18) * 0.0625)


def _bf16_q(i: Int) -> Scalar[DType.bfloat16]:
    return Scalar[DType.bfloat16](Float32((i % 97) - 48) * 0.02)


def _bf16_w_uk(i: Int) -> Scalar[DType.bfloat16]:
    """`w_uk`, `[B_HEADS, V_DEPTH, B_NOPE]`."""
    return Scalar[DType.bfloat16](Float32((i % 29) - 14) * 0.01)


def _bf16_w_uv(i: Int) -> Scalar[DType.bfloat16]:
    """`w_uv`, `[B_HEADS, B_V, V_DEPTH]`."""
    return Scalar[DType.bfloat16](Float32((i % 23) - 11) * 0.01)


def _bf16_owned_selection[
    dcp_size: Int, dcp_interleave: Int
](rank: Int, t: Int, cache_len: Int) -> List[Int]:
    """Token `t`'s selected cached positions that `rank` owns, in order.

    Token 0 selects nothing. Every other token selects `B_TOPK` distinct
    cached positions in a scrambled order spread over the whole cache, which
    the group's ranks split by ownership.
    """
    var owned = List[Int]()
    if t == 0:
        return owned^
    var layout = ContextParallelLayout[dcp_size, dcp_interleave](rank)
    var m = max(cache_len // B_TOPK, 1)
    while gcd(m, cache_len) != 1:
        m += 1
    for i in range(B_TOPK):
        var pos = (i * m + 3 * t + 1) % cache_len
        if layout.owns(pos):
            owned.append(pos)
    return owned^


def _run_bf16_branch[
    dcp_size: Int,
    dcp_interleave: Int,
    q_absorbed: Bool = False,
    latent_output: Bool = False,
    owned_rows: Bool = False,
    heads: Int = B_HEADS,
    kv_norm_multiply_before_cast: Bool = False,
    cache_dtype: DType = DType.bfloat16,
](
    ctx: DeviceContext,
    seq_lens: List[Int],
    cache_len: Int,
    rank: Int,
    q_in: List[Scalar[DType.bfloat16]],
    mut blocks_out: List[UInt16],
    mut out_out: List[Float32],
    mut lse_out: List[Float32],
    mixed_split: Optional[MixedSplit] = None,
    first_token: Int = 0,
    first_row: Int = 0,
    gamma: Float32 = Float32(1.0),
) raises:
    """Runs `mla_decode_branch_bf16`, as the BF16 `.cp` op does, for one rank.

    The BF16 cache starts as `_bf16_cache_pattern`. `q_in` is
    `[tokens, heads, B_Q_DEPTH]`, or `[tokens, heads, Q_DEPTH]` already
    absorbed with `q_absorbed`. Every token attends over the same `B_TOPK`
    causally visible rows. With `owned_rows`, each token instead attends over
    the rows of `_bf16_owned_selection` this rank owns, compacted to the front
    of its index row as local slots with `-1` after them and a per-token
    length below `B_TOPK` (0 for token 0), and the rank's cache holds each
    cached position's `_bf16_cache_pattern` row at its local slot, so the
    ranks' results merge to a group of one's. A `float8_e4m3fn` `cache_dtype`
    is the unit-scale FP8 cache: the pattern is cast to FP8 and each byte is
    returned in the low half of its word. Returns the cache as raw 16-bit
    words, the output (`[tokens, heads, B_V]`, or `V_DEPTH` wide with
    `latent_output`) and the LSE.
    """
    comptime bf16 = DType.bfloat16
    comptime q_depth = Q_DEPTH if q_absorbed else B_Q_DEPTH
    comptime out_depth = V_DEPTH if latent_output else B_V
    comptime kv_params = KVCacheStaticParams(
        num_heads=1, head_size=Q_DEPTH, is_mla=True
    )
    var batch_size = len(seq_lens)
    var q_max = 0
    var total = 0
    for s in seq_lens:
        q_max = max(q_max, s)
        total += s
    var num_keys = cache_len + q_max
    var pages = ceildiv(num_keys, PAGE_SIZE)
    var block_elems = batch_size * pages * PAGE_SIZE * Q_DEPTH

    var blocks_host = ctx.enqueue_create_host_buffer[cache_dtype](block_elems)
    for i in range(block_elems):
        blocks_host[i] = _bf16_cache_pattern(
            first_row * pages * PAGE_SIZE * Q_DEPTH + i
        ).cast[cache_dtype]()
    var layout = ContextParallelLayout[dcp_size, dcp_interleave](rank)
    comptime if owned_rows:
        # Each cached position this rank owns, at its local slot.
        for b in range(batch_size):
            for pos in range(cache_len):
                if not layout.owns(pos):
                    continue
                var src = ((first_row + b) * pages * PAGE_SIZE + pos) * Q_DEPTH
                var dst = (
                    b * pages * PAGE_SIZE + layout.local_slot(pos)
                ) * Q_DEPTH
                for d in range(Q_DEPTH):
                    blocks_host[dst + d] = _bf16_cache_pattern(src + d).cast[
                        cache_dtype
                    ]()
    var blocks_dev = ctx.enqueue_create_buffer[cache_dtype](block_elems)
    ctx.enqueue_copy(blocks_dev, blocks_host)
    var lut_host = ctx.enqueue_create_host_buffer[DType.uint32](
        batch_size * pages
    )
    for i in range(batch_size * pages):
        lut_host[i] = UInt32(i)
    var lut_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size * pages)
    ctx.enqueue_copy(lut_dev, lut_host)
    var cl_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size)
    var ro_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size + 1)
    ro_host[0] = 0
    for b in range(batch_size):
        cl_host[b] = UInt32(cache_len)
        ro_host[b + 1] = ro_host[b] + UInt32(seq_lens[b])
    var cl_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    ctx.enqueue_copy(cl_dev, cl_host)
    var ro_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)
    ctx.enqueue_copy(ro_dev, ro_host)

    # `B_TOPK` distinct causally visible rows per token, in a scrambled order.
    var idx_host = ctx.enqueue_create_host_buffer[DType.int32](total * B_TOPK)
    var len_host = ctx.enqueue_create_host_buffer[DType.int32](total)
    for b in range(batch_size):
        for s in range(seq_lens[b]):
            var t = Int(ro_host[b]) + s
            comptime if owned_rows:
                if B_TOPK > cache_len:
                    raise Error("B_TOPK must not exceed the cached keys")
                var owned = _bf16_owned_selection[dcp_size, dcp_interleave](
                    rank, t, cache_len
                )
                len_host[t] = Int32(len(owned))
                for i in range(B_TOPK):
                    idx_host[t * B_TOPK + i] = Int32(
                        b * pages * PAGE_SIZE + layout.local_slot(owned[i])
                    ) if i < len(owned) else Int32(-1)
                continue
            var visible = cache_len + s + 1
            if B_TOPK > visible:
                raise Error("B_TOPK must not exceed the visible keys")
            var m = _coprime_multiplier(visible)
            len_host[t] = Int32(B_TOPK)
            for i in range(B_TOPK):
                var pos = (i * m + 3 * (t + first_token) + 1) % visible
                idx_host[t * B_TOPK + i] = Int32(b * pages * PAGE_SIZE + pos)
    var idx_dev = ctx.enqueue_create_buffer[DType.int32](total * B_TOPK)
    ctx.enqueue_copy(idx_dev, idx_host)
    var len_dev = ctx.enqueue_create_buffer[DType.int32](total)
    ctx.enqueue_copy(len_dev, len_host)

    var q_n = total * heads * q_depth
    if len(q_in) != q_n:
        raise Error("q_in has the wrong size")
    var q_host = ctx.enqueue_create_host_buffer[bf16](q_n)
    for i in range(q_n):
        q_host[i] = q_in[i]
    var q_dev = ctx.enqueue_create_buffer[bf16](q_n)
    ctx.enqueue_copy(q_dev, q_host)
    var kv_n = total * Q_DEPTH
    var kv_host = ctx.enqueue_create_host_buffer[bf16](kv_n)
    for i in range(kv_n):
        kv_host[i] = Scalar[bf16](
            Float32(((first_token * Q_DEPTH + i) % 61) - 30) * 0.03
        )
    var kv_dev = ctx.enqueue_create_buffer[bf16](kv_n)
    ctx.enqueue_copy(kv_dev, kv_host)
    var wuk_n = heads * V_DEPTH * B_NOPE
    var wuk_host = ctx.enqueue_create_host_buffer[bf16](wuk_n)
    for i in range(wuk_n):
        wuk_host[i] = _bf16_w_uk(i)
    var wuk_dev = ctx.enqueue_create_buffer[bf16](wuk_n)
    ctx.enqueue_copy(wuk_dev, wuk_host)
    var wuv_n = heads * B_V * V_DEPTH
    var wuv_host = ctx.enqueue_create_host_buffer[bf16](wuv_n)
    for i in range(wuv_n):
        wuv_host[i] = _bf16_w_uv(i)
    var wuv_dev = ctx.enqueue_create_buffer[bf16](wuv_n)
    ctx.enqueue_copy(wuv_dev, wuv_host)
    var freqs_n = num_keys * B_ROPE
    var freqs_host = ctx.enqueue_create_host_buffer[DType.float32](freqs_n)
    for i in range(freqs_n):
        freqs_host[i] = Float32(0.5) if i % 2 == 0 else Float32(0.25)
    var freqs_dev = ctx.enqueue_create_buffer[DType.float32](freqs_n)
    ctx.enqueue_copy(freqs_dev, freqs_host)
    var gamma_dev = ctx.enqueue_create_buffer[bf16](V_DEPTH)
    ctx.enqueue_memset(gamma_dev, Scalar[bf16](gamma))
    var out_n = total * heads * out_depth
    var out_dev = ctx.enqueue_create_buffer[bf16](out_n)
    ctx.enqueue_memset(out_dev, Scalar[bf16](7.0))
    var lse_dev = ctx.enqueue_create_buffer[DType.float32](total * heads)
    ctx.enqueue_memset(lse_dev, BF16_LSE_SENTINEL)
    ctx.synchronize()

    var kv_collection = PagedKVCacheCollection[
        cache_dtype, kv_params, PAGE_SIZE, scales_origin=MutAnyOrigin
    ](
        TileTensor(
            blocks_dev,
            row_major(
                Int64(batch_size * pages),
                Idx[1],
                Int64(NUM_LAYERS),
                Idx[PAGE_SIZE],
                Idx[1],
                Idx[Q_DEPTH],
            ),
        ).as_unsafe_any_origin(),
        TileTensor(cl_dev, row_major(batch_size))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(batch_size, pages))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(q_max),
        UInt32(cache_len),
    )
    var kv_in_tt = TileTensor(
        kv_dev.unsafe_ptr(), row_major((total, Idx[Q_DEPTH]))
    )

    @inline(.always)
    def kv_input_fn[
        width: Int
    ](coords: Coord[Int, Int]) {var kv_in_tt} -> SIMD[bf16, width]:
        return kv_in_tt.load[width=width](coords)

    var decode_rows = 0
    if mixed_split:
        decode_rows = 1
    var scalar_args, scalar_args_buf = _cp_scalar_args[
        heads, cache_dtype == DType.float8_e4m3fn
    ](ctx, seq_lens, cache_len, decode_rows)
    mla_decode_branch_bf16[
        mask_str="causal",
        sparse_mla=True,
        skip_masked_tiles=not ctx.target.is_amd_gpu(),
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        q_absorbed=q_absorbed,
        latent_output=latent_output,
        kernels=AMDMLAGraph if ctx.target.is_amd_gpu() else SM100MLAGraph,
        kv_norm_multiply_before_cast=kv_norm_multiply_before_cast,
    ](
        TileTensor(
            out_dev.unsafe_ptr(),
            row_major((total, Idx[heads], Idx[out_depth])),
        ),
        TileTensor(
            q_dev.unsafe_ptr(), row_major((total, Idx[heads], Idx[q_depth]))
        ),
        TileTensor(ro_dev.unsafe_ptr(), row_major(batch_size + 1)),
        TileTensor(freqs_dev.unsafe_ptr(), row_major((num_keys, Idx[B_ROPE]))),
        TileTensor(gamma_dev.unsafe_ptr(), row_major(Idx[V_DEPTH])),
        kv_collection,
        UInt32(0),
        SCALE,
        Float32(1e-6),
        TileTensor(
            wuk_dev.unsafe_ptr(),
            row_major((Idx[heads], Idx[V_DEPTH], Idx[B_NOPE])),
        ),
        TileTensor(
            wuv_dev.unsafe_ptr(),
            row_major((Idx[heads], Idx[B_V], Idx[V_DEPTH])),
        ),
        scalar_args,
        kv_input_fn,
        ctx,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](idx_dev.unsafe_ptr()),
        indices_stride=B_TOPK,
        topk_lengths=NonNullPointer[DType.int32](
            len_dev.unsafe_ptr().as_imm().as_unsafe_any_origin()
        ),
        lse_out=NonNullPointer[DType.float32](lse_dev),
        split_len_bound=B_TOPK,
        dcp_rank=rank,
        mixed_split=mixed_split,
    )
    ctx.enqueue_copy(blocks_host, blocks_dev)
    var out_host = ctx.enqueue_create_host_buffer[bf16](out_n)
    ctx.enqueue_copy(out_host, out_dev)
    var lse_host = ctx.enqueue_create_host_buffer[DType.float32](total * heads)
    ctx.enqueue_copy(lse_host, lse_dev)
    ctx.synchronize()

    blocks_out = List[UInt16](length=block_elems, fill=0)
    for i in range(block_elems):
        comptime if cache_dtype == DType.bfloat16:
            blocks_out[i] = bitcast[DType.uint16](blocks_host[i])
        else:
            blocks_out[i] = UInt16(bitcast[DType.uint8](blocks_host[i]))
    out_out = List[Float32](length=out_n, fill=0)
    for i in range(out_n):
        out_out[i] = out_host[i].cast[DType.float32]()
    lse_out = List[Float32](length=total * heads, fill=0)
    for i in range(total * heads):
        lse_out[i] = lse_host[i]

    _ = blocks_dev^
    _ = lut_dev^
    _ = cl_dev^
    _ = ro_dev^
    _ = idx_dev^
    _ = len_dev^
    _ = q_dev^
    _ = kv_dev^
    _ = wuk_dev^
    _ = wuv_dev^
    _ = freqs_dev^
    _ = gamma_dev^
    _ = out_dev^
    _ = lse_dev^
    _ = scalar_args_buf^


# What `_run_bf16_branch` fills the LSE plane with before the run, so a
# compare can tell a written value from an untouched row.
comptime BF16_LSE_SENTINEL = Float32(123.0)


def _bf16_plain_q[
    heads: Int = B_HEADS
](total: Int, first_token: Int = 0) -> List[Scalar[DType.bfloat16]]:
    """`total` query rows of the global pattern, starting at `first_token`."""
    var q = List[Scalar[DType.bfloat16]](capacity=total * heads * B_Q_DEPTH)
    for i in range(total * heads * B_Q_DEPTH):
        q.append(_bf16_q(first_token * heads * B_Q_DEPTH + i))
    return q^


def run_bf16_cp_store[
    dcp_size: Int, dcp_interleave: Int
](ctx: DeviceContext, seq_lens: List[Int], cache_len: Int) raises:
    """Checks the CP latent store and the LSE of the BF16 branch.

    Like `run_fused_cp_store`: each rank stores exactly the new tokens it
    owns, at `local_slot(pos)`, with the words a group of one stores there,
    and leaves every other word of its cache as it was.
    """
    print(
        t"bf16_cp_store: dcp={dcp_size} interleave={dcp_interleave}"
        t" cache_len={cache_len}"
    )
    var total = 0
    var q_max = 0
    for s in seq_lens:
        total += s
        q_max = max(q_max, s)
    var q = _bf16_plain_q(total)
    var ref_words = List[UInt16]()
    var out = List[Float32]()
    var lse = List[Float32]()
    _run_bf16_branch[1, 1](ctx, seq_lens, cache_len, 0, q, ref_words, out, lse)
    var pages = ceildiv(cache_len + q_max, PAGE_SIZE)
    for r in range(dcp_size):
        var got = List[UInt16]()
        _run_bf16_branch[dcp_size, dcp_interleave](
            ctx, seq_lens, cache_len, r, q, got, out, lse
        )
        var layout = ContextParallelLayout[dcp_size, dcp_interleave](r)
        var want = List[UInt16](length=len(ref_words), fill=0)
        for i in range(len(want)):
            want[i] = bitcast[DType.uint16](_bf16_cache_pattern(i))
        var stored = 0
        for b in range(len(seq_lens)):
            for s in range(seq_lens[b]):
                var pos = cache_len + s
                if not layout.owns(pos):
                    continue
                var slot = layout.local_slot(pos)
                var src = (b * pages * PAGE_SIZE + pos) * Q_DEPTH
                var dst = (b * pages * PAGE_SIZE + slot) * Q_DEPTH
                var changed = False
                for d in range(Q_DEPTH):
                    want[dst + d] = ref_words[src + d]
                    changed = changed or ref_words[src + d] != bitcast[
                        DType.uint16
                    ](_bf16_cache_pattern(src + d))
                assert_true(changed, "the plain store left a new row as is")
                stored += 1
        var bad = 0
        for i in range(len(want)):
            if got[i] != want[i]:
                bad += 1
        print(t"  rank={r} stored={stored} mismatched_words={bad}")
        assert_true(bad == 0, "the CP store differs from the expected image")
        for v in lse:
            assert_true(not isnan(v) and not isinf(v), "token LSE not finite")


def run_bf16_cp_owned_rows[
    dcp_size: Int, dcp_interleave: Int, heads: Int = B_HEADS
](ctx: DeviceContext, seq_lens: List[Int], cache_len: Int) raises:
    """Checks the BF16 `.cp` branch on compacted owned rows and empty tokens.

    Each rank attends over the selected rows it owns, compacted as local
    slots with a per-token length below `B_TOPK` (`_run_bf16_branch` with
    `owned_rows`). A token with no rows, token 0 on every rank, must return
    LSE `-inf` and a zero output; every other row a finite LSE. The ranks'
    base-2 LSE merge,

        m = max_r lse_r;  w_r = 2^(lse_r - m);  O = sum_r w_r O_r / sum_r w_r

    must match a group of one attending over the whole selection.
    """
    print(
        t"bf16_cp_owned_rows: dcp={dcp_size} interleave={dcp_interleave}"
        t" heads={heads}"
        t" cache_len={cache_len}"
    )
    var total = 0
    for s in seq_lens:
        total += s
    var q = _bf16_plain_q[heads](total)
    var words = List[UInt16]()
    var ref_out = List[Float32]()
    var ref_lse = List[Float32]()
    _run_bf16_branch[1, 1, owned_rows=True, heads=heads](
        ctx, seq_lens, cache_len, 0, q, words, ref_out, ref_lse
    )
    var n = total * heads
    var merged_m = List[Float64](length=n, fill=min_or_neg_inf[DType.float64]())
    var merged_w = List[Float64](length=n, fill=0)
    var merged_o = List[Float64](length=n * B_V, fill=0)
    var empty_rows = 0
    var short_rows = 0
    for r in range(dcp_size):
        var out = List[Float32]()
        var lse = List[Float32]()
        _run_bf16_branch[
            dcp_size, dcp_interleave, owned_rows=True, heads=heads
        ](ctx, seq_lens, cache_len, r, q, words, out, lse)
        for t in range(total):
            var length = len(
                _bf16_owned_selection[dcp_size, dcp_interleave](r, t, cache_len)
            )
            if length == 0:
                empty_rows += 1
            elif length < B_TOPK:
                short_rows += 1
            for h in range(heads):
                var i = t * heads + h
                var v = Float64(lse[i])
                if length == 0:
                    assert_true(
                        isinf(v) and v < 0, String(t"empty token LSE {v}")
                    )
                    for d in range(B_V):
                        assert_true(
                            out[i * B_V + d] == 0, "empty token O is not zero"
                        )
                    continue
                assert_true(
                    not isnan(v) and not isinf(v), "token LSE not finite"
                )
                var m_new = max(merged_m[i], v)
                var c_old = exp2(merged_m[i] - m_new)
                var c_new = exp2(v - m_new)
                merged_w[i] = merged_w[i] * c_old + c_new
                for d in range(B_V):
                    var o_old = merged_o[i * B_V + d]
                    merged_o[i * B_V + d] = o_old * c_old + c_new * Float64(
                        out[i * B_V + d]
                    )
                merged_m[i] = m_new
    assert_true(empty_rows >= dcp_size, "no rank had an empty token")
    assert_true(short_rows > 0, "no rank had a partial selection")

    var max_out_err = Float64(0)
    var max_lse_err = Float64(0)
    for t in range(total):
        for h in range(heads):
            var i = t * heads + h
            if t == 0:
                # The group of one has no rows for token 0 either.
                assert_true(
                    isinf(ref_lse[i]) and ref_lse[i] < 0, "reference LSE"
                )
                assert_true(merged_w[i] == 0, "a rank had rows for token 0")
                continue
            var lse = merged_m[i] + log2(merged_w[i])
            max_lse_err = max(max_lse_err, abs(lse - Float64(ref_lse[i])))
            assert_almost_equal(lse, Float64(ref_lse[i]), atol=1e-2, rtol=1e-3)
            for d in range(B_V):
                var o = merged_o[i * B_V + d] / merged_w[i]
                var want = Float64(ref_out[i * B_V + d])
                max_out_err = max(max_out_err, abs(o - want))
                assert_almost_equal(o, want, atol=2e-2, rtol=2e-2)
    print(
        t"  empty_rows={empty_rows} short_rows={short_rows}"
        t" max_out_err={max_out_err} max_lse_err={max_lse_err}"
    )


def run_bf16_branch_modes(
    ctx: DeviceContext, seq_lens: List[Int], cache_len: Int
) raises:
    """Checks the BF16 `.cp` op's `latent_output` and `q_absorbed` modes.

    `latent_output` must return the latent the default projects through
    `w_uv`, with the same LSE bit for bit; `q_absorbed`, given the default's
    query absorbed on the host, `[q_nope @ w_uk, q_rope]`, must attend as the
    default does, to BF16 rounding of the absorbed query.
    """
    print(t"bf16_branch_modes: cache_len={cache_len}")
    var total = 0
    for s in seq_lens:
        total += s
    var q = _bf16_plain_q(total)
    var words = List[UInt16]()
    var out = List[Float32]()
    var lse = List[Float32]()
    _run_bf16_branch[1, 1](ctx, seq_lens, cache_len, 0, q, words, out, lse)
    var max_abs = Float32(0)
    for v in out:
        assert_true(not isnan(v) and not isinf(v), "default output not finite")
        max_abs = max(max_abs, abs(v))
    assert_true(max_abs > 0, "the default output is all zero")

    # `latent_output`: the latent, projected by `w_uv` on the host.
    var latent = List[Float32]()
    var latent_lse = List[Float32]()
    _run_bf16_branch[1, 1, latent_output=True](
        ctx, seq_lens, cache_len, 0, q, words, latent, latent_lse
    )
    var max_proj_err = Float64(0)
    for t in range(total):
        for h in range(B_HEADS):
            var i = t * B_HEADS + h
            assert_true(
                latent_lse[i] == lse[i], "latent_output changed the LSE"
            )
            for v in range(B_V):
                var acc = Float64(0)
                for l in range(V_DEPTH):
                    acc += Float64(latent[i * V_DEPTH + l]) * Float64(
                        _bf16_w_uv((h * B_V + v) * V_DEPTH + l).cast[
                            DType.float32
                        ]()
                    )
                var want = Float64(out[i * B_V + v])
                max_proj_err = max(max_proj_err, abs(acc - want))
                assert_almost_equal(acc, want, atol=1e-2, rtol=1e-2)

    # `q_absorbed`: the default's query, absorbed on the host.
    var q_abs = List[Scalar[DType.bfloat16]](
        length=total * B_HEADS * Q_DEPTH, fill=0
    )
    for t in range(total):
        for h in range(B_HEADS):
            var q_base = (t * B_HEADS + h) * B_Q_DEPTH
            var a_base = (t * B_HEADS + h) * Q_DEPTH
            for l in range(V_DEPTH):
                var acc = Float32(0)
                for n in range(B_NOPE):
                    acc += (
                        q[q_base + n].cast[DType.float32]()
                        * _bf16_w_uk((h * V_DEPTH + l) * B_NOPE + n).cast[
                            DType.float32
                        ]()
                    )
                q_abs[a_base + l] = acc.cast[DType.bfloat16]()
            for j in range(B_ROPE):
                q_abs[a_base + V_DEPTH + j] = q[q_base + B_NOPE + j]
    var absorbed = List[Float32]()
    var absorbed_lse = List[Float32]()
    _run_bf16_branch[1, 1, q_absorbed=True](
        ctx, seq_lens, cache_len, 0, q_abs, words, absorbed, absorbed_lse
    )
    var max_abs_err = Float64(0)
    var max_lse_err = Float64(0)
    for i in range(total * B_HEADS):
        max_lse_err = max(
            max_lse_err, abs(Float64(absorbed_lse[i]) - Float64(lse[i]))
        )
        assert_almost_equal(absorbed_lse[i], lse[i], atol=1e-2, rtol=1e-2)
    for i in range(len(out)):
        max_abs_err = max(max_abs_err, abs(Float64(absorbed[i] - out[i])))
        assert_almost_equal(absorbed[i], out[i], atol=1e-2, rtol=2e-2)
    print(
        t"  max_out={max_abs} max_proj_err={max_proj_err}"
        t" max_absorbed_err={max_abs_err} max_absorbed_lse_err={max_lse_err}"
    )


# ===-----------------------------------------------------------------------===#
# NVFP4 latent cache
# ===-----------------------------------------------------------------------===#

# A packed row: the 512-element latent as e2m1 pairs, then the 64 rope dims as
# FP8 bytes.
comptime NV_PACKED_ROW = V_DEPTH // 2 + B_ROPE
# One E4M3 scale per 16 latent elements.
comptime NV_SF_PER_ROW = V_DEPTH // 16
# `quantization_granularity` counts packed bytes: 16 elements are 8 bytes.
comptime NV_QUANT_GRANULARITY = 8


def _nvfp4_value_byte(i: Int) -> UInt8:
    """Byte `i` of the initial packed cache.

    Latent bytes hold any two e2m1 codes; rope bytes stay small finite FP8
    (never the E4M3 NaN encodings 0x7F and 0xFF).
    """
    if i % NV_PACKED_ROW < V_DEPTH // 2:
        return UInt8((i * 37 + 11) % 256)
    var mag = UInt8((i * 13 + 5) % 0x38)
    return mag | (UInt8(0x80) if i % 3 == 0 else UInt8(0))


def _nvfp4_scale_byte(i: Int) -> UInt8:
    """Byte `i` of the initial scale pool: an E4M3 scale in about [0.1, 1]."""
    return UInt8(0x28 + (i * 5) % 24)


def _nvfp4_scale_row(
    scales_lut: List[Int], pages: Int, b: Int, slot: Int
) -> Int:
    """Batch entry `b`'s slot `slot` in the scale pool.

    The pool's blocks are `PAGE_SIZE` rows apart (one layer).
    """
    return scales_lut[b * pages + slot // PAGE_SIZE] * PAGE_SIZE + (
        slot % PAGE_SIZE
    )


def _run_nvfp4_branch[
    dcp_size: Int,
    dcp_interleave: Int,
    sel_dcp: Int = dcp_size,
    sel_interleave: Int = dcp_interleave,
    heads: Int = B_HEADS,
](
    ctx: DeviceContext,
    seq_lens: List[Int],
    cache_len: Int,
    rank: Int,
    q_in: List[Scalar[DType.bfloat16]],
    mut values_out: List[UInt8],
    mut scales_out: List[UInt8],
    mut scales_lut_out: List[Int],
    mut out_out: List[Float32],
    mut lse_out: List[Float32],
    mixed_split: Optional[MixedSplit] = None,
    first_token: Int = 0,
    first_row: Int = 0,
    sel_rank: Int = -1,
) raises:
    """Runs `mla_decode_branch_bf16` over an NVFP4 cache, as the
    `.sparse.nvfp4.cp` op does, for one rank.

    The packed values start as `_nvfp4_value_byte` and the scale pool as
    `_nvfp4_scale_byte`; then each cached position this rank owns gets the
    initial value row and scale row of its global position at its local slot,
    so the ranks hold one cache between them. Each token attends over the
    rows of `_bf16_owned_selection` this rank owns, compacted as local slots:
    value rows first, their scale-pool rows `B_TOPK` columns later, `-1`
    after both and a per-token length. With `sel_dcp` and `sel_rank` the
    selection is instead the rows rank `sel_rank` of a `sel_dcp` group owns
    (`sel_interleave` positions in turn), so a group of one can attend over
    exactly one rank's share at the positions' own slots. Returns the value
    and scale bytes, the scale lookup table, the output
    `[tokens, heads, B_V]` and the LSE.
    """
    comptime bf16 = DType.bfloat16
    comptime fp8 = DType.float8_e4m3fn
    comptime kv_params = KVCacheStaticParams(
        num_heads=1,
        head_size=NV_PACKED_ROW,
        is_mla=True,
        fp8_tail_size=B_ROPE,
    )
    comptime stride = 2 * B_TOPK
    var batch_size = len(seq_lens)
    var q_max = 0
    var total = 0
    for s in seq_lens:
        q_max = max(q_max, s)
        total += s
    var num_keys = cache_len + q_max
    var pages = ceildiv(num_keys, PAGE_SIZE)
    var n_pages = batch_size * pages
    var value_elems = n_pages * PAGE_SIZE * NV_PACKED_ROW
    var scale_elems = n_pages * PAGE_SIZE * NV_SF_PER_ROW
    if B_TOPK > cache_len:
        raise Error("B_TOPK must not exceed the cached keys")

    # The values' table is the identity; the scales' a permutation of it,
    # sized for the whole batch so a slice can index past its own rows.
    var lut_pages = (batch_size + first_row) * pages
    var lut_host = ctx.enqueue_create_host_buffer[DType.uint32](n_pages)
    var slut_host = ctx.enqueue_create_host_buffer[DType.uint32](lut_pages)
    var mult = _coprime_multiplier(lut_pages)
    scales_lut_out = List[Int](length=lut_pages, fill=0)
    for i in range(n_pages):
        lut_host[i] = UInt32(i)
    for i in range(lut_pages):
        var sb = (i * mult + 1) % lut_pages
        slut_host[i] = UInt32(sb)
        scales_lut_out[i] = sb

    var values_host = ctx.enqueue_create_host_buffer[DType.uint8](value_elems)
    for i in range(value_elems):
        values_host[i] = _nvfp4_value_byte(
            first_row * pages * PAGE_SIZE * NV_PACKED_ROW + i
        )
    var scales_host = ctx.enqueue_create_host_buffer[fp8](scale_elems)
    for i in range(scale_elems):
        scales_host[i] = bitcast[fp8, 1](
            SIMD[DType.uint8, 1](
                _nvfp4_scale_byte(
                    first_row * pages * PAGE_SIZE * NV_SF_PER_ROW + i
                )
            )
        )[0]
    var layout = ContextParallelLayout[dcp_size, dcp_interleave](rank)
    for b in range(batch_size):
        for pos in range(cache_len):
            if not layout.owns(pos):
                continue
            var slot = layout.local_slot(pos)
            var src = (first_row + b) * pages * PAGE_SIZE + pos
            var dst = b * pages * PAGE_SIZE + slot
            for d in range(NV_PACKED_ROW):
                values_host[dst * NV_PACKED_ROW + d] = _nvfp4_value_byte(
                    src * NV_PACKED_ROW + d
                )
            var src_s = _nvfp4_scale_row(
                scales_lut_out, pages, first_row + b, pos
            )
            var dst_s = _nvfp4_scale_row(scales_lut_out, pages, b, slot)
            for g in range(NV_SF_PER_ROW):
                scales_host[dst_s * NV_SF_PER_ROW + g] = bitcast[fp8, 1](
                    SIMD[DType.uint8, 1](
                        _nvfp4_scale_byte(src_s * NV_SF_PER_ROW + g)
                    )
                )[0]
    var values_dev = ctx.enqueue_create_buffer[DType.uint8](value_elems)
    ctx.enqueue_copy(values_dev, values_host)
    var scales_dev = ctx.enqueue_create_buffer[fp8](scale_elems)
    ctx.enqueue_copy(scales_dev, scales_host)
    var lut_dev = ctx.enqueue_create_buffer[DType.uint32](n_pages)
    ctx.enqueue_copy(lut_dev, lut_host)
    var slut_dev = ctx.enqueue_create_buffer[DType.uint32](n_pages)
    ctx.enqueue_copy(slut_dev, slut_host)
    var cl_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size)
    var ro_host = ctx.enqueue_create_host_buffer[DType.uint32](batch_size + 1)
    ro_host[0] = 0
    for b in range(batch_size):
        cl_host[b] = UInt32(cache_len)
        ro_host[b + 1] = ro_host[b] + UInt32(seq_lens[b])
    var cl_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size)
    ctx.enqueue_copy(cl_dev, cl_host)
    var ro_dev = ctx.enqueue_create_buffer[DType.uint32](batch_size + 1)
    ctx.enqueue_copy(ro_dev, ro_host)

    # Value rows, then their scale rows, both compacted the same way.
    var idx_host = ctx.enqueue_create_host_buffer[DType.int32](total * stride)
    var len_host = ctx.enqueue_create_host_buffer[DType.int32](total)
    for b in range(batch_size):
        for s in range(seq_lens[b]):
            var t = Int(ro_host[b]) + s
            var owned = _bf16_owned_selection[sel_dcp, sel_interleave](
                sel_rank if sel_rank >= 0 else rank, t + first_token, cache_len
            )
            len_host[t] = Int32(len(owned))
            for i in range(B_TOPK):
                var value_row = Int32(-1)
                var scale_row = Int32(-1)
                if i < len(owned):
                    var slot = layout.local_slot(owned[i])
                    value_row = Int32(b * pages * PAGE_SIZE + slot)
                    scale_row = Int32(
                        _nvfp4_scale_row(scales_lut_out, pages, b, slot)
                    )
                idx_host[t * stride + i] = value_row
                idx_host[t * stride + B_TOPK + i] = scale_row
    var idx_dev = ctx.enqueue_create_buffer[DType.int32](total * stride)
    ctx.enqueue_copy(idx_dev, idx_host)
    var len_dev = ctx.enqueue_create_buffer[DType.int32](total)
    ctx.enqueue_copy(len_dev, len_host)

    var q_n = total * heads * B_Q_DEPTH
    if len(q_in) != q_n:
        raise Error("q_in has the wrong size")
    var q_host = ctx.enqueue_create_host_buffer[bf16](q_n)
    for i in range(q_n):
        q_host[i] = q_in[i]
    var q_dev = ctx.enqueue_create_buffer[bf16](q_n)
    ctx.enqueue_copy(q_dev, q_host)
    var kv_n = total * Q_DEPTH
    var kv_host = ctx.enqueue_create_host_buffer[bf16](kv_n)
    for i in range(kv_n):
        kv_host[i] = Scalar[bf16](
            Float32(((first_token * Q_DEPTH + i) % 61) - 30) * 0.03
        )
    var kv_dev = ctx.enqueue_create_buffer[bf16](kv_n)
    ctx.enqueue_copy(kv_dev, kv_host)
    var wuk_n = heads * V_DEPTH * B_NOPE
    var wuk_host = ctx.enqueue_create_host_buffer[bf16](wuk_n)
    for i in range(wuk_n):
        wuk_host[i] = _bf16_w_uk(i)
    var wuk_dev = ctx.enqueue_create_buffer[bf16](wuk_n)
    ctx.enqueue_copy(wuk_dev, wuk_host)
    var wuv_n = heads * B_V * V_DEPTH
    var wuv_host = ctx.enqueue_create_host_buffer[bf16](wuv_n)
    for i in range(wuv_n):
        wuv_host[i] = _bf16_w_uv(i)
    var wuv_dev = ctx.enqueue_create_buffer[bf16](wuv_n)
    ctx.enqueue_copy(wuv_dev, wuv_host)
    var freqs_n = num_keys * B_ROPE
    var freqs_host = ctx.enqueue_create_host_buffer[DType.float32](freqs_n)
    for i in range(freqs_n):
        freqs_host[i] = Float32(0.5) if i % 2 == 0 else Float32(0.25)
    var freqs_dev = ctx.enqueue_create_buffer[DType.float32](freqs_n)
    ctx.enqueue_copy(freqs_dev, freqs_host)
    var gamma_dev = ctx.enqueue_create_buffer[bf16](V_DEPTH)
    ctx.enqueue_memset(gamma_dev, Scalar[bf16](1.0))
    var out_n = total * heads * B_V
    var out_dev = ctx.enqueue_create_buffer[bf16](out_n)
    ctx.enqueue_memset(out_dev, Scalar[bf16](7.0))
    var lse_dev = ctx.enqueue_create_buffer[DType.float32](total * heads)
    ctx.enqueue_memset(lse_dev, Float32(123.0))
    ctx.synchronize()

    comptime Collection = PagedKVCacheCollection[
        DType.uint8,
        kv_params,
        PAGE_SIZE,
        MutAnyOrigin,
        ImmAnyOrigin,
        ImmAnyOrigin,
        MutAnyOrigin,
        scale_dtype_=fp8,
        quantization_granularity_=NV_QUANT_GRANULARITY,
    ]
    var values_tt = TileTensor(
        values_dev,
        row_major(
            Int64(n_pages),
            Idx[1],
            Int64(NUM_LAYERS),
            Idx[PAGE_SIZE],
            Idx[1],
            Idx[NV_PACKED_ROW],
        ),
    )
    var scales_tt = TileTensor(
        scales_dev,
        row_major(
            Int64(n_pages),
            Idx[1],
            Int64(NUM_LAYERS),
            Idx[PAGE_SIZE],
            Idx[1],
            Idx[NV_SF_PER_ROW],
        ),
    )
    var kv_collection = Collection(
        rebind[Collection.blocks_tt_type](values_tt.as_unsafe_any_origin()),
        TileTensor(cl_dev, row_major(batch_size))
        .as_imm()
        .as_unsafe_any_origin(),
        TileTensor(lut_dev, row_major(batch_size, pages))
        .as_imm()
        .as_unsafe_any_origin(),
        UInt32(q_max),
        UInt32(cache_len),
        rebind[Collection.scales_tt_type](scales_tt.as_unsafe_any_origin()),
        TileTensor(slut_dev, row_major(batch_size, pages))
        .as_imm()
        .as_unsafe_any_origin(),
    )
    var kv_in_tt = TileTensor(
        kv_dev.unsafe_ptr(), row_major((total, Idx[Q_DEPTH]))
    )

    @inline(.always)
    def kv_input_fn[
        width: Int
    ](coords: Coord[Int, Int]) {var kv_in_tt} -> SIMD[bf16, width]:
        return kv_in_tt.load[width=width](coords)

    var decode_rows = 0
    if mixed_split:
        decode_rows = 1
    var scalar_args, scalar_args_buf = _cp_scalar_args[heads, True](
        ctx, seq_lens, cache_len, decode_rows
    )
    mla_decode_branch_bf16[
        mask_str="causal",
        sparse_mla=True,
        skip_masked_tiles=True,
        dcp_size=dcp_size,
        dcp_interleave=dcp_interleave,
        kernels=SM100MLAGraph,
    ](
        TileTensor(
            out_dev.unsafe_ptr(),
            row_major((total, Idx[heads], Idx[B_V])),
        ),
        TileTensor(
            q_dev.unsafe_ptr(),
            row_major((total, Idx[heads], Idx[B_Q_DEPTH])),
        ),
        TileTensor(ro_dev.unsafe_ptr(), row_major(batch_size + 1)),
        TileTensor(freqs_dev.unsafe_ptr(), row_major((num_keys, Idx[B_ROPE]))),
        TileTensor(gamma_dev.unsafe_ptr(), row_major(Idx[V_DEPTH])),
        kv_collection,
        UInt32(0),
        SCALE,
        Float32(1e-6),
        TileTensor(
            wuk_dev.unsafe_ptr(),
            row_major((Idx[heads], Idx[V_DEPTH], Idx[B_NOPE])),
        ),
        TileTensor(
            wuv_dev.unsafe_ptr(),
            row_major((Idx[heads], Idx[B_V], Idx[V_DEPTH])),
        ),
        scalar_args,
        kv_input_fn,
        ctx,
        d_indices=rebind[MutPointer[Int32, MutAnyOrigin]](idx_dev.unsafe_ptr()),
        indices_stride=stride,
        topk_lengths=NonNullPointer[DType.int32](
            len_dev.unsafe_ptr().as_imm().as_unsafe_any_origin()
        ),
        lse_out=NonNullPointer[DType.float32](lse_dev),
        split_len_bound=B_TOPK,
        dcp_rank=rank,
        mixed_split=mixed_split,
    )
    ctx.enqueue_copy(values_host, values_dev)
    ctx.enqueue_copy(scales_host, scales_dev)
    var out_host = ctx.enqueue_create_host_buffer[bf16](out_n)
    ctx.enqueue_copy(out_host, out_dev)
    var lse_host = ctx.enqueue_create_host_buffer[DType.float32](total * heads)
    ctx.enqueue_copy(lse_host, lse_dev)
    ctx.synchronize()

    values_out = List[UInt8](length=value_elems, fill=0)
    for i in range(value_elems):
        values_out[i] = values_host[i]
    scales_out = List[UInt8](length=scale_elems, fill=0)
    for i in range(scale_elems):
        scales_out[i] = bitcast[DType.uint8, 1](SIMD[fp8, 1](scales_host[i]))[0]
    out_out = List[Float32](length=out_n, fill=0)
    for i in range(out_n):
        out_out[i] = out_host[i].cast[DType.float32]()
    lse_out = List[Float32](length=total * heads, fill=0)
    for i in range(total * heads):
        lse_out[i] = lse_host[i]

    _ = values_dev^
    _ = scales_dev^
    _ = lut_dev^
    _ = slut_dev^
    _ = cl_dev^
    _ = ro_dev^
    _ = idx_dev^
    _ = len_dev^
    _ = q_dev^
    _ = kv_dev^
    _ = wuk_dev^
    _ = wuv_dev^
    _ = freqs_dev^
    _ = gamma_dev^
    _ = out_dev^
    _ = lse_dev^
    _ = scalar_args_buf^


def run_nvfp4_cp_store[
    dcp_size: Int, dcp_interleave: Int
](ctx: DeviceContext, seq_lens: List[Int], cache_len: Int) raises:
    """Checks the CP latent store of the NVFP4 branch: values and scales.

    Each rank must store exactly the new tokens it owns: the packed row at
    `local_slot(pos)` with the bytes a group of one stores at `pos`, and its
    32 scales at the local slot's scale-pool row with the scales a group of
    one stores at `pos`'s. Every other value and scale byte keeps the image
    the rank started from.
    """
    print(
        t"nvfp4_cp_store: dcp={dcp_size} interleave={dcp_interleave}"
        t" cache_len={cache_len}"
    )
    var total = 0
    var q_max = 0
    for s in seq_lens:
        total += s
        q_max = max(q_max, s)
    var q = _bf16_plain_q(total)
    var ref_values = List[UInt8]()
    var ref_scales = List[UInt8]()
    var slut = List[Int]()
    var out = List[Float32]()
    var lse = List[Float32]()
    _run_nvfp4_branch[1, 1](
        ctx, seq_lens, cache_len, 0, q, ref_values, ref_scales, slut, out, lse
    )
    var pages = ceildiv(cache_len + q_max, PAGE_SIZE)
    for r in range(dcp_size):
        var got_values = List[UInt8]()
        var got_scales = List[UInt8]()
        _run_nvfp4_branch[dcp_size, dcp_interleave](
            ctx,
            seq_lens,
            cache_len,
            r,
            q,
            got_values,
            got_scales,
            slut,
            out,
            lse,
        )
        var layout = ContextParallelLayout[dcp_size, dcp_interleave](r)
        # The image the rank started from: the initial pattern, with its
        # owned cached positions moved to their local slots.
        var want_values = List[UInt8](length=len(ref_values), fill=0)
        for i in range(len(want_values)):
            want_values[i] = _nvfp4_value_byte(i)
        var want_scales = List[UInt8](length=len(ref_scales), fill=0)
        for i in range(len(want_scales)):
            want_scales[i] = _nvfp4_scale_byte(i)
        for b in range(len(seq_lens)):
            for pos in range(cache_len):
                if not layout.owns(pos):
                    continue
                var slot = layout.local_slot(pos)
                var src = b * pages * PAGE_SIZE + pos
                var dst = b * pages * PAGE_SIZE + slot
                for d in range(NV_PACKED_ROW):
                    want_values[dst * NV_PACKED_ROW + d] = _nvfp4_value_byte(
                        src * NV_PACKED_ROW + d
                    )
                var src_s = _nvfp4_scale_row(slut, pages, b, pos)
                var dst_s = _nvfp4_scale_row(slut, pages, b, slot)
                for g in range(NV_SF_PER_ROW):
                    want_scales[dst_s * NV_SF_PER_ROW + g] = _nvfp4_scale_byte(
                        src_s * NV_SF_PER_ROW + g
                    )
        # Then the new tokens it owns, as the group of one stored them.
        var stored = 0
        for b in range(len(seq_lens)):
            for s in range(seq_lens[b]):
                var pos = cache_len + s
                if not layout.owns(pos):
                    continue
                var slot = layout.local_slot(pos)
                var src = b * pages * PAGE_SIZE + pos
                var dst = b * pages * PAGE_SIZE + slot
                var changed = False
                for d in range(NV_PACKED_ROW):
                    var v = ref_values[src * NV_PACKED_ROW + d]
                    want_values[dst * NV_PACKED_ROW + d] = v
                    changed = changed or v != _nvfp4_value_byte(
                        src * NV_PACKED_ROW + d
                    )
                var src_s = _nvfp4_scale_row(slut, pages, b, pos)
                var dst_s = _nvfp4_scale_row(slut, pages, b, slot)
                var scales_changed = False
                for g in range(NV_SF_PER_ROW):
                    var v = ref_scales[src_s * NV_SF_PER_ROW + g]
                    want_scales[dst_s * NV_SF_PER_ROW + g] = v
                    scales_changed = scales_changed or v != _nvfp4_scale_byte(
                        src_s * NV_SF_PER_ROW + g
                    )
                assert_true(changed, "the plain store left a new row as is")
                assert_true(
                    scales_changed, "the plain store left a new row's scales"
                )
                stored += 1
        var bad_values = 0
        for i in range(len(want_values)):
            if got_values[i] != want_values[i]:
                bad_values += 1
        var bad_scales = 0
        for i in range(len(want_scales)):
            if got_scales[i] != want_scales[i]:
                bad_scales += 1
        print(
            t"  rank={r} stored={stored} mismatched_value_bytes={bad_values}"
            t" mismatched_scale_bytes={bad_scales}"
        )
        assert_true(
            bad_values == 0, "the CP store's values differ from the expected"
        )
        assert_true(
            bad_scales == 0, "the CP store's scales differ from the expected"
        )


def run_nvfp4_cp_owned_rows[
    dcp_size: Int, dcp_interleave: Int, heads: Int = B_HEADS
](ctx: DeviceContext, seq_lens: List[Int], cache_len: Int) raises:
    """Checks the NVFP4 `.cp` branch on compacted owned value and scale rows.

    Each rank, reading its share at local slots through the value and scale
    halves of its index rows, must return exactly, bit for bit, what a group
    of one returns for the same selected positions at their own slots. As in
    `run_bf16_cp_owned_rows`, a token with no rows (token 0) must return LSE
    `-inf` and a zero output, every other a finite LSE, and the ranks' base-2
    LSE merge must match a group of one over the whole selection. That merge
    is exact in the LSE; the NVFP4 kernel multiplies FP8 probabilities by the
    FP8 values, so each rank's output rounds its own normalized probabilities
    and the merged output matches to FP8 precision, within 5% of the output's
    largest magnitude.
    """
    print(
        t"nvfp4_cp_owned_rows: dcp={dcp_size} interleave={dcp_interleave}"
        t" heads={heads}"
        t" cache_len={cache_len}"
    )
    var total = 0
    for s in seq_lens:
        total += s
    var q = _bf16_plain_q[heads](total)
    var values = List[UInt8]()
    var scales = List[UInt8]()
    var slut = List[Int]()
    var ref_out = List[Float32]()
    var ref_lse = List[Float32]()
    _run_nvfp4_branch[1, 1, heads=heads](
        ctx, seq_lens, cache_len, 0, q, values, scales, slut, ref_out, ref_lse
    )
    var n = total * heads
    var merged_m = List[Float64](length=n, fill=min_or_neg_inf[DType.float64]())
    var merged_w = List[Float64](length=n, fill=0)
    var merged_o = List[Float64](length=n * B_V, fill=0)
    var empty_rows = 0
    var short_rows = 0
    var max_abs = Float64(0)
    for r in range(dcp_size):
        var out = List[Float32]()
        var lse = List[Float32]()
        _run_nvfp4_branch[dcp_size, dcp_interleave, heads=heads](
            ctx, seq_lens, cache_len, r, q, values, scales, slut, out, lse
        )
        # The same selected positions, read by a group of one at their own
        # slots: the rank must match it exactly.
        var one_out = List[Float32]()
        var one_lse = List[Float32]()
        _run_nvfp4_branch[
            1,
            1,
            sel_dcp=dcp_size,
            sel_interleave=dcp_interleave,
            heads=heads,
        ](
            ctx,
            seq_lens,
            cache_len,
            0,
            q,
            values,
            scales,
            slut,
            one_out,
            one_lse,
            sel_rank=r,
        )
        var bad = 0
        for i in range(n):
            var same = (
                lse[i] == one_lse[i] or isinf(lse[i]) and isinf(one_lse[i])
            )
            if not same:
                bad += 1
            for d in range(B_V):
                if out[i * B_V + d] != one_out[i * B_V + d]:
                    bad += 1
        assert_true(
            bad == 0,
            String(t"rank {r} differs from a group of one in {bad} values"),
        )
        for t in range(total):
            var length = len(
                _bf16_owned_selection[dcp_size, dcp_interleave](r, t, cache_len)
            )
            if length == 0:
                empty_rows += 1
            elif length < B_TOPK:
                short_rows += 1
            for h in range(heads):
                var i = t * heads + h
                var v = Float64(lse[i])
                if length == 0:
                    assert_true(
                        isinf(v) and v < 0, String(t"empty token LSE {v}")
                    )
                    for d in range(B_V):
                        assert_true(
                            out[i * B_V + d] == 0, "empty token O is not zero"
                        )
                    continue
                assert_true(
                    not isnan(v) and not isinf(v), "token LSE not finite"
                )
                var m_new = max(merged_m[i], v)
                var c_old = exp2(merged_m[i] - m_new)
                var c_new = exp2(v - m_new)
                merged_w[i] = merged_w[i] * c_old + c_new
                for d in range(B_V):
                    var o_old = merged_o[i * B_V + d]
                    merged_o[i * B_V + d] = o_old * c_old + c_new * Float64(
                        out[i * B_V + d]
                    )
                merged_m[i] = m_new
    assert_true(empty_rows >= dcp_size, "no rank had an empty token")
    assert_true(short_rows > 0, "no rank had a partial selection")

    for v in ref_out:
        max_abs = max(max_abs, abs(Float64(v)))
    assert_true(max_abs > 0, "the reference output is all zero")
    var max_out_err = Float64(0)
    var max_lse_err = Float64(0)
    for t in range(total):
        for h in range(heads):
            var i = t * heads + h
            if t == 0:
                assert_true(
                    isinf(ref_lse[i]) and ref_lse[i] < 0, "reference LSE"
                )
                assert_true(merged_w[i] == 0, "a rank had rows for token 0")
                continue
            var lse = merged_m[i] + log2(merged_w[i])
            max_lse_err = max(max_lse_err, abs(lse - Float64(ref_lse[i])))
            assert_almost_equal(lse, Float64(ref_lse[i]), atol=1e-3, rtol=1e-4)
            for d in range(B_V):
                var o = merged_o[i * B_V + d] / merged_w[i]
                var want = Float64(ref_out[i * B_V + d])
                max_out_err = max(max_out_err, abs(o - want))
                assert_almost_equal(o, want, atol=0.05 * max_abs, rtol=0)
    print(
        t"  empty_rows={empty_rows} short_rows={short_rows} max_out={max_abs}"
        t" max_out_err={max_out_err} max_lse_err={max_lse_err}"
    )


def _assert_lse_written(lse: Float32, sentinel: Float32, row: Int) raises:
    assert_true(
        lse != sentinel and not isnan(lse) and not (isinf(lse) and lse > 0),
        String(t"LSE row {row} is unwritten, NaN or +inf: {lse}"),
    )


def _compare_mixed_rows[
    width: Int = B_V, lse_sentinel: Float32 = BF16_LSE_SENTINEL
](
    name: String,
    mixed_out: List[Float32],
    mixed_lse: List[Float32],
    first_token: Int,
    ref_out: List[Float32],
    ref_lse: List[Float32],
    heads: Int,
) raises:
    """Compares the mixed run's rows from `first_token` against the alone
    run's, one row of `len(ref_lse) // heads` tokens, each `width` wide."""
    var tokens = len(ref_lse) // heads
    var max_out_err = Float64(0)
    var max_lse_err = Float64(0)
    for t in range(tokens):
        for h in range(heads):
            var i = t * heads + h
            var m = (first_token + t) * heads + h
            # Both runs start from the sentinel, so an arm that wrote no LSE
            # would return it from both and pass the compare below.
            _assert_lse_written(ref_lse[i], lse_sentinel, m)
            _assert_lse_written(mixed_lse[m], lse_sentinel, m)
            max_lse_err = max(
                max_lse_err, abs(Float64(mixed_lse[m]) - Float64(ref_lse[i]))
            )
            assert_almost_equal(mixed_lse[m], ref_lse[i], atol=1e-2, rtol=1e-3)
            for d in range(width):
                var got = Float64(mixed_out[m * width + d])
                var want = Float64(ref_out[i * width + d])
                max_out_err = max(max_out_err, abs(got - want))
                assert_almost_equal(got, want, atol=2e-2, rtol=2e-2)
    print(
        t"{name}: tokens={tokens} max_out_err={max_out_err}"
        t" max_lse_err={max_lse_err}"
    )


def run_bf16_mixed_split[
    dcp_size: Int,
    dcp_interleave: Int,
    cache_dtype: DType = DType.bfloat16,
](
    ctx: DeviceContext,
    cache_len: Int,
    decode_len: Int = 1,
    prefill_len: Int = 40,
) raises:
    """Checks the BF16 `.cp` branch's two-view split against per-row runs.

    A decode row of `decode_len` tokens and a `prefill_len`-token prefill row
    run together through the split and each row alone, on the same rank of the
    same group, so the alone run's cache image and store ownership match the
    split run's; the split run must match both rows' outputs and LSEs on every
    rank. `cache_dtype` picks a BF16 or a unit-scale FP8 latent cache. The
    prefill row must have the longer query: the page count of its run alone
    is then the mixed run's, which keeps each row's cache pattern aligned.
    """
    print(
        t"bf16_mixed_split: dcp={dcp_size} interleave={dcp_interleave}"
        t" cache_len={cache_len} cache={cache_dtype}"
        t" rows={decode_len}+{prefill_len}"
    )
    var seq_lens = List[Int](decode_len, prefill_len, __list_literal__=None)
    var split = _mixed_split(ctx, seq_lens, cache_len)
    var total = decode_len + prefill_len
    var q = _bf16_plain_q(total)
    var first_token = 0
    for row in range(2):
        var one_lens = List[Int](seq_lens[row], __list_literal__=None)
        var one_q = _bf16_plain_q(seq_lens[row], first_token)
        for r in range(dcp_size):
            var one_words = List[UInt16]()
            var one_out = List[Float32]()
            var one_lse = List[Float32]()
            _run_bf16_branch[dcp_size, dcp_interleave, cache_dtype=cache_dtype](
                ctx,
                one_lens,
                cache_len,
                r,
                one_q,
                one_words,
                one_out,
                one_lse,
                first_token=first_token,
                first_row=row,
            )
            var words = List[UInt16]()
            var out = List[Float32]()
            var lse = List[Float32]()
            _run_bf16_branch[dcp_size, dcp_interleave, cache_dtype=cache_dtype](
                ctx, seq_lens, cache_len, r, q, words, out, lse, split
            )
            _compare_mixed_rows(
                String(t"bf16_mixed_split rank {r} row {row}"),
                out,
                lse,
                first_token,
                one_out,
                one_lse,
                B_HEADS,
            )
        first_token += seq_lens[row]


def run_bf16_mixed_split_round_once[
    dcp_size: Int, dcp_interleave: Int
](ctx: DeviceContext, cache_len: Int) raises:
    """Checks the split views keep `kv_norm_multiply_before_cast`.

    The same mixed batch runs whole and split with the flag on and a
    gamma away from one, where the two rounding orders differ; the
    split run must store the whole run's latent words exactly and
    match its outputs and LSEs.
    """
    print(
        t"bf16_mixed_split_round_once: dcp={dcp_size}"
        t" interleave={dcp_interleave} cache_len={cache_len}"
    )
    var seq_lens = List[Int](1, 40, __list_literal__=None)
    var split = _mixed_split(ctx, seq_lens, cache_len)
    var total = 41
    var q = _bf16_plain_q(total)
    comptime round_once = True
    var gamma = Float32(1.25)
    for r in range(dcp_size):
        var whole_words = List[UInt16]()
        var whole_out = List[Float32]()
        var whole_lse = List[Float32]()
        _run_bf16_branch[
            dcp_size, dcp_interleave, kv_norm_multiply_before_cast=round_once
        ](
            ctx,
            seq_lens,
            cache_len,
            r,
            q,
            whole_words,
            whole_out,
            whole_lse,
            gamma=gamma,
        )
        var words = List[UInt16]()
        var out = List[Float32]()
        var lse = List[Float32]()
        _run_bf16_branch[
            dcp_size, dcp_interleave, kv_norm_multiply_before_cast=round_once
        ](
            ctx,
            seq_lens,
            cache_len,
            r,
            q,
            words,
            out,
            lse,
            split,
            gamma=gamma,
        )
        var bad_words = 0
        for i in range(len(words)):
            if words[i] != whole_words[i]:
                bad_words += 1
        print(t"  rank={r} mismatched_words={bad_words}")
        assert_true(
            bad_words == 0,
            "the split run's latent store differs from the whole run's",
        )
        _compare_mixed_rows(
            String(t"bf16_mixed_split_round_once rank {r}"),
            out,
            lse,
            0,
            whole_out,
            whole_lse,
            B_HEADS,
        )


def run_nvfp4_mixed_split[
    dcp_size: Int, dcp_interleave: Int
](ctx: DeviceContext, cache_len: Int) raises:
    """Checks the NVFP4 `.cp` branch's two-view split against per-row runs.

    A decode row and a 40-token prefill row run together through the split
    and each row alone, on the same rank of the same group, so the alone
    run's cache image and store ownership match the split run's; the split
    run must match both rows' outputs and LSEs on every rank.
    """
    print(
        t"nvfp4_mixed_split: dcp={dcp_size} interleave={dcp_interleave}"
        t" cache_len={cache_len}"
    )
    var seq_lens = List[Int](1, 40, __list_literal__=None)
    var split = _mixed_split(ctx, seq_lens, cache_len)
    var total = 41
    var q = _bf16_plain_q(total)
    var first_token = 0
    for row in range(2):
        var one_lens = List[Int](seq_lens[row], __list_literal__=None)
        var one_q = _bf16_plain_q(seq_lens[row], first_token)
        for r in range(dcp_size):
            var one_values = List[UInt8]()
            var one_scales = List[UInt8]()
            var one_slut = List[Int]()
            var one_out = List[Float32]()
            var one_lse = List[Float32]()
            _run_nvfp4_branch[dcp_size, dcp_interleave](
                ctx,
                one_lens,
                cache_len,
                r,
                one_q,
                one_values,
                one_scales,
                one_slut,
                one_out,
                one_lse,
                first_token=first_token,
                first_row=row,
            )
            var values = List[UInt8]()
            var scales = List[UInt8]()
            var slut = List[Int]()
            var out = List[Float32]()
            var lse = List[Float32]()
            _run_nvfp4_branch[dcp_size, dcp_interleave](
                ctx,
                seq_lens,
                cache_len,
                r,
                q,
                values,
                scales,
                slut,
                out,
                lse,
                split,
            )
            _compare_mixed_rows(
                String(t"nvfp4_mixed_split rank {r} row {row}"),
                out,
                lse,
                first_token,
                one_out,
                one_lse,
                B_HEADS,
            )
        first_token += seq_lens[row]


def run_fused_mixed_split(ctx: DeviceContext, cache_len: Int) raises:
    """Checks the FP8 `.cp` branch's two-view split against per-row runs."""
    print(t"fused_mixed_split: cache_len={cache_len}")
    var seq_lens = List[Int](1, 40, __list_literal__=None)
    var split = _mixed_split(ctx, seq_lens, cache_len)
    var blocks = List[UInt8]()
    var out = List[Float32]()
    var lse = List[Float32]()
    var lengths = List[Int]()
    _run_fused_cp[1, 1](
        ctx, seq_lens, cache_len, 0, blocks, out, lse, lengths, split
    )
    var split_out = out^
    var split_lse = lse^
    var first_token = 0
    for row in range(2):
        var one_lens = List[Int](seq_lens[row], __list_literal__=None)
        var one_blocks = List[UInt8]()
        var one_out = List[Float32]()
        var one_lse = List[Float32]()
        var one_lengths = List[Int]()
        _run_fused_cp[1, 1](
            ctx,
            one_lens,
            cache_len,
            0,
            one_blocks,
            one_out,
            one_lse,
            one_lengths,
            first_token=first_token,
            first_row=row,
        )
        _compare_mixed_rows[width=V_DEPTH](
            String(t"fused_mixed_split row {row}"),
            split_out,
            split_lse,
            first_token,
            one_out,
            one_lse,
            F_HEADS,
        )
        first_token += seq_lens[row]


def main() raises:
    with DeviceContext() as ctx:
        seed(7)
        # The merge property runs on the backend under test: gfx950 reaches
        # the graph's AMD sparse arms, SM10x the `.cp` op's own kernels. The
        # SM100 store and branch-mode cases below stay SM10x-only; gfx950's CP
        # store is covered by test_mla_fused_rope_rmsnorm_cp.mojo and its
        # sparse branch modes by test_mla_k31_sparse_shapes_amd.mojo, so the
        # B200 coverage this file had is unchanged.
        comptime if ctx.target.is_amd_gpu():
            _cp_cases[AMDMLAGraph](ctx)
            # gfx950 splits a mixed step too; each view must match the same
            # rows run alone, on every cache and group shape GLM reaches.
            run_bf16_mixed_split[1, 1](ctx, cache_len=101)
            run_bf16_mixed_split[2, 1](ctx, cache_len=101)
            run_bf16_mixed_split[4, PAGE_SIZE](ctx, cache_len=250)
            # A verify-width decode row and a prefill row just past the
            # decode width, and a cache that crosses a page edge.
            run_bf16_mixed_split[1, 1](
                ctx, cache_len=127, decode_len=3, prefill_len=9
            )
            run_bf16_mixed_split[1, 1](
                ctx, cache_len=250, decode_len=2, prefill_len=130
            )
            # The unit-scale FP8 cache stages Q in FP8, one buffer per view.
            run_bf16_mixed_split[1, 1, DType.float8_e4m3fn](ctx, cache_len=101)
            run_bf16_mixed_split[2, 1, DType.float8_e4m3fn](
                ctx, cache_len=250, decode_len=3, prefill_len=17
            )
            # Each view must keep the caller's round-once latent store.
            run_bf16_mixed_split_round_once[1, 1](ctx, cache_len=101)
            run_bf16_mixed_split_round_once[2, 1](ctx, cache_len=101)
        else:
            comptime if _is_sm10x_gpu(ctx.default_device_info):
                _cp_cases[SM100MLAGraph](ctx)
                # Small top-k: decode rows, then ragged 1-3 token prefill rows.
                run_cp_case[.float8_e4m3fn, .float8_e4m3fn](
                    "fp8_k64_decode", ctx, [1, 1, 1], cache_len=200, topk=64
                )
                run_cp_case[.float8_e4m3fn, .float8_e4m3fn](
                    "fp8_k64_ragged", ctx, [1, 3, 2], cache_len=300, topk=64
                )
                run_cp_case[.bfloat16, .bfloat16](
                    "bf16_k64_ragged", ctx, [2, 1, 3], cache_len=130, topk=64
                )
                run_cp_case[.bfloat16, .float8_e4m3fn](
                    "bf16q_fp8kv_k64_ragged",
                    ctx,
                    [3, 1],
                    cache_len=257,
                    topk=64,
                )
                # GLM's top-k.
                run_cp_case[.float8_e4m3fn, .float8_e4m3fn](
                    "fp8_k2048_ragged",
                    ctx,
                    [1, 2, 3],
                    cache_len=2100,
                    topk=2048,
                )
                run_cp_case[.bfloat16, .bfloat16](
                    "bf16_k2048_ragged", ctx, [2, 1], cache_len=2300, topk=2048
                )
                # The fused branch: CP store + per-token lengths + LSE.
                run_fused_cp_store[4, 1](ctx, [1, 3, 2], cache_len=300)
                run_fused_cp_store[2, PAGE_SIZE](ctx, [2, 3], cache_len=250)
                # The BF16 branch: CP store, latent output and absorbed query.
                run_bf16_cp_store[2, 1](ctx, [1, 3, 2], cache_len=101)
                run_bf16_cp_store[4, PAGE_SIZE](ctx, [2, 3], cache_len=250)
                run_bf16_branch_modes(ctx, [1, 3, 2], cache_len=101)
                # Compacted owned rows, short lengths and an empty token.
                run_bf16_cp_owned_rows[4, 1](ctx, [1, 3, 2], cache_len=101)
                run_bf16_cp_owned_rows[2, PAGE_SIZE](ctx, [2, 3], cache_len=250)
                # The NVFP4 branch: values and scales stored at the local slot,
                # and compacted owned value/scale rows merged across ranks.
                run_nvfp4_cp_store[2, 1](ctx, [1, 3, 2], cache_len=101)
                run_nvfp4_cp_store[8, 1](ctx, [2, 3, 1], cache_len=300)
                run_nvfp4_cp_store[4, PAGE_SIZE](ctx, [2, 3], cache_len=250)
                run_nvfp4_cp_owned_rows[4, 1](ctx, [1, 3, 2], cache_len=101)
                run_nvfp4_cp_owned_rows[8, 1](ctx, [2, 3, 1], cache_len=300)
                run_nvfp4_cp_owned_rows[2, PAGE_SIZE](
                    ctx, [2, 3], cache_len=250
                )
                # Page interleave over several pages. New tokens at 127..129 cross
                # the first page edge from rank 0 to rank 1. At 2047..2050 an
                # 8-rank group's last rank ends its page and rank 0 starts its
                # third, while ranks 1 to 6 store nothing. Over 2051 cached keys
                # the selections reach second-lap slots and rank 0's ragged tail;
                # over 1000 rank 7 holds a partial page.
                run_fused_cp_store[4, PAGE_SIZE](ctx, [2, 3], cache_len=127)
                run_fused_cp_store[8, PAGE_SIZE](ctx, [1, 3, 4], cache_len=2047)
                run_bf16_cp_store[8, PAGE_SIZE](ctx, [1, 3, 4], cache_len=2047)
                run_bf16_cp_owned_rows[8, PAGE_SIZE](
                    ctx, [1, 3, 2], cache_len=2051
                )
                run_nvfp4_cp_store[8, PAGE_SIZE](ctx, [1, 3, 4], cache_len=2047)
                run_nvfp4_cp_owned_rows[8, PAGE_SIZE](
                    ctx, [1, 3, 2], cache_len=1000
                )
                # A DCP group smaller than TP attends its share of the heads:
                # TP8 x DCP4 runs 32 of GLM's 64 per device, TP8 x DCP2 16.
                run_bf16_cp_owned_rows[4, 1, heads=32](
                    ctx, [1, 3, 2], cache_len=101
                )
                run_bf16_cp_owned_rows[2, PAGE_SIZE, heads=16](
                    ctx, [2, 3], cache_len=250
                )
                run_nvfp4_cp_owned_rows[4, 1, heads=32](
                    ctx, [2, 3, 1], cache_len=300
                )
                run_nvfp4_cp_owned_rows[2, PAGE_SIZE, heads=16](
                    ctx, [2, 3], cache_len=250
                )
                # In-flight batching sends prefill rows through the decode
                # step; this row runs past the fold bound beside a decode row.
                run_bf16_cp_owned_rows[4, 1](ctx, [1, 40, 4], cache_len=250)
                run_nvfp4_cp_owned_rows[8, 1](ctx, [1, 40, 4], cache_len=300)
                # A mixed step splits into a decode and a prefill view; each
                # view must match the same rows run alone.
                run_bf16_mixed_split[1, 1](ctx, cache_len=101)
                run_bf16_mixed_split[2, 1](ctx, cache_len=101)
                # The split views must keep the caller's round-once latent
                # store, not silently fall back to rounding before gamma.
                run_bf16_mixed_split_round_once[1, 1](ctx, cache_len=101)
                run_nvfp4_mixed_split[1, 1](ctx, cache_len=101)
                run_nvfp4_mixed_split[2, 1](ctx, cache_len=101)
                run_fused_mixed_split(ctx, cache_len=300)
                # A step can give the `.cp` branch zero tokens; it must
                # return at its guard and leave the cache unchanged.
                run_fused_cp_store[2, 1](ctx, [0], cache_len=250)
