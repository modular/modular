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
"""Wall-clock per-call time of GLM-5.3-Flash's DSA attention decode kernels.

Target: AI100 (aic100) or AI200 (aic200), `DRAGONFLY_NUM_CORES` NSPs, at the TP8
per-device decode shape: 8 MLA heads over the 512-wide latent cache, and the
replicated indexer (32 index heads of 128, int8 index keys with one fp16 scale
per 4-token pool, top-512 pools), 128-token pages, one layer.

Every decode step has each sequence one token past a context of `context - 1`
tokens, so the step closes a pool (the most work the ring does) and the
indexer scores `context / 4` pools. Sequences take scattered pages.

`stage` rows time each launch of the separate decode path on its own, through
the launchers the registered ops call: `store_latent`, the indexer's
`ring_close`, `store_pooled` (of the closed pool), `seed_tail`, `scores`,
`select` (and its merge launch past 65536 tokens), `expand`, and
`sparse_mla`. `sequence` is all of them per step, back to back.

`ab_fused` and `ab_sequence` time the fused launch and the launches it
replaces in alternating windows of one run; `ab_fused_enqueue` and
`ab_sequence_enqueue` are the host time the same windows spend enqueuing,
before they synchronize.

Each row is `RUNS` timed windows after one untimed warm-up window; a window
enqueues `launches` back-to-back calls and synchronizes once, and its time is
divided by `launches`. Every context runs with the known-answer model's page
table width (`MODEL_PAGES`), so a short context takes the model's cores per
unit in the sparse MLA.

One line per row:

```text
DSABENCH,<row>,<shape>,mean_us=..,min_us=..,max_us=..,n=..,launches=..
```
"""

from std.math import ceildiv, max, min
from std.os import getenv
from std.time import perf_counter_ns

from max.gpu.host import DeviceBuffer, DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.glm53.indexer import (
    F32Ptr,
    GLM53_INDEX_DIM,
    GLM53_INDEX_HEADS,
    GLM53_INDEX_KPOOL,
    GLM53_INDEX_PAGE,
    GLM53_INDEX_POOL_TOPK,
    GLM53_INDEX_ROW,
    GLM53_INDEX_SELECTION_WIDTH,
    glm53_index_mnp,
    glm53_index_scores,
    glm53_index_select,
    glm53_kpool_expand_topk,
    glm53_kpool_ring_close,
    glm53_kpool_seed_tail,
    glm53_store_pooled,
)
from builtin_kernels.qaic.attention.mha_ragged_paged import (
    fa_ragged_paged_thread_mask,
    sparse_decode_cores_per_unit,
)
from builtin_kernels.qaic.glm53.mla import (
    GLM53_MLA_LATENT_DIM,
    GLM53_MLA_PAGE,
    _mla_sparse_hmx_entry,
    mla_store_latent,
)
from builtin_kernels.qaic.glm53.dsa_decode_core import (
    dsa_decode_core,
    dsa_merge_scratch_words,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime RUNS: Int = 10
comptime MLA_HEADS: Int = 8
"""MLA heads per SoC at TP8 (64 / 8)."""
comptime MLA_SCALE: Float16 = 0.0625
comptime LATENT_EPS: Float32 = 1e-6
comptime MODEL_PAGES: Int = 64
"""Page-table width of the known-answer model (8192 tokens of 128): a short
context still sees the model's page table, so its sparse MLA takes the
model's cores per unit."""


def _report(row: String, shape: String, times_us: List[Float64], launches: Int):
    var total = Float64(0)
    var low = times_us[0]
    var high = times_us[0]
    for t in times_us:
        total += t
        low = min(low, t)
        high = max(high, t)
    print(
        "DSABENCH,",
        row,
        ",",
        shape,
        ",mean_us=",
        total / Float64(len(times_us)),
        ",min_us=",
        low,
        ",max_us=",
        high,
        ",n=",
        len(times_us),
        ",launches=",
        launches,
        sep="",
    )


@inline(.always)
def _next(mut seed: UInt32) -> Float32:
    seed = seed * 1103515245 + 12345
    return Float32(Int(seed >> 8) % 1000001) * 1e-6


def _random_buffer[
    dtype: DType
](
    ctx: DeviceContext,
    count: Int,
    mut seed: UInt32,
    low: Float32,
    high: Float32,
) raises -> DeviceBuffer[dtype]:
    """A device buffer of `count` values drawn from `[low, high)` (rounded
    to the nearest integer for integer types)."""
    var host = ctx.enqueue_create_host_buffer[dtype](max(count, 1))
    ctx.synchronize()
    var ptr = host.unsafe_ptr()
    for i in range(count):
        var value = low + (high - low) * _next(seed)
        comptime if dtype.is_integral():
            ptr.unsafe_offset(i)[] = Scalar[dtype](Int(value))
        else:
            ptr.unsafe_offset(i)[] = value.cast[dtype]()
    var device = ctx.enqueue_create_buffer[dtype](max(count, 1))
    ctx.enqueue_copy(device, host)
    ctx.synchronize()
    return device^


def _int_buffer[
    dtype: DType
](ctx: DeviceContext, values: List[Int]) raises -> DeviceBuffer[dtype]:
    var host = ctx.enqueue_create_host_buffer[dtype](max(len(values), 1))
    ctx.synchronize()
    for i in range(len(values)):
        host[i] = Scalar[dtype](values[i])
    var device = ctx.enqueue_create_buffer[dtype](max(len(values), 1))
    ctx.enqueue_copy(device, host)
    ctx.synchronize()
    return device^


struct DecodeCase:
    """One decode step's operands and caches: `batch` sequences, each one
    token past `context - 1` cached tokens."""

    var batch: Int
    var context: Int
    var cache_length: Int
    var max_pages: Int
    var mnp: Int
    var shape: String
    # Indexer operands.
    var q: DeviceBuffer[.float16]
    var qs: DeviceBuffer[.float32]
    var merge: DeviceBuffer[.int32]
    var fused_selection: DeviceBuffer[.int32]
    var k: DeviceBuffer[.float16]
    var gate: DeviceBuffer[.float16]
    var ape: DeviceBuffer[.float32]
    var tail: DeviceBuffer[.float16]
    var codes: DeviceBuffer[.int8]
    var scales: DeviceBuffer[.float16]
    var ring_pooled: DeviceBuffer[.float16]
    var closed: DeviceBuffer[.int32]
    var scores: DeviceBuffer[.float32]
    var pool_ids: DeviceBuffer[.int32]
    var selection: DeviceBuffer[.int32]
    # MLA operands.
    var latent: DeviceBuffer[.float16]
    var gamma: DeviceBuffer[.float16]
    var latent_cache: DeviceBuffer[.float16]
    var q_latent: DeviceBuffer[.float16]
    var o_latent: DeviceBuffer[.float16]
    var fused_o_latent: DeviceBuffer[.float16]
    # Step metadata.
    var row_offsets: DeviceBuffer[.uint32]
    var cache_lengths: DeviceBuffer[.uint32]
    var lut: DeviceBuffer[.uint32]
    var slots: DeviceBuffer[.uint32]
    var ring_offsets: DeviceBuffer[.uint32]

    def __init__(out self, ctx: DeviceContext, batch: Int, context: Int) raises:
        self.batch = batch
        self.context = context
        self.cache_length = context - 1
        self.max_pages = max(ceildiv(context, GLM53_MLA_PAGE), MODEL_PAGES)
        self.mnp = glm53_index_mnp(context // GLM53_INDEX_KPOOL)
        self.shape = String("b", batch, "_ctx", context)
        var pages = batch * self.max_pages
        var seed: UInt32 = UInt32(20261031 + batch * 131 + context)
        comptime H = GLM53_INDEX_HEADS
        comptime D = GLM53_INDEX_DIM
        comptime L = GLM53_MLA_LATENT_DIM
        comptime KP = GLM53_INDEX_KPOOL
        self.q = _random_buffer[.float16](ctx, batch * H * D, seed, -1, 1)
        self.qs = _random_buffer[.float32](ctx, batch * H, seed, -0.2, 0.2)
        self.merge = ctx.enqueue_create_buffer[.int32](
            dsa_merge_scratch_words(batch)
        )
        self.fused_selection = ctx.enqueue_create_buffer[.int32](
            batch * GLM53_INDEX_SELECTION_WIDTH
        )
        self.k = _random_buffer[.float16](ctx, batch * D, seed, -1, 1)
        self.gate = _random_buffer[.float16](ctx, batch * D, seed, -2, 2)
        self.ape = _random_buffer[.float32](ctx, KP * D, seed, -0.5, 0.5)
        self.tail = _random_buffer[.float16](
            ctx, batch * 2 * KP * D, seed, -1, 1
        )
        self.codes = _random_buffer[.int8](
            ctx, pages * GLM53_INDEX_PAGE * GLM53_INDEX_ROW, seed, -127, 128
        )
        self.scales = _random_buffer[.float16](
            ctx, pages * GLM53_INDEX_PAGE, seed, 0.005, 0.02
        )
        self.ring_pooled = ctx.enqueue_create_buffer[.float16](batch * D)
        self.closed = ctx.enqueue_create_buffer[.int32](batch)
        self.scores = ctx.enqueue_create_buffer[.float32](batch * self.mnp)
        self.pool_ids = ctx.enqueue_create_buffer[.int32](
            batch * GLM53_INDEX_POOL_TOPK
        )
        self.selection = ctx.enqueue_create_buffer[.int32](
            batch * GLM53_INDEX_SELECTION_WIDTH
        )
        self.latent = _random_buffer[.float16](ctx, batch * L, seed, -2, 2)
        self.gamma = _random_buffer[.float16](ctx, L, seed, 0.5, 1.5)
        self.latent_cache = _random_buffer[.float16](
            ctx, pages * GLM53_MLA_PAGE * L, seed, -1, 1
        )
        self.q_latent = _random_buffer[.float16](
            ctx, batch * MLA_HEADS * L, seed, -1, 1
        )
        self.o_latent = ctx.enqueue_create_buffer[.float16](
            batch * MLA_HEADS * L
        )
        self.fused_o_latent = ctx.enqueue_create_buffer[.float16](
            batch * MLA_HEADS * L
        )
        var offsets = List[Int]()
        var lengths = List[Int]()
        var slot_rows = List[Int]()
        for b in range(batch + 1):
            offsets.append(b)
        for b in range(batch):
            lengths.append(self.cache_length)
            # Distinct, unsorted ring rows.
            slot_rows.append((b * 5 + 3) % (batch + 1))
        # Page `i` of sequence `b`: interleaved across sequences and walked
        # backwards, so no sequence's pages are contiguous.
        var table = List[Int]()
        for b in range(batch):
            for i in range(self.max_pages):
                table.append((self.max_pages - 1 - i) * batch + b)
        self.row_offsets = _int_buffer[.uint32](ctx, offsets)
        self.cache_lengths = _int_buffer[.uint32](ctx, lengths)
        self.lut = _int_buffer[.uint32](ctx, table)
        self.slots = _int_buffer[.uint32](ctx, slot_rows)
        self.ring_offsets = _int_buffer[.uint32](ctx, offsets)
        # The tail ring has one row per slot; slots go up to `batch`.
        self.tail = _random_buffer[.float16](
            ctx, (batch + 1) * 2 * KP * D, seed, -1, 1
        )

    def store_latent(mut self, ctx: DeviceContext) raises:
        mla_store_latent(
            self.latent.unsafe_ptr().as_unsafe_any_origin(),
            self.gamma.unsafe_ptr().as_unsafe_any_origin(),
            self.latent_cache.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.max_pages,
            1,
            0,
            self.batch,
            self.batch,
            GLM53_MLA_LATENT_DIM,
            LATENT_EPS,
            ctx,
        )

    def ring_close(mut self, ctx: DeviceContext) raises:
        glm53_kpool_ring_close(
            ctx,
            self.ring_pooled.unsafe_ptr().as_unsafe_any_origin(),
            self.closed.unsafe_ptr().as_unsafe_any_origin(),
            self.tail.unsafe_ptr().as_unsafe_any_origin(),
            self.k.unsafe_ptr().as_unsafe_any_origin(),
            self.gate.unsafe_ptr().as_unsafe_any_origin(),
            self.ape.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.slots.unsafe_ptr().as_unsafe_any_origin(),
            self.batch,
        )

    def store_pooled(mut self, ctx: DeviceContext) raises:
        glm53_store_pooled(
            ctx,
            self.ring_pooled.unsafe_ptr().as_unsafe_any_origin(),
            self.ring_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.closed.unsafe_ptr().as_unsafe_any_origin(),
            self.codes.unsafe_ptr().as_unsafe_any_origin(),
            self.scales.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.batch,
            self.max_pages,
            1,
            0,
        )

    def seed_tail(mut self, ctx: DeviceContext) raises:
        glm53_kpool_seed_tail(
            ctx,
            self.tail.unsafe_ptr().as_unsafe_any_origin(),
            self.k.unsafe_ptr().as_unsafe_any_origin(),
            self.gate.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.slots.unsafe_ptr().as_unsafe_any_origin(),
            self.batch,
        )

    def score(mut self, ctx: DeviceContext) raises:
        glm53_index_scores[32](
            ctx,
            self.scores.unsafe_ptr().as_unsafe_any_origin(),
            self.mnp,
            self.q.unsafe_ptr().as_unsafe_any_origin(),
            self.qs.unsafe_ptr().as_unsafe_any_origin(),
            self.codes.unsafe_ptr().as_unsafe_any_origin(),
            self.scales.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.batch,
            1,
            self.max_pages,
            1,
            0,
            self.context // GLM53_INDEX_KPOOL,
        )

    def select(mut self, ctx: DeviceContext) raises:
        glm53_index_select(
            ctx,
            self.pool_ids.unsafe_ptr().as_unsafe_any_origin(),
            self.scores.unsafe_ptr().as_unsafe_any_origin(),
            self.mnp,
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.batch,
            self.batch,
            self.context // GLM53_INDEX_KPOOL,
        )

    def expand(mut self, ctx: DeviceContext) raises:
        glm53_kpool_expand_topk(
            ctx,
            self.selection.unsafe_ptr().as_unsafe_any_origin(),
            self.pool_ids.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.batch,
            self.batch,
        )

    def sparse_mla[unit: Int](mut self, ctx: DeviceContext) raises:
        """`mla_sparse_attention`'s launch at its cores per unit, `unit`
        (one entry, so the module keeps few D=512 attention kernels)."""
        var live_blocks = min(
            ceildiv(GLM53_INDEX_SELECTION_WIDTH, GLM53_MLA_PAGE), self.max_pages
        )
        if (
            sparse_decode_cores_per_unit(
                self.batch, 1, live_blocks, DRAGONFLY_NUM_CORES, True
            )
            != unit
        ):
            raise Error("bench_glm53_dsa: sparse MLA unit mismatch")
        comptime kernel = _mla_sparse_hmx_entry[
            DRAGONFLY_NUM_CORES,
            MLA_HEADS,
            0 if unit == DRAGONFLY_NUM_CORES else unit,
        ]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(
                num_cores=DRAGONFLY_NUM_CORES,
                core_thread_mask=UInt32(
                    fa_ragged_paged_thread_mask[n_kv_heads=1]()
                ),
            ),
            compiled,
            self.q_latent.unsafe_ptr().as_unsafe_any_origin(),
            self.latent_cache.unsafe_ptr().as_unsafe_any_origin(),
            self.o_latent.unsafe_ptr().as_unsafe_any_origin(),
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.max_pages,
            1,
            UInt32(0),
            self.batch,
            MLA_SCALE,
            self.selection.unsafe_ptr().as_unsafe_any_origin(),
        )

    def fused[unit: Int](mut self, ctx: DeviceContext) raises:
        """The fused decode op's one launch for the same step."""
        dsa_decode_core[MLA_HEADS, only_unit_cores=unit](
            ctx,
            self.latent.unsafe_ptr().as_unsafe_any_origin(),
            self.gamma.unsafe_ptr().as_unsafe_any_origin(),
            self.latent_cache.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.max_pages,
            1,
            self.q_latent.unsafe_ptr().as_unsafe_any_origin(),
            self.fused_o_latent.unsafe_ptr().as_unsafe_any_origin(),
            self.q.unsafe_ptr().as_unsafe_any_origin(),
            # `qs` itself, so both of its factors are 1 and the two paths
            # score alike.
            self.qs.unsafe_ptr().as_unsafe_any_origin(),
            self.k.unsafe_ptr().as_unsafe_any_origin(),
            self.gate.unsafe_ptr().as_unsafe_any_origin(),
            self.ape.unsafe_ptr().as_unsafe_any_origin(),
            self.tail.unsafe_ptr().as_unsafe_any_origin(),
            self.slots.unsafe_ptr().as_unsafe_any_origin(),
            self.codes.unsafe_ptr().as_unsafe_any_origin(),
            self.scales.unsafe_ptr().as_unsafe_any_origin(),
            self.lut.unsafe_ptr().as_unsafe_any_origin(),
            self.max_pages,
            1,
            self.row_offsets.unsafe_ptr().as_unsafe_any_origin(),
            self.cache_lengths.unsafe_ptr().as_unsafe_any_origin(),
            self.merge.unsafe_ptr().as_unsafe_any_origin(),
            self.fused_selection.unsafe_ptr().as_unsafe_any_origin(),
            0,
            self.batch,
            1.0,
            1.0,
            LATENT_EPS,
            MLA_SCALE,
        )

    def sequence[unit: Int](mut self, ctx: DeviceContext) raises:
        """The separate decode path's launches for one step, in the model's
        order."""
        self.ring_close(ctx)
        self.store_pooled(ctx)
        self.seed_tail(ctx)
        self.score(ctx)
        self.select(ctx)
        self.expand(ctx)
        self.store_latent(ctx)
        self.sparse_mla[unit](ctx)


def _stage_names() -> List[String]:
    return [
        "store_latent",
        "ring_close",
        "store_pooled",
        "seed_tail",
        "scores",
        "select",
        "expand",
        "sparse_mla",
        "sequence",
    ]


def _run_stage[
    unit: Int
](mut decode_case: DecodeCase, ctx: DeviceContext, stage: Int) raises:
    if stage == 0:
        decode_case.store_latent(ctx)
    elif stage == 1:
        decode_case.ring_close(ctx)
    elif stage == 2:
        decode_case.store_pooled(ctx)
    elif stage == 3:
        decode_case.seed_tail(ctx)
    elif stage == 4:
        decode_case.score(ctx)
    elif stage == 5:
        decode_case.select(ctx)
    elif stage == 6:
        decode_case.expand(ctx)
    elif stage == 7:
        decode_case.sparse_mla[unit](ctx)
    else:
        decode_case.sequence[unit](ctx)


def _profile[unit: Int](ctx: DeviceContext, batch: Int, context: Int) raises:
    var decode_case = DecodeCase(ctx, batch, context)
    # Real selections for the sparse MLA rows.
    decode_case.sequence[unit](ctx)
    ctx.synchronize()
    var launches = 10 if context <= 16384 else 4
    var names = _stage_names()
    for stage in range(len(names)):
        var times_us = List[Float64]()
        for run in range(RUNS + 1):
            var start = perf_counter_ns()
            for _ in range(launches):
                _run_stage[unit](decode_case, ctx, stage)
            ctx.synchronize()
            var end = perf_counter_ns()
            if run > 0:
                times_us.append(
                    Float64(Int(end - start)) / (Float64(launches) * 1000.0)
                )
        _report(
            String("stage_", names[stage]),
            decode_case.shape,
            times_us,
            launches,
        )


def _differing[
    dtype: DType
](
    ctx: DeviceContext,
    a: DeviceBuffer[dtype],
    b: DeviceBuffer[dtype],
    count: Int,
) raises -> Int:
    var host_a = ctx.enqueue_create_host_buffer[dtype](count)
    var host_b = ctx.enqueue_create_host_buffer[dtype](count)
    ctx.enqueue_copy(host_a, a)
    ctx.enqueue_copy(host_b, b)
    ctx.synchronize()
    var differing = 0
    for i in range(count):
        if host_a[i] != host_b[i]:
            differing += 1
    return differing


def _ab[unit: Int](ctx: DeviceContext, batch: Int, context: Int) raises:
    """The fused launch against the launches it replaces, in alternating
    windows of the same run."""
    var decode_case = DecodeCase(ctx, batch, context)
    # Both paths from the same caches: the step is idempotent (its token's
    # latent row, closed pool and ring slots are rewritten with the same
    # values), so their outputs must agree bit for bit.
    decode_case.sequence[unit](ctx)
    decode_case.fused[unit](ctx)
    ctx.synchronize()
    var mismatches = _differing(
        ctx,
        decode_case.o_latent,
        decode_case.fused_o_latent,
        batch * MLA_HEADS * GLM53_MLA_LATENT_DIM,
    ) + _differing(
        ctx,
        decode_case.selection,
        decode_case.fused_selection,
        batch * GLM53_INDEX_SELECTION_WIDTH,
    )
    print(
        "DSABENCH,ab_check,",
        decode_case.shape,
        ",fused_vs_sequence_differing=",
        mismatches,
        sep="",
    )
    var launches = 10 if context <= 16384 else 4
    var fused_us = List[Float64]()
    var sequence_us = List[Float64]()
    var fused_host_us = List[Float64]()
    var sequence_host_us = List[Float64]()
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        for _ in range(launches):
            decode_case.fused[unit](ctx)
        var fused_enqueued = perf_counter_ns()
        ctx.synchronize()
        var middle = perf_counter_ns()
        for _ in range(launches):
            decode_case.sequence[unit](ctx)
        var sequence_enqueued = perf_counter_ns()
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            var per_launch = Float64(launches) * 1000.0
            fused_us.append(Float64(Int(middle - start)) / per_launch)
            sequence_us.append(Float64(Int(end - middle)) / per_launch)
            fused_host_us.append(
                Float64(Int(fused_enqueued - start)) / per_launch
            )
            sequence_host_us.append(
                Float64(Int(sequence_enqueued - middle)) / per_launch
            )
    _report("ab_fused", decode_case.shape, fused_us, launches)
    _report("ab_sequence", decode_case.shape, sequence_us, launches)
    _report("ab_fused_enqueue", decode_case.shape, fused_host_us, launches)
    _report(
        "ab_sequence_enqueue", decode_case.shape, sequence_host_us, launches
    )


def empty_kernel(output: Pointer[Float32, MutUnsafeAnyOrigin]):
    """Returns at once on every thread: the cost of a launch and nothing else.
    """
    return


def _bench_launch_floor(ctx: DeviceContext) raises:
    var buffer = ctx.enqueue_create_buffer[.float32](32)
    var output = buffer.unsafe_ptr().as_unsafe_any_origin()
    var times_us = List[Float64]()
    comptime launches = 20
    for run in range(RUNS + 1):
        var start = perf_counter_ns()
        for _ in range(launches):
            var compiled = ctx.compile_function[empty_kernel]()
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                compiled,
                output,
            )
        ctx.synchronize()
        var end = perf_counter_ns()
        if run > 0:
            times_us.append(
                Float64(Int(end - start)) / (Float64(launches) * 1000.0)
            )
    _report("empty_kernel", "launch_floor", times_us, launches)


comptime _LIVE_BLOCKS = ceildiv(GLM53_INDEX_SELECTION_WIDTH, GLM53_MLA_PAGE)
comptime _B1_UNIT = sparse_decode_cores_per_unit(
    1, 1, _LIVE_BLOCKS, DRAGONFLY_NUM_CORES, True
)
"""Cores per unit of the attention at decode batch 1 (a full selection)."""
comptime _B8_UNIT = sparse_decode_cores_per_unit(
    8, 1, _LIVE_BLOCKS, DRAGONFLY_NUM_CORES, True
)


def _contexts() raises -> List[Int]:
    """Contexts from `GLM53_DSA_CONTEXTS` (comma separated), else 64 to
    128k."""
    var spec = getenv("GLM53_DSA_CONTEXTS", "")
    var out = List[Int]()
    if spec == "":
        out = [64, 256, 1024, 4096, 16384, 65536, 131072]
        return out^
    for part in spec.split(","):
        out.append(Int(String(part)))
    return out^


def main() raises:
    var mode = getenv("GLM53_DSA_BENCH", "all")
    with DeviceContext.qaic() as ctx:
        _bench_launch_floor(ctx)
        if mode == "all" or mode == "ab":
            for context in _contexts():
                _ab[_B1_UNIT](ctx, 1, context)
                _ab[_B8_UNIT](ctx, 8, context)
        if mode == "all" or mode == "profile":
            for context in _contexts():
                _profile[_B1_UNIT](ctx, 1, context)
                _profile[_B8_UNIT](ctx, 8, context)
