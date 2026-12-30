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

"""Split-K partition-count heuristics for MHA and MLA decode kernels.

Exposes per-backend functions that decide how many partitions the decode
split-K loop should run across, plus num_keys-independent upper bounds used
to launch graph-stable decode grids whose extra partitions early-return in
the kernel. CUDA uses a simple SM-fill target clamped to the single-warp
reducer limit; HIP (MI355X) uses a wave-aligned formula tuned for both MHA
and MLA decode shapes.
"""

from std.bit import next_power_of_two, prev_power_of_two
from max.gpu.host import DeviceContext
from std.math import align_up, ceildiv, clamp

# The split-K reducer's `MAX_PARTITIONS` limit.
comptime MAX_HIP_PARTITIONS = 256

# Block-M of the AMD BF16 MLA decode kernel: one 16x16x32 MMA row tile
# (`flare_mla_decoding_dispatch`). The BF16 sparse arm's partition count
# (`amd_sparse_mla_bf16_num_partitions`) uses it so its split matches the
# launch.
# TODO(KERN-3871): the dense AMD BF16 decode's default count assumes block-M
# 32 (`flare_mla_decoding_dispatch`), so above 16 heads it sizes the split for
# half the workgroups it launches. Fixing it changes every dense BF16 MLA
# decode split and needs its own A/B.
comptime AMD_MLA_BF16_DECODE_BLOCK_M = 16


@inline(.always)
def _bucket_partitions(n: Int) -> Int:
    """Bucket a partition count up to a fixed grid-shape ladder.

    Power-of-two bucketing leaves a 2x gap between 64 and 128, meaningful
    for h=64 / h=128 shapes where the target landing point is often in the
    65..127 range and 128 is wasteful. We insert mid-points {48, 96} to
    halve the worst-case over-partitioning above 32 while keeping the
    bucket count small enough for HIP graph capture.

    Ladder: 1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 192, 256.

    The SM100 path has an analogous helper, `_bucket_num_partitions` in
    `nvidia/sm100/mla_decode_dispatch.mojo`, with a different ladder
    (top = `half_sms`, parameterized on GPU SM count), driven by SM100's
    wave-fill target instead of an AMD-reducer hard cap. They aren't
    shared because the constraints differ; the pattern is the same.
    """
    if n <= 32:
        return next_power_of_two(n)
    if n <= 48:
        return 48
    if n <= 64:
        return 64
    if n <= 96:
        return 96
    if n <= 128:
        return 128
    if n <= 192:
        return 192
    return 256


def cuda_mha_decoding_max_num_partitions(
    batch_size: Int,
    heads_per_group: Int,
    sm_count: Int,
) -> Int:
    """Returns the num_keys-independent upper bound on CUDA decode split-K partitions.

    Targets one partition per idle SM, clamped to [1, 32]: the 32 ceiling is
    the MHA split-K reducer's single-warp WARP_SIZE limit and the lower bound
    guards the large-batch case where `batch_size * heads_per_group > sm_count`
    would otherwise drive the SM term to zero. Not rounded to a power of two
    so an exact target avoids over-partitioning.

    Args:
        batch_size: Number of decode requests in the batch.
        heads_per_group: Query heads sharing each kv-head group (kv_num_heads for MHA).
        sm_count: Device multiprocessor count used to size the SM-fill target.

    Returns:
        Partition count clamped to [1, 32], used as the upper bound for every num_keys.
    """
    # num_keys-independent partition target: fill one partition per idle SM,
    # clamped to [1, 32]. The 32 ceiling is the MHA split-K reducer's
    # single-warp WARP_SIZE limit; the lower bound of 1 guards the case where
    # batch_size * heads_per_group > sm_count drives the SM term to 0
    # (large-batch decode), which would otherwise return 0 partitions and
    # divide by zero downstream in get_start_and_end_for_partitions. Not rounded
    # to a power of two: the reducer handles any count in [1, 32], so an exact
    # target avoids over-partitioning (e.g. 17 -> 32). The actual count
    # (cuda_mha_decoding_num_partitions) only further mins this with
    # num_keys // 512, so this is the upper bound for every num_keys -- used to
    # launch a num_keys-independent (graph-stable) decode grid whose extra
    # partitions early-return in the kernel.
    return clamp(sm_count // (batch_size * heads_per_group), 1, 32)


def cuda_mha_decoding_num_partitions(
    batch_size: Int,
    num_keys: Int,
    heads_per_group: Int,
    sm_count: Int,
) -> Int:
    """Returns the CUDA decode split-K partition count for the given shape.

    Takes the num_keys-independent upper bound from
    `cuda_mha_decoding_max_num_partitions` and further limits it so each
    partition spans at least 512 keys. The `max(1, ...)` floor preserves the
    >= 1 guard when `num_keys < 512`.

    Args:
        batch_size: Number of decode requests in the batch.
        num_keys: Number of key cache entries to scan.
        heads_per_group: Query heads sharing each kv-head group (kv_num_heads for MHA).
        sm_count: Device multiprocessor count used to size the SM-fill target.

    Returns:
        Partition count in [1, 32] further limited by `num_keys // 512`.
    """
    # The num_keys-independent upper bound, further limited so each partition
    # spans at least 512 keys. Deriving from the max keeps the SM-fill target
    # and the [1, 32] clamp in one place, so max >= actual holds by
    # construction. The max(1, ...) floor preserves the >= 1 guard when
    # num_keys < 512 (a 0 here divides by zero downstream).
    return min(
        cuda_mha_decoding_max_num_partitions(
            batch_size, heads_per_group, sm_count
        ),
        max(1, num_keys // 512),
    )


# The decode fold envelope: S>1 with more query heads per device routes to
# MLA prefill instead (see `mla_decode_max_seq_len` in mla.mojo), so the fold
# helper's two-tile rule only applies at or below this head count.
comptime AMD_MLA_DECODE_FOLD_MAX_NUM_HEADS = 16

# Query tokens (S) the MTP fold carries with one kernel per S, up to the
# `MLA_DECODE_MAX_SEQ_LEN` chokepoint in mla.mojo.
comptime AMD_MLA_DECODE_MTP_SEQ_LEN = 8

# Query tokens (S) a short prompt chunk pads up to on the absorbed decode path.
# A chunk over a long cached context folds H*S rows across grid.y M-tiles of
# the spill-free geometry, so its query width is a padding ceiling rather than
# a kernel count; `mla_decode_max_seq_len` routes up to this to decode.
comptime AMD_MLA_DECODE_FOLD_MAX_SEQ_LEN = 128


def amd_mla_decode_fold_seq_len_bucket(q_seq_len: Int) -> Int:
    """Returns the query width a short prompt chunk's launch pads its rows up to.

    `AMDMLA.decode_dispatch` folds 8 < S <= `AMD_MLA_DECODE_FOLD_MAX_SEQ_LEN`
    on a padding ceiling (16, 32, 64 or 128), not on the raw S, so the grid it
    launches and the split-K count it derives come from the ceiling. Every
    host-side producer of that count derives it from this function too.

    Args:
        q_seq_len: Folded query tokens per sequence (S); 1 is plain decode.

    Returns:
        `q_seq_len` itself on the MTP ladder (S <= 8), else the smallest
        power-of-two ceiling >= S starting at 16. Only the fold envelope's
        16/32/64/128 buckets launch; the host gate rejects a wider S.
    """
    if q_seq_len <= AMD_MLA_DECODE_MTP_SEQ_LEN:
        return q_seq_len
    return max(16, next_power_of_two(q_seq_len))


def amd_mla_decode_fold_m_tile_rows(num_heads: Int, q_seq_len: Int) -> Int:
    """Returns the rows per grid.y M-tile the AMD MLA decode token-fold launch uses.

    Up to `AMD_MLA_DECODE_MTP_SEQ_LEN` query tokens this is the MTP ladder:
    one spill-free tile of `align_up(H*S, 16)` rows while that fits the
    64-row occupancy cliff, and past it two half-height tiles of
    `align_up(ceil(H*S/2), 16)` rows when the half-height tile is
    head-aligned (`BM % num_heads == 0`, the case the tile-offset row math is
    validated on). A wider short-prompt chunk pads its query rows to a bucket
    ceiling and spans as many M-tiles as `H*S` needs, each the tallest whole
    number of tokens under the cliff (48 rows at 12 heads, 64 at 16).

    Args:
        num_heads: Query heads on this device.
        q_seq_len: Folded query tokens per sequence (S); 1 is plain decode.

    Returns:
        The M-tile height, or 0 when this head count has no head-aligned tile
        under 64 rows (5, 7, 9-11, 13-15, and anything past the fold envelope),
        the case the host gate rejects for S beyond the MTP ladder.
    """
    comptime warp_local_m_max = 64
    var fold_m = num_heads * q_seq_len
    if q_seq_len <= AMD_MLA_DECODE_MTP_SEQ_LEN:
        if align_up(fold_m, 16) <= warp_local_m_max:
            return align_up(fold_m, 16)
        var bm_tile = align_up(ceildiv(fold_m, 2), 16)
        return bm_tile if bm_tile % num_heads == 0 else align_up(fold_m, 16)
    if num_heads > AMD_MLA_DECODE_FOLD_MAX_NUM_HEADS:
        return 0
    var rows = warp_local_m_max
    while rows >= 16:
        if rows % num_heads == 0:
            return rows
        rows -= 16
    return 0


def amd_mla_decode_fold_num_m_tiles(num_heads: Int, q_seq_len: Int) -> Int:
    """Number of grid.y M-tiles the AMD MLA decode token-fold launch spans.

    The fold packs `M = num_heads * q_seq_len` query rows into the MMA M
    dimension, so the launch covers them in `M-tile rows`-high tiles (see
    `amd_mla_decode_fold_m_tile_rows`): one CTA per (batch, partition, tile).
    A short prompt chunk pads S up to a bucket ceiling first
    (`amd_mla_decode_fold_seq_len_bucket`), which is the width the launch folds
    and therefore the width these tiles cover. This helper is that ladder rule
    as a pure function of `(num_heads, q_seq_len)`, so the partition heuristic,
    the device-graph capture key and the launch count the same tiles instead of
    re-deriving the ladder.

    Args:
        num_heads: Query heads on this device (fold envelope: <= 16).
        q_seq_len: Query tokens per sequence (S), raw or already bucketed; 1
            is plain decode.

    Returns:
        The M-tile count: `ceildiv(H*S_bucket, tile rows)`; 1 when no
        head-aligned tile exists (a fold the host gate rejects).
    """
    if q_seq_len <= 1:
        return 1
    var bucket = amd_mla_decode_fold_seq_len_bucket(q_seq_len)
    var rows = amd_mla_decode_fold_m_tile_rows(num_heads, bucket)
    if rows == 0:
        return 1
    return ceildiv(num_heads * bucket, rows)


def hip_mha_decoding_num_partitions(
    batch_size: Int,
    num_keys: Int,
    heads_per_group: Int,
    sm_count: Int,
    is_mla: Bool = False,
    block_m: Int = 32,
    num_m_tiles: Int = 1,
    q_seq_len: Int = 1,
) -> Int:
    """Wave-aligned split-K target for MI355X MHA + MLA decode.

    Two regimes, distinguished by whether the kernel packs queries
    by BM (MLA) or spawns one CTA per kv-head (MHA):

    - **MHA-style** (`heads_per_group < BM`): the call comes from
      `get_mha_decoding_num_partitions` passing
      `heads_per_group = num_heads // group = kv_num_heads`, which is
      typically small (≤ 8). Each (kv_head, batch) is its own CTA in
      grid_y, so `actual_ctas_per_partition = heads_per_group ×
      batch_size`. When `work_items = heads_per_group × batch_size ≥
      sm_count`, one partition already fills the GPU; use few
      partitions, just enough to amortize key reads. Derived from the
      original heuristic's HIGH_OCC branch, with two changes: its cap
      narrows to 32 at exactly 16 kv heads from batch 8 up, and the
      16-kv-head key-stream rule below pre-empts the branch entirely
      once a full unsplit wave and 8 pages are reached.

    - **MLA-style** (`heads_per_group ≥ BM`): the call comes from
      `mla.mojo` passing `heads_per_group = num_heads` (≥ BM=32 for
      h ∈ {32, 64, 128}). MLA packs BM queries into one CTA, so
      `actual_ctas_per_partition = ceildiv(num_heads, BM) ×
      batch_size`. Even when `work_items` looks large (e.g. bs=8
      h=64 → 512), actual CTAs are only 16; needs many partitions.
      Apply the 2-wave wave-aligned formula:
          one_wave    = sm_count // ctas_per_partition
          two_wave    = 2 × sm_count // ctas_per_partition
          work_floor  = ceildiv(pages, MAX_PAGES_PER_SPLIT)
          np_target   = clamp(work_floor, one_wave, two_wave)

      EXCEPTION (MLA num_heads <= 16, e.g. Kimi-K2.5 TP=4, and single-kv-head
      MHA): the one_wave floor underfills. With num_blocks_y=1,
      ctas_per_partition = batch_size, so one wave (np = sm/bs) gives each CU
      exactly one CTA: no second block to overlap HBM-read latency. These
      shapes are latency-bound, so target two full waves instead:
          np_target   = min(two_wave, pages)
      Measured on MI355: two-wave np is 5-10% faster than one-wave across
      bs=4 (32K-128K) and bs=8/16 short context; past two waves regresses on
      reduce cost. MLA bs=1 is unchanged (two_wave=512 clamps to the 256 cap);
      single-kv-head MHA does move, since its finer split floor doubles pages.

      Multi-tile fold (num_m_tiles > 1, the AMD MLA M > 64 two-tile fold):
      each (batch, partition) already spans num_m_tiles CTAs, and the
      split-K workspace round trip (per-partition partials + stats, then
      the reduce read) scales with np, so past one full wave the extra
      partitions cost more reduce work than the latency they hide. Target
      ONE wave of the true CTA count instead, rounded UP to the next
      power-of-two rung (the mid-point buckets rag the per-partition key
      stream against the 128-key BN tiles):
          np_target   = min(next_power_of_two(one_wave), pages)
      Measured on MI355 (Kimi K3 verify, H=12, fp8 KV, decode+reduce): one
      wave beats two by 12% at bs=4/32K (np=32 56.9us vs np=64 64.7us) and
      the single-tile two-wave default (np=128, 84.1us) by 32%; bs=2/32K
      np=64 vs 128: -24%; bs=3/32K np=64 vs 128: -7%; bs=1/120K np=128 vs
      256: -15.5%; np=256 at bs=4/32K regresses +36%.

      Single-tile fold at heads_per_group <= 8 with M = heads * S > 16
      (DSpark drafter, H=8 S=7): the fold packs the whole query into one M tile, so
      ctas_per_partition = batch_size and one wave fills the device on the
      batch axis alone. Same rule and same reason as the two-tile fold --
      a second wave doubles np, and the split-K workspace round trip then
      costs more than the stalls it hides. Measured on MI355 (drafter,
      S=7, b4, fp8 KV, nk 87040, decode+reduce): np=64 84.1us against the
      two-wave np=128 99.3us, and half a wave (np=32) 136.6us. Held to
      <= 8 heads so the H=12 S=8 verify shape keeps its two-tile rule, and
      to M > 16 because M <= 16 runs the legacy BM=16 launch, which is
      latency-bound per CTA like plain H=16 S=1 decode.

      This target deliberately supersedes `work_floor` (the 1280-key
      per-partition cap the heads >= 32 branch clamps to): among the
      measured shapes that cap binds only at 120K context x batch >= 2,
      and there the curve still falls with np — bs=4/120K: np=32 169.0us
      < np=64 176.1us < np=128 206.9us < np=192 210.5us (6 reps ABBA) —
      so the cap's np=96 would sit ~10% above the measured optimum. Once
      each partition's K-loop runs long, the split-K reduce round trip
      outweighs the shorter key streams the cap would buy.

    Phase 0 sweep (PARTITIONING_PLAN.md) validated MLA-style at h=64:
        bs=1  ctx=131K → np=128 (capped, fills GPU at 1-wave + cap)
        bs=2  ctx=65K  → np=64  (one_wave=64 dominates)
        bs=2  ctx=80K  → np=64  (one_wave=64 dominates; work_floor 64 capped)
        bs=2  ctx=131K → np=128 (work_floor=103 → bucket to 128)
        bs=8  ctx=80K  → np=32  (work_floor 64 capped by two_wave=32)
        bs=8  ctx=131K → np=32  (work_floor 103 capped by two_wave=32)
        bs=16 ctx=131K → np=16  (work_floor 103 capped by two_wave=16)

    AMD reducer constraint: `mla_splitk_reduce` supports MAX_PARTITIONS
    up to `parts_per_lane × WARP_SIZE`; the 256-partition specialization
    (parts_per_lane=4) lifts the MLA-style cap to 256. Only nk >= 64K
    (pages >= 256) actually reaches np=256; smaller nk is page-limited.

    Tunables (MLA-style):
        block_m              = 32   (default MLA decode block-M)
        SPLIT_PAGE_SIZE      = 256  (min keys per partition; 128 for
                                     single-kv-head MHA)
        MAX_PAGES_PER_SPLIT  = 5    (= 1280 keys per partition cap)
        MAX_HIP_PARTITIONS   = 256  (reducer's MAX_PARTITIONS limit; the
                                     MHA-style branch above stays pinned ≤64)

    Args:
        batch_size: Number of decode requests in the batch.
        num_keys: Number of key cache entries to scan.
        heads_per_group: Not a group size: the kv-head count for MHA
            (`num_heads // group`), `num_heads` for MLA.
        sm_count: Device multiprocessor count used to size the wave-fill target.
        is_mla: Whether the caller is the MLA decode path (defaults to `False`).
        block_m: Number of query rows packed into each MLA workgroup. Read
            for MLA only; MHA callers keep the default.
        num_m_tiles: M-tiles (grid.y blocks) each (batch, partition) spans,
            from `amd_mla_decode_fold_num_m_tiles` (2 for the AMD MLA decode
            two-tile S>1 fold, more for a padded short-chunk fold); 1 for
            every other caller. Multiplies `ctas_per_partition`, which
            otherwise counts only the `ceildiv(heads_per_group, block_m)`
            packing.
        q_seq_len: Query rows (S) folded into the MMA M dimension, i.e. the
            width the launch folds (a short prompt chunk's bucket ceiling, see
            `amd_mla_decode_fold_seq_len_bucket`), not its raw S; 1 for plain
            decode and for every MHA caller. Selects the one-wave target for
            the single-tile MLA fold above 16 folded rows.
    """
    comptime SPLIT_PAGE_SIZE = 256
    comptime MAX_PAGES_PER_SPLIT = 5
    # Empirically-tuned divisor used in the MHA HIGH_OCC branch to scale
    # partitions inversely with work_items. NOT WARP_SIZE — it's a
    # workload-shaping constant inherited from the pre-Phase-1 heuristic
    # (happens to equal 64 on gfx950 by coincidence).
    comptime MHA_OCC_SCALE_DIVISOR = 64

    # No partitioning for very short caches — split-K overhead exceeds win.
    if num_keys <= SPLIT_PAGE_SIZE:
        return 1

    # On the MHA side `heads_per_group` is the kv-head count (`num_heads //
    # group`); on the MLA side it is `num_heads`.
    var kv_num_heads = heads_per_group

    # At exactly 16 kv heads the optimum is a fixed key-stream length per
    # partition rather than a wave-fill target, because 16 x batch_size CTAs
    # already fill a wave before any split. So take one partition per split
    # page — worth 4-12% on the EAGLE3 draft shape (depth 128, bf16) at batch
    # 16-128 across 2048-32768 keys, neutral beyond — under three measured
    # bounds: past 16 partitions the reduce and
    # launch cost of the 16 x batch_size x partitions grid outgrows the shorter
    # key stream (a reducer bound, so it stays a literal); below one unsplit
    # wave, partitions are the only way to fill the device (batch 4 loses 12% at
    # 32K keys), gated on `sm_count` so it tracks the device rather than MI355's
    # 256 CUs; and below 8 pages splitting at all costs 8-12%. The ladder rounds
    # up, so 9 pages launches 16 partitions with 7 key-empty -- safe, an empty
    # partition resets its own softmax stats before storing them
    # (`mha_decode.mojo`).
    var coarse_pages = ceildiv(num_keys, SPLIT_PAGE_SIZE)
    if (
        (not is_mla)
        and kv_num_heads == 16
        and kv_num_heads * batch_size >= sm_count
        and coarse_pages >= 8
    ):
        return _bucket_partitions(min(coarse_pages, 16))

    var work_items = heads_per_group * batch_size

    # MHA-style cheap-reducer cap; never above 64 so the MLA-only
    # MAX_HIP_PARTITIONS bump (128->256) does not change MHA grids.
    #
    # 32 at exactly 16 kv heads from batch 8 up: partitions past 32 only
    # shorten an already-short key stream while adding reduce work. Only the
    # band the rule above leaves behind reaches here -- batch 8 to 15, or
    # fewer than 8 pages.
    #
    # 64 elsewhere: at 8 or fewer kv heads 48 and 64 are still the optimum, and
    # below batch 8 the optimum flips with `num_keys` in opposite directions for
    # 16 and 32 kv heads, so one bound cannot model it. 32 kv heads (plain MHA,
    # no GQA) wants 16-32 at 64K keys too, but is the noisiest shape measured
    # here (up to 15.9% between identical batches) and unmeasured past 64K.
    # TODO: tighten 32 kv heads once a stable protocol can resolve it.
    var mha_partition_cap = 32 if (
        kv_num_heads == 16 and batch_size >= 8
    ) else 64

    # MHA-style: kv_num_heads spawns CTAs directly in grid_y.
    if (not is_mla) and heads_per_group < block_m:
        if work_items >= sm_count:
            # High occupancy: 1 partition already fills the GPU. Scale
            # partition size up as work_items grows so we don't
            # over-partition (more concurrent CTAs → fewer per-CTA pages
            # is fine). The divisor is empirical, not WARP_SIZE.
            var occupancy_scale = max(1, work_items // MHA_OCC_SCALE_DIVISOR)
            var np_mha = min(
                ceildiv(num_keys, SPLIT_PAGE_SIZE * occupancy_scale),
                mha_partition_cap,
            )
            return min(_bucket_partitions(np_mha), MAX_HIP_PARTITIONS)
        # Low occupancy MHA: rare. Fall through to MLA-style formula
        # since it handles the wave-fill case correctly with
        # ctas_per_partition = work_items (BM packing is a no-op when
        # heads_per_group < BM).

    # MLA-style: also every MHA shape with 32+ kv heads, at any occupancy.
    # num_m_tiles > 1 only for the AMD MLA two-tile fold: each (batch,
    # partition) then spans that many grid.y CTAs, which the
    # ceildiv(heads_per_group, block_m) packing above does not count (the
    # S=1 multi-tile grid it models is a different launch).
    #
    # The product below is the true CTA count only while the head packing is
    # a single tile (fold heads <= 16 against block_m 32 today); at
    # heads > block_m it would double-count the packing tiles, so a fold
    # there must re-derive the count rather than scale this one.
    assert (
        num_m_tiles == 1 or ceildiv(heads_per_group, block_m) == 1
    ), "num_m_tiles > 1 only models a single-tile head packing."
    var ctas_per_partition = max(
        1, ceildiv(heads_per_group, block_m) * batch_size * num_m_tiles
    )

    # Single-kv-head MHA takes a finer split floor: grid_y is 1, so partitions
    # are the only thing filling the GPU, and a 256-key floor allows just 8
    # partitions at 2048 keys where two waves want 512 // batch_size; halving is
    # worth 19-23% at 2048 keys and 10-20% at 4096 across batch 1-8. 64 keys
    # per partition measured slower again, so stop at 128. A finer floor stays
    # exact because the split-K range helper aligns each partition up to a BN
    # tile and empties the leftovers.
    var mha_single_kv_head = (not is_mla) and kv_num_heads == 1
    var split_floor = (
        SPLIT_PAGE_SIZE // 2 if mha_single_kv_head else SPLIT_PAGE_SIZE
    )
    var pages = ceildiv(num_keys, split_floor)
    var one_wave = max(1, sm_count // ctas_per_partition)
    var two_wave = max(1, (2 * sm_count) // ctas_per_partition)
    var work_floor = ceildiv(pages, MAX_PAGES_PER_SPLIT)

    var np_target: Int
    # Single-kv-head MHA underfills at `one_wave` for the same reason MLA at
    # `heads_per_group <= 16` does: `ctas_per_partition` is then exactly
    # `batch_size`. Measured separately for MHA (bs=32, 16 q-heads over 1
    # kv-head, depth 128): one_wave leaves 8-22% at nk 4096-8192, for plain
    # decode and the S=4 token fold alike. Held to one kv head because more kv
    # heads multiply grid_y, which `ctas_per_partition` does not account for.
    var one_wave_underfills = (
        heads_per_group <= 16 if is_mla else mha_single_kv_head
    )
    if one_wave_underfills:
        # num_heads <= 16 (Kimi-K2.5 TP=4) packs all heads into one block
        # (num_blocks_y=1), so ctas_per_partition = batch_size — tiny. Decode
        # is latency-bound: each CTA stalls on HBM K-reads, so fill TWO waves
        # — a second CTA per CU hides the first's stalls. Bounded by available
        # pages (cannot split below one page) and the 256-partition cap. The
        # one_wave floor used below underfills here: measured on MI355, the
        # two-wave np is 5-10% faster than one-wave across bs=4 (32K-128K) and
        # bs=8/16 short context, while going *past* two waves regresses (split-K
        # reduce cost). MLA bs=1 is unchanged: two_wave=512 clamps to the
        # 256-partition cap = one wave, the most CTAs it can reach. Single-kv-head
        # MHA is capped at 64 instead and does move, because its finer split
        # floor doubles `pages`.
        #
        # A multi-tile fold launch (num_m_tiles > 1) already splits each
        # (batch, partition) across num_m_tiles CTAs, and its split-K
        # workspace round trip (per-partition partials + stats, then the
        # reduce read) scales with np, so a second partition wave costs more
        # reduce work than the stalls it hides. Target ONE wave of the true
        # CTA count instead. Measured on MI355 (Kimi K3 verify, H=12, fp8 KV,
        # decode+reduce): one wave (np=32 at bs=4/32K, 56.9us) beats two waves
        # (np=64, 64.7us) by 12% and the single-tile two-wave default (np=128,
        # 84.1us) by 32%; bs=2/32K np=64 vs 128 -24%; bs=1/120K np=128 vs 256
        # -15.5%; np=256 at bs=4/32K regresses +36%.
        # The drafter fold (H <= 8, M = H * S > 16) is single-tile with
        # batch-only CTAs, so it takes the same one-wave target (see the
        # docstring). M <= 16, S=1 included, keeps the two-wave rule: it runs
        # the legacy BM=16 launch, latency-bound per CTA like H=16 S=1.
        comptime max_single_tile_fold_heads = 8
        comptime legacy_fold_rows = 16
        var single_tile_fold = (
            is_mla
            and heads_per_group <= max_single_tile_fold_heads
            and heads_per_group * q_seq_len > legacy_fold_rows
        )
        var target_wave = two_wave
        if num_m_tiles > 1 or single_tile_fold:
            # Round the wave target up to a power-of-two rung. The ladder's
            # mid-point buckets (48, 96, ...) exist to relieve over-partitioning
            # in the work-floor branch; on a wave-fill target they rag the
            # per-partition key stream against the 128-key BN tiles
            # (32K/48 = 5.33 tiles per partition, a 6-tile pole 50% longer
            # than np=64's even 4) and measured +10.7% at bs=3/32K (72.5us vs
            # np=128's 65.5us, 6 reps ABBA) where np=64 measured best (60.7us).
            target_wave = next_power_of_two(one_wave)
        np_target = min(target_wave, pages)
    else:
        # MLA num_heads >= 32, MHA with 32+ kv heads (which skips the MHA-style
        # branch at any occupancy, since `heads_per_group < BM` is false), and
        # multi-kv-head low-occupancy MHA: keep the tuned
        # wave-aligned target — clamp work_floor to [one_wave, two_wave]
        # (one_wave floor, two_wave cap; validated for num_heads=64/128 in the
        # Phase-0/1 sweeps).
        np_target = clamp(work_floor, one_wave, two_wave)

    # The MHA split-K reducer runs in a single warp and only handles up to
    # WARP_SIZE partitions, hence the 64 ceiling on `mha_partition_cap`. MLA
    # uses a partition-aware reducer and keeps the full 256.
    var partition_cap = MAX_HIP_PARTITIONS if is_mla else mha_partition_cap
    var num_partitions = min(np_target, pages, partition_cap)

    # Bucket to a fixed ladder (1, 2, ..., 64, 96, 128, 192, 256) so
    # HIP graph capture sees a small number of decode grid shapes.
    return min(_bucket_partitions(num_partitions), partition_cap)


# AMD MLA decode key-tile height (`BN` in `flare_mla_decoding_dispatch`).
comptime MLA_DECODE_KEY_TILE_ROWS = 128


def amd_sparse_mla_decode_num_partitions(
    batch_size: Int,
    topk: Int,
    num_heads: Int,
    sm_count: Int,
    block_m: Int = 32,
) -> Int:
    """Returns the split-K partition count for AMD sparse MLA decode.

    Sparse decode attends at most `topk` selected rows per query token, so
    the split is sized by `topk` rather than by the context length: past
    `topk` tokens of context the kernel's work no longer grows. The count
    is a function of `(batch_size, topk, num_heads, sm_count)` only, so the
    decode kernel and the device-graph capture key
    (`amd_mla_decode_dispatch_scalars`) compute the same value from the same
    inputs.

    With `num_heads <= 16` every token is one CTA per partition, and the
    count is the smaller of two bounds measured on MI355X (GLM-5.3, top-k
    2048 and 2051, 8 and 16 heads, batch 1-128):

    - Two waves of CTAs, `2 * sm_count // batch_size`, rounded down to a
      power of two so it never exceeds them. A third wave costs reduce
      work: at batch 64, 16 partitions is 2.7 us slower than 8.
    - One 128-row decode tile per partition: `ceildiv(topk, 128)` rounded
      up to a power of two. The kernel aligns partitions to whole tiles, so
      splits past it are empty, and fewer leave the longest partition two
      tiles. A 2051-row selection (k-pool tail, 17 tiles) takes 32
      partitions, 15 of them empty, and is 2.7 us faster at batch 1-8 than
      at 16, whose longest partition holds two tiles.

    At top-k 2048 this gives 16 partitions up to batch 32 where the dense
    heuristic's 256-key pages gave 8: 0.8-1.5 us faster per layer at batch
    1-16 and 0.5 us at batch 32 once a token sees 1024+ keys. Batch 33-63
    and 65-127 round down (4 at batch 96 is 2.2 us faster than the dense
    ladder's 8). The one loss is batch 17-32 when every token sees at most
    128 keys: the data fits one partition and the second wave costs ~1 us.

    More than 16 heads is unmeasured for sparse decode and keeps the dense
    MLA heuristic over `topk` keys.

    Args:
        batch_size: Query tokens in the decode batch (one per sequence).
        topk: Selected rows per token, the sparse index row stride.
        num_heads: Query heads on this device.
        sm_count: Device compute-unit count.
        block_m: MLA block-M for the dense fallback above 16 heads.

    Returns:
        A power-of-two partition count, at most `MAX_HIP_PARTITIONS`, for
        `num_heads <= 16`.
    """
    if num_heads > 16:
        return hip_mha_decoding_num_partitions(
            batch_size,
            topk,
            num_heads,
            sm_count,
            is_mla=True,
            block_m=block_m,
        )
    var two_wave = max(1, (2 * sm_count) // max(1, batch_size))
    var tiles = next_power_of_two(
        max(1, ceildiv(topk, MLA_DECODE_KEY_TILE_ROWS))
    )
    return min(prev_power_of_two(min(two_wave, tiles)), MAX_HIP_PARTITIONS)


def amd_sparse_mla_inplace_decode_num_partitions(
    batch_size: Int,
    topk: Int,
    num_heads: Int,
    sm_count: Int,
) -> Int:
    """Returns the split-K partition count for AMD sparse MLA decode that
    reads the selected rows in place (the FP8 cache arm).

    Like `amd_sparse_mla_decode_num_partitions` the count depends only on
    `(batch_size, topk, num_heads, sm_count)`. Reading in place aligns
    partitions to 16-row strips rather than 128-row tiles, and a workgroup's
    time is mostly a fixed chain of index reads, row reads, softmax and
    store, so the split wants smaller partitions than the gather arm but
    only one wave of them. With `num_heads <= 16` the count is the smaller
    of two bounds, rounded down to a power of two, measured on MI355X
    (GLM-5.3, top-k 2048 and 2051, 8 heads, batch 1-128):

    - One wave of CTAs, `sm_count // batch_size`. A second wave costs more
      than it hides: at batch 32, 16 partitions is 1.9 us slower than 8 at
      top-k 2048 and 5.3 us slower at 2051.
    - At least 32 rows per partition, `topk // 32`: at batch 1, 128
      partitions is no faster than 64.

    At top-k 2048 or 2051 this gives 64 partitions at batch 1-4, 32 at
    batch 8, and half as many per doubling of the batch, down to 2 at batch
    128: the fastest count at each measured batch (1, 4, 8, 16, 32, 64 and
    128) but batch 4, which is 0.3 us off its best (32).

    More than 16 heads is unmeasured and keeps the dense MLA heuristic over
    `topk` keys.

    Args:
        batch_size: Query tokens in the decode batch (one per sequence).
        topk: Selected rows per token, the sparse index row stride.
        num_heads: Query heads on this device.
        sm_count: Device compute-unit count.

    Returns:
        A power-of-two partition count, at most `MAX_HIP_PARTITIONS`, for
        `num_heads <= 16`.
    """
    comptime ROWS_PER_PARTITION = 32
    if num_heads > 16:
        return hip_mha_decoding_num_partitions(
            batch_size, topk, num_heads, sm_count, is_mla=True
        )
    var one_wave = max(1, sm_count // max(1, batch_size))
    var rows = max(1, topk // ROWS_PER_PARTITION)
    return min(prev_power_of_two(min(one_wave, rows)), MAX_HIP_PARTITIONS)


def amd_sparse_mla_bf16_num_partitions(
    seq_len: Int, indices_stride: Int, num_heads: Int, sm_count: Int
) -> Int:
    """Returns the split-K partition count for the AMD BF16 sparse MLA arm.

    The arm reads each token's compacted selection in place with the BF16
    decode kernel. Above 16 heads the count is
    `amd_sparse_mla_decode_num_partitions` at that kernel's block-M.

    At 16 heads or fewer each token is one workgroup per partition, and the
    kernel holds a whole 128-row key tile in LDS, so one workgroup fits per
    CU, and a workgroup costs about one tile of fixed work (query load,
    softmax state, stats store) plus its tiles. The count minimizes waves of
    workgroups times that cost, preferring fewer partitions on a tie (less
    reduce work), and never leaves a partition empty. For example, with
    17 tiles per selection and 48 query tokens on 256 CUs, the previous
    rule's 8 partitions take 2 waves of 3 tiles, while 5 take one wave of
    4.

    Args:
        seq_len: Query tokens across the batch (flattened query rows).
        indices_stride: Selected rows per token, the sparse index row stride.
        num_heads: Query heads on this device.
        sm_count: Device compute-unit count.

    Returns:
        The partition count to launch with.
    """
    if num_heads > AMD_MLA_BF16_DECODE_BLOCK_M:
        return amd_sparse_mla_decode_num_partitions(
            seq_len,
            indices_stride,
            num_heads,
            sm_count,
            block_m=AMD_MLA_BF16_DECODE_BLOCK_M,
        )
    var tokens = max(1, seq_len)
    # A full wave of tokens already fills every CU; the model below was only
    # measured up to 96 tokens, so larger launches stay unsplit as before.
    if tokens >= sm_count:
        return 1
    var tiles = max(1, ceildiv(indices_stride, MLA_DECODE_KEY_TILE_ROWS))
    var best_np = 1
    var best_cost = tiles + 1
    for np in range(2, min(tiles, MAX_HIP_PARTITIONS) + 1):
        var tiles_per_part = ceildiv(tiles, np)
        # Tile-aligned splits leave the partitions past this one empty.
        if ceildiv(tiles, tiles_per_part) != np:
            continue
        var cost = ceildiv(tokens * np, sm_count) * (tiles_per_part + 1)
        if cost < best_cost:
            best_cost = cost
            best_np = np
    return best_np


def mha_decoding_num_partitions(
    batch_size: Int,
    num_keys: Int,
    heads_per_group: Int,
    ctx: DeviceContext,
    is_mla: Bool = False,
    num_m_tiles: Int = 1,
    q_seq_len: Int = 1,
) raises -> Int:
    """Dispatches to the backend-specific decode split-K partition heuristic.

    Queries the device multiprocessor count lazily and routes CUDA and HIP to
    their tuned heuristics; every other backend (Metal, accelerators with no
    split-K decode path) returns 1 so the decode kernel runs unsplit.

    Args:
        batch_size: Number of decode requests in the batch.
        num_keys: Number of key cache entries to scan.
        heads_per_group: Query heads sharing each kv-head group (kv_num_heads for MHA, num_heads for MLA).
        ctx: Device context used to query the backend API and SM count.
        is_mla: Whether the caller is the MLA decode path (HIP only).
        num_m_tiles: M-tiles each (batch, partition) spans (AMD MLA
            two-tile fold only; see `hip_mha_decoding_num_partitions`).
        q_seq_len: Query rows (S) folded into the MMA M dimension; 1 for
            plain decode (see `hip_mha_decoding_num_partitions`).

    Returns:
        Number of split-K partitions for the decode kernel's split-K loop.
    """
    var api = ctx.api()
    if api == "hip" or api == "cuda":
        # MULTIPROCESSOR_COUNT is only meaningful for the split-K heuristics,
        # so query it lazily here rather than for every backend.
        var sm_count = ctx.device().multiprocessor_count()
        if api == "hip":
            return hip_mha_decoding_num_partitions(
                batch_size,
                num_keys,
                heads_per_group,
                sm_count,
                is_mla=is_mla,
                num_m_tiles=num_m_tiles,
                q_seq_len=q_seq_len,
            )
        # The multi-tile fold is an AMD-only launch geometry; the CUDA
        # heuristic has no equivalent, so a non-default count here is a
        # caller bug.
        if num_m_tiles > 1:
            raise Error(
                "num_m_tiles > 1 is only valid on the HIP MLA decode path."
            )
        if q_seq_len > 1:
            raise Error(
                "q_seq_len > 1 is only valid on the HIP MLA decode path."
            )
        # Blackwell consumer parts (GB10) decode on the FA2 kernels, and their
        # split-K path corrupts a few elements of some output rows:
        # `test_mha_rel_logits_ragged_paged` reproduces it at 2048 keys with 2
        # and 4 partitions, while one partition matches `mha_gpu_naive`.
        # TODO(rachfop): remove this clamp and the companion one in
        # `mha_decoding_max_num_partitions` once the reduction is correct at
        # 2048+ keys there.
        comptime if ctx.target.is_nvidia_gpu():
            if (
                ctx.default_device_info.compute >= 12.0
                and ctx.default_device_info.compute < 13.0
            ):
                return 1
        return cuda_mha_decoding_num_partitions(
            batch_size,
            num_keys,
            heads_per_group,
            sm_count,
        )
    # CUDA and HIP have tuned split-K decode heuristics above. Every other
    # backend (Metal, plus accelerators with no split-K decode path) runs the
    # decode unsplit; a single partition is always valid — the decode kernel
    # reads this count only to bound its split-K loop.
    return 1


def mha_decoding_max_num_partitions(
    batch_size: Int,
    num_keys: Int,
    heads_per_group: Int,
    ctx: DeviceContext,
) raises -> Int:
    """Returns the num_keys-independent upper bound on `mha_decoding_num_partitions`.

    Used to launch a graph-stable decode grid. Only the CUDA decode path
    over-launches and early-returns the extra partitions; every other backend
    keeps `max == actual` so the `max >= actual` invariant holds and no
    over-launch path is taken.

    Args:
        batch_size: Number of decode requests in the batch.
        num_keys: Number of key cache entries to scan.
        heads_per_group: Query heads sharing each kv-head group (kv_num_heads for MHA).
        ctx: Device context used to query the backend API and SM count.

    Returns:
        Upper bound on the partition count for any num_keys on this backend.
    """
    # num_keys-independent upper bound on mha_decoding_num_partitions, used to
    # launch a graph-stable decode grid. Only the CUDA decode path over-launches
    # and early-returns the extra partitions; every other backend keeps
    # max == actual so the (max >= actual) invariant holds and no over-launch
    # path is taken.
    if ctx.api() == "cuda":
        # Keep the over-launched grid in step with the GB10 clamp in
        # `mha_decoding_num_partitions`.
        comptime if ctx.target.is_nvidia_gpu():
            if (
                ctx.default_device_info.compute >= 12.0
                and ctx.default_device_info.compute < 13.0
            ):
                return 1
        var sm_count = ctx.device().multiprocessor_count()
        return cuda_mha_decoding_max_num_partitions(
            batch_size, heads_per_group, sm_count
        )
    return mha_decoding_num_partitions(
        batch_size, num_keys, heads_per_group, ctx
    )


def amd_mla_decode_dispatch_scalars(
    batch_size: Int,
    max_cache_valid_length: Int,
    q_max_seq_len: Int,
    num_heads: Int,
    is_fp8_kv: Bool,
    ctx: DeviceContext,
    sparse_indices_stride: Int = 0,
) raises -> Tuple[Int, Int, Int]:
    """Returns the AMD MLA decode dispatch metadata.

    Returns `(batch_size, q_max_seq_len, num_partitions)`. The AMD MLA decode
    kernel bakes its split-K grid from `mha_decoding_num_partitions(...,
    is_mla=True)` at dispatch time and never reads `num_partitions` from the
    scalar buffer, so the value serves only as the device-graph capture key (the
    decode graph op forwards it as the launch's
    `num_partitions` override, which the kernel's own ladder would answer
    identically). To keep that key equal to the baked grid, dense MLA passes the
    raw `max_cache_valid_length` and `num_heads` (`kv_heads == 1` for MLA), with
    no `q_max_seq_len` length adjustment: the query width enters only through
    the fold's M-tile count (`amd_mla_decode_fold_num_m_tiles`) and the
    single-tile S>1 one-wave target, both keyed on the width the launch folds --
    a short prompt chunk's bucket ceiling
    (`amd_mla_decode_fold_seq_len_bucket`), not its raw S.

    No AMD sparse op (`sparse_indices_stride > 0`) reads the value either.
    The FP8-weight sparse ops size their split with
    `amd_sparse_mla_inplace_decode_num_partitions` of their own token count,
    and the BF16-weight arm with `amd_sparse_mla_bf16_num_partitions`, so the
    key depends on `batch_size` and `q_max_seq_len` alone. It matches the
    BF16 arm on a BF16 cache and, at one query token with an FP8 cache, the
    FP8-weight ops.

    Args:
        batch_size: Current decode batch size.
        max_cache_valid_length: Max valid KV-cache length across the batch.
        q_max_seq_len: Max query sequence length (1 for decode).
        num_heads: Number of Q attention heads.
        is_fp8_kv: Whether the KV cache is FP8.
        ctx: Device context used to read the CU count.
        sparse_indices_stride: Selected rows per token for sparse MLA, the
            sparse index row stride; 0 for dense MLA.

    Returns:
        The packed `(batch_size, q_max_seq_len, num_partitions)` metadata.
    """
    var np: Int
    if sparse_indices_stride > 0:
        var sm_count = ctx.device().multiprocessor_count()
        if q_max_seq_len == 1 and is_fp8_kv:
            np = amd_sparse_mla_inplace_decode_num_partitions(
                batch_size, sparse_indices_stride, num_heads, sm_count
            )
        elif not is_fp8_kv:
            np = amd_sparse_mla_bf16_num_partitions(
                batch_size * q_max_seq_len,
                sparse_indices_stride,
                num_heads,
                sm_count,
            )
        else:
            np = mha_decoding_num_partitions(
                batch_size * q_max_seq_len,
                sparse_indices_stride,
                num_heads,
                ctx,
                is_mla=True,
            )
        return (batch_size, q_max_seq_len, np)
    # Only inside the decode fold envelope: wider heads route S>1 steps to
    # prefill, so their decode key keeps the single-tile count. The launch pads
    # a short prompt chunk's query rows to a bucket ceiling, so both the tile
    # count and the one-wave target key on that ceiling rather than raw S.
    var fold_q_seq_len = amd_mla_decode_fold_seq_len_bucket(q_max_seq_len)
    var fold_num_m_tiles = 1
    if num_heads <= AMD_MLA_DECODE_FOLD_MAX_NUM_HEADS:
        fold_num_m_tiles = amd_mla_decode_fold_num_m_tiles(
            num_heads, fold_q_seq_len
        )
    np = mha_decoding_num_partitions(
        batch_size,
        max_cache_valid_length,
        num_heads,
        ctx,
        is_mla=True,
        num_m_tiles=fold_num_m_tiles,
        q_seq_len=fold_q_seq_len,
    )
    return (batch_size, q_max_seq_len, np)
