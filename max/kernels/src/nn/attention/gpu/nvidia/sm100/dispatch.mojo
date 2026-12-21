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

"""
Provides the SM100 (Blackwell) flash-attention host-side dispatch entry point
that selects a 1Q or 2Q FA4 kernel configuration, builds the Q/K/V/O TMA
descriptors and tile scheduler, and enqueues the kernel onto the device.
"""

from std.collections import OptionalReg
from std.math import ceildiv, clamp, nan
from std.sys import get_defined_int
from max.gpu.primitives.grid_controls import pdl_launch_attributes
from max.gpu.host.info import B200, GPUInfo, _max_resident_clusters
from max.gpu.host.nvidia.tma import TensorMapSwizzle
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    Dim,
)
from max.gpu.host.nvidia import (
    ClusterAttributeLaunchConfig,
    GridBlockAttributeLaunchConfig,
)
from nn.attention.gpu.nvidia.common import ImmutTileTensor1D
from layout import Coord, TensorEngine
from layout.tma_async import RaggedTMA3DTile, TMATensorTile
from std.logger import Logger
from nn.attention.gpu.nvidia.sm100.attention import (
    FA4_CLUSTER_SPLITK_SIZES,
    FA4Config,
    MHA_PDL_LEVEL,
)
from nn.attention.gpu.nvidia.common import (
    NonNullPointer,
    NullPointer,
    OptionalPointer,
    Pack,
    q_tma_fused,
    q_tma_prefill,
)
from nn.attention.mha_mask import (
    CausalMask,
    MHAMask,
    TileMaskStatus,
    sliding_window_causal_start_column,
)
from nn.attention.mha_operand import MHAOperand
from nn.attention.gpu.nvidia.mha_tile_scheduler import TransientScheduler
from nn.attention.mha_utils import (
    MHAConfig,
    MHAPartitionScheme,
    NoPartition,
    OptionallyStaticInt,
    SplitKPartition,
    StaticInt,
)
from .attention_utils import (
    kv_sub_tile_rows,
    kv_tma_fold_chunks,
    fa4_o_store_swizzle,
    splitk_p_ladder,
)
from .kernel import SM100MHA2Q
from .fa4_splitk_combine import P_MAX, fa4_splitk_combine

comptime logger = Logger()

# Debug instrument for the unfused (workspace) split-K path -- see
# `launch_workspace` below for what it grades and why it must exist.
comptime FA4_WS_POISON: Bool = get_defined_int["FA4_WS_POISON", 0]() != 0
# Benchmark lever: every shape that reaches the 1Q/2Q gate takes the 2Q config
# at P == 1, ignoring an explicit `num_partitions` (2Q has no split-K). The
# short-prompt WS routes ahead of the gate are unaffected.
comptime FA4_FORCE_2Q: Bool = get_defined_int["FA4_FORCE_2Q", 0]() != 0
# Query rows (prompt tokens x GQA group) a split KV cache's 1Q tile holds. At or
# below it, attention over such a cache runs the 1Q tile with a partition
# count; above it, the 2Q K-tail tile, which cannot split.
comptime SPLIT_KV_1Q_MAX_Q_ROWS = 128


# Outcomes of `_ws_g_route`.
comptime WS_G_FUSED = 0
comptime WS_G_UNFUSED = 1
comptime WS_G_NONE = 2
comptime WS_G_FUSED_1Q = 3


@inline(.always)
def _ws_g_route(
    fused_available: Bool,
    fused_bm_eff: Int,
    unfused_bm_eff: Int,
    max_prompt_len: Int,
    fused_1q_bm_eff: Int = 0,
) -> Int:
    """Picks the WS-G or fused 1Q config for a prompt, or `WS_G_NONE`.

    A prompt single-tiles into the fused config when it fits `fused_bm_eff`
    (`32 // group`), else into the fused 1Q BM=128 config when it fits
    `fused_1q_bm_eff` (`128 // group`, 0 when there is none), else into the
    unfused one when it fits `unfused_bm_eff`. Otherwise the caller falls
    through to Layout-E / the 1Q-2Q carve. The configs are separate comptime
    instantiations, so this runtime choice is the only thing keeping a prompt
    past `fused_bm_eff` off the slower Layout-E.
    """
    if fused_available and fused_bm_eff >= max_prompt_len:
        return WS_G_FUSED
    if fused_available and fused_1q_bm_eff >= max_prompt_len:
        return WS_G_FUSED_1Q
    if unfused_bm_eff >= max_prompt_len:
        return WS_G_UNFUSED
    return WS_G_NONE


@inline(.always)
def _bucket_ws[sm_count: Int](n: Int, p_max: Int, raw_grid: Int) -> Int:
    """Snap a desired workspace split-K partition count UP to the nearest
    `splitk_p_ladder` rung, then CAP at `p_max` (`ws_p_ceiling`'s
    capture-invariant ceiling).

    The cap is NOT snapped: when `p_max` binds, `P` is off-rung and the combine
    takes its generic runtime-`P` kernel (the common case on B200). The ladder is
    shared with `fa4_splitk_combine`, which specializes per rung.

    `raw_grid` is invariant within a CUDA-graph capture, so `p_max` is fixed per
    capture and the ladder only bounds the `grid.x` values the `num_keys`-driven
    `by_cache` ramp produces below it. Over-bucketing past `by_cache` (never past
    `p_max`) is correctness-safe: surplus partitions get empty KV windows, egress
    `-inf`, and the combine folds them. Mirrors `_bucket_num_partitions` in
    `mla_decode_dispatch.mojo`.

    Rungs below 12 (`2,4,6,8,10`) keep a short cache at a mid/high-batch
    `raw_grid` from jumping straight to 12 partitions; `2`, `4`, and `10` double
    as the fill-all-SM cluster candidates (`_cluster_splitk_candidates`).

    A partition is useful only if it fills an idle SM. An FA4 CTA uses the full
    TMEM of one SM. A `raw_grid` of `sm_count` or more thus fills every wave
    but the last one. The last wave leaves some SMs idle when `raw_grid` is not
    a multiple of `sm_count`.

    The guard below returns one partition for a short cache. But it keeps the
    split while the last wave is half full or less
    (`0 < raw_grid % sm_count <= sm_count // 2`). A split then fills SMs that
    are idle. A fuller last wave has too few idle SMs, and the split costs a
    wave instead.
    """
    comptime _LADDER = splitk_p_ladder[sm_count]()
    comptime first_rung: Int = _LADDER[0]
    # A split to `first_rung` divides the per-CTA work by `first_rung`, so it
    # pays only if it cuts the wave count by more than that same factor.
    var waves_unsplit = ceildiv(raw_grid, sm_count)
    var waves_split = ceildiv(first_rung * raw_grid, sm_count)
    var split_saves_a_wave = waves_split < first_rung * waves_unsplit

    var short_cache = n < first_rung
    var grid_saturated = raw_grid >= sm_count
    if short_cache and grid_saturated and not split_saves_a_wave:
        return 1
    comptime for v in _LADDER:
        if n <= v:
            return min(v, p_max)
    return min(sm_count, p_max)


# `raw_grid` below which `ws_p_ceiling` follows one GPC wave's SM-fill before
# its measured plateau.
comptime WS_RAW_GRID_CLAMP: UInt32 = 4

# Last `raw_grid` covered by the B200 ragged partition sweep.
comptime WS_SWEEP_MAX_RAW_GRID: UInt32 = 24


@inline(.always)
def ws_p_ceiling[
    sm_count: Int, oversubscribe: Bool
](raw_grid: UInt32) -> UInt32:
    """Capture-invariant partition-count ceiling for the split-K crossover:
    follows one GPC wave's SM-fill, holds the plateau through
    `WS_SWEEP_MAX_RAW_GRID`, then decays toward one partition.

    `raw_grid` is capture-invariant (see `_bucket_ws`), so this is a single
    fixed value per CUDA-graph capture.

    `WS_RAW_GRID_CLAMP` clamps `raw_grid` instead of multiplying the wave-fill:
    a flat multiple reproduces the moderate-batch optimum but also scales the
    already-good small-`raw_grid` case into a measured regression, so clamping
    leaves small grids untouched while lifting a small one-wave toward the
    plateau. Beyond the sweep, the inverse target keeps the split grid near a
    fixed wave budget rather than growing with `raw_grid`.

    `oversubscribe` targets `oversub` CTAs per SM rather than one. The factor
    comes from the ragged (roughly exponential) cache-length distributions the
    constants were swept on, where most CTAs early-return with no work and
    over-splitting is what fills the SMs. A sliding-window mask caps the cache
    length, so its distribution is near-uniform, every CTA gets work, and the
    ceiling should target `sm_count` directly -- pass `False` there. Measured
    2026-10-07 and 2026-10-09 on B200 (`sm_count` 148) over eleven shapes of a
    12-head sliding-window-4096 model, the best `P x raw_grid` is about
    `sm_count`: `raw_grid` 24 wants 6, 48 wants 2 to 3, and 96 and above want
    1.
    """
    comptime assert (
        WS_SWEEP_MAX_RAW_GRID % WS_RAW_GRID_CLAMP == 0
    ), "WS_RAW_GRID_CLAMP must divide WS_SWEEP_MAX_RAW_GRID exactly"
    comptime oversub = (
        WS_SWEEP_MAX_RAW_GRID // WS_RAW_GRID_CLAMP if oversubscribe else 1
    )
    var g = max(raw_grid, 1)
    return clamp(
        UInt32(sm_count) * oversub // g,
        1,
        UInt32(sm_count) // min(g, WS_RAW_GRID_CLAMP),
    )


@inline(.always)
def _ws_g_p_ceiling[
    sm_count: Int, oversubscribe: Bool
](raw_grid: UInt32) -> UInt32:
    """Partition-count ceiling for the WS-G decode route.

    Past the one-wave sweep a split only helps while the split grid still fits
    one wave. A larger P adds waves of CTAs that each pay the fixed per-CTA
    cost, so the ceiling follows sm_count // raw_grid there. The decode graph of
    a batch that fills the GPU is captured at the longest cache, so this ceiling
    is the only bound that also holds for the short caches replayed on it.

    `oversubscribe` passes straight through to `ws_p_ceiling`.
    """
    var p = ws_p_ceiling[sm_count, oversubscribe](raw_grid)
    if raw_grid > WS_SWEEP_MAX_RAW_GRID:
        p = clamp(p, UInt32(1), UInt32(sm_count) // raw_grid)
    return p


@inline(.always)
def _ws_g_by_cache[
    MaskType: MHAMask, //, depth: Int, BM_mask: Int, BN: Int, page_size: Int
](mask: MaskType, num_keys: UInt32) -> UInt32:
    """Returns the split-K partition count that the WS-G decode route wants.
    `_bucket_ws` then snaps the count to a rung and caps it.

    A row bias adds a bias load and computed masking to each key tile. For
    a sliding window with a row bias, a partition takes half the usual keys,
    but at least one `BN` tile, because the extra tile work costs more than
    the split-K combine. The span is the widest window that a replayed decode
    graph can see. The start of a window aligns only to
    `start_column_alignment`, so a row can see up to `alignment - 1` keys
    more than `window`.

    Other masks get one partition for each `512 * depth // 128` visible keys.
    """
    comptime base_kpp = 512 * depth // 128
    comptime window = MaskType.sliding_window_size()
    comptime if window > 0 and MaskType.has_row_bias:
        comptime alignment = MaskType.start_column_alignment[
            BM_mask, BN, page_size
        ]()
        comptime kpp = max(BN, base_kpp // 2)
        return ceildiv(
            min(num_keys, UInt32(window + alignment - 1)), UInt32(kpp)
        )
    return _visible_keys[BM_mask, BN, page_size](mask, num_keys) // UInt32(
        base_kpp
    )


@inline(.always)
def _1q_fills_waves_better[
    sm_count: UInt32
](raw_grid_2q: UInt32, raw_grid_1q: UInt32, visible_keys: UInt32) -> Bool:
    """Whether 1Q's grid finishes sooner than 2Q's nearly empty last wave.

    One CTA per SM. Over 32K or more visible keys a 1Q wave takes 0.53-0.54
    of a 2Q wave (B200, d64); over fewer keys the ratio climbs past 0.6 and
    2Q's larger tile wins.
    """
    return (
        visible_keys >= 32768
        and ceildiv(raw_grid_1q, sm_count) * 54
        < ceildiv(raw_grid_2q, sm_count) * 100
    )


@inline(.always)
def _raw_grid[
    cfg: FA4Config
](max_prompt_len: UInt32, batch_size: UInt32) -> UInt32:
    """Work items the launch needs: prompt tiles x scheduled heads x batch.

    The config type is unbound (not `FA4Config[dtype]`); `dtype` was only ever
    used to pin that type.
    """
    comptime heads_sched = UInt32(
        cfg.num_kv_heads if cfg.fuse_gqa else cfg.num_q_heads
    )
    return (
        ceildiv(max_prompt_len, UInt32(cfg.PairBM_eff()))
        * heads_sched
        * batch_size
    )


# Keys per shared-key workspace partition. Depth-free, unlike the 1Q/WS-G
# `512 * depth // 128` divisor which under-splits at d512; only one swept shape
# is bound by this and it admits a wide band, so the exact value is not
# load-bearing.
comptime SK_WS_KEYS_PER_PARTITION: UInt32 = 384


@inline(.always)
def _sk_ws_partitions[
    sm_count: Int
](visible_keys: UInt32, raw_grid: UInt32) -> UInt32:
    """Workspace split-K `P` for the shared-key (deep-head) route.

    Separate from `ws_p_ceiling` / `_bucket_ws`: two of their choices are
    measurably wrong here, and changing them in place would retune the other
    three routes off this route's sweep.

    Two rules (measured at d256 and d512):

    1. The binding constraint is the WAVE, so the ceiling is
       `sm_count // raw_grid` -- WITHOUT `ws_p_ceiling`'s clamp floor, which
       overshoots a non-monotone cliff here.
    2. Snap DOWN to a `splitk_p_ladder` rung, never return the raw ceiling: an
       off-rung `P` falls back to the generic runtime-`P` combine, which costs
       more than the extra wave, and the raw ceiling sits on a bistable wave
       edge.

    `SK_WS_KEYS_PER_PARTITION` bounds the shallow-key case from over-splitting.
    Evidence is four d512 and five d256 shapes (batch in {1,4}, keys in
    {4096,8192,32768}); outside that box is extrapolation.
    """
    # `visible_keys`, not the raw cache length: a windowed mask over a long
    # cache would otherwise be split into partitions that see nothing. Those
    # are correctness-safe (they egress `-inf` and the combine folds them) but
    # pure launch cost. Inert for Null/Causal, where `start_column == 0`.
    var by_keys: UInt32 = max(
        UInt32(1), visible_keys // SK_WS_KEYS_PER_PARTITION
    )
    var by_wave: UInt32 = max(
        UInt32(1), UInt32(sm_count) // max(raw_grid, UInt32(1))
    )
    var want: UInt32 = min(by_keys, by_wave)
    # Ascending ladder, so the last rung at or below `want` wins -- i.e. snap
    # DOWN. `1` is not a rung and is the correct answer when nothing fits: the
    # caller's `> 1` test then takes the plain single-CTA launch.
    var p: UInt32 = 1
    comptime for v in splitk_p_ladder[sm_count]():
        if UInt32(v) <= want:
            p = UInt32(v)
    return p


# Keys per partition `mha_split_kv_decode_num_partitions` sizes for. A multiple
# of the 512-key step at which an engine probes cache lengths for distinct
# partition counts, so every count it can return is found by that walk.
comptime SPLIT_KV_KEYS_PER_PARTITION = 512


def mha_split_kv_decode_num_partitions[
    sm_count: Int
](
    batch_size: Int,
    num_keys: Int,
    kv_heads_per_device: Int,
    sliding_window: Int = 0,
) -> Int:
    """Returns the split-K partition count for decode and speculative verify
    over a split KV cache (key wider than value), the count an engine puts in
    the dispatch metadata.

    The split cache's 1Q route honors the metadata count exactly
    (`mha_sm100_dispatch`'s `split_kv` arm), so this is the production policy
    for that route, and engines that key graph captures on the count port it.
    It is not `_sk_ws_partitions` or the WS-G ceiling: those size routes the
    split cache never takes.

    One partition per `SPLIT_KV_KEYS_PER_PARTITION` visible keys, no more than
    fill one wave of SMs with one CTA per (request, KV head), snapped DOWN to a
    `splitk_p_ladder` rung (each rung has its own unrolled
    `fa4_splitk_combine`; any other count takes its runtime-bound fallback)
    and capped at the combine's `P_MAX`. A windowed group sees at most its
    window, so a window under 512 keys always runs one partition.

    Parameters:
        sm_count: The device's SM count, the ladder's top rung.

    Args:
        batch_size: Requests in the batch.
        num_keys: The batch's largest cache length, in keys.
        kv_heads_per_device: KV heads on one device.
        sliding_window: The group's attention window, or 0 for none.

    Returns:
        A partition count in `[1, min(sm_count, P_MAX)]`.
    """
    var visible_keys = num_keys
    if sliding_window > 0:
        visible_keys = min(num_keys, sliding_window)
    var by_wave = max(1, sm_count // max(1, batch_size * kv_heads_per_device))
    var want = min(visible_keys // SPLIT_KV_KEYS_PER_PARTITION, by_wave, P_MAX)
    var p = 1
    comptime for rung in splitk_p_ladder[sm_count]():
        if rung <= want:
            p = rung
    return p


@inline(.always)
def _visible_keys[
    MaskType: MHAMask, //, BM_mask: Int, BN: Int, page_size: Int
](mask: MaskType, num_keys: UInt32) -> UInt32:
    """Size the split-K ladder against keys the mask leaves visible, not the
    raw cache length.

    Split-K `P` divides the key range a single query tile iterates, so the
    right measure is that band width, `num_keys - start_column` -- the same
    quantity `mha.mojo`'s FA2 decode correction and the FA4 warps work in
    (`load_warp.mojo` / `mma_warp.mojo`).

    Evaluated at the LAST query row (no prefill/decode distinction):

    * `Null` / `Causal` / `CausalPadding`: `start_column == 0`, so the result is
      exactly `num_keys` -- the correction is inert.
    * `SlidingWindow*` / `Chunked`: the band is ~`window` wide at every row, and
      the last row reports it faithfully. The first row would report
      `window + max_prompt_len` and under-correct long windowed prefill.

    So there is deliberately no `max_prompt_len` test here.

    `start_column` (not `total_iters`) because `total_iters` is NOT host-callable
    for every mask: `CausalPaddingMask.total_iters` dereferences its
    `valid_lengths` tensor in DEVICE memory, so calling it from this host-side
    dispatch segfaults. `start_column` is host-safe for every mask in the tree,
    and `mha.mojo` already depends on that. Using `num_keys` as the right edge is
    conservative (never under-partitions).

    O(1) for every mask that reaches here: the only masks whose `start_column`
    still scans (`MaterializedMask` / `AndMask`) report `UNKNOWN_MASK`, which
    every caller gates on before calling this, so split-K is comptime-pruned for
    them. `OrMask` (hence `ChunkedCausalMask`, the Llama4 production mask) is
    closed-form.

    Parameters:
        MaskType: Concrete `MHAMask` implementation to query (inferred).
        BM_mask: Query tile height the kernel masks against (route's
            `config.PairBM_eff()`).
        BN: Key tile width in columns.
        page_size: KV cache page size in key columns (0 or 1 if unpaged).

    Args:
        mask: The mask functor.
        num_keys: Raw batch-max KV length (`max_cache_valid_length`).

    Returns:
        Visible key count in `[0, num_keys]`, for `P` sizing ONLY. The kernel
        still receives the RAW `num_keys` as its key range.
    """
    if num_keys == 0:
        return 0
    # `start_column <= num_keys - 1` for every mask, so this cannot underflow
    # and is always >= 1.
    return num_keys - mask.start_column[BM_mask, BN, page_size](
        # Pre-launch dispatch is batch-aggregate; no per-sequence id is
        # available. Masks whose `start_column` depends on `seq_id` must not size
        # `P` through here (the same caveat the FA2 decode correction in
        # `mha.mojo` carries).
        UInt32(0),
        num_keys - 1,
    )


@inline(.always)
def _cluster_splitk_candidates[gpu: GPUInfo]() -> List[Int]:
    """Cluster/DSMEM split-K candidate set: partition counts whose per-GPC
    tiling wastes zero SMs (`_max_resident_clusters[gpu](C) * C == sm_count`).

    A cluster/DSMEM launch is GPC-resident, so a `C` that doesn't evenly divide
    every GPC size leaves idle SMs past one wave. Restricting to zero-waste sizes
    means oversubscribing across waves is as cheap as the workspace route, so
    partition-count and mechanism become independent: pick `P` via the shared
    `ws_p_ceiling` / `_bucket_ws`, use cluster/DSMEM iff `P` is one of these,
    else workspace.

    This gives `[2]` on B200 and `[2, 4, 10]` on B300. A GPU with no known
    GPC layout gets no candidates, so it always takes the
    workspace split-K, which needs no occupancy model.
    """
    var candidates = List[Int]()
    comptime for c in FA4_CLUSTER_SPLITK_SIZES:
        comptime resident = _max_resident_clusters[gpu](c)
        comptime if resident and resident.value() * c == gpu.sm_count:
            candidates.append(c)
    return candidates^


# ===-----------------------------------------------------------------------===#
# Decode launch planning
# ===-----------------------------------------------------------------------===#

# Routes `FA4DecodeRoutes.plan` picks. Zero is no route: a caller that keys
# graph captures on a plan's code reads zero as "not planned".
comptime FA4_ROUTE_FUSED_1Q = 1
comptime FA4_ROUTE_WS_G_FUSED = 2
comptime FA4_ROUTE_WS_G_UNFUSED = 3
comptime FA4_ROUTE_WS_E = 4
comptime FA4_ROUTE_1Q = 5
comptime FA4_ROUTE_1Q_TAIL = 6
comptime FA4_ROUTE_2Q = 7


@fieldwise_init
struct FA4DecodePlan(TrivialRegisterPassable):
    """The launch `mha_sm100_dispatch` makes for a dense, unsplit cache."""

    var route: Int
    """An `FA4_ROUTE_*` value."""
    var partitions: UInt32
    """Split-K partitions the route launches; 1 runs unsplit."""

    def code(self) -> Int:
        """Returns one positive integer per distinct launch."""
        return self.route * (P_MAX + 1) + Int(self.partitions)


trait FA4KeyBand:
    """What the decode split reads of a mask: the keys it leaves a row.

    `mha_sm100_dispatch` reads them off its mask type. The attention dispatch
    policy knows the window only at run time and reads them through
    `WindowKeyBand`, which calls the same start-column function.
    """

    @staticmethod
    def known_range[BM: Int, BN: Int]() -> Bool:
        """Whether the mask's visible range is statically known, which every
        split-K route needs."""
        ...

    def oversubscribe(self) -> Bool:
        """Whether the split may target more than one CTA per SM: true when
        no window caps the cache length."""
        ...

    def visible_keys[
        BM_mask: Int, BN: Int, page_size: Int
    ](self, num_keys: UInt32) -> UInt32:
        """Returns the keys the mask leaves the last query row."""
        ...

    def ws_g_by_cache[
        depth: Int, BM_mask: Int, BN: Int, page_size: Int
    ](self, num_keys: UInt32) -> UInt32:
        """Returns the partitions the WS-G route wants before bucketing."""
        ...


@fieldwise_init
struct MaskKeyBand[MaskType: MHAMask](FA4KeyBand):
    """The key band of the mask a launch carries."""

    var mask: Self.MaskType

    @staticmethod
    def known_range[BM: Int, BN: Int]() -> Bool:
        return (
            Self.MaskType.nonfull_sets[BM, BN]()[0]
            != TileMaskStatus.UNKNOWN_MASK
        )

    def oversubscribe(self) -> Bool:
        return Self.MaskType.sliding_window_size() == 0

    def visible_keys[
        BM_mask: Int, BN: Int, page_size: Int
    ](self, num_keys: UInt32) -> UInt32:
        return _visible_keys[BM_mask, BN, page_size](self.mask, num_keys)

    def ws_g_by_cache[
        depth: Int, BM_mask: Int, BN: Int, page_size: Int
    ](self, num_keys: UInt32) -> UInt32:
        return _ws_g_by_cache[depth, BM_mask, BN, page_size](
            self.mask, num_keys
        )


@fieldwise_init
struct WindowKeyBand(FA4KeyBand):
    """The key band of a causal mask, windowed (`SlidingWindowCausalMask`)
    or not (`CausalMask`), whose window is known only at run time."""

    var window: UInt32
    """Keys the window holds; 0 for no window."""

    @staticmethod
    def known_range[BM: Int, BN: Int]() -> Bool:
        return True

    def oversubscribe(self) -> Bool:
        return self.window == 0

    def visible_keys[
        BM_mask: Int, BN: Int, page_size: Int
    ](self, num_keys: UInt32) -> UInt32:
        if num_keys == 0 or self.window == 0:
            return num_keys
        return num_keys - sliding_window_causal_start_column[BN, page_size](
            num_keys - 1, self.window
        )

    def ws_g_by_cache[
        depth: Int, BM_mask: Int, BN: Int, page_size: Int
    ](self, num_keys: UInt32) -> UInt32:
        # Neither mask carries a row bias, so the band sizes the split.
        return self.visible_keys[BM_mask, BN, page_size](num_keys) // UInt32(
            512 * depth // 128
        )


@inline(.always)
def _ws_p_ceiling_for[
    sm_count: Int
](oversubscribe: Bool, raw_grid: UInt32) -> UInt32:
    if oversubscribe:
        return ws_p_ceiling[sm_count, True](raw_grid)
    return ws_p_ceiling[sm_count, False](raw_grid)


@inline(.always)
def _ws_g_p_ceiling_for[
    sm_count: Int
](oversubscribe: Bool, raw_grid: UInt32) -> UInt32:
    if oversubscribe:
        return _ws_g_p_ceiling[sm_count, True](raw_grid)
    return _ws_g_p_ceiling[sm_count, False](raw_grid)


@inline(.always)
def _is_cluster_candidate[gpu: GPUInfo](p: UInt32) -> Bool:
    comptime for C in _cluster_splitk_candidates[gpu]():
        if p == UInt32(C):
            return True
    return False


struct FA4DecodeRoutes[
    dtype: DType,
    *,
    num_q_heads: Int,
    group: Int,
    depth: Int,
    swizzle_mode: TensorMapSwizzle,
    page_size: Int,
    gpu: GPUInfo,
]:
    """The FA4 configurations `mha_sm100_dispatch` launches over a dense cache
    whose key and value share `depth`, and the choice among them.

    The launch and the attention dispatch policy both call `plan`, so a
    capture keyed on the plan replays the launch eager execution makes.
    `num_q_heads` sizes only the launched grid; `plan` takes the head count
    (`q_heads`) as an argument, so a caller that knows it only at run time may
    instantiate any multiple of `group`.

    Parameters:
        dtype: The query and cache element type.
        num_q_heads: Query heads the launch configs carry.
        group: Query heads per KV head.
        depth: The key and value head width.
        swizzle_mode: The TMA swizzle of the configs.
        page_size: KV cache page size in keys.
        gpu: The target GPU, whose SM count and GPC layout size the
            split.
    """

    comptime cfg_2q = FA4Config[Self.dtype](
        num_q_heads=Self.num_q_heads,
        group=Self.group,
        qk_depth=Self.depth,
        ov_depth=Self.depth,
        swizzle_mode=Self.swizzle_mode,
        page_size=Self.page_size,
        is_mla=False,
    )
    comptime cfg_1q = Self.cfg_2q.with_num_q(1)
    # A non-dividing group (9, 6) is instantiated twice: fused (one CTA per KV
    # head, `BM_eff = 32 // group`, wins at tiny prompts) and unfused (one CTA
    # per q-head, `BM_eff = 32`).
    comptime cfg_ws_unfused = Self.cfg_2q.with_bm(32)
    comptime cfg_ws_fused = Self.cfg_2q.with_bm(32, fuse_nondividing=True)
    # Past the fused BM=32 bound, the same groups fuse into the 1Q BM=128
    # tile.
    comptime cfg_1q_fused = Self.cfg_2q.with_bm(128, fuse_nondividing=True)
    # Layout-E (BM=64, m_pack=2): one rung down the tile ladder from
    # Layout-G.
    comptime cfg_ws_e = Self.cfg_2q.with_bm(64)
    comptime ws_depth = Self.depth == 64 or Self.depth == 128

    @staticmethod
    def fused_1q_ok[KB: FA4KeyBand]() -> Bool:
        """Whether the fused 1Q BM=128 route serves the configs and mask."""
        comptime if not Self.ws_depth:
            return False
        else:
            return (
                (Self.dtype.is_half_float() or Self.dtype == .float8_e4m3fn)
                and Self.cfg_ws_fused.fuse_nondividing
                and Self.cfg_1q_fused.fuse_nondividing
                and Self.cfg_1q_fused.supported()
                and KB.known_range[
                    Self.cfg_1q_fused.PairBM_eff(), Self.cfg_1q_fused.BN
                ]()
            )

    @staticmethod
    def ws_g_ok[fused: Bool, KB: FA4KeyBand]() -> Bool:
        """Whether a WS-G BM=32 route serves the configs and mask."""
        comptime if not Self.ws_depth:
            return False
        else:
            comptime cfg = Self.cfg_ws_fused if fused else Self.cfg_ws_unfused
            return (
                cfg.supported()
                and KB.known_range[cfg.PairBM_eff(), cfg.BN]()
                and (not fused or cfg.fuse_nondividing)
            )

    @staticmethod
    def ws_e_ok[KB: FA4KeyBand]() -> Bool:
        """Whether the Layout-E route serves the configs and mask."""
        comptime if not Self.ws_depth:
            return False
        else:
            return (
                Self.cfg_ws_e.supported()
                and KB.known_range[
                    Self.cfg_ws_e.PairBM_eff(), Self.cfg_ws_e.BN
                ]()
            )

    @staticmethod
    def _grid[
        cfg: FA4Config
    ](max_prompt_len: UInt32, batch_size: UInt32, q_heads: UInt32) -> UInt32:
        """`_raw_grid` over `q_heads` query heads."""
        var heads = q_heads
        comptime if cfg.fuse_gqa:
            heads = q_heads // UInt32(Self.group)
        return (
            ceildiv(max_prompt_len, UInt32(cfg.PairBM_eff()))
            * heads
            * batch_size
        )

    @staticmethod
    def plan[
        KB: FA4KeyBand
    ](
        band: KB,
        max_prompt_len: UInt32,
        batch_size: UInt32,
        max_cache_valid_length: UInt32,
        q_heads: UInt32,
        num_rows_q: UInt32,
        num_partitions_override: Int = 0,
    ) -> FA4DecodePlan:
        """Returns the route and the split the launch takes.

        Args:
            band: The keys the mask leaves a row.
            max_prompt_len: The batch's widest query.
            batch_size: Requests in the batch.
            max_cache_valid_length: The batch's largest cache length.
            q_heads: Query heads on the device.
            num_rows_q: Query rows over the whole batch.
            num_partitions_override: An exact partition count, or 0 to let
                the ladder pick.

        Returns:
            The plan.
        """
        comptime sm = Self.gpu.sm_count
        var override = num_partitions_override > 0
        var oversub = band.oversubscribe()
        var raw_grid_2q = Self._grid[Self.cfg_2q](
            max_prompt_len, batch_size, q_heads
        )
        comptime if Self.ws_depth:
            comptime if Self.fused_1q_ok[KB]():
                if (
                    _ws_g_route(
                        True,
                        Self.cfg_ws_fused.BM_eff(),
                        Self.cfg_ws_unfused.BM_eff(),
                        Int(max_prompt_len),
                        Self.cfg_1q_fused.BM_eff(),
                    )
                    == WS_G_FUSED_1Q
                ):
                    var p: UInt32
                    if override:
                        p = UInt32(num_partitions_override)
                    else:
                        var raw = Self._grid[Self.cfg_1q_fused](
                            max_prompt_len, batch_size, q_heads
                        )
                        p = UInt32(
                            _bucket_ws[sm](
                                Int(
                                    band.visible_keys[
                                        Self.cfg_1q_fused.PairBM_eff(),
                                        Self.cfg_1q_fused.BN,
                                        Self.page_size,
                                    ](max_cache_valid_length)
                                    // 512
                                ),
                                Int(_ws_p_ceiling_for[sm](oversub, raw)),
                                Int(raw),
                            )
                        )
                    return FA4DecodePlan(FA4_ROUTE_FUSED_1Q, max(p, 1))
            comptime for fused in [True, False]:
                comptime cfg = (
                    Self.cfg_ws_fused if fused else Self.cfg_ws_unfused
                )
                comptime if Self.ws_g_ok[fused, KB]():
                    # Route WS iff the whole prompt fits one WS tile.
                    if _ws_g_route(
                        Self.cfg_ws_fused.fuse_nondividing,
                        Self.cfg_ws_fused.BM_eff(),
                        Self.cfg_ws_unfused.BM_eff(),
                        Int(max_prompt_len),
                    ) == (WS_G_FUSED if fused else WS_G_UNFUSED):
                        var p: UInt32
                        if override:
                            p = UInt32(num_partitions_override)
                        else:
                            var raw = Self._grid[cfg](
                                max_prompt_len, batch_size, q_heads
                            )
                            # `_bucket_ws` buckets UP then caps at the
                            # ceiling, so handing it `by_cache` directly is
                            # identical to pre-clamping it.
                            p = UInt32(
                                _bucket_ws[sm](
                                    Int(
                                        band.ws_g_by_cache[
                                            Self.depth,
                                            cfg.PairBM_eff(),
                                            cfg.BN,
                                            Self.page_size,
                                        ](max_cache_valid_length)
                                    ),
                                    Int(_ws_g_p_ceiling_for[sm](oversub, raw)),
                                    Int(raw),
                                )
                            )
                        return FA4DecodePlan(
                            FA4_ROUTE_WS_G_FUSED if fused else FA4_ROUTE_WS_G_UNFUSED,
                            max(p, 1),
                        )
            comptime if Self.ws_e_ok[KB]():
                if UInt32(Self.cfg_ws_e.BM_eff()) >= max_prompt_len:
                    var raw_e = Self._grid[Self.cfg_ws_e](
                        max_prompt_len, batch_size, q_heads
                    )
                    # Three measured guards on the shared formula:
                    #  (1) `ws_e_min_keys`: workspace's fixed combine cost is
                    #      not amortized below a depth-keyed cache floor
                    #      (8192 @ d128, 65536 @ d64).
                    #  (2) d64 workspace is unproven beyond raw_grid <= 2.
                    #  (3) `ws_e_p_cap`: past ~64 partitions the combine
                    #      overhead dominates.
                    comptime ws_e_min_keys = UInt32(
                        8192 if Self.depth >= 128 else 65536
                    )
                    comptime ws_e_p_cap = UInt32(64)
                    comptime ws_e_max_raw_grid_d64 = UInt32(2)
                    var p: UInt32
                    if override:
                        p = UInt32(num_partitions_override)
                    else:
                        var by_cache = band.visible_keys[
                            Self.cfg_ws_e.PairBM_eff(),
                            Self.cfg_ws_e.BN,
                            Self.page_size,
                        ](max_cache_valid_length) // UInt32(
                            512 * Self.depth // 128
                        )
                        var ceiling = min(
                            _ws_p_ceiling_for[sm](oversub, raw_e), ws_e_p_cap
                        )
                        p = UInt32(
                            _bucket_ws[sm](
                                Int(by_cache), Int(ceiling), Int(raw_e)
                            )
                        )
                    if p > 1 and (
                        _is_cluster_candidate[Self.gpu](p)
                        # An explicit override bypasses the guards: they
                        # say when workspace split-K pays. `ws_e_min_keys`
                        # reads the RAW cache length on purpose.
                        or override
                        or (
                            max_cache_valid_length >= ws_e_min_keys
                            and (
                                Self.depth >= 128
                                or raw_e <= ws_e_max_raw_grid_d64
                            )
                        )
                    ):
                        return FA4DecodePlan(FA4_ROUTE_WS_E, p)
                    return FA4DecodePlan(FA4_ROUTE_WS_E, 1)
        # The last-wave rule's 1Q/2Q ratio is measured at d64 on B200 only.
        comptime one_q_tail_measured = (
            Self.gpu.compute == B200.gpu_info().compute
            and Self.depth == 64
            and KB.known_range[Self.cfg_1q.PairBM_eff(), Self.cfg_1q.BN]()
        )
        # An explicit `num_partitions` forces BM < 256: 2Q has no split-K.
        if not FA4_FORCE_2Q and (
            override
            or max_prompt_len <= UInt32(Self.cfg_1q.BM_eff())
            or raw_grid_2q <= UInt32(sm // 2)
        ):
            # A d64 partition amortizes the combine at half the keys of a
            # d128 one; other depths keep 512 pending their own sweep.
            comptime one_q_min_kpp = 256 if Self.depth == 64 else 512
            comptime if KB.known_range[
                Self.cfg_1q.PairBM_eff(), Self.cfg_1q.BN
            ]():
                var p: UInt32
                if override:
                    p = UInt32(num_partitions_override)
                else:
                    var raw_1q = Self._grid[Self.cfg_1q](
                        max_prompt_len, batch_size, q_heads
                    )
                    var by_cache = band.visible_keys[
                        Self.cfg_1q.PairBM_eff(),
                        Self.cfg_1q.BN,
                        Self.page_size,
                    ](max_cache_valid_length) // UInt32(one_q_min_kpp)
                    p = UInt32(
                        _bucket_ws[sm](
                            Int(by_cache),
                            Int(_ws_p_ceiling_for[sm](oversub, raw_1q)),
                            Int(raw_1q),
                        )
                    )
                # Workspace split-K is verified only at depths 64 to 128.
                if p > 1 and (
                    _is_cluster_candidate[Self.gpu](p)
                    or (Self.depth >= 64 and Self.depth <= 128)
                ):
                    return FA4DecodePlan(FA4_ROUTE_1Q, p)
            return FA4DecodePlan(FA4_ROUTE_1Q, 1)
        comptime if one_q_tail_measured:
            # Only when every row is a full prompt, so the grid is the work.
            if (
                not FA4_FORCE_2Q
                and num_rows_q == max_prompt_len * batch_size
                and _1q_fills_waves_better[UInt32(sm)](
                    raw_grid_2q,
                    Self._grid[Self.cfg_1q](
                        max_prompt_len, batch_size, q_heads
                    ),
                    band.visible_keys[
                        Self.cfg_1q.PairBM_eff(),
                        Self.cfg_1q.BN,
                        Self.page_size,
                    ](max_cache_valid_length),
                )
            ):
                return FA4DecodePlan(FA4_ROUTE_1Q_TAIL, 1)
        return FA4DecodePlan(FA4_ROUTE_2Q, 1)


@inline(.always)
def mha_sm100_dispatch[
    q_type: DType,
    KVType: MHAOperand,
    MaskType: MHAMask,
    output_type: DType,
    MaxPromptLenType: OptionallyStaticInt,
    KVRowOffsetsEngine: TensorEngine,
    SinkEngine: TensorEngine,
    //,
    config: MHAConfig,
    group: Int,
    ragged: Bool,
    sink: Bool,
    _is_cache_length_accurate: Bool,
](
    output: DeviceBuffer[output_type],
    q_arg: Pointer[Scalar[q_type], _],
    k: KVType,
    v: KVType,
    num_rows_q: Int,
    mask: MaskType,
    valid_length: Pointer[UInt32, _],
    max_prompt_len_arg: MaxPromptLenType,
    max_cache_valid_length_arg: Int,
    scale: Float32,
    kv_input_row_offsets: OptionalReg[
        ImmutTileTensor1D[.uint32, Engine=KVRowOffsetsEngine]
    ],
    batch_size_arg: Int,
    ctx: DeviceContext,
    sink_weights: OptionalReg[ImmutTileTensor1D[q_type, Engine=SinkEngine]],
    # Caller-supplied EXACT split-K partition count (`mha.mojo`'s
    # `num_partitions`). `0` => auto (the `ws_p_ceiling` / `_bucket_ws` ladder
    # picks `P`); non-zero is honored verbatim rather than bucketed -- pinning
    # `P` is the whole point (determinism tests, partition sweeps). Honoring it
    # also forces BM < 256, since the 2Q route has no split-K at all.
    num_partitions_override: Int = 0,
) raises:
    """Dispatches the SM100 FA4 flash-attention kernel for a prefill or decode workload.

    Selects between the 1Q split-K and 2Q FA4 configurations based on a
    occupancy and prompt-length heuristic, constructs the Q/K/V/O TMA tile
    descriptors and transient tile scheduler, threads optional ragged
    valid-length, KV-row-offset, and sink-attention arguments through to the
    compiled kernel, and enqueues the launch onto the supplied device context.

    Decode is not a separate route: a single-token prompt is just the shortest
    prefill, so it takes the same ladder and lands on the smallest tile that
    single-tiles it. `max_prompt_len_arg` must be dynamic even when it is 1 --
    see the note on the missing `_is_decoding` guard in the body.

    Parameters:
        q_type: Element type of the query tensor (inferred).
        KVType: Key/value operand descriptor with dtype and page size
            (inferred).
        MaskType: Attention mask scheme applied to the Q@K' scores (inferred).
        output_type: Element type of the attention output buffer (inferred).
        MaxPromptLenType: Optionally-static type encoding the maximum prompt
            length (inferred).
        KVRowOffsetsEngine: `TensorEngine` policy of `kv_input_row_offsets`
            (inferred).
        SinkEngine: `TensorEngine` policy of `sink_weights` (inferred).
        config: MHA configuration supplying dtype, head count, depth, and
            swizzle mode.
        group: Number of query heads per KV head (GQA group size).
        ragged: Whether to dispatch the variable-length valid-length path.
        sink: Whether to thread sink-attention weights into the kernel.
        _is_cache_length_accurate: Whether the supplied cache length is
            accurate, threaded to the compiled kernel.

    Args:
        output: Device buffer that receives the attention output rows.
        q_arg: Pointer to the query tensor data.
        k: Key operand descriptor.
        v: Value operand descriptor.
        num_rows_q: Number of query rows to attend over.
        mask: Attention mask applied to the Q@K' scores.
        valid_length: Per-row valid KV length pointer, used when `ragged` is set.
        max_prompt_len_arg: Maximum prompt length, optionally static.
        max_cache_valid_length_arg: Maximum valid KV cache length across the batch.
        scale: Scalar applied to the Q@K' product before softmax.
        kv_input_row_offsets: Optional per-row KV input offsets for ragged layouts.
        batch_size_arg: Number of sequences in the batch.
        ctx: Device context used to build TMA descriptors and enqueue the kernel.
        sink_weights: Optional sink-attention weights used when `sink` is set.
        num_partitions_override: Exact split-K partition count to use, or `0`
            for the automatic ladder. A non-zero value is honored verbatim
            (cluster/DSMEM when it is a `CLUSTER_SPLITK_CANDIDATES` member,
            else the workspace route, which admits any `P`) and additionally
            forces a BM < 256 route, since 2Q cannot split at all. Overriding
            bypasses the capture-invariant `ws_p_ceiling` ceiling and the
            measured Layout-E workspace guards.
    """
    comptime assert (
        config.dtype == KVType.dtype and config.dtype == q_type
    ), "config, kv, and q types must all match for FA3."
    # NOTE: deliberately NO `_is_decoding[MaxPromptLenType]()` guard here.
    # `mha.mojo` routes every SM100 `depth <= 128` half-float/fp8 shape here
    # regardless of `is_token_generation`; a `seq_len == 1` prompt arrives as a
    # `DynamicInt(1)` and lands on the smallest single-tiling tile. What's
    # unsupported is a *statically* known `1`: the Q TMA builder hard-codes
    # `decoding=False`, so a `StaticInt[1]` caller would silently get the wrong
    # descriptor. `kernel.mojo`'s `_is_decoding(...) == False` assert is the
    # fail-loud backstop -- don't reinstate a guard here, it would re-block the
    # runtime-1 decode route.
    comptime fa4_config_2q = FA4Config[KVType.dtype](
        num_q_heads=config.num_heads,
        group=group,
        qk_depth=config.depth,
        ov_depth=config.v_depth,
        swizzle_mode=config.swizzle_mode,
        page_size=KVType.page_size,
        is_mla=False,
    )
    # A cache whose rows pack a key and a narrower value (`config.v_depth <
    # config.depth`) has two routes: the 1Q tile with split-K for
    # `q_rows <= SPLIT_KV_1Q_MAX_Q_ROWS`, and the 2Q K-tail tile for longer
    # prompts (see the `split_kv` arm of the num_q dispatch below).
    comptime split_kv = KVType.v_col_base > 0
    comptime assert split_kv == (
        config.v_depth != config.depth
    ), "a value narrower than its key needs a split KV cache, and vice versa"
    # `ws_shared_key` deep-arm admission. A DEPTH-LEVEL predicate
    # (`config.depth in (256, 512)`); `mha.mojo`'s `fa4_route` is the sole feeder
    # of d256/d512 here -- it admits decode at every depth and short prefill
    # (`max_prompt_len * group <= 32`), routing large d256/d512 prefill
    # upstream, and only for ragged/unpadded callers (FA4 drops `valid_length`
    # when `ragged` is False, so a padded non-ragged caller would attend its pad
    # rows).
    # Load-bearing: it gates the 2Q `supported()` assert below AND the num_q
    # dispatch's first arm -- the 2Q config is degenerate at these depths
    # (`BN == 0` at d256, negative at d512), so an unconditional assert would
    # fail before the deep arm ran. If `fa4_route` and this predicate ever
    # disagree, that assert fires loudly.
    comptime deep_ws_shared_key = config.depth in (256, 512)
    comptime if not deep_ws_shared_key:
        comptime assert fa4_config_2q.supported(), fa4_config_2q.description()

    # A windowed mask caps the cache length, so the distribution is not the
    # ragged one `ws_p_ceiling`'s over-subscription was tuned for.
    comptime splitk_oversubscribe = MaskType.sliding_window_size() == 0

    var q = q_arg.unsafe_bitcast[Scalar[KVType.dtype]]()

    var max_cache_valid_length: UInt32 = UInt32(max_cache_valid_length_arg)
    var batch_size: UInt32 = UInt32(batch_size_arg)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def with_fa4_config[
        NumPartitionsType: OptionallyStaticInt,
        PartitionType: MHAPartitionScheme,
        OWorkspaceType: OptionalPointer,
        //,
        fa4_config: FA4Config[KVType.dtype],
    ](
        num_partitions: NumPartitionsType,
        partition: PartitionType,
        # Workspace (traditional/unfused) split-K O target. Supplied only when
        # `PartitionType.do_partition`: the O store is redirected here (a
        # `[P, num_rows_q, num_q_heads, ov_depth]` buffer) instead of `output`,
        # and a separate combine kernel merges it into `output`. Every other
        # launch omits it and infers the null conformer from this default.
        o_workspace_ptr: OWorkspaceType = NullPointer[output_type](),
    ) raises {imm}:
        # `num_partitions` is ALWAYS static: the 2Q config (and its in-kernel 1Q
        # switch) carry a static 1, and each num_q==1 split-K config is compiled
        # once per static partition count `P` (cluster size `P`) — the dispatch
        # picks which `P` kernel to launch at runtime. So the cluster size is a
        # comptime constant that matches the kernel's static `nvvm.cluster_dim`.
        comptime assert Bool(
            NumPartitionsType.static_value
        ), "split-K num_partitions must be static (compiled once per P)"
        # The O-store redirect and the partition scheme are one decision:
        # workspace split-K writes partials to `o_partial`, every other route
        # writes straight to `output`. Biconditional, so BOTH halves of a
        # mismatch are a compile error rather than a TMA descriptor built over a
        # dangling address.
        # A scheme that carries its own f32 O buffer stores the partials
        # without the descriptor, so it supplies no O target here.
        comptime assert PartitionType.do_partition == (
            not OWorkspaceType.is_null
            or not PartitionType.OPartialPointerType.is_null
        ), (
            "workspace split-K must supply the O-partial target, and only it"
            " may: `do_partition` and the O pointer must agree"
        )
        comptime assert (
            OWorkspaceType.is_null or PartitionType.OPartialPointerType.is_null
        ), "the O partials go through the descriptor or the f32 buffer"
        comptime assert (
            OWorkspaceType.is_null or OWorkspaceType.dtype == output_type
        ), "the O-partial workspace must match the kernel's output dtype"
        comptime swizzle_mode = fa4_config.swizzle_mode
        # O is staged in 64-column SWIZZLE_128B blocks (narrower only for a
        # split-K band; see `fa4_o_store_swizzle`), so each TMA line is a full
        # 128 B row instead of a 16 B SWIZZLE_NONE box.
        comptime output_swizzle_mode = fa4_o_store_swizzle[
            output_type, fa4_config
        ]()
        comptime BM = fa4_config.BM
        comptime fuse_gqa = fa4_config.fuse_gqa
        comptime num_threads = fa4_config.num_threads
        # `MMA_M // cta_group` drives q_tma_op and ragged_tma_store BM under a
        # unified expression: 128 for 2Q single-CTA (128 // 1), 2Q pair-CTA
        # (256 // 2), and 1Q single-CTA (128 // 1); 32 for the WS BM=32 config
        # (MMA_M=32 // 1).
        comptime BM_per_mma = fa4_config.MMA_M // fa4_config.cta_group()
        comptime assert BM == 32 or BM == 64 or BM == 128 or BM == 256

        # Every O writer issues one copy per swizzle block (rank-3 store).
        comptime store_blocks_per_op = 0

        comptime RaggedStoreType = RaggedTMA3DTile[
            output_type,
            output_swizzle_mode,
            BM=BM_per_mma,
            BN=fa4_config.ov_depth,
            middle_dim=fa4_config.num_kv_heads if fuse_gqa else fa4_config.num_q_heads,
            group=fa4_config.group if fuse_gqa else 1,
            tma_blocks_per_op=store_blocks_per_op,
        ]

        # Workspace (traditional/unfused) split-K redirects the O store to the
        # per-partition workspace `o_partial` with a P-extended row axis; the
        # kernel writes partition `p`'s tile at ragged row `p*num_rows_q + token`
        # and a separate combine kernel merges into `output`. Every other config
        # stores straight to `output`. `do_partition` is comptime, so exactly one
        # branch is codegen'd.
        var ragged_tma_store: RaggedStoreType
        comptime if not OWorkspaceType.is_null:
            ragged_tma_store = RaggedStoreType.create(
                ctx,
                # `OptionalPointer.value()` is immutable — its other users are
                # all read-only inputs, whereas this is a store target. `rebind`
                # reconciles `OWorkspaceType.dtype` with `output_type`, which the
                # assert above pins to the same dtype (the tie is not expressible
                # through the trait).
                rebind[MutPointer[Scalar[output_type], MutAnyOrigin]](
                    o_workspace_ptr.value().unsafe_mut_cast[True]()
                ),
                rows=Int(partition.max_num_partitions()) * num_rows_q,
            )
        else:
            ragged_tma_store = RaggedStoreType.create(
                ctx,
                output.unsafe_ptr(),
                rows=num_rows_q,
            )

        # KGEN cannot fold a Coord-valued conditional, so the rank-3 (prefill)
        # vs rank-4 (fused-GQA) Q tile choice must be made by spelling one
        # alias per `comptime if` branch. The Q descriptor shape threads into
        # the SM100MHA2Q struct via inferred `q_tile_shape`/`q_desc_shape`
        # Coord params so the rank choice is invisible to the struct's
        # signature.
        comptime PairBM_eff = fa4_config.PairBM_eff()
        comptime SchedulerType = TransientScheduler[
            UInt32(PairBM_eff),
            UInt32(
                fa4_config.num_kv_heads if fuse_gqa else fa4_config.num_q_heads
            ),
            flip_prompt_idx=MaskType == CausalMask,
            pair_cta=fa4_config.pair_cta,
            splitk_partitions=UInt32(fa4_config.splitk_partitions),
        ]
        var scheduler: SchedulerType = SchedulerType()
        # Depth-chunk TMA fold (SM100): fold the BK0 (K) / v_cols_per_cta (V)
        # depth chunks into one rank-4 TMA when byte-equivalent. Each
        # `kv_tma_fold_chunks` is the single source of truth shared with the
        # `tma_copy_k` / `tma_copy_v` issue sites in `load_warp.mojo`; the builder
        # and issue site must pass identical args so the baked descriptor rank and
        # issue-coord rank agree.
        #   K: smem_BN == k_rows_per_cta (K's per-CTA tile_rows); box_rows ==
        #      kv_sub_tile_rows(k_rows_per_cta, page_size).
        #   V: smem_BN == BN (V's tile_rows, num_v_sub_tiles == 1); box_rows ==
        #      kv_sub_tile_rows(BN, page_size).
        comptime k_sub_BN = kv_sub_tile_rows(
            fa4_config.k_rows_per_cta(), KVType.page_size
        )
        comptime k_row_major = fa4_config.k_row_major()
        comptime k_fold_chunks = kv_tma_fold_chunks[
            KVType.dtype,
            fa4_config.swizzle_mode,
            BK=fa4_config.k_tma_box_cols(),
            head_size=fa4_config.qk_depth,
            box_rows=k_sub_BN,
            smem_BN=fa4_config.k_rows_per_cta(),
            page_size=KVType.page_size,
            row_major=k_row_major,
        ]()
        # Producer/consumer agreement: if the Q@K' consumer reads the page-dense
        # (row-major) K layout, the producer MUST have actually folded it
        # (`k_fold_chunks >= 2`). `k_row_major()` mirrors this predicate, so a
        # mismatch here means the two drifted.
        comptime assert (not k_row_major) or (
            k_fold_chunks > 1
        ), "k_row_major() implies the K row-major fold; predicate drift"
        var k_tma_op = k.create_tma_tile[
            fa4_config.swizzle_mode,
            BN=k_sub_BN,
            depth=fa4_config.qk_depth,
            BK=fa4_config.k_tma_box_cols(),
            fold_chunks=k_fold_chunks,
            row_major=k_row_major,
        ](ctx)
        # V TMA box geometry per layout comes from `v_tma_box_rows()` /
        # `v_tma_box_cols()` -- the one selector dispatch, kernel, and the
        # `fa4_load` signature all route through (see their docstrings). Byte
        # layout for Layout-E is CONTIGUOUS `mn = p*ov_depth + d`.
        #
        # `v_row_major` / `v_fold_chunks` stay inline scalar ternaries (NOT a
        # `comptime if`/`else` branching the whole `create_tma_tile`): Mojo
        # unifies a `var`'s type structurally across both branches, so two
        # different `TMATensorTile` shapes assigned to `v_tma_op` in separate
        # branches fail to parse. Layout-E forces them False/1 (Phase 1:
        # correctness-only, no row-major page-dense fold).
        comptime v_sub_BN = fa4_config.v_tma_box_rows(KVType.page_size)
        comptime v_sub_cols = fa4_config.v_tma_box_cols()
        comptime v_row_major = (
            False if fa4_config.m_pack == 2 else fa4_config.v_row_major()
        )
        # A split cache's V copies select their columns of the shared K|V row
        # by depth offset, which the folded descriptor cannot express.
        comptime v_fold_chunks = 1 if (
            fa4_config.m_pack == 2 or split_kv
        ) else kv_tma_fold_chunks[
            KVType.dtype,
            fa4_config.swizzle_mode,
            BK=v_sub_cols,
            head_size=fa4_config.ov_depth,
            box_rows=v_sub_BN,
            smem_BN=fa4_config.v_tma_tile_rows(),
            page_size=KVType.page_size,
            row_major=v_row_major,
        ]()
        # Producer/consumer agreement: if the P@V consumer reads the page-dense
        # (row-major) V layout, the producer MUST have actually folded it
        # (`v_fold_chunks >= 2`). `v_row_major()` mirrors this predicate, so a
        # mismatch here means the two drifted. Trivially holds for Layout-E
        # (`v_row_major` forced False).
        comptime assert (not v_row_major) or (
            v_fold_chunks > 1
        ), "v_row_major() implies the V row-major fold; predicate drift"
        # Non-vacuity: a geometry change that silently drops this fold back to
        # 1 is a 4x TMA-issue regression with a green build and green tests.
        comptime v_sk_fold_must_engage = fa4_config.ws_shared_key and (
            KVType.page_size == 0
            or KVType.page_size >= fa4_config.v_tma_tile_rows()
        )
        comptime assert (
            not v_sk_fold_must_engage
        ) or v_fold_chunks > 1, (
            "shared-key V depth-chunk TMA fold did not engage"
        )
        var v_tma_op = v.create_tma_tile[
            fa4_config.swizzle_mode,
            BN=v_sub_BN,
            depth=fa4_config.ov_depth,
            BK=v_sub_cols,
            fold_chunks=v_fold_chunks,
            row_major=v_row_major,
        ](ctx)

        @inline(.always)
        def launch_with_q_tma(
            q_tma_op: TMATensorTile[...],
        ) raises {imm}:
            @inline(.always)
            def with_sink[
                SinkType: OptionalPointer
            ](sink_ptr: SinkType) raises {imm}:
                @inline(.always)
                def with_kv_offsets[
                    KVRowOffsetsType: OptionalPointer
                ](kv_row_offsets: KVRowOffsetsType) raises {imm}:
                    @inline(.always)
                    def with_valid_length[
                        ValidLengthType: OptionalPointer
                    ](valid_len: ValidLengthType) raises {imm}:
                        # the pack contains all possibly 0-sized objects
                        comptime PackType = Pack[
                            MaskType,
                            SchedulerType,
                            ValidLengthType,
                            SinkType,
                            KVRowOffsetsType,
                            MaxPromptLenType,
                            PartitionType,
                        ]
                        var pack: PackType = {
                            mask,
                            scheduler,
                            valid_len,
                            sink_ptr,
                            kv_row_offsets,
                            max_prompt_len_arg,
                            partition,
                        }

                        var max_num_prompt_tiles: UInt32 = ceildiv(
                            max_prompt_len_arg.as_uint32(), UInt32(PairBM_eff)
                        )
                        # Over-launch the prompt-tile (x) axis by the partition count
                        # for the traditional (workspace) split-K scheme. For
                        # `NoPartition` this is `*1` (byte-identical to the non-split
                        # launch); for `SplitKPartition` it widens x by `P` so the grid
                        # has one CTA per (tile, partition). This matches `get_seq_info`,
                        # which inflates the scheduler tile space by the runtime
                        # `partition.num_partitions()` (see `common.mojo`). No cluster is
                        # formed (workspace split-K keeps `splitk_partitions == 1`, so
                        # `cluster_size()==1` and `cluster_dim=None`); over-launched CTAs
                        # that map past the real prompt are marked invalid by
                        # `SeqInfo.is_valid` and early-return.
                        var block_x: UInt32 = (
                            max_num_prompt_tiles
                            * partition.max_num_partitions()
                        )
                        logger.info(
                            "------ Dispatching to SM100 FMHA-",
                            fa4_config.num_q,
                            "Q ------",
                        )
                        logger.info(
                            "QKV Type:",
                            KVType.dtype,
                            "Depth:",
                            fa4_config.qk_depth,
                            "Number of Q // KV Heads:",
                            fa4_config.num_q_heads,
                            "//",
                            fa4_config.num_kv_heads,
                            "Batch Size:",
                            batch_size,
                            "Max Num Prompt Tiles:",
                            max_num_prompt_tiles,
                        )

                        # Covers the in-kernel 1Q/2Q switch: when
                        # `can_switch_to_1q()` the kernel constructs the 1Q smem
                        # layout over the same dynamic smem region, so this is the
                        # max of both footprints (see `FA4Config.launch_smem_used`).
                        comptime smem_use = fa4_config.launch_smem_used()

                        comptime KernelStruct = SM100MHA2Q[
                            q_tma_op.tile_shape,
                            q_tma_op.desc_shape,
                            KVType,
                            output_type,
                            MaskType,
                            SchedulerType,
                            fa4_config,
                            ValidLengthType,
                            SinkType,
                            KVRowOffsetsType,
                            _is_cache_length_accurate,
                            MaxPromptLenType,
                            PartitionType,
                        ]
                        # Every config uses the static `kernel` entry; the cluster
                        # size is baked into its `nvvm.cluster_dim` metadata.
                        comptime kernel = KernelStruct.kernel

                        comptime name = String(
                            "nq",
                            fa4_config.num_q,
                            "d",
                            fa4_config.qk_depth,
                            "qh",
                            fa4_config.num_q_heads,
                            "kvh",
                            fa4_config.num_kv_heads,
                            ".",
                        )
                        var grid_dim = Dim(
                            SchedulerType.grid_dim(
                                batch_size,
                                block_x,
                                num_partitions.as_uint32(),
                            )
                        )
                        # Unifies pair-CTA (cluster_size==2) and num_q==1 split-K
                        # (cluster_size==P): both are the comptime `cluster_size()`,
                        # matching the static `nvvm.cluster_dim` metadata on the
                        # `kernel` entry (split-K is compiled once per static P).
                        comptime if fa4_config.cluster_size() > 1:
                            ctx.enqueue_function[kernel](
                                q_tma_op,
                                k_tma_op,
                                v_tma_op,
                                ragged_tma_store,
                                k,
                                scale,
                                batch_size,
                                max_cache_valid_length,
                                pack,
                                # Total query-row count, used only by the workspace
                                # (traditional/unfused) split-K egress as the per-partition
                                # `o_partial`/`lse_partial` row stride; harmless (unused)
                                # for every other config.
                                UInt32(num_rows_q),
                                execution_config=ClusterAttributeLaunchConfig(
                                    grid_dim=grid_dim,
                                    block_dim=(num_threads, 1, 1),
                                    cluster_dim=Dim(
                                        fa4_config.cluster_size(), 1, 1
                                    ),
                                    shared_mem_bytes=smem_use,
                                    attributes=pdl_launch_attributes(
                                        MHA_PDL_LEVEL
                                    ),
                                ),
                            )
                        else:
                            ctx.enqueue_function[kernel](
                                q_tma_op,
                                k_tma_op,
                                v_tma_op,
                                ragged_tma_store,
                                k,
                                scale,
                                batch_size,
                                max_cache_valid_length,
                                pack,
                                # Total query-row count, used only by the workspace
                                # (traditional/unfused) split-K egress as the per-partition
                                # `o_partial`/`lse_partial` row stride; harmless (unused)
                                # for every other config.
                                UInt32(num_rows_q),
                                execution_config=GridBlockAttributeLaunchConfig(
                                    grid_dim=grid_dim,
                                    block_dim=(num_threads, 1, 1),
                                    shared_mem_bytes=smem_use,
                                    attributes=pdl_launch_attributes(
                                        MHA_PDL_LEVEL
                                    ),
                                ),
                            )

                    # --- ragged dispatch ---
                    comptime if ragged:
                        with_valid_length[NonNullPointer[.uint32]](
                            {valid_length.as_imm().as_unsafe_any_origin()}
                        )
                    else:
                        with_valid_length[NullPointer[.uint32]]({})

                # --- kv_input_row_offsets dispatch ---
                if case .some(kv_input_row_offsets) = kv_input_row_offsets:
                    with_kv_offsets[NonNullPointer[.uint32]](
                        {kv_input_row_offsets.unsafe_ptr()}
                    )
                else:
                    with_kv_offsets[NullPointer[.uint32]]({})

            # --- sink dispatch ---
            comptime if sink:
                with_sink[NonNullPointer[KVType.dtype]](
                    {
                        rebind[ImmPointer[Scalar[KVType.dtype], ImmAnyOrigin]](
                            sink_weights.value().unsafe_ptr()
                        )
                    }
                )
            else:
                with_sink[NullPointer[KVType.dtype]]({})

        comptime if fuse_gqa:
            launch_with_q_tma(
                q_tma_fused[
                    swizzle_mode,
                    BM=BM_per_mma,
                    depth=fa4_config.qk_depth,
                    q_num_heads=fa4_config.num_q_heads,
                    group=fa4_config.group,
                    decoding=False,
                    fuse_gqa=True,
                    num_qk_stages=fa4_config.num_qk_stages,
                ](ctx, q, num_rows_q)
            )
        else:
            launch_with_q_tma(
                q_tma_prefill[
                    swizzle_mode,
                    BM=BM_per_mma,
                    depth=fa4_config.qk_depth,
                    q_num_heads=fa4_config.num_q_heads,
                    num_qk_stages=fa4_config.num_qk_stages,
                ](ctx, q, num_rows_q)
            )

    @inline(.always)
    def launch_workspace[
        fa4_config: FA4Config[KVType.dtype],
        f32_partials: Bool = False,
    ](p: UInt32) raises {imm}:
        """Traditional (unfused / workspace) split-K launch: run the plain 1Q
        config over an over-launched grid that writes each partition's
        locally-normalized `O_p/l_p` + fused per-row LSE to a transient
        `o_partial`/`lse_partial` global workspace, then merge them into `output`
        with a separate `fa4_splitk_combine` kernel (same stream, so it runs after
        the attention completes). No launch cluster, no in-kernel DSMEM combine.

        `p` is both the grid over-launch factor (`block_x *= p`) and the
        workspace row extent, and every launched CTA writes a real or
        `-inf`-empty row, so it is also the count the combine reduces.
        `SplitKPartition` keeps `num`/`max` as separate fields (FA2 decode does
        distinguish them); should this route ever over-launch, split this
        parameter rather than the struct.

        The config itself stays at `splitk_partitions == 1` (so
        `cluster_size() == 1` and `cluster_dim=None`) and `P` is carried purely
        at runtime by the `SplitKPartition`. That partition SCHEME is a comptime
        TYPE flowing into `with_fa4_config`, which is why this is a separate
        generic `def` rather than a `comptime if` selecting a shared
        `var partition`: Mojo unifies a `var`'s type across both branches, so
        both ctors would have to type-check. Same idiom as
        `with_valid_length[NonNullPointer]` vs `[NullPointer]`.

        `f32_partials` stores the partials in f32 rather than `output_type`, so
        the output is rounded once rather than twice; the 1Q egress writes them
        without the O-store descriptor.
        """
        comptime intermediate_type = (
            DType.float32 if f32_partials else output_type
        )
        # `o_partial`: `[p, num_rows_q, num_q_heads, ov_depth]` locally-
        # normalized partials. `lse_partial`: one fused-LSE f32 per (partition,
        # row, q-head), `[p, num_rows_q, num_q_heads]` -- matching the O-store
        # TMA row extent.
        var rows_x_heads = num_rows_q * fa4_config.num_q_heads
        var lse_partial = ctx.enqueue_create_buffer[.float32](
            Int(p) * rows_x_heads
        )
        var o_partial = ctx.enqueue_create_buffer[intermediate_type](
            Int(p) * rows_x_heads * fa4_config.ov_depth
        )
        # `-D FA4_WS_POISON=1` supplies the garbage that grades
        # `fa4_splitk_combine.mojo`'s no-initialization contract. The defect it
        # catches is `0 * garbage`: an empty partition skips its O store, and
        # fresh device memory is usually zeroed, so a missing `scale != 0`
        # select or a dropped `-inf` LSE write looks correct. Poisoning
        # `lse_partial` is the load-bearing half -- `-inf` there is the only
        # thing that makes `scale` exactly 0. Off by default and
        # comptime-pruned, so production codegen is untouched.
        comptime if FA4_WS_POISON:
            ctx.enqueue_memset(lse_partial, nan[.float32]())
            ctx.enqueue_memset(o_partial, nan[intermediate_type]())
        # Attention: per-partition partials -> workspace (fused LSE via the
        # `SplitKPartition` pointer = `lse_partial`). f32 partials ride on the
        # partition; otherwise the O store is redirected to `o_partial` via
        # `o_workspace_ptr`.
        var num_partitions: UInt32
        comptime if f32_partials:
            var f32_partition = SplitKPartition[
                .float32, NonNullPointer[intermediate_type]
            ](
                lse_partial.unsafe_ptr().as_unsafe_any_origin(),
                p,
                p,
                NonNullPointer[intermediate_type](o_partial),
            )
            with_fa4_config[fa4_config](StaticInt[1](), f32_partition)
            num_partitions = f32_partition.num_partitions()
        else:
            var partition = SplitKPartition[.float32](
                lse_partial.unsafe_ptr().as_unsafe_any_origin(),
                p,
                p,
            )
            with_fa4_config[fa4_config](
                StaticInt[1](),
                partition,
                NonNullPointer[intermediate_type](o_partial),
            )
            num_partitions = partition.num_partitions()
        # Combine: reduce the partials into `output`. Bind to
        # `partition.num_partitions()` (not `max_num_partitions()`) so an
        # over-launching caller would need no combine-side change.
        fa4_splitk_combine[output_type, fa4_config.ov_depth, intermediate_type](
            ctx,
            output.unsafe_ptr().unsafe_mut_cast[True]().as_unsafe_any_origin(),
            o_partial.unsafe_ptr().as_unsafe_any_origin(),
            lse_partial.unsafe_ptr().as_unsafe_any_origin(),
            num_partitions,
            UInt32(num_rows_q),
            UInt32(fa4_config.num_q_heads),
        )
        _ = o_partial^
        _ = lse_partial^

    # --- num_q dispatch ---
    comptime if split_kv:
        # Two routes. A prompt whose query rows fit one 1Q tile (decode,
        # speculative verify, short prefill) takes the 1Q tile, whose
        # non-shared K stage holds the whole 192-wide key in three chunks, with
        # split-K. Anything longer takes the 2Q K-tail tile, which cannot split
        # and has no in-kernel 1Q switch. Neither is warp-specialized, and the
        # value's column offset rules out a page-dense TMA fold.
        #
        # A partition count that cannot be honored raises here rather than
        # demoting to one partition as the other routes' `debug_assert`s do:
        # those compile out of production builds, and split-K is a work
        # decomposition, so a demoted launch still computes the right answer
        # and nothing downstream would notice.
        comptime fa4_config_1q = fa4_config_2q.with_num_q(1)
        comptime assert fa4_config_2q.k_tail(), fa4_config_2q.description()
        comptime assert (
            not fa4_config_2q.can_switch_to_1q()
        ), "the K-tail tile has no in-kernel 1Q body"
        comptime assert (
            fa4_config_1q.supported()
            and not fa4_config_1q.k_tail()
            and not fa4_config_1q.use_ws
            and fa4_config_1q.fuse_gqa
            and fa4_config_1q.BM == SPLIT_KV_1Q_MAX_Q_ROWS
        ), fa4_config_1q.description()
        comptime assert not (
            fa4_config_2q.k_row_major()
            or fa4_config_2q.v_row_major()
            or fa4_config_1q.k_row_major()
            or fa4_config_1q.v_row_major()
        ), "a split KV cache needs whole-tile pages"
        var q_rows = Int(max_prompt_len_arg.as_uint32()) * group
        if q_rows > SPLIT_KV_1Q_MAX_Q_ROWS:
            if num_partitions_override > 0:
                raise Error(
                    t"a split KV cache's prefill tile cannot split, but"
                    t" num_partitions={num_partitions_override} was given for"
                    t" {q_rows} query rows (the split-K tile holds"
                    t" {SPLIT_KV_1Q_MAX_Q_ROWS})"
                )
            with_fa4_config[fa4_config_2q](
                StaticInt[1](), NoPartition[.float32]()
            )
            return
        if num_partitions_override > P_MAX:
            raise Error(
                t"num_partitions={num_partitions_override} exceeds the split-K"
                t" combine's limit of {P_MAX}"
            )
        comptime split1q_mask_ok = MaskType.nonfull_sets[
            fa4_config_1q.PairBM_eff(), fa4_config_1q.BN
        ]()[0] != TileMaskStatus.UNKNOWN_MASK
        var split1q_p: UInt32 = 1
        if num_partitions_override > 0:
            split1q_p = UInt32(num_partitions_override)
        else:
            comptime if split1q_mask_ok:
                # No count given: the 1Q route's own sizing.
                var raw_grid_split1q: UInt32 = _raw_grid[fa4_config_1q](
                    max_prompt_len_arg.as_uint32(), batch_size
                )
                var by_cache_split1q: UInt32 = _visible_keys[
                    fa4_config_1q.PairBM_eff(),
                    fa4_config_1q.BN,
                    KVType.page_size,
                ](mask, max_cache_valid_length) // UInt32(512)
                var p_ceiling_split1q: UInt32 = ws_p_ceiling[
                    ctx.default_device_info.sm_count,
                    splitk_oversubscribe,
                ](raw_grid_split1q)
                split1q_p = UInt32(
                    _bucket_ws[ctx.default_device_info.sm_count](
                        Int(by_cache_split1q),
                        Int(p_ceiling_split1q),
                        Int(raw_grid_split1q),
                    )
                )
        if split1q_p > 1:
            comptime if split1q_mask_ok:
                comptime for C in _cluster_splitk_candidates[
                    ctx.default_device_info
                ]():
                    comptime splitk_cfg = fa4_config_1q.with_splitk(C)
                    comptime assert (
                        splitk_cfg.supported()
                    ), splitk_cfg.description()
                    if split1q_p == UInt32(C):
                        with_fa4_config[splitk_cfg](
                            StaticInt[C](), NoPartition[.float32]()
                        )
                        return
                launch_workspace[fa4_config_1q, f32_partials=True](split1q_p)
                return
            else:
                raise Error(
                    t"num_partitions={split1q_p} cannot be honored: split-K"
                    t" needs a mask whose visible range is known on the host"
                )
        with_fa4_config[fa4_config_1q](StaticInt[1](), NoPartition[.float32]())
    elif deep_ws_shared_key:
        comptime fa4_config_ws_sk = fa4_config_2q.ws_shared_key_vehicle()
        comptime ws_sk_mask_ok = MaskType.nonfull_sets[
            fa4_config_ws_sk.PairBM_eff(), fa4_config_ws_sk.BN
        ]()[0] != TileMaskStatus.UNKNOWN_MASK
        comptime assert fa4_config_ws_sk.supported() and ws_sk_mask_ok, (
            "ws_shared_key deep route cannot fire at this shape: "
            + fa4_config_ws_sk.description()
        )
        # UNFUSED (workspace) split-K at a runtime-pinned `P`. This is the arm
        # `supported()`'s shared-key conjunct (4) deliberately carves out: it
        # rejects the FUSED cross-CTA split-K, whose `ws_maxsum1` and
        # `ws_l2_stage` collapse onto one pointer once `ws_epilogue_ml_f32()`
        # is 0 -- while `ws_o_row_off` plus `_ws_write_lse` ride the plain
        # epilogue arm untouched, which is the route production decode takes.
        #
        # `fa4_config_ws_sk` therefore keeps BOTH invariants `launch_workspace`
        # needs and `supported()` already guarantees: `splitk_partitions == 1`
        # (required by `kernel.mojo`'s `not (do_partition and splitk_partitions
        # > 1)`) and `num_q == 1` (required by its "workspace egress is 1Q-only"
        # fence). `P` rides at runtime on the `SplitKPartition`, and every warp
        # recovers its window from `splitk_window` via the grid index.
        #
        # `P` selection. An explicit `num_partitions` is honored VERBATIM --
        # pinning it is the whole point for determinism tests and partition
        # sweeps, and bucketing it to a rung would defeat the caller. `0`
        # (auto) goes through `_sk_ws_partitions`, which is this route's own
        # measured formula rather than the `ws_p_ceiling` / `_bucket_ws` pair
        # the other three routes share; see its docstring for the two places
        # those two are measurably wrong here.
        var sk_p: UInt32
        if num_partitions_override > 0:
            sk_p = UInt32(num_partitions_override)
        else:
            sk_p = _sk_ws_partitions[ctx.default_device_info.sm_count](
                _visible_keys[
                    fa4_config_ws_sk.PairBM_eff(),
                    fa4_config_ws_sk.BN,
                    KVType.page_size,
                ](mask, max_cache_valid_length),
                _raw_grid[fa4_config_ws_sk](
                    max_prompt_len_arg.as_uint32(), batch_size
                ),
            )
            # Range guard on the AUTO path only -- an explicit override is the
            # caller's business and `mha.mojo` already bounds it.
            #
            # This is the only instrument that can catch a bad auto-selection,
            # and the reason is the same one that makes this whole route hard
            # to test: split-K is a work DECOMPOSITION, so a wrong-but-valid
            # `P` still computes the right answer and no oracle can see it. A
            # `P` outside this range is the one auto-selection failure that is
            # NOT invisible -- `0` would silently demote to the single-CTA
            # launch, and an off-ladder count above `P_MAX` overruns the
            # per-lane LSE array of `fa4_splitk_combine`'s runtime-`P`
            # fallback. Both are bounded by construction today
            # (`_sk_ws_partitions` floors at 1 and its top rung is
            # `sm_count`), which is exactly why the bound wants an assertion
            # rather than a sentence in a docstring.
            #
            # The top rung has its own unrolled combine, so it is in range on
            # a device with more than `P_MAX` SMs.
            debug_assert[assert_mode="safe"](
                sk_p >= UInt32(1)
                and (
                    sk_p <= UInt32(P_MAX)
                    or sk_p == UInt32(ctx.default_device_info.sm_count)
                ),
                (
                    "shared-key auto-selected a partition count outside"
                    " [1, FA4_COMBINE_P_MAX] that is not the top rung"
                ),
            )
        if sk_p > UInt32(1):
            launch_workspace[fa4_config_ws_sk](sk_p)
        else:
            # Reached either by auto-selection returning 1 (short cache,
            # or `raw_grid` already filling the machine) or by an explicit
            # `num_partitions <= 1`. NOT reachable with an override >= 2:
            # workspace split-K is unconditionally available on this route, so
            # such an override always takes the branch above. Kept as a forward
            # guard -- any future comptime gate on that call would silently
            # serve `P == 1` and let a caller believe it pinned a count it
            # never got. This is the only instrument that can catch that, since
            # split-K is a work decomposition and a demoted cell still computes
            # the right answer.
            debug_assert[assert_mode="safe"](
                num_partitions_override <= 1,
                (
                    "num_partitions override could not be honored on the"
                    " shared-key route: workspace split-K is unavailable"
                ),
            )
            with_fa4_config[fa4_config_ws_sk](
                StaticInt[1](), NoPartition[DType.float32]()
            )
    else:
        # The route and its split come from `FA4DecodeRoutes.plan`, which the
        # attention dispatch policy (`attn_dispatch.mojo`) also calls, so an
        # engine keys its graph captures on the launch made here.
        #
        # Each split-K `P` is compiled once (`StaticInt[P]`, cluster size
        # `P`): cluster/DSMEM when `P` is one of the zero-SM-waste
        # `_cluster_splitk_candidates`, else the workspace route, which admits
        # any `P`.
        comptime R = FA4DecodeRoutes[
            KVType.dtype,
            num_q_heads=config.num_heads,
            group=group,
            depth=config.depth,
            swizzle_mode=config.swizzle_mode,
            page_size=KVType.page_size,
            gpu=ctx.default_device_info,
        ]
        comptime Band = MaskKeyBand[MaskType]
        var plan = R.plan(
            Band(mask),
            max_prompt_len_arg.as_uint32(),
            batch_size,
            max_cache_valid_length,
            UInt32(config.num_heads),
            UInt32(num_rows_q),
            num_partitions_override,
        )

        @inline(.always)
        def launch_split[
            cfg: FA4Config[KVType.dtype],
            *,
            split: Bool = True,
            workspace: Bool = True,
        ](p: UInt32) raises {imm}:
            # A mask whose visible range is not static has no split-K
            # kernel: `plan` never splits it, and none is instantiated.
            comptime if split:
                if p > UInt32(1):
                    comptime for C in _cluster_splitk_candidates[
                        ctx.default_device_info
                    ]():
                        comptime splitk_cfg = cfg.with_splitk(C)
                        comptime assert (
                            splitk_cfg.supported()
                        ), splitk_cfg.description()
                        if p == UInt32(C):
                            with_fa4_config[splitk_cfg](
                                StaticInt[C](), NoPartition[.float32]()
                            )
                            return
                    comptime if workspace:
                        launch_workspace[cfg](p)
                        return
            # An override lands here only when split-K is unavailable;
            # silently serving `P == 1` would let a test believe it pinned a
            # partition count it never got.
            debug_assert[assert_mode="safe"](
                num_partitions_override <= 1,
                (
                    "num_partitions override could not be honored: split-K"
                    " unavailable"
                ),
            )
            with_fa4_config[cfg](StaticInt[1](), NoPartition[.float32]())

        comptime if R.fused_1q_ok[Band]():
            if plan.route == FA4_ROUTE_FUSED_1Q:
                launch_split[R.cfg_1q_fused](plan.partitions)
                return
        comptime if R.ws_g_ok[True, Band]():
            if plan.route == FA4_ROUTE_WS_G_FUSED:
                launch_split[R.cfg_ws_fused](plan.partitions)
                return
        comptime if R.ws_g_ok[False, Band]():
            if plan.route == FA4_ROUTE_WS_G_UNFUSED:
                launch_split[R.cfg_ws_unfused](plan.partitions)
                return
        comptime if R.ws_e_ok[Band]():
            if plan.route == FA4_ROUTE_WS_E:
                launch_split[R.cfg_ws_e](plan.partitions)
                return
        if plan.route == FA4_ROUTE_1Q:
            # Workspace split-K is verified only at depths 64 to 128.
            launch_split[
                R.cfg_1q,
                split=Band.known_range[R.cfg_1q.PairBM_eff(), R.cfg_1q.BN](),
                workspace=config.depth >= 64 and config.depth <= 128,
            ](plan.partitions)
            return
        if plan.route == FA4_ROUTE_1Q_TAIL:
            with_fa4_config[R.cfg_1q](StaticInt[1](), NoPartition[.float32]())
            return
        with_fa4_config[R.cfg_2q](StaticInt[1](), NoPartition[.float32]())
