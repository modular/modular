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
"""Dispatch logic for grouped 1D-1D block-scaled SM100 matmul.

Selects optimal kernel configuration based on (N, K) shape and workload
size, with parameters tuned via ablation on B200. NVFP4 gets shape-tuned
three-regime dispatch; MXFP4 and MXFP8 use default configs.

When `override=True`, uses the caller's AB_swapped/mma_bn/cta_group/
num_pipeline_stages directly (for ablation studies and benchmarking).
When `override=False` (default), ignores those parameters and selects
from the tuning table based on (N, K) and `estimated_total_m`.

NVFP4 routing (B200-tuned via ablation):

  (N=512, K=7168) Kimi K2.5 TP=8 up-proj: shape-specific 2-branch override.
    Phase-2 ablation showed regime classifier picks suboptimal
    (mma_bn, cta_group) here; all regimes converge on cta_group=2, stages=6,
    with mma_bn=64 for decode (avg_m <= 8) and mma_bn=128 otherwise.

  Other shapes: three-regime classifier keyed on
  avg_m = estimated_total_m / num_active_experts.

    Decode (avg_m <= 8):           AB_swapped=True, mma_bn=8,  cta_group=1
    Small prefill (avg_m <= 64):   AB_swapped=True, mma_bn=64, cta_group=2
    Large prefill (avg_m > 64):    AB_swapped=True, mma_bn=128, cta_group=2

  With no tuned stage row for the shape, the large-prefill row takes
  mma_bn=256 instead (`_large_prefill_mma_bn`). An MMA costs about 70 clocks at
  N 128 and about 119 at N 256, so the wider tile issues half as many
  instructions for the same work and reaches 15% more FLOP/s (measured).

  Tuned stages live in `NVFP4_TUNED_STAGES`, one row per (N, K, regime).
  A decode (shape, regime) pair with no row there groups two k-tiles per
  stage at `DECODE_K_GROUP_STAGES` when its k-tile count is even, else
  uses `DECODE_DEFAULT_STAGES`; the other regimes fall through to
  stages=auto.
"""

from std.collections import Optional
from std.math import ceildiv

from max.gpu.host import DeviceContext
from max.gpu.compute.arch.mma_nvidia_sm100 import UMMAKind
from max.gpu.primitives.grid_controls import PDLLevel
from layout import TileTensor

from linalg.fp4_utils import (
    MXFP8_SF_DTYPE,
    MXFP8_SF_VECTOR_SIZE,
    block_scaled_umma_kind,
    is_w4a8_operand_pair,
)
from structured_kernels.trace_buf import NullTrace, TraceBuf
from ..structured_kernels.config import (
    BlockScaledMatmulConfig,
    GEMMKind,
    _compute_output_tile_shape,
)
from .grouped_1d1d_matmul import grouped_matmul_block_scaled
from .grouped_1d1d_matmul_kernel import (
    NullSwiGLUOutput,
    SwiGLUOutput,
)
from ..structured_kernels.row_scales import NullRowScales, RowScales


# Regime thresholds on avg_m = estimated_total_m / num_active_experts. Rows
# (avg_m <= DECODE_AVG_M) pick the decode config; rows in
# (DECODE_AVG_M, SMALL_PREFILL_AVG_M] pick small prefill; rest pick large
# prefill. Tuned on B200 NVFP4 traffic; don't change without a new ablation.
comptime DECODE_AVG_M = 8
comptime SMALL_PREFILL_AVG_M = 64

comptime DECODE_WIDE_BN_AVG_M = 6
"""Smallest `avg_m` above which a decode launch takes mma_bn=16. The top of the
decode band has several tokens per expert, so an 8-wide tile walks each weight
tile more than once; the 16-wide tile halves those walks. ML4 TP8 down (N=6144,
K=768) at 256 tokens: 69 -> 61 us. Up to 128 tokens the two tiles tie."""

# Decode depth for shapes without an `NVFP4_TUNED_STAGES` row. On B200 the
# auto depth (10 stages) was 3-6% slower than 6 at 8-64 tokens.
comptime DECODE_DEFAULT_STAGES = 6

# Decode stages hold two 128-byte k-tiles of each weight row when the
# k-tile count is even. A stage's barrier and scale handoff then cover twice
# the bytes, which bounds one CTA's rate in a partial wave. On B200, eight
# k-tiles in four stages beat one tile per stage and the other (group,
# depth) pairs tried.
comptime DECODE_K_GROUP = 2
comptime DECODE_K_GROUP_STAGES = 8

# NVFP4 values in one 128-byte k-tile.
comptime _NVFP4_K_TILE = 256

# Tuned NVFP4 pipeline depths as (N, K, regime, stages), where `regime` is
# the regime row's `upper_avg_m` bound (-1 = large prefill). A (shape,
# regime) pair absent from this table uses stages=auto (maximum depth
# against the SMEM budget), except decode, which uses
# `DECODE_K_GROUP_STAGES` or `DECODE_DEFAULT_STAGES`. Every row is a B200
# ablation result (bench_grouped_matmul); don't add one without a
# measurement.
comptime NVFP4_TUNED_STAGES = [
    # DeepSeek-V3 up-proj.
    (4096, 7168, SMALL_PREFILL_AVG_M, 6),
    (4096, 7168, -1, 7),
    # DeepSeek-V3 down-proj.
    (7168, 2048, SMALL_PREFILL_AVG_M, 6),
    (7168, 2048, -1, 6),
    # Kimi K2.5 TP=8 down-proj.
    (7168, 256, -1, 6),
]


def _k_group[K: Int, regime: Int]() -> Int:
    """Returns the k-tiles per pipeline stage for one (K, regime).

    Parameters:
        K: Reduction dimension (unpacked element count).
        regime: The regime row's `upper_avg_m` bound (-1 = large prefill).

    Returns:
        `DECODE_K_GROUP` for decode when it divides the k-tile count, else 1.
    """
    comptime if (
        regime == DECODE_AVG_M
        and ceildiv(K, _NVFP4_K_TILE) % DECODE_K_GROUP == 0
    ):
        return DECODE_K_GROUP
    return 1


# Measured MXFP8/W4A8 decode k groupings as (N, K, k-tiles per stage). A
# decode launch walks one weight tile per active expert, so its k-loop runs at
# the mbarrier arrival rate (one arrival per 128-element k-tile), and grouping
# k-tiles per stage covers the same bytes with fewer arrivals. A shape absent
# from this table and from `W4A8_DECODE_K_GROUPS` keeps one k-tile per stage.
# Every row is a B200 result from `bench_moe_w4a8_decode`, bit-identical to the
# one-k-tile schedule; the NVFP4 rule above (2 at 8 stages) was measured on
# NVFP4 shapes and does not carry over, so don't add a row without a
# measurement.
comptime MXFP8_DECODE_K_GROUPS = [
    # MiMo-V2-Flash TP4 routed experts, gate/up (32 k-tiles), measured -14%
    # at c1 and -7% at 232 experts against one k-tile per stage.
    (1024, 4096, 4),
    # MiMo-V2-Flash TP4 routed experts, down (4 k-tiles), measured -16% at c1
    # and -9% at 232 experts. A grouping of 4 tied at c1 and lost 1.7% at 232
    # experts.
    (4096, 512, 2),
]


def _decode_k_group[N: Int, K: Int]() -> Int:
    """Returns the k-tiles per pipeline stage an MXFP8 decode launch takes.

    Parameters:
        N: Output N dimension.
        K: Reduction dimension (unpacked element count).

    Returns:
        The `MXFP8_DECODE_K_GROUPS` row for (N, K), else 1.
    """
    comptime for row in MXFP8_DECODE_K_GROUPS:
        comptime if row[0] == N and row[1] == K:
            comptime assert (
                ceildiv(K, 128) % row[2] == 0
            ), "a decode k grouping must divide the k-tile count"
            return row[2]
    return 1


# Measured W4A8 decode k groupings as (N, K, k-tiles per stage), for launches
# without the fused SwiGLU epilogue. With a few routed rows a device, each CTA
# walks one weight tile, so a launch lasts one CTA's k-loop and is bound by its
# issue rate, not DRAM. Four k-tiles per stage at the same SMEM depth amortize
# each stage's barrier and SFB handoff over four times the weight bytes.
# Groups of 6 and 12 do not compile. Every row is a B200 result, bit-identical
# to the one-k-tile schedule. A W4A8 launch this table does not cover (another
# shape, or the fused epilogue) takes its `MXFP8_DECODE_K_GROUPS` row.
comptime W4A8_DECODE_K_GROUPS = [
    # DeepSeek-V4-Flash TP2 routed experts, gate/up (K 4096) and down (K 2048).
    (4096, 4096, 4),
    (4096, 2048, 4),
    # Ergo TP8 routed experts, up (N 4096 K 8192) and down (N 8192 K 4096),
    # measured with `bench_moe_w4a8_decode_ergo`.
    (4096, 8192, 4),
    (8192, 4096, 4),
]


def _w4a8_decode_k_group[N: Int, K: Int, fuse_swiglu: Bool]() -> Int:
    """Returns the W4A8 decode k-tiles per pipeline stage for (N, K).

    A result of 1 means that `W4A8_DECODE_K_GROUPS` does not apply, and the
    caller falls back to `MXFP8_DECODE_K_GROUPS`.

    Parameters:
        N: Output N dimension.
        K: Reduction dimension (unpacked element count).
        fuse_swiglu: Whether the launch fuses SwiGLU into its epilogue; the
            rows were measured without it.

    Returns:
        The `W4A8_DECODE_K_GROUPS` row for (N, K) without the fused epilogue,
        else 1.
    """
    comptime if not fuse_swiglu:
        comptime for row in W4A8_DECODE_K_GROUPS:
            comptime if row[0] == N and row[1] == K:
                comptime assert (
                    ceildiv(K, 128) % row[2] == 0
                ), "a decode k grouping must divide the k-tile count"
                return row[2]
    return 1


def _tuned_stages[N: Int, K: Int, regime: Int]() -> Optional[Int]:
    """Look up the tuned pipeline depth for one (N, K, regime).

    Parameters:
        N: Output N dimension.
        K: Reduction dimension (unpacked element count).
        regime: The regime row's `upper_avg_m` bound (-1 = large prefill).

    Returns:
        The tuned stage count in k-tiles. Without a table row, the decode
        regime gets `DECODE_K_GROUP_STAGES` when it groups k-tiles, else
        `DECODE_DEFAULT_STAGES`, and the other regimes None (stages=auto).
    """
    comptime for row in NVFP4_TUNED_STAGES:
        comptime if row[0] == N and row[1] == K and row[2] == regime:
            return Optional[Int](row[3])
    comptime if regime == DECODE_AVG_M:
        comptime if _k_group[K, regime]() > 1:
            return Optional[Int](DECODE_K_GROUP_STAGES)
        return Optional[Int](DECODE_DEFAULT_STAGES)
    return Optional[Int](None)


def _has_tuned_stages[N: Int, K: Int, regime: Int]() -> Bool:
    """Returns whether `NVFP4_TUNED_STAGES` has a row for one (N, K, regime).

    Parameters:
        N: Output N dimension.
        K: Reduction dimension (unpacked element count).
        regime: The regime row's `upper_avg_m` bound (-1 = large prefill).

    Returns:
        True when a measured pipeline depth pins this (N, K, regime).
    """
    comptime for row in NVFP4_TUNED_STAGES:
        comptime if row[0] == N and row[1] == K and row[2] == regime:
            return True
    return False


comptime M_TILE_ROWS = 256
"""Rows a CTA pair covers along M: the height of one output tile."""

comptime WIDE_TILE_MAX_PAD_FIFTHS = 5
"""Largest M padding, in fifths of the rows an expert holds, that still takes
the wide tile: 5 means a fifth. A shape whose last M tile is emptier than
that keeps the narrow tile."""

comptime WIDE_TILE_MIN_K = 1024
"""Smallest K, in unpacked elements, that takes the wide tile. The wide tile has
one accumulator stage, so its epilogue cannot overlap the next tile's MMAs; a
shorter K does not give the mainloop enough work to hide that."""


def _large_prefill_mma_bn[N: Int, K: Int, fuse_swiglu: Bool]() -> Int:
    """Returns the widest MMA N tile the large-prefill regime may use.

    A tcgen05 NVFP4 MMA costs about 70 clocks at N 128 and about 119 at N 256
    on B200, so the wider tile does twice the work in 1.7x the time: measured
    15% more FLOP/s, with a bit-identical output. Two limits keep it away from
    some shapes: `N % 256 == 0` keeps the tile inside a whole number of N
    tiles, and a shape with its own measured stage row would need that depth
    re-ablated for the wider tile, whose per-stage shared memory differs. A
    fused SwiGLU epilogue may take it too; it costs one pipeline stage more
    than the plain epilogue, because its drain pass needs the whole tile in
    scratch (see `num_output_stages`). A K below `WIDE_TILE_MIN_K` keeps the
    narrow tile: Mistral Large 4's rank-local down projection (N 6144, K 768)
    runs 13% faster on it at 16384 tokens (the matmul alone, 310 to 275 us).

    Whether a shape *should* take it depends on how full its M tiles are, which
    is a runtime quantity: see `_wide_tile_fills`.

    Parameters:
        N: Output N dimension.
        K: Reduction dimension (unpacked element count).
        fuse_swiglu: Whether the fused SwiGLU epilogue runs.

    Returns:
        256 when the shape may use the wide tile, else 128.
    """
    comptime if (
        N % 256 == 0
        and K >= WIDE_TILE_MIN_K
        and not _has_tuned_stages[N, K, -1]()
    ):
        return 256
    return 128


def _wide_tile_fills(avg_m: Int) -> Bool:
    """Whether a shape's M tiles are full enough to pay for the wide N tile.

    The wide tile halves the tiles a shape runs, so it is worth its one lost
    pipeline stage only when the tiles it does run are mostly useful rows. The
    narrow tile's cost tracks rows (its epilogue stores a tile's live rows),
    the wide tile's cost tracks tiles, and they cross when the last M tile is
    about a third full: measured on B200 from 256 to 683 rows an expert, the
    wide tile wins at 256, 448, 512, 640 and 683 rows (0%, 14%, 0%, 20% and 12%
    padding) and loses at 341 and 384 (50% and 33%).

    `num_active_experts` is floored to at least one by the caller, so `avg_m` is
    `estimated_total_m / num_active_experts`.

    Args:
        avg_m: Rows an active expert holds, on average.

    Returns:
        True when the wide tile is worth it for this fill.
    """
    if avg_m <= 0:
        return False
    var pad = (M_TILE_ROWS - avg_m % M_TILE_ROWS) % M_TILE_ROWS
    return WIDE_TILE_MAX_PAD_FIFTHS * pad <= avg_m


def _decode_bn_for_tokens(total_m: Int, num_active_experts: Int) -> Int:
    """Returns the MMA N tile a decode launch takes.

    The dispatch calls this with the `(total_m, num_active_experts)` it
    receives, and the tests call it with the same pair, so a test cannot pin a
    tile the launch does not use. The caller has already found the launch to be
    decode (`avg_m <= DECODE_AVG_M`).

    Args:
        total_m: Estimated total rows across active experts.
        num_active_experts: Number of active experts, possibly zero.

    Returns:
        16 when the experts hold more than `DECODE_WIDE_BN_AVG_M` rows each, else
        8.
    """
    if total_m > num_active_experts * DECODE_WIDE_BN_AVG_M:
        return 16
    return 8


def _large_prefill_bn_for_tokens[
    N: Int, K: Int, fuse_swiglu: Bool
](total_m: Int, num_active_experts: Int) -> Int:
    """Returns the MMA N tile the large-prefill regime launches.

    The dispatch calls this with the `(total_m, num_active_experts)` it
    receives, and the tests call it with the same pair, so a test cannot pin a
    tile the launch does not use. The dispatch keeps an outer `comptime` guard
    on `_large_prefill_mma_bn` as well: the wide branch must not be
    instantiated for a shape where it is illegal, even though this helper
    returns 128 there.

    Parameters:
        N: Output N dimension.
        K: Reduction dimension (unpacked element count).
        fuse_swiglu: Whether the fused SwiGLU epilogue runs.

    Args:
        total_m: Estimated total rows across active experts.
        num_active_experts: Number of active experts, possibly zero.

    Returns:
        256 when the wide tile is legal and its M tiles are full enough, else
        128.
    """
    var avg_m = total_m // max(num_active_experts, 1)
    comptime if _large_prefill_mma_bn[N, K, fuse_swiglu]() == 256:
        if _wide_tile_fills(avg_m):
            return 256
    return 128


def _launch_grouped_block_scaled[
    transpose_b: Bool,
    AB_swapped: Bool,
    mma_bn: Int,
    cta_group: Int,
    num_pipeline_stages: Optional[Int] = None,
    k_group_size: Int = 1,
    scaling_kind: UMMAKind = UMMAKind.KIND_MXF4NVF4,
    pdl_level: PDLLevel = PDLLevel.ON,
    fuse_swiglu: Bool = False,
    SwiGLUOutputT: SwiGLUOutput = NullSwiGLUOutput[],
    swiglu_match_bf16: Bool = True,
    swiglu_disable_compute: Bool = False,
    swiglu_enable_trace: Bool = False,
    TraceBufT: TraceBuf = NullTrace,
    swiglu_use_inplace: Bool = False,
    first_tile_scan: Bool = False,
    RowScalesT: RowScales = NullRowScales,
    grid_scale: Int = 1,
](
    c: TileTensor,
    a: TileTensor,
    b: TileTensor,
    a_scales: TileTensor,
    b_scales: TileTensor,
    a_offsets: TileTensor,
    a_scale_offsets: TileTensor,
    expert_ids: TileTensor,
    expert_scales: TileTensor,
    num_active_experts: Int,
    ctx: DeviceContext,
    swiglu_out: SwiGLUOutputT = NullSwiGLUOutput[](),
    trace_buf: TraceBufT = NullTrace(),
    a_row_scales: RowScalesT = NullRowScales(),
) raises:
    """Build config and launch grouped block-scaled matmul kernel.

    Parameters:
        transpose_b: Whether B is transposed.
        AB_swapped: Whether A/B operands are swapped.
        mma_bn: MMA tile N dimension.
        cta_group: CTA group size.
        num_pipeline_stages: Pipeline depth override. None = auto-compute.
        k_group_size: K-tiles per pipeline stage.
        scaling_kind: Block-scaling format (NVFP4, MXFP4, or MXFP8).
        pdl_level: Programmatic dependent launch level.
        fuse_swiglu: When True, the kernel fuses SwiGLU + block-scaled
            quant (NVFP4 or MXFP8) into the epilogue. Caller pre-permutes
            W on the N axis with sigma so adjacent N columns hold the
            (gate, up) pair.
        SwiGLUOutputT: Trait impl for the fused-output sink. Defaults to
            zero-sized `NullSwiGLUOutput` when `fuse_swiglu=False`.
        swiglu_match_bf16: When True, the SwiGLU epilogue applies an
            fp32 -> bf16 -> fp32 round-trip on the SMEM scratchpad to
            match the chained reference's BF16 GMEM precision.
        swiglu_disable_compute: Diagnostic only. When True, the
            cooperative SwiGLU+quant body is skipped while keeping the
            EPI structure intact. Output is invalid; do not use in
            production.
        swiglu_enable_trace: When True, the kernel records per-tile
            timestamps into `trace_buf`. DCEs to a no-op when False.
        TraceBufT: Trait impl for the per-CTA timestamp buffer.
        swiglu_use_inplace: When True, the fused epilogue uses the
            in-place register path (no SMEM scratch) on decode shapes.
            Default False keeps the cooperative path.
        first_tile_scan: When True, every warp finds its CTA's first tile
            with a warp scan of the group slots; False keeps lane 0's walk.
        RowScalesT: Per-row output scales type. Defaults to the no-op
            `NullRowScales`.
        grid_scale: CTAs launched per SM, forwarded to the launcher.
    """
    # `grouped_matmul_block_scaled` feeds the weights into the kernel's A slot
    # when `AB_swapped`, so the config's per-operand dtypes have to follow the
    # tensors. Invisible until the two dtypes differ, which is W4A8.
    comptime a_type = b.dtype if AB_swapped else a.dtype
    comptime b_type = a.dtype if AB_swapped else b.dtype
    comptime c_type = c.dtype
    comptime sfa_dtype = a_scales.dtype
    comptime sfb_dtype = b_scales.dtype
    comptime umma_shape = (128 * cta_group, mma_bn, 32)

    # A one-stage accumulator pipeline -- every MMA_N above 128, where a second
    # stage would not fit TMEM -- makes the fused SwiGLU epilogue drain every
    # sub-stage into its own C scratch region before it releases the
    # accumulator, so the C-tile array has to hold the whole MMA_N extent at
    # once: MMA_N / sub-tile-width output stages, not the usual two. Only that
    # epilogue drains this way, so only it pays the shared memory.
    comptime drains_whole_tile = fuse_swiglu and mma_bn > 128
    comptime c_sub_tile_width = Int(
        _compute_output_tile_shape(c_type, umma_shape, cta_group, AB_swapped)[0]
    )
    comptime num_output_stages = (
        ceildiv(mma_bn, c_sub_tile_width) if drains_whole_tile else 2
    )

    comptime config = BlockScaledMatmulConfig[
        a_type, b_type, c_type, sfa_dtype, sfb_dtype, transpose_b
    ](
        scaling_kind=scaling_kind,
        cluster_shape=(cta_group, 1, 1),
        mma_shape=umma_shape,
        block_swizzle_size=8,
        cta_group=cta_group,
        AB_swapped=AB_swapped,
        k_group_size=k_group_size,
        num_pipeline_stages=num_pipeline_stages,
        num_accum_pipeline_stages=1 if mma_bn > 128 else 2,
        num_output_stages=num_output_stages,
        is_gmm=True,
        gemm_kind=GEMMKind.GMM,
    )

    # Gate the in-place register-only epilogue path: it wins on the
    # small-BN / decode regime (mma_bn <= 8) where the SMEM scratchpad
    # round-trip dominates, but loses on the prefill regime (mma_bn >=
    # 64) because the per-tile cross-lane shuffles cost more than the
    # cooperative loop's SMEM-amortized work pattern. The user-level
    # opt-in (`swiglu_use_inplace=True`) is honored only on shapes the
    # path is known to win on.
    comptime _swiglu_use_inplace = swiglu_use_inplace and (mma_bn <= 8)

    grouped_matmul_block_scaled[
        transpose_b=transpose_b,
        config=config,
        pdl_level=pdl_level,
        fuse_swiglu=fuse_swiglu,
        SwiGLUOutputT=SwiGLUOutputT,
        swiglu_match_bf16=swiglu_match_bf16,
        swiglu_disable_compute=swiglu_disable_compute,
        swiglu_enable_trace=swiglu_enable_trace,
        TraceBufT=TraceBufT,
        swiglu_use_inplace=_swiglu_use_inplace,
        first_tile_scan=first_tile_scan,
        RowScalesT=RowScalesT,
        grid_scale=grid_scale,
    ](
        c,
        a,
        a_offsets,
        a_scale_offsets,
        b,
        expert_ids,
        a_scales,
        b_scales,
        expert_scales,
        num_active_experts,
        ctx,
        swiglu_out,
        trace_buf,
        a_row_scales,
    )


def grouped_matmul_nvfp4_dispatch[
    transpose_b: Bool = True,
    override: Bool = False,
    AB_swapped: Bool = True,
    mma_bn: Int = 8,
    cta_group: Int = 1,
    num_pipeline_stages: Int = -1,
    pdl_level: PDLLevel = PDLLevel.ON,
    fuse_swiglu: Bool = False,
    SwiGLUOutputT: SwiGLUOutput = NullSwiGLUOutput[],
    swiglu_match_bf16: Bool = True,
    swiglu_disable_compute: Bool = False,
    swiglu_enable_trace: Bool = False,
    TraceBufT: TraceBuf = NullTrace,
    swiglu_use_inplace: Bool = False,
    RowScalesT: RowScales = NullRowScales,
](
    c: TileTensor,
    a: TileTensor,
    b: TileTensor,
    a_scales: TileTensor,
    b_scales: TileTensor,
    a_offsets: TileTensor,
    a_scale_offsets: TileTensor,
    expert_ids: TileTensor,
    expert_scales: TileTensor,
    num_active_experts: Int,
    estimated_total_m: Int,
    ctx: DeviceContext,
    swiglu_out: SwiGLUOutputT = NullSwiGLUOutput[](),
    trace_buf: TraceBufT = NullTrace(),
    a_row_scales: RowScalesT = NullRowScales(),
) raises:
    """Dispatch grouped NVFP4 matmul with shape-tuned configuration.

    When override=False (default, production), selects kernel parameters
    from the tuning table keyed on (N, K). The caller's
    AB_swapped/mma_bn/cta_group/num_pipeline_stages are ignored.

    When override=True (ablation/benchmarking), uses the caller's
    parameter values directly. num_pipeline_stages=-1 = auto-compute.

    Parameters:
        transpose_b: Whether B is transposed (must be True).
        override: If True, use caller's config params directly.
            If False, use tuning table.
        AB_swapped: A/B swap (only used when override=True).
        mma_bn: MMA tile N dimension (only used when override=True).
        cta_group: CTA group size (only used when override=True).
        num_pipeline_stages: Pipeline depth (only used when override=True).
            -1 = auto-compute.
        pdl_level: Programmatic dependent launch level.
        fuse_swiglu: When True, the kernel fuses SwiGLU + NVFP4 quant
            into the epilogue (caller pre-permutes W with σ).
        SwiGLUOutputT: Trait impl for the fused-output sink. Defaults to
            zero-sized `NullSwiGLUOutput` when `fuse_swiglu=False`.
        swiglu_match_bf16: When True, the SwiGLU+NVFP4 epilogue applies an
            fp32 -> bf16 -> fp32 round-trip on the SMEM scratchpad to match
            the chained reference's BF16 GMEM precision (byte-exact).
        swiglu_disable_compute: Diagnostic only. When True, the cooperative
            SwiGLU+quant body is skipped while keeping the EPI structure
            intact. Output is invalid; do not use in production.
        swiglu_enable_trace: When True, the kernel records per-tile
            timestamps into `trace_buf`. DCEs to a no-op when False.
        TraceBufT: Trait impl for the per-CTA timestamp buffer. Defaults to
            zero-sized `NullTrace` when `swiglu_enable_trace=False`.
        swiglu_use_inplace: When True, the fused SwiGLU+NVFP4 epilogue
            uses the in-place register-only path (no SMEM scratch).
            Default False keeps the original scatter+cooperative path.
        RowScalesT: Per-row output scales type. Defaults to the no-op
            `NullRowScales`.

    Args:
        c: Output tensor (total_tokens, N).
        a: Input A tensor (total_tokens, K//2 packed).
        b: Weight tensor B (num_experts, N, K//2 packed).
        a_scales: Scale factors for A (5D).
        b_scales: Scale factors for B (6D).
        a_offsets: Per-expert token offsets (num_active_experts + 1).
        a_scale_offsets: Per-expert scale offsets (num_active_experts).
        expert_ids: Active expert IDs (num_active_experts).
        expert_scales: Per-expert output scaling (num_experts).
        num_active_experts: Number of active experts.
        estimated_total_m: Estimated number of total non-padded tokens.
        ctx: Device context.
        swiglu_out: Sink carrier when `fuse_swiglu=True` (packed
            NVFP4 + E4M3 SF tile). `NullSwiGLUOutput()` otherwise.
        trace_buf: Per-CTA timestamp buffer when `swiglu_enable_trace=True`.
            `NullTrace()` otherwise.
        a_row_scales: Per-row output scales: output row `m` is scaled by
            `expert_scales[e] * a_row_scales[m]`, before SwiGLU when
            `fuse_swiglu`. `NullRowScales()` for none.
    """
    comptime if override:
        # Ablation/benchmarking: use caller's explicit parameters.
        comptime _stages = Optional[Int](
            num_pipeline_stages
        ) if num_pipeline_stages > 0 else Optional[Int](None)
        _launch_grouped_block_scaled[
            transpose_b,
            AB_swapped,
            mma_bn,
            cta_group,
            num_pipeline_stages=_stages,
            pdl_level=pdl_level,
            fuse_swiglu=fuse_swiglu,
            SwiGLUOutputT=SwiGLUOutputT,
            swiglu_match_bf16=swiglu_match_bf16,
            swiglu_disable_compute=swiglu_disable_compute,
            swiglu_enable_trace=swiglu_enable_trace,
            TraceBufT=TraceBufT,
            swiglu_use_inplace=swiglu_use_inplace,
            RowScalesT=RowScalesT,
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            a_scale_offsets,
            expert_ids,
            expert_scales,
            num_active_experts,
            ctx,
            swiglu_out,
            trace_buf,
            a_row_scales,
        )
    else:
        # Production: tuning table keyed on (N, K).
        comptime N = type_of(c).static_shape[1]
        comptime packed_K = type_of(a).static_shape[1]
        comptime K = packed_K * 2  # NVFP4: 2 values per byte

        # Nested forwarder: every regime threads the SAME 13 runtime args
        # and the SAME forwarding comptime params (pdl_level, fuse_swiglu,
        # the swiglu knobs, the trace knobs) to the launcher; only
        # (mma_bn, cta_group, stages) vary. Factoring the call here keeps
        # the regime selection below a one-liner per regime.
        @inline(.always)
        def _regime[
            mma_bn: Int,
            cta_group: Int,
            stages: Optional[Int],
            k_group: Int,
        ]() raises {imm}:
            _launch_grouped_block_scaled[
                transpose_b,
                True,
                mma_bn=mma_bn,
                cta_group=cta_group,
                num_pipeline_stages=stages,
                k_group_size=k_group,
                pdl_level=pdl_level,
                fuse_swiglu=fuse_swiglu,
                SwiGLUOutputT=SwiGLUOutputT,
                swiglu_match_bf16=swiglu_match_bf16,
                swiglu_disable_compute=swiglu_disable_compute,
                swiglu_enable_trace=swiglu_enable_trace,
                TraceBufT=TraceBufT,
                swiglu_use_inplace=swiglu_use_inplace,
                RowScalesT=RowScalesT,
            ](
                c,
                a,
                b,
                a_scales,
                b_scales,
                a_offsets,
                a_scale_offsets,
                expert_ids,
                expert_scales,
                num_active_experts,
                ctx,
                swiglu_out,
                trace_buf,
                a_row_scales,
            )

        # Kimi K2.5 TP=8 up-proj: (N=512, K=7168) has an unusually small N
        # dimension, so the global-ablation winner for both (mma_bn, cta_group)
        # and stages differs from the regime-default classifier. All three
        # regimes converge on cta_group=2, stages=6; only mma_bn changes with
        # decode vs prefill. This path goes straight to
        # `_launch_grouped_block_scaled` with an explicit stages=6, since
        # the two-way split it needs doesn't fit the three-regime rows
        # `_regime` iterates.
        @inline(.always)
        def _launch512[mma_bn: Int, cta_group: Int]() raises {imm}:
            _launch_grouped_block_scaled[
                transpose_b,
                True,
                mma_bn,
                cta_group,
                num_pipeline_stages=6,
                pdl_level=pdl_level,
                fuse_swiglu=fuse_swiglu,
                SwiGLUOutputT=SwiGLUOutputT,
                swiglu_match_bf16=swiglu_match_bf16,
                swiglu_disable_compute=swiglu_disable_compute,
                swiglu_enable_trace=swiglu_enable_trace,
                TraceBufT=TraceBufT,
                swiglu_use_inplace=swiglu_use_inplace,
                RowScalesT=RowScalesT,
            ](
                c,
                a,
                b,
                a_scales,
                b_scales,
                a_offsets,
                a_scale_offsets,
                expert_ids,
                expert_scales,
                num_active_experts,
                ctx,
                swiglu_out,
                trace_buf,
                a_row_scales,
            )

        comptime if N == 512 and K == 7168:
            if estimated_total_m <= num_active_experts * DECODE_AVG_M:
                _launch512[64, 2]()
            else:
                _launch512[128, 2]()
        else:
            # Three-regime classifier on avg_m = estimated_total_m /
            # num_active_experts, iterated as an ordered (upper-bound,
            # config) table. First-match-and-return reproduces the original
            # `if avg <= D / elif avg <= S / else` cascade exactly: the
            # decode row (upper=DECODE_AVG_M) wins first, else small-prefill
            # (upper=SMALL_PREFILL_AVG_M), else the unbounded large-prefill
            # row. The row's `upper_avg_m` doubles as the regime key into
            # `NVFP4_TUNED_STAGES`, so a new tuned shape is one table row
            # there and nothing here.
            #
            # The large-prefill row's N width is a rule on (N, K), whether the
            # epilogue is fused, and how full the shape's M tiles are; the
            # same helper is what the test pins.
            comptime large_stages = _tuned_stages[N, K, -1]()
            comptime large_k_group = _k_group[K, -1]()
            comptime regimes = [
                # (upper_avg_m, mma_bn, cta_group). The large-prefill row is
                # chosen by fill below, so it is not in this list.
                (DECODE_AVG_M, 8, 1),
                (SMALL_PREFILL_AVG_M, 64, 2),
            ]
            comptime for r in regimes:
                comptime _stages = _tuned_stages[N, K, r[0]]()
                if estimated_total_m <= num_active_experts * r[0]:
                    comptime if r[0] == DECODE_AVG_M:
                        if (
                            _decode_bn_for_tokens(
                                estimated_total_m, num_active_experts
                            )
                            == 16
                        ):
                            _regime[16, r[2], _stages, _k_group[K, r[0]]()]()
                            return
                    _regime[r[1], r[2], _stages, _k_group[K, r[0]]()]()
                    return
            # Large prefill. The outer guard is comptime so an illegal wide
            # instantiation is never compiled; the helper then picks by fill.
            comptime if _large_prefill_mma_bn[N, K, fuse_swiglu]() == 256:
                if (
                    _large_prefill_bn_for_tokens[N, K, fuse_swiglu](
                        estimated_total_m, num_active_experts
                    )
                    == 256
                ):
                    _regime[256, 2, large_stages, large_k_group]()
                else:
                    _regime[128, 2, large_stages, large_k_group]()
            else:
                _regime[128, 2, large_stages, large_k_group]()
            return


def grouped_matmul_mxfp8_dispatch[
    transpose_b: Bool = True,
    override: Bool = False,
    AB_swapped: Bool = True,
    mma_bn: Int = 8,
    cta_group: Int = 1,
    num_pipeline_stages: Int = -1,
    k_group_size: Int = 1,
    grid_scale: Int = 1,
    pdl_level: PDLLevel = PDLLevel.ON,
    fuse_swiglu: Bool = False,
    SwiGLUOutputT: SwiGLUOutput = NullSwiGLUOutput[
        MXFP8_SF_DTYPE, MXFP8_SF_VECTOR_SIZE
    ],
    swiglu_match_bf16: Bool = True,
    swiglu_disable_compute: Bool = False,
    swiglu_enable_trace: Bool = False,
    TraceBufT: TraceBuf = NullTrace,
    swiglu_use_inplace: Bool = False,
](
    c: TileTensor,
    a: TileTensor,
    b: TileTensor,
    a_scales: TileTensor,
    b_scales: TileTensor,
    a_offsets: TileTensor,
    a_scale_offsets: TileTensor,
    expert_ids: TileTensor,
    expert_scales: TileTensor,
    num_active_experts: Int,
    estimated_total_m: Int,
    ctx: DeviceContext,
    swiglu_out: SwiGLUOutputT = NullSwiGLUOutput[](),
    trace_buf: TraceBufT = NullTrace(),
) raises:
    """Dispatch grouped MXFP8 matmul with regime-classified configs.

    Mirror of `grouped_matmul_nvfp4_dispatch` for MXFP8 (E4M3 elements,
    E8M0 per-32-element scales). Hands off to the `KIND_MXF8F6F4`
    launcher with `AB_swapped=True` and the same avg-tokens-per-expert
    regime split as NVFP4:

        decode (avg_m <= 8):         mma_bn=8,   cta_group=1
        small prefill (avg_m <= 64): mma_bn=64,  cta_group=2
        large prefill:               mma_bn=128, cta_group=2

    The non-fused (BF16-output) and fused paths classify identically,
    except that the decode row of two shapes (hidden 6144, moe_dim 2048
    experts) takes mma_bn=32; tile choice does not change the matmul
    output, which the fused dispatch test checks byte for byte. Pipeline
    stages come from the stage budget except where a measured (N, K) row
    pins them. The decode k grouping is the `W4A8_DECODE_K_GROUPS` row for W4A8
    operands without the fused epilogue, two for the hidden 6144 rows, and
    otherwise `MXFP8_DECODE_K_GROUPS`. Note: the dtype-routing dispatch
    `grouped_matmul_block_scaled_sm100_dispatch` sends all W4A8 here, and
    MXFP8 only at one decode shape (N=6144, K=2048); Inkling 2's expert
    shapes take `_inkling2_mxfp8_dispatch`, and every other MXFP8 shape
    launches plain with `AB_swapped=False, mma_bn=128, cta_group=1`.

    When `fuse_swiglu=True`, the kernel emits packed MXFP8 plus a 5D
    E8M0 scale tile in place of the BF16 C store. Caller must
    pre-permute `W` on the N axis with `sigma(2i)=i, sigma(2i+1)=H+i`
    (same permutation pattern as the NVFP4 fused path).

    Parameters:
        transpose_b: Whether B is transposed (must be True).
        override: If True, use the caller's `AB_swapped`/`mma_bn`/
            `cta_group`/`num_pipeline_stages`/`k_group_size` directly
            (ablation and benchmarking).
            If False (production), select from the tuning table keyed on
            (N, K, avg tokens per expert) and ignore them.
        AB_swapped: A/B swap (only used when override=True).
        mma_bn: MMA tile N dimension (only used when override=True).
        cta_group: CTA group size (only used when override=True).
        num_pipeline_stages: Pipeline depth (only used when
            override=True). Any value <= 0 keeps the stage budget's own
            pick, the same sentinel the tuning rows use.
        k_group_size: K-tiles per pipeline stage (only used when
            override=True).
        grid_scale: CTAs launched per SM (only used when override=True;
            every tuning row launches one).
        pdl_level: Programmatic dependent launch level.
        fuse_swiglu: When True, the kernel fuses SwiGLU + MXFP8 quant
            into the epilogue.
        SwiGLUOutputT: Trait impl for the fused-output sink. Defaults
            to the MXFP8-flavored `NullSwiGLUOutput` so the kernel ABI
            is byte-identical to the non-fused MXFP8 path when off.
        swiglu_match_bf16: When True, the SwiGLU+MXFP8 epilogue rounds
            through bf16 to match the chained reference's precision.
        swiglu_disable_compute: Diagnostic only.
        swiglu_enable_trace: When True, records per-tile timestamps.
        TraceBufT: Trait impl for the per-CTA timestamp buffer.
        swiglu_use_inplace: When True, the fused epilogue takes the
            in-place register path on the decode regime (honored only
            where mma_bn <= 8, same gating as NVFP4).

    Args:
        c: Output tensor (total_tokens, N).
        a: Input A tensor (total_tokens, K). MXFP8 (one fp8 per byte).
        b: Weight tensor B (num_experts, N, K). MXFP8.
        a_scales: Scale factors for A (5D, E8M0).
        b_scales: Scale factors for B (6D, E8M0).
        a_offsets: Per-expert token offsets (num_active_experts + 1).
        a_scale_offsets: Per-expert scale offsets (num_active_experts).
        expert_ids: Active expert IDs (num_active_experts).
        expert_scales: Per-expert output scaling (num_experts).
        num_active_experts: Number of active experts.
        estimated_total_m: Estimated number of total non-padded tokens.
        ctx: Device context.
        swiglu_out: Sink carrier when `fuse_swiglu=True`. `NullSwiGLUOutput
            [MXFP8_SF_DTYPE, MXFP8_SF_VECTOR_SIZE]()` otherwise.
        trace_buf: Per-CTA timestamp buffer when trace is on.
    """
    # Per-(N, K) decode pipeline-stage override. The stage auto-maximizer
    # picks 12 stages for the (mma_bn=8, cta_group=1) decode tile, but the
    # (N=6144, K=6144/3072) MXFP8 thin-decode shapes run ~5-7% faster at 6
    # (better weight-TMA cadence; numerically identical -- stages is pipeline
    # depth only). Scoped per-(N, K) so only the measured shapes change and
    # all others keep auto; decode regime only (the prefill rows below keep
    # the classifier's pick); non-fused only, matching what was measured
    # (the hidden 6144, moe_dim 2048 rows below set their own).
    # Measured on B200 for an MXFP8 MoE thin-decode workload (EP8), stages=6
    # vs auto across M in {1, 8, 16, 32}:
    #   gate_up N=6144 K=6144: -5.3% (M16: 110.6 -> 104.7 us)
    #   down    N=6144 K=3072: -7.3% (M16:  59.8 ->  55.4 us)
    comptime _decode_N = type_of(c).static_shape[1]
    comptime _decode_K = type_of(a).static_shape[1]
    # Routed experts of hidden 6144, moe_dim 2048 (the fused gate/up, N 4096
    # K 6144, and the down, N 6144 K 2048) take a 32-token tile, 8 k-tiles
    # deep, two a stage: it reads an expert's weights once for up to 32 rows,
    # where the 8-token tile re-reads them when routing piles tokens on few
    # experts.
    comptime _h6144_moe2048 = not is_w4a8_operand_pair[a.dtype, b.dtype]() and (
        (fuse_swiglu and _decode_N == 4096 and _decode_K == 6144)
        or (not fuse_swiglu and _decode_N == 6144 and _decode_K == 2048)
    )
    comptime _decode_bn = 32 if _h6144_moe2048 else 8
    comptime _decode_stages = 6 if (
        not fuse_swiglu
        and _decode_N == 6144
        and (_decode_K == 6144 or _decode_K == 3072)
    ) else (8 if _h6144_moe2048 else -1)
    comptime _w4a8_decode_kg = _w4a8_decode_k_group[
        _decode_N, _decode_K, fuse_swiglu
    ]() if is_w4a8_operand_pair[a.dtype, b.dtype]() else (
        2 if _h6144_moe2048 else 1
    )
    comptime _decode_kg = _w4a8_decode_kg if _w4a8_decode_kg > 1 else (
        _decode_k_group[_decode_N, _decode_K]()
    )
    # The config rounds the depth down to a multiple of the grouping, so a
    # shape with both a pinned depth and a grouping would silently lose stages.
    comptime assert (
        _decode_stages <= 0 or _decode_stages % _decode_kg == 0
    ), "a pinned decode depth must be a multiple of the decode k grouping"

    # Large-prefill k-tiles per pipeline stage for DeepSeek-V4.1's W4A8
    # experts (E2M1 weights, MXFP8 tokens). Two k-tiles a stage halve the
    # stage barriers and scale handoffs of the auto-staged loop; the output
    # is bit-identical. B200, 96 experts, mma_bn 128, cta_group 2, two
    # remote runs, lognormal routing around 457 rows an expert:
    #   gate_up N=4608 K=5120: 1.064 -> 0.895 ms, 1.004 -> 0.946 ms
    #   down    N=5120 K=2304: 0.570 -> 0.454 ms, 0.507 -> 0.483 ms
    # and 5-16% at 500 and 1,000 uniform rows an expert. A 256-token tile
    # is faster still on the plain GEMM but the fused SwiGLU epilogue does
    # not build at mma_bn 256.
    comptime _b_N = type_of(b).static_shape[1]
    comptime _prefill_k_group = 2 if (
        is_w4a8_operand_pair[a.dtype, b.dtype]()
        and (
            (_b_N == 4608 and _decode_K == 5120)
            or (_b_N == 5120 and _decode_K == 2304)
        )
    ) else 1

    # Nested forwarder: the MXFP8 regimes differ in (mma_bn, cta_group) and
    # -- decode only -- pipeline stages, plus per-shape k-group; AB_swapped,
    # scaling_kind, and all the other forwarding comptime params + the 13
    # runtime args are identical.
    # Factor the call here and select via the same ordered (upper-bound,
    # config) table as the NVFP4 path. Stages travel per-row as an Int with
    # -1 = auto (the classifier's pick), mirroring the NVFP4 table sentinel.
    # One forwarder for both paths: only (AB_swapped, mma_bn, cta_group,
    # stages, k_group, grid) differ between the caller's override and a
    # tuning row, so every other forwarding parameter and the 13 runtime
    # arguments appear once.
    @inline(.always)
    def _go[
        mma_bn: Int,
        cta_group: Int,
        stages: Optional[Int],
        k_group: Int,
        grid: Int,
        ab_swapped: Bool,
        scan: Bool = False,
    ]() raises {imm}:
        _launch_grouped_block_scaled[
            transpose_b,
            AB_swapped=ab_swapped,
            mma_bn=mma_bn,
            cta_group=cta_group,
            num_pipeline_stages=stages,
            k_group_size=k_group,
            grid_scale=grid,
            first_tile_scan=scan,
            scaling_kind=UMMAKind.KIND_MXF8F6F4,
            pdl_level=pdl_level,
            fuse_swiglu=fuse_swiglu,
            SwiGLUOutputT=SwiGLUOutputT,
            swiglu_match_bf16=swiglu_match_bf16,
            swiglu_disable_compute=swiglu_disable_compute,
            swiglu_enable_trace=swiglu_enable_trace,
            TraceBufT=TraceBufT,
            swiglu_use_inplace=swiglu_use_inplace,
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            a_scale_offsets,
            expert_ids,
            expert_scales,
            num_active_experts,
            ctx,
            swiglu_out,
            trace_buf,
        )

    comptime if override:
        comptime _override_stages = Optional[Int](
            num_pipeline_stages
        ) if num_pipeline_stages > 0 else Optional[Int](None)
        _go[
            mma_bn,
            cta_group,
            _override_stages,
            k_group_size,
            grid_scale,
            AB_swapped,
        ]()
        return

    # (upper_avg_m, mma_bn, cta_group, stages_int, k_group). upper_avg_m < 0
    # = unbounded (large prefill). Only the decode row carries a stage
    # override; prefill rows use -1 (= auto). The decode and large-prefill
    # rows carry shape-scoped k-group overrides; all others use 1.
    # First-match-and-return reproduces the original decode / small-prefill /
    # large-prefill cascade exactly.
    comptime regimes = [
        (DECODE_AVG_M, _decode_bn, 1, _decode_stages, _decode_kg),
        (SMALL_PREFILL_AVG_M, 64, 2, -1, 1),
        (-1, 128, 2, -1, _prefill_k_group),
    ]
    comptime for r in regimes:
        comptime _s = Optional[Int](r[3]) if r[3] >= 0 else Optional[Int](None)
        if r[0] < 0 or estimated_total_m <= num_active_experts * r[0]:
            # Decode calls with fewer routed rows than groups list mostly
            # empty slots (DeepSeek-V4-Flash at TP2 passes all 128 local
            # experts for 6 rows a token), which is exactly when lane 0's
            # walk over the slots is long: those take the warp-scan
            # instantiation. With rows >= groups the walk is short and the
            # scan instantiation's extra code costs ~1% per call, so they
            # keep the walk. One extra decode instantiation per shape.
            comptime if r[0] == DECODE_AVG_M:
                if estimated_total_m < num_active_experts:
                    _go[r[1], r[2], _s, r[4], 1, True, scan=True]()
                    return
            _go[r[1], r[2], _s, r[4], 1, True]()
            return


comptime INKLING2_MXFP8_NARROW_AVG_M = 128
"""Largest `estimated_total_m / num_active_experts` at which Inkling 2's MXFP8
experts take the 32-token tile. Inkling 2 estimates every routed slot (tokens
times top-8) over its 48 local experts, which is 8x the rows a device gets, so
this is 16 rows per expert. Above it the 128-token tile wins: at 32 rows per
expert gate/up takes 175 us on the 32-token tile and 167 us on the 128-token
one, and down 86 and 83 us; at 15 rows down takes 81 and 83 us."""

comptime INKLING2_MXFP8_WIDE_AVG_M = 1024
"""Largest `estimated_total_m / num_active_experts` at which Inkling 2's MXFP8
experts take the 128-token tile: 128 rows per expert, as above. Past it most
experts span two 128-row tiles and the 256-token tile reads their weights
once: at 154 rows per expert gate/up takes 223 us on the 128-token tile and
202 us on the 256-token one, and down 117 and 115 us; at 124-126 the
128-token tile still wins, 185 to 204 us for gate/up and 96 to 113 for
down."""

comptime INKLING2_MXFP8_DOWN_WIDE_MAX_AVG_M = 2048
"""Largest `estimated_total_m / num_active_experts` at which Inkling 2's down
projection (K 2304) takes the 256-token tile: 256 rows per expert. Past it
most experts need a mostly empty second 256-row tile and the 128-token tile
wins: at 257 rows per expert down takes 137 us on the 128-token tile and 154
us on the 256-token one, at 386 rows 183 and 199 us. Gate/up stays within 3%
either way (266 and 273 us at 257 rows, 355 and 358 at 386), so it keeps the
256-token tile."""


def _is_inkling2_mxfp8_expert[N: Int, K: Int]() -> Bool:
    """Returns whether (N, K) is one of Inkling 2's MXFP8 expert matmuls.

    Parameters:
        N: Output N dimension.
        K: Reduction dimension (unpacked element count).

    Returns:
        True for the gate/up (N 4608, K 4608) and down (N 4608, K 2304)
        projections of hidden 4608, expert intermediate 2304.
    """
    return N == 4608 and (K == 4608 or K == 2304)


def _inkling2_mxfp8_dispatch[
    transpose_b: Bool,
    pdl_level: PDLLevel,
](
    c: TileTensor,
    a: TileTensor,
    b: TileTensor,
    a_scales: TileTensor,
    b_scales: TileTensor,
    a_offsets: TileTensor,
    a_scale_offsets: TileTensor,
    expert_ids: TileTensor,
    expert_scales: TileTensor,
    num_active_experts: Int,
    estimated_total_m: Int,
    ctx: DeviceContext,
) raises:
    """Launches Inkling 2's MXFP8 expert matmuls with B200-measured tiles.

    The plain MXFP8 launch puts tokens on a 128-row M tile, so at decode each
    tile streams a mostly empty activation tile: 51-85% of the HBM read
    ceiling. Swapped tiles sized to the rows per expert reach 92-96% at
    decode and 68-74% at 7k-token prefill. Outputs are bit-identical across
    tiles.

    Parameters:
        transpose_b: Whether B is transposed (must be True).
        pdl_level: Programmatic dependent launch level.

    Args:
        c: Output tensor (total_tokens, N).
        a: Input A tensor (total_tokens, K), E4M3.
        b: Weight tensor B (num_experts, N, K), E4M3.
        a_scales: Scale factors for A (5D, E8M0).
        b_scales: Scale factors for B (6D, E8M0).
        a_offsets: Per-expert token offsets (num_active_experts + 1).
        a_scale_offsets: Per-expert scale offsets (num_active_experts).
        expert_ids: Active expert IDs (num_active_experts).
        expert_scales: Per-expert output scaling (num_experts).
        num_active_experts: Number of active experts.
        estimated_total_m: Estimated number of total non-padded tokens.
        ctx: Device context.
    """

    # No warp-scan first tile, even below one slot a group: with
    # `moe_create_indices` putting the groups with rows first, it measured
    # no faster at 1-5 tokens (within 1 us of 8-26 us, B200).
    @inline(.always)
    def _go[
        mma_bn: Int, cta_group: Int, stages: Int, k_group: Int
    ]() raises {imm}:
        grouped_matmul_mxfp8_dispatch[
            transpose_b,
            override=True,
            AB_swapped=True,
            mma_bn=mma_bn,
            cta_group=cta_group,
            num_pipeline_stages=stages,
            k_group_size=k_group,
            pdl_level=pdl_level,
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            a_scale_offsets,
            expert_ids,
            expert_scales,
            num_active_experts,
            estimated_total_m,
            ctx,
        )

    comptime is_down = type_of(a).static_shape[1] == 2304
    if estimated_total_m <= num_active_experts * INKLING2_MXFP8_NARROW_AVG_M:
        _go[32, 1, 8, 2]()
    elif (
        estimated_total_m <= num_active_experts * INKLING2_MXFP8_WIDE_AVG_M
        or (
            is_down
            and estimated_total_m
            > num_active_experts * INKLING2_MXFP8_DOWN_WIDE_MAX_AVG_M
        )
    ):
        _go[128, 2, -1, 2]()
    else:
        _go[256, 2, -1, 1]()


def grouped_matmul_block_scaled_sm100_dispatch[
    transpose_b: Bool = True,
    pdl_level: PDLLevel = PDLLevel.ON,
    RowScalesT: RowScales = NullRowScales,
](
    c: TileTensor,
    a: TileTensor,
    b: TileTensor,
    a_scales: TileTensor,
    b_scales: TileTensor,
    a_offsets: TileTensor,
    a_scale_offsets: TileTensor,
    expert_ids: TileTensor,
    expert_scales: TileTensor,
    num_active_experts: Int,
    estimated_total_m: Int,
    ctx: DeviceContext,
    a_row_scales: RowScalesT = NullRowScales(),
) raises:
    """Dispatch grouped block-scaled matmul based on input dtypes.

    Routes NVFP4 to shape-tuned decode/prefill dispatch, and MXFP4/MXFP8
    to a common launcher with default configs, except MXFP8 at one decode
    shape, which takes the MXFP8 regime table, and Inkling 2's MXFP8 expert
    shapes, which take their own measured tiles.

    Parameters:
        transpose_b: Whether B is transposed (must be True).
        pdl_level: Programmatic dependent launch level.
        RowScalesT: Per-row output scales type. Defaults to the no-op
            `NullRowScales`; only NVFP4 supports others.

    Args:
        c: Output tensor (total_tokens, N).
        a: Input A tensor (total_tokens, K//2 packed).
        b: Weight tensor B (num_experts, N, K//2 packed).
        a_scales: Scale factors for A (5D).
        b_scales: Scale factors for B (6D).
        a_offsets: Per-expert token offsets (num_active_experts + 1).
        a_scale_offsets: Per-expert scale offsets (num_active_experts).
        expert_ids: Active expert IDs (num_active_experts).
        expert_scales: Per-expert output scaling (num_experts).
        num_active_experts: Number of active experts.
        estimated_total_m: Estimated number of total non-padded tokens.
        ctx: Device context.
        a_row_scales: Per-row output scales, one per `a` row (NVFP4 only).
    """
    comptime scaling_kind = block_scaled_umma_kind[
        a.dtype, b.dtype, a_scales.dtype
    ]()
    comptime assert not RowScalesT.Enabled or (
        scaling_kind == UMMAKind.KIND_MXF4NVF4
        and not is_w4a8_operand_pair[a.dtype, b.dtype]()
    ), "per-row input scales are only supported for NVFP4"

    # W4A8 lands in shared memory with the same byte geometry as MXFP8 -- the
    # FP4 TMA copy pads the weights on the way in -- so it takes the same
    # regime-tuned launcher.
    comptime if is_w4a8_operand_pair[a.dtype, b.dtype]():
        grouped_matmul_mxfp8_dispatch[transpose_b, pdl_level=pdl_level](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            a_scale_offsets,
            expert_ids,
            expert_scales,
            num_active_experts,
            estimated_total_m,
            ctx,
        )
    elif scaling_kind == UMMAKind.KIND_MXF4NVF4:
        grouped_matmul_nvfp4_dispatch[
            transpose_b, pdl_level=pdl_level, RowScalesT=RowScalesT
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            a_scale_offsets,
            expert_ids,
            expert_scales,
            num_active_experts,
            estimated_total_m,
            ctx,
            a_row_scales=a_row_scales,
        )
    elif scaling_kind == UMMAKind.KIND_MXF4:
        _launch_grouped_block_scaled[
            transpose_b,
            AB_swapped=False,
            mma_bn=128,
            cta_group=1,
            scaling_kind=UMMAKind.KIND_MXF4,
            pdl_level=pdl_level,
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            a_scale_offsets,
            expert_ids,
            expert_scales,
            num_active_experts,
            ctx,
        )
    elif scaling_kind == UMMAKind.KIND_MXF8F6F4:
        comptime if _is_inkling2_mxfp8_expert[
            type_of(c).static_shape[1], type_of(a).static_shape[1]
        ]():
            _inkling2_mxfp8_dispatch[transpose_b, pdl_level](
                c,
                a,
                b,
                a_scales,
                b_scales,
                a_offsets,
                a_scale_offsets,
                expert_ids,
                expert_scales,
                num_active_experts,
                estimated_total_m,
                ctx,
            )
            return
        # Hy4's routed-expert down projection at decode takes the MXFP8
        # regime table's tuned decode row; prefill keeps the 128-token tile.
        comptime if (
            type_of(c).static_shape[1] == 6144
            and type_of(a).static_shape[1] == 2048
        ):
            if estimated_total_m <= num_active_experts * DECODE_AVG_M:
                grouped_matmul_mxfp8_dispatch[transpose_b, pdl_level=pdl_level](
                    c,
                    a,
                    b,
                    a_scales,
                    b_scales,
                    a_offsets,
                    a_scale_offsets,
                    expert_ids,
                    expert_scales,
                    num_active_experts,
                    estimated_total_m,
                    ctx,
                )
                return
        _launch_grouped_block_scaled[
            transpose_b,
            AB_swapped=False,
            mma_bn=128,
            cta_group=1,
            scaling_kind=UMMAKind.KIND_MXF8F6F4,
            pdl_level=pdl_level,
        ](
            c,
            a,
            b,
            a_scales,
            b_scales,
            a_offsets,
            a_scale_offsets,
            expert_ids,
            expert_scales,
            num_active_experts,
            ctx,
        )
