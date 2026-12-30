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
"""VTCM-budget matmul tile-sizing.

`MatmulParams` (the `(MC, KC, NC)` triple) plus `get_matmul_params_generic`,
which picks the tiling for the `MATMUL_GENERIC_KIND` k-loop (the sole production
matmul backend).
"""

from std.math import ceildiv


from ..utils import DRAGONFLY_NUM_CORES
from .matmul_smem_alloc import (
    GENERIC_VTCM_SLACK,
    GENERIC_VTCM_TOTAL,
    generic_batch_size,
)


# `get_matmul_params_packed` takes the generic picker's AI100 buffer caps and
# MC target, multiplied on a target with more VTCM, so its taller A tiles read
# each B tile from DDR fewer times.
comptime _TILE_CAP_SCALE: Int = max(GENERIC_VTCM_TOTAL // (8 * 1024 * 1024), 1)
# The MC target of `get_matmul_params_generic`.
comptime _BASE_MC_TARGET: Int = 512
# The tallest A tile the packed picker aims for: 512 rows on AI100, 1024 on
# AI200.
comptime PACKED_MC_TARGET: Int = _TILE_CAP_SCALE * _BASE_MC_TARGET
# The largest packed B tile the packed picker takes. One tile then stays
# within 1 MiB, the B buffer cap on AI100.
comptime PACKED_KC_MAX: Int = 2048
comptime PACKED_NC_MAX: Int = 256


def packed_kc_ok(kc: Int) -> Bool:
    """Returns whether a packed B tile's K extent is one the matmul reads.

    Args:
        kc: The K extent of one packed B tile.

    Returns:
        True when `kc` is a positive multiple of 32, at most `PACKED_KC_MAX`.
    """
    return kc > 0 and kc % 32 == 0 and kc <= PACKED_KC_MAX


def packed_nc_ok(nc: Int) -> Bool:
    """Returns whether a packed B tile's N extent is one the matmul reads.

    Args:
        nc: The N extent of one packed B tile.

    Returns:
        True when `nc` is a positive multiple of 32, at most `PACKED_NC_MAX`.
    """
    return nc > 0 and nc % 32 == 0 and nc <= PACKED_NC_MAX


@always_inline
def _even_m_tiles(M_pad: Int, MC: Int) -> Int:
    """Returns an MC that splits `M_pad` into as many M tiles as `MC` does,
    of near-equal height.

    The kernel deals output tiles to the cores by count. Above
    `_BASE_MC_TARGET` (512) rows a tile's HMX work, not its B load, sets its
    time, so a short last M tile leaves the cores unevenly loaded. Tiles no
    taller than that keep their height.

    Args:
        M_pad: The row count, padded to a multiple of 32.
        MC: The M tile height the caps and the budget allow.

    Returns:
        The M tile height, at most `MC`.
    """
    comptime HMX_M: Int = 32
    var num_m_tiles = ceildiv(M_pad, MC)
    if MC <= _BASE_MC_TARGET or num_m_tiles == 1:
        return MC
    return ceildiv(ceildiv(M_pad, num_m_tiles), HMX_M) * HMX_M


@always_inline
def _balanced_m_tiles(M_pad: Int, N_pad: Int, MC: Int, NC: Int) -> Int:
    """Returns `_even_m_tiles(M_pad, MC)`, or `_BASE_MC_TARGET` when tiles
    of that height load the busiest core with fewer rows.

    The cores share the output tiles by count, so a taller tile can
    leave too few tiles to share evenly. Its fewer reads of B pay for at most
    2% more rows on the busiest core.

    Args:
        M_pad: The row count, padded to a multiple of 32.
        N_pad: The column count, padded to a multiple of 32.
        MC: The M tile height the caps and the budget allow.
        NC: The N tile width.

    Returns:
        The M tile height, at most `MC`.
    """
    var mc = _even_m_tiles(M_pad, MC)
    if mc <= _BASE_MC_TARGET:
        return mc
    var num_n_tiles = ceildiv(N_pad, NC)
    var tall = (
        ceildiv(ceildiv(M_pad, mc) * num_n_tiles, DRAGONFLY_NUM_CORES) * mc
    )
    var short = (
        ceildiv(
            ceildiv(M_pad, _BASE_MC_TARGET) * num_n_tiles, DRAGONFLY_NUM_CORES
        )
        * _BASE_MC_TARGET
    )
    return mc if tall * 50 <= short * 51 else _BASE_MC_TARGET


@fieldwise_init
struct MatmulParams(RegisterPassable):
    var MC: Int
    var KC: Int
    var NC: Int


def get_matmul_params_generic[
    in_type: DType,
    mxfp6_fixed_grid: Bool = False,
](M_pad: Int, N_pad: Int, K_pad: Int) -> MatmulParams:
    """Picks (MC, KC, NC) for the generic (MATMUL_GENERIC_KIND) k-loop.

    The generic-batch
    kernel stages A as raw + crouton (no ring — A is croutonized once per k-slice
    then read-only for the tile sweep), B in a DEPTH-4 tile-axis ring + crouton
    (Bc_raw0..3 + Bc_crouton = 5 B), and C as a shared landing pad plus
    `batch_size` per-tile accumulators. The tile shape is chosen at its
    batch_size==1 residency

        4·MC·KC + 10·KC·NC + 4·MC·NC   ≤ VTCM_TOTAL - VTCM_SLACK   (bytes)

    which needs its own derivation. `generic_batch_size` (in matmul_smem_alloc)
    then solves for the largest batch_size that fits the remaining budget at the
    returned (MC, KC, NC). Per-buffer caps (deliberate, see `MatmulGenericVtcm`):
    each A/B buffer ≤ 1 MiB, each C buffer ≤ 2 MiB. KC is HARD-CAPPED at 2048 so
    a single K-tile never exceeds 2048 elements, keeping KC — and therefore MC·KC
    and KC·NC — modest, with MC ≤ 512 and NC ≤ 256.

    Search: NC and MC target moderate tile sizes (NC_TARGET=256, MC_TARGET=512
    — empirically-good targets), NOT the raw
    per-buffer ceiling. Maxing NC to N_pad cascades badly: shrinking NC for the
    budget RAISES the KC cap (AB_CAP/NC), which then re-violates MC*KC — so a
    large-N shape collapses to NC=32. NC_FLOOR=64 stops that cascade.
      1. NC: largest pow2 multiple of HMX_N=32 ≤ min(N_pad, NC_TARGET),
         shrunk only if a whole-K staging buffer (K_pad·NC·2) exceeds AB_CAP.
      2. KC: prefer a SINGLE K-tile (KC = K_pad, num_k=1) when K_pad ≤
         KC_HARD_CAP=2048 and the whole-K buffer fits AB_CAP; otherwise cap KC at
         min(AB_CAP/(NC_FLOOR·2), KC_HARD_CAP, K_pad) rounded down to a multiple
         of HMX_K=32 that divides K_pad evenly (no K-tail), then regrow NC. num_k
         = K_pad // KC falls out of the hard cap, it is NOT targeted.
         MC-PINNING (large-M only): when M_pad ≥ 2·MC_TARGET (≥ 2 full
         MC_TARGET-row tiles), KC is additionally capped at AB_CAP/(MC_TARGET·2)
         = 1024 — this lets step 3's MC reach MC_TARGET (MC*KC*2 ≤ AB_CAP) rather
         than being forced to 256 by a maxed KC, HALVING num_m_tiles (and the
         redundant cross-m-row B-croutonize + DDR read-back) toward the
         M-partition backend's floor. num_k roughly doubles in exchange, so the
         gate is 2·MC_TARGET (not MC_TARGET): the trade only pays when the new
         num_m_tiles ≥ 2 — at M_pad=MC_TARGET (new num_m_tiles==1) the doubled
         HMX-dispatch cost outweighs the saved single B pass for high-K/low-N
         shapes (measured). Smaller-M shapes keep the KC-first order unchanged.
      3. MC: largest pow2 multiple of HMX_M=32 with MC*KC*2 ≤ 1 MiB, capped by
         min(M_pad, MC_TARGET). With the large-M KC cap from step 2 this reaches
         MC_TARGET=512 for the real large-M weight shapes.
      4. Shrink MC → KC (re-enforcing KC | K_pad) by halves until every
         per-buffer cap holds AND the real working set fits VTCM_TOTAL-SLACK.
         NC is not shrunk here (see the cascade above); with NC≤256 and
         MC≤512 the worst case is well under budget, so MC/KC shrink suffices.
      5. Budget-aware single-M-tile grow: if M_pad fits the tile-size envelope
         (mc_single = smallest HMX_M multiple ≥ M_pad ≤ MC_TARGET, i.e. minimal
         padding — num_m_tiles==1, dropping redundant per-m-row B-croutonize
         passes) WITHOUT shrinking NC below step-1's value — checked against the
         real VTCM budget only, using the num_k-aware ring-depth footprint
         (num_k==1 needs one raw lane per operand, not depth-4) — adopt it; else
         keep steps 1-4 verbatim. Two guards keep this zero-regression: never
         grow past MC_TARGET (a larger single tile's A-croutonize + dispatch cost
         outweighs the dropped B pass when few n-tiles land per NSP), and never
         shrink NC (a narrower NC costs more HMX dispatch efficiency than the
         single-tile B reuse buys).

    `KC | K_pad` keeps `num_k_tiles = K_pad // KC` exact — no K-tail anywhere in
    the k-loop. M/N tails are handled by per-tile bounds clamping in the k-loop,
    matching every existing backend.

    `mxfp6_fixed_grid=True` (set by every caller that dispatches
    `_dma_b[..., b_mxfp6_fixed_grid=True]` — `matmul.mxfp6`'s point-wise op
    and grouped-matmul's `b_form="mxfp6"` and `b_form="mxfp4"`) additionally
    requires every K-tile start `pc*KC` to land on a `CHUNK_K` (128-element)
    MXFP6 chunk boundary, the fixed-grid decode's own precondition (see
    `_dma_b` in `matmul_universal_impl.mojo`). The constraint — and therefore
    this parameter — is width-independent: the MXFP4 fixed grid
    (`b_form="mxfp4"`) chunks the same 128-K spans, so its callers set this
    same flag. Step 2's multi-tile KC search rounds to
    `CHUNK_K` instead of `HMX_K` and only accepts a `CHUNK_K`-multiple divisor
    of K_pad; when K_pad's `≤2048` divisor lattice has no such candidate at
    all (e.g. K_pad=2112 — not itself a multiple of 128, and none of its
    32-multiple divisors ≤2048 are either), it falls back to a single K-tile
    spanning the whole of K_pad instead of respecting `KC_HARD_CAP` — `pc` is
    then always 0, trivially chunk-aligned. Step 4's KC-shrink loop mirrors
    this (steps by `CHUNK_K`, never re-shrinks the unaligned-fallback's pinned
    KC=K_pad, since any smaller value would reintroduce the same
    misalignment).
    """
    comptime HMX_M: Int = 32
    comptime HMX_K: Int = 32
    comptime HMX_N: Int = 32
    comptime AB_CAP: Int = 1024 * 1024  # per A/B ping-pong buffer (bytes)
    comptime C_CAP: Int = 2 * 1024 * 1024  # per C buffer (bytes)
    comptime NC_TARGET: Int = 256
    comptime NC_FLOOR: Int = 64  # any lower and the AB_CAP shrink cascades to NC=32
    comptime MC_TARGET: Int = 512
    comptime KC_HARD_CAP: Int = 2048  # a single K-tile may not exceed this
    # MXFP6 fixed-grid chunk size (`qaic.mxfp6.MXFP6_NUM_ELEMENTS_PER_CHUNK`
    # (4096) // `MXFP6_BLOCK_SIZE` (32) — see `_dma_b`'s CHUNK_K). Only
    # meaningful when mxfp6_fixed_grid=True.
    comptime CHUNK_K: Int = 128
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK

    # Target NC = largest pow2 multiple of HMX_N ≤ min(N_pad, NC_TARGET).
    var nc_target = HMX_N
    while nc_target * 2 <= min(N_pad, NC_TARGET):
        nc_target *= 2

    # Shrink NC (from nc_target) only as far as the single-K-tile per-buffer cap
    # forces, so the "prefer a single K-tile" test below sees the largest NC that
    # still fits a whole-K staging buffer.
    var NC = nc_target
    while NC > NC_FLOOR and K_pad * NC * 2 > AB_CAP:
        NC //= 2

    # Prefer a SINGLE K-tile (num_k=1, no k-loop overlap needed) ONLY when K_pad
    # is within the hard KC ceiling AND a whole-K staging buffer still fits
    # AB_CAP. Otherwise cap KC at min(AB_CAP/(NC_FLOOR·2), KC_HARD_CAP, K_pad),
    # rounded down to a multiple of HMX_K that divides K_pad evenly (no K-tail),
    # then regrow NC without re-shrinking that KC. The HARD cap means num_k falls
    # out of the arithmetic (K_pad // KC), rather than being targeted: e.g.
    # K_pad=6400 → KC=1600 (the largest HMX_K-multiple divisor ≤ 2048) → num_k=4;
    # K_pad=5120 → KC=1280 → num_k=4. KC | K_pad is required.
    var KC: Int
    # Only meaningful when mxfp6_fixed_grid=True: whether step 2 fell back to
    # a single, unaligned-w.r.t.-KC_HARD_CAP K-tile because K_pad has no
    # CHUNK_K-multiple divisor within the cap. KC is then pinned at K_pad —
    # step 4 must never shrink it (see the docstring).
    var mxfp6_unaligned_single_k = False
    if K_pad <= KC_HARD_CAP and K_pad * NC * 2 <= AB_CAP:
        KC = K_pad
    else:
        var kc_cap = min(min(AB_CAP // (NC_FLOOR * 2), KC_HARD_CAP), K_pad)
        # MC-pinning policy (large-M only). The default kc_cap above maximizes
        # KC (derived from NC_FLOOR), which then forces MC down via the MC step's
        # per-buffer cap (MC·KC·2 ≤ AB_CAP): at KC=1792/2048 that pins MC=256,
        # giving num_m_tiles = M_pad/256 and thus a redundant cross-m-row
        # B-croutonize + DDR read-back per extra m-tile. When ≥ 2 full
        # MC_TARGET (512)-row tiles are available (M_pad ≥ 2·MC_TARGET), cap KC
        # at AB_CAP/(MC_TARGET·2) instead, so the MC step below reaches
        # MC=MC_TARGET and HALVES num_m_tiles (M_pad/256 → M_pad/512), matching
        # the M-partition backend's redundancy floor (num_m_tiles = num_cores at
        # M=8192).
        #
        # Gated at 2·MC_TARGET, NOT MC_TARGET: `num_k = K_pad // KC` roughly
        # doubles under this cap (extra HMX dispatches per k-slice), and that
        # cost is only repaid when the halved cross-m-row B read-back is large
        # enough — i.e. when the new num_m_tiles ≥ 2 (M_pad ≥ 2·MC_TARGET).
        # Gemma4 M-scale A/B (per-iter-synced auto path): at M_pad=512 (new
        # num_m_tiles==1, saving nothing but one redundant B pass) the high-K /
        # low-N shapes (O_sliding K=8192, O_full K=16384, MLP_down K=21504, all
        # N=5376) REGRESS because the KC-halving (num_k 8→16 / 12→21)
        # dominates the tiny read-back saving, while the low-K / wide-N shapes
        # gain; net ≈ neutral and mixed, so M=512 is left on the KC-first
        # order. From M_pad=2048 up every shape wins, and M=8192 (num_m 32→16)
        # closes most of the gap to the M-partition backend. Small-M shapes
        # (M_pad < 2·MC_TARGET) are also already winners, so their tiling must
        # not change.
        if M_pad >= 2 * MC_TARGET:
            kc_cap = min(kc_cap, AB_CAP // (MC_TARGET * 2))
        comptime if mxfp6_fixed_grid:
            # `_dma_b`'s b_mxfp6_fixed_grid branch requires every K-tile
            # start (pc*KC) to be CHUNK_K-aligned, so the divisor search
            # below steps by CHUNK_K instead of HMX_K. When K_pad's ≤kc_cap
            # divisor lattice has no CHUNK_K-multiple candidate at all (e.g.
            # K_pad=2112: 2112 % 128 == 64, and none of its 32-multiple
            # divisors ≤2048 — 32,64,96,192,352,704,1056 — are 128-multiples
            # either), fall back to ONE K-tile spanning all of K_pad: pc is
            # then always 0, trivially aligned, bypassing KC_HARD_CAP (still
            # comfortably inside the real VTCM budget — reverified by step 4,
            # which is skipped for KC in this fallback).
            KC = (kc_cap // CHUNK_K) * CHUNK_K
            if KC < CHUNK_K:
                KC = CHUNK_K
            while KC > CHUNK_K and K_pad % KC != 0:
                KC -= CHUNK_K
            if K_pad % KC != 0:
                KC = K_pad
                mxfp6_unaligned_single_k = True
        else:
            KC = (kc_cap // HMX_K) * HMX_K
            if KC < HMX_K:
                KC = HMX_K
            while KC > HMX_K and K_pad % KC != 0:
                KC -= HMX_K

        # Grow NC back up as far as possible WITHOUT shrinking that KC.
        NC = HMX_N
        while NC * 2 <= min(nc_target, AB_CAP // (KC * 2)):
            NC *= 2
        if NC < NC_FLOOR:
            NC = NC_FLOOR

    # MC = largest pow2 multiple of HMX_M with MC*KC*2 ≤ AB_CAP, ≤ min(M_pad,
    # MC_TARGET).
    var mc_ceiling = min(M_pad, MC_TARGET)
    var MC = HMX_M
    while (MC * 2) * KC * 2 <= AB_CAP and (MC * 2) <= mc_ceiling:
        MC *= 2

    # Shrink MC → KC (NC held ≥ NC_FLOOR) until per-buffer caps hold and the
    # real working set fits the VTCM budget. Coefficients track the generic-batch
    # `MatmulGenericVtcm` footprint at batch_size==1: 4·MC·KC (A: raw + crouton,
    # no ring), 10·KC·NC (B: depth-4 tile ring + crouton = 5 bufs), 4·MC·NC (C:
    # shared landing pad + one accumulator), all ×2 for fp16. `generic_batch_size`
    # grows the accumulator count from there to fill the remaining budget, so
    # keeping selection at the batch_size==1 minimum guarantees ≥ 1 tile fits.
    while MC > HMX_M and (
        MC * KC * 2 > AB_CAP
        or MC * NC * 2 > C_CAP
        or 4 * MC * KC + 10 * KC * NC + 4 * MC * NC > budget
    ):
        MC //= 2
    comptime if mxfp6_fixed_grid:
        # Never shrink KC when step 2 pinned it at K_pad (the
        # unaligned-fallback single K-tile): any smaller value would
        # reintroduce the exact chunk-misalignment the fallback exists to
        # avoid (K_pad has no CHUNK_K-aligned divisor within the cap by
        # construction of that branch). Otherwise, mirror the default loop
        # but step by CHUNK_K to preserve `_dma_b`'s alignment precondition.
        if not mxfp6_unaligned_single_k:
            while KC > CHUNK_K and (
                MC * KC * 2 > AB_CAP
                or KC * NC * 2 > AB_CAP
                or MC * NC * 2 > C_CAP
                or 4 * MC * KC + 10 * KC * NC + 4 * MC * NC > budget
            ):
                var kc2 = KC - CHUNK_K
                while kc2 > CHUNK_K and K_pad % kc2 != 0:
                    kc2 -= CHUNK_K
                KC = kc2
    else:
        while KC > HMX_K and (
            MC * KC * 2 > AB_CAP
            or KC * NC * 2 > AB_CAP
            or MC * NC * 2 > C_CAP
            or 4 * MC * KC + 10 * KC * NC + 4 * MC * NC > budget
        ):
            var kc2 = KC - HMX_K
            while kc2 > HMX_K and K_pad % kc2 != 0:
                kc2 -= HMX_K
            KC = kc2

    # ---- Budget-aware single-M-tile grow (num_m_tiles==1 trade) ----------
    # The MC above is capped at MC_TARGET / AB_CAP, so wide-M shapes still get
    # num_m_tiles > 1, re-croutonizing the whole B panel once per M tile — pure
    # redundant work (A-crouton reuse only removes the same-m-row A pass, not the
    # cross-m-row B pass). Growing MC to cover M_pad in ONE tile removes it.
    #
    # mc_single covers M in ONE tile with MINIMAL padding: the smallest HMX_M
    # multiple ≥ M_pad (M_pad is already a HMX_M multiple, so == M_pad). A pow2
    # target would over-pad (M_pad=352 → 512, ~46% wasted rows) and inflate the
    # footprint enough to force NC below baseline.
    #
    # Two guards make this zero-regression by construction:
    #   * mc_single ≤ MC_TARGET: never grow the single tile past the empirically
    #     good tile-size envelope. Beyond MC_TARGET the larger tile's A-croutonize
    #     (paid ~once/NSP but not amortized when few n-tiles land per NSP) and
    #     lower HMX-dispatch efficiency outweigh the dropped B pass — measured as
    #     a device-layer regression at M_pad=768 (MC 512→768). So a single M-tile
    #     is only taken when M_pad itself fits the envelope (e.g. M=336 → 352).
    #   * NC never shrinks below the step-1 value: a narrower NC loses more HMX
    #     dispatch efficiency than the single-tile B reuse buys (measured).
    # The VTCM check uses the generic-batch batch_size==1 footprint (per-buffer
    # caps dropped for this single-tile candidate).
    var mc_single = ceildiv(M_pad, HMX_M) * HMX_M
    if mc_single > MC and mc_single <= MC_TARGET:
        # Footprint tracks the generic-batch `MatmulGenericVtcm` at batch_size==1,
        # independent of num_k (A no longer rings; B is always the depth-4 tile
        # ring): 4·MC·KC (A) + 10·KC·NC (B) + 4·MC·NC (C). `generic_batch_size`
        # grows the accumulator count afterward, so this single-M-tile candidate
        # only needs room for one tile at the grown NC.
        # Largest pow2 multiple of HMX_N ≤ the NC ceiling whose real working
        # set fits the VTCM budget at (mc_single, KC).
        var nc_grow = HMX_N
        while (
            nc_grow * 2 <= nc_target
            and 4 * mc_single * KC
            + 10 * KC * (nc_grow * 2)
            + 4 * mc_single * (nc_grow * 2)
            <= budget
        ):
            nc_grow *= 2
        if (
            nc_grow >= NC
            and 4 * mc_single * KC + 10 * KC * nc_grow + 4 * mc_single * nc_grow
            <= budget
        ):
            MC = mc_single
            NC = nc_grow

    return MatmulParams(MC, KC, NC)


def get_matmul_params_packed(
    M_pad: Int, N_pad: Int, KC: Int, NC: Int
) -> MatmulParams:
    """Picks MC for the generic k-loop over a caller-packed B grid.

    The packed grid fixes KC and NC, so only MC is chosen. MC follows steps 3
    to 5 of `get_matmul_params_generic` at that KC and NC, with the buffer caps
    and the MC target scaled to the target's VTCM: the largest power-of-two
    multiple of 32 up to `min(M_pad, PACKED_MC_TARGET)` that fits the caps and
    the VTCM budget, grown to one M tile when `M_pad` fits in
    `PACKED_MC_TARGET` rows and the budget. MC then splits M evenly over the
    M tiles (`_even_m_tiles`), and drops to `_BASE_MC_TARGET` rows when the
    busiest core would otherwise compute more than 2% more rows
    (`_balanced_m_tiles`). `PACKED_MC_TARGET` is 512 on AI100 and 1024 on
    AI200. `KC` and `NC` must pass `packed_kc_ok` and `packed_nc_ok`.

    Args:
        M_pad: The row count, padded to a multiple of 32.
        N_pad: The column count, padded to a multiple of 32.
        KC: The K extent of one packed B tile.
        NC: The N extent of one packed B tile.

    Returns:
        The tile sizes, with `KC` and `NC` unchanged.
    """
    comptime HMX_M: Int = 32
    comptime AB_CAP: Int = _TILE_CAP_SCALE * 1024 * 1024
    comptime C_CAP: Int = _TILE_CAP_SCALE * 2 * 1024 * 1024
    comptime MC_TARGET: Int = PACKED_MC_TARGET
    var budget = GENERIC_VTCM_TOTAL - GENERIC_VTCM_SLACK

    var MC = HMX_M
    while (MC * 2) * KC * 2 <= AB_CAP and MC * 2 <= min(M_pad, MC_TARGET):
        MC *= 2
    while MC > HMX_M and (
        MC * NC * 2 > C_CAP or 4 * MC * KC + 10 * KC * NC + 4 * MC * NC > budget
    ):
        MC //= 2

    var mc_single = ceildiv(M_pad, HMX_M) * HMX_M
    if (
        mc_single > MC
        and mc_single <= MC_TARGET
        and 4 * mc_single * KC + 10 * KC * NC + 4 * mc_single * NC <= budget
    ):
        MC = mc_single
    return MatmulParams(_balanced_m_tiles(M_pad, N_pad, MC, NC), KC, NC)


# DDR read rate over one core's tile-load rate: below this many busy cores
# the generic matmul is bound by its busiest core, above it by DDR. Tuned for
# aic100 and used unchanged on other targets.
comptime _DDR_CORE_RATIO: Int = 8

# HVX decode cost of one compressed-B (MX) element, in bytes of tile load.
comptime _MX_DECODE_BYTES: Int = 3

# Below this many bytes on the busiest core a matmul is bound by its fixed
# costs (barriers, the first fetch of its code on cores that have not run
# it), so its tiles are not narrowed.
comptime _SPREAD_MIN_CORE_BYTES: Int = 192 * 1024


@always_inline
def _tiling_cost(
    M_real: Int,
    K_real: Int,
    N_real: Int,
    M_pad: Int,
    N_pad: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    num_cores: Int,
    b_compressed: Bool,
) -> Tuple[Int, Int, Int]:
    """Estimated (cost, DDR bytes, busiest core's cost) of
    `DragonflyMatmulUniversal.run`'s per-core tile blocks at (MC, NC).

    A core reads its A rows once per batch and its B columns once per m-row;
    the cost is the larger of the DDR bytes and `_DDR_CORE_RATIO` times the
    busiest core's bytes, a compressed B also paying its HVX decode. Walks
    the m-rows in order, so the cores come in order too and no division is
    needed per row (the target divides in software)."""
    var num_m_tiles = ceildiv(M_pad, MC)
    var num_n_tiles = ceildiv(N_pad, NC)
    var total_tiles = num_m_tiles * num_n_tiles
    var per_core = ceildiv(total_tiles, num_cores)
    var batch = max(min(generic_batch_size(MC, KC, NC), num_n_tiles), 1)
    var b_bytes = 1 if b_compressed else 2
    var b_decode = _MX_DECODE_BYTES if b_compressed else 0
    var ddr = 0
    var worst = 0
    var core = 0
    var core_cost = 0
    var c = 0
    for m in range(num_m_tiles):
        var row_lo = m * num_n_tiles
        var row_hi = row_lo + num_n_tiles
        var rows = max(min(MC, M_real - m * MC), 0)
        while c * per_core + per_core <= row_lo:
            c += 1
        while c * per_core < row_hi:
            var lo = max(row_lo, c * per_core)
            var hi = min(row_hi, c * per_core + per_core)
            var cnt = hi - lo
            var batches = 1 if cnt <= batch else ceildiv(cnt, batch)
            var cols = max(
                min(N_real, (hi - row_lo) * NC) - (lo - row_lo) * NC, 0
            )
            var bytes = (
                batches * rows * K_real * 2
                + cols * K_real * b_bytes
                + rows * cols * 2
            )
            if c != core:
                worst = max(worst, core_cost)
                core = c
                core_cost = 0
            ddr += bytes
            core_cost += bytes + cols * K_real * b_decode
            if c * per_core + per_core > row_hi:
                break
            c += 1
    worst = max(worst, core_cost)
    return (max(ddr, _DDR_CORE_RATIO * worst), ddr, worst)


@always_inline
def spread_tiling[
    nc_free: Bool, b_compressed: Bool
](
    M_real: Int,
    K_real: Int,
    N_real: Int,
    M_pad: Int,
    N_pad: Int,
    MC: Int,
    KC: Int,
    NC: Int,
    num_cores: Int,
) -> Tuple[Int, Int]:
    """Narrower (MC, NC) for `DragonflyMatmulUniversal.run` over `num_cores`
    cores when the `get_matmul_params_generic` tiles leave cores idle, or
    the given ones. KC is never changed.

    Each output element keeps its K tiling, so the result is unchanged.
    Splitting N makes more cores read the same A rows and splitting M the
    same B rows, so the smaller operand is split first; `nc_free` is False
    when a packed B grid fixes NC. With one m-row an fp16 B is narrowed to
    NC_FLOOR, which lets the B loads overlap the HMX (a compressed B gains
    nothing: its decode, not the load, binds). The narrower tiles are
    kept only when the busiest core loads at least `_SPREAD_MIN_CORE_BYTES`
    and `_tiling_cost` drops by more than 5%, or neither the DDR bytes nor
    the busiest core's grow."""
    comptime HMX_TILE: Int = 32
    comptime NC_FLOOR: Int = 64
    var mc = MC
    var nc = NC
    var num_m_tiles = ceildiv(M_pad, mc)
    var num_n_tiles = ceildiv(N_pad, nc)
    if num_m_tiles * num_n_tiles > num_cores:
        return (MC, NC)
    comptime if nc_free:
        if M_real <= N_real:
            while num_m_tiles * num_n_tiles < num_cores and nc > NC_FLOOR:
                nc //= 2
                num_n_tiles = ceildiv(N_pad, nc)
    if num_m_tiles * num_n_tiles < num_cores:
        var want = ceildiv(num_cores, num_n_tiles)
        mc = max(HMX_TILE, ceildiv(ceildiv(M_pad, want), HMX_TILE) * HMX_TILE)
        num_m_tiles = ceildiv(M_pad, mc)
    comptime if nc_free and not b_compressed:
        if num_m_tiles == 1 and nc > NC_FLOOR:
            nc = NC_FLOOR
    if mc == MC and nc == NC:
        return (MC, NC)
    var old = _tiling_cost(
        M_real,
        K_real,
        N_real,
        M_pad,
        N_pad,
        MC,
        KC,
        NC,
        num_cores,
        b_compressed,
    )
    if old[2] < _SPREAD_MIN_CORE_BYTES:
        return (MC, NC)
    var new = _tiling_cost(
        M_real,
        K_real,
        N_real,
        M_pad,
        N_pad,
        mc,
        KC,
        nc,
        num_cores,
        b_compressed,
    )
    if new[0] * 20 < old[0] * 19 or (new[1] <= old[1] and new[2] <= old[2]):
        return (mc, nc)
    return (MC, NC)
