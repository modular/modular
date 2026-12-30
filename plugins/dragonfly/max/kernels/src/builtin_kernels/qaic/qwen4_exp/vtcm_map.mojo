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
"""The resident VTCM region map of the qwen4_exp decode layer kernels on Dragonfly."""

from std.math import align_down, align_up, ceildiv

from qaic_max.qshim import qshim_get_base_vtcm_addr, qshim_get_vtcm_size

from ..ffn_mega_moe.ffn_gemv_arm import FFN_GEMV_ARM_MAX_ROWS
from ..gemv_mxfp6 import MXFP6_GEMV_WIN_CHUNKS, gemv_mxfp6_vtcm_bytes
from ..glm53.layer_trace import DRAGONFLY_STAMP_VTCM_RESERVE
from ..grouped_matmul_ragged.grouped_gemv_mxfp6 import (
    grouped_gemv_mxfp6_vtcm_bytes,
)
from ..qshmem_allreduce import _AR_SLOT_BYTES, _QSHMEM_AR_MAX_RANKS
from ..state_space.decode_core import (
    DECODE_CORE_T4_CORES,
    _window_floats,
    decode_core_cols_vtcm_bytes,
    decode_core_vtcm_bytes,
)
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES

# Per-rank shapes of Qwen3.8-Flash-Next at TP=8 (`model_config.py`).
comptime _HIDDEN: Int = 2560
comptime _HC: Int = 4
comptime _LOWRANK: Int = 320
comptime _NUM_EXPERTS: Int = 512
comptime _MOE_DIM: Int = 640
comptime _HEAD_DIM: Int = 128
comptime _NV_PER_RANK: Int = 48 // 8
comptime _NK_PER_RANK: Int = 16 // 8

comptime _CORE_SCALE: Int = ceildiv(16, DRAGONFLY_NUM_CORES)
"""Rows a core deals relative to 16 cores: 1 at 16 cores, 4 at 4."""

comptime RESIDENT_MAX_ROWS: Int = 8
"""Decode rows the activation slots hold (`HC_DECODE_MAX_ROWS`)."""
comptime RESIDENT_ALIGN: Int = 2048
comptime QSHMEM_CORE0_TCM_BYTES: Int = _QSHMEM_AR_MAX_RANKS * Int(
    _AR_SLOT_BYTES
)
"""Core 0's qshmem allreduce slots, the front of its VTCM: 2 MiB on AI100,
4 MiB on AI200."""
comptime LANE_N_PREFETCH_BYTES: Int = 2 * 1024 * 1024
"""Lane N's shared-expert gate and up prefetch (`2 * _SHARED_PREFETCH_BYTES`
in its `moe_layer.mojo`), directly below the stamp reserve."""
comptime RESIDENT_BYTES_CAP: Int = 1280 * 1024 * _CORE_SCALE
"""The plan's budget for all slots together: ~1.25 MB at 16 cores, scaled by
the rows a core deals when the SoC has fewer."""


def _slot_bytes(n_bytes: Int) -> Int:
    return ceildiv(n_bytes, RESIDENT_ALIGN) * RESIDENT_ALIGN


comptime _F16: Int = 2
comptime _F32: Int = 4
comptime _HC_DOWN_SLICE: Int = _slot_bytes(
    ceildiv(_LOWRANK, DRAGONFLY_NUM_CORES) * _HC * _HIDDEN * _F16
)
"""One core's rows of `W_down [lowrank, hc * hidden]`: 409,600 B at 16 cores."""
comptime _DECODE_UNITS: Int = ceildiv(
    RESIDENT_MAX_ROWS * _NV_PER_RANK, DRAGONFLY_NUM_CORES
)
"""Most (sequence, value head) units one core's GDN decode core takes."""
comptime _DECODE_PAIRS: Int = _DECODE_UNITS + 1
"""The key-head pairs those units read, at most one more than the units."""
comptime _T4_ITEMS: Int = ceildiv(
    RESIDENT_MAX_ROWS * _NV_PER_RANK * (_HEAD_DIM // 64),
    min(DECODE_CORE_T4_CORES, DRAGONFLY_NUM_CORES),
)
"""Most (unit, 64-column half) items one core of the column-split GDN decode
core takes (`decode_core_cols_bounds`)."""
comptime _T4_UNITS: Int = ceildiv(_T4_ITEMS, _HEAD_DIM // 64) + 1
comptime _T4_PAIRS: Int = _T4_UNITS + 1

comptime NORMED_SLOT_BYTES: Int = _slot_bytes(
    RESIDENT_MAX_ROWS * _HC * _HIDDEN * _F16
) * _CORE_SCALE
"""Also the streaming HC read's scratch, whose slices grow with `_CORE_SCALE`."""
comptime LOW_SLOT_BYTES: Int = _slot_bytes(RESIDENT_MAX_ROWS * _LOWRANK * _F32)
comptime X_SLOT_BYTES: Int = _slot_bytes(RESIDENT_MAX_ROWS * _HIDDEN * _F16)
comptime WIN_SLOT_BYTES: Int = 24 * 1024 * _CORE_SCALE
comptime HCB_DOWN_SLOT_BYTES: Int = _HC_DOWN_SLICE
comptime ROUTER_SLOT_BYTES: Int = _slot_bytes(
    ceildiv(_NUM_EXPERTS, DRAGONFLY_NUM_CORES) * _HIDDEN * _F16
)
# The column-sliced HC read of the MXFP8 arm (`hc_site.mojo`, `stream`) streams
# each core's slice of `W_down` and `W_up` into one landing area, `HCS_SLOT`.
comptime _MX8_CHUNK_BYTES: Int = 4224
"""One MXFP8 chunk (32 rows by 128 columns, `mxfp8.mojo`)."""
comptime HCS_K_SLICE: Int = _HC * _HIDDEN // DRAGONFLY_NUM_CORES
"""Columns of the stacked width a core's split-K DOWN GEMV owns."""
comptime HCS_COLS: Int = _HIDDEN // DRAGONFLY_NUM_CORES
"""Columns of `hidden` a core's UP rows and mixed output own."""
comptime HCS_DOWN_BYTES: Int = (
    ceildiv(_LOWRANK, 32) * (HCS_K_SLICE // 128) * _MX8_CHUNK_BYTES
)
"""A core's `W_down` chunks: every row tile, its `HCS_K_SLICE / 128` chunks."""
comptime HCS_UP_BYTES: Int = (
    _HC * (HCS_COLS // 32) * ceildiv(_LOWRANK, 128) * _MX8_CHUNK_BYTES
)
"""A core's `W_up` chunks: its `HCS_COLS` rows of every stream."""
comptime HCS_SITE_BYTES: Int = _slot_bytes(HCS_DOWN_BYTES + HCS_UP_BYTES)
comptime NEXT_HCA_DOWN_SLOT_BYTES: Int = max(_HC_DOWN_SLICE, HCS_SITE_BYTES)

comptime _TABLES_MAX_EXPERTS: Int = 2048
"""Experts the MoE's resident routing tables hold room for (512 here)."""
comptime TABLES_MAX_SLOTS: Int = 512
"""Routed slots (rows times top-k) the tables hold: a full decode pass
(`QWEN4_EXP_MOE_MAX_ROWS` rows at top-k 10) takes 240."""
comptime TABLES_SLOT_BYTES: Int = _slot_bytes(
    align_up(TABLES_MAX_SLOTS * 2, 128)
    + align_up(TABLES_MAX_SLOTS * 4, 128)
    + 2 * align_up((_TABLES_MAX_EXPERTS + 1) * 4, 128)
)
"""The MoE half's routing tables at `TABLES_MAX_SLOTS` (router weights and
restore map) and `_TABLES_MAX_EXPERTS` (start indices and ids): 20,480 B.
Same layout as `moe_layer.mojo`'s `_qe_tables_slot`."""

comptime RESIDENT_BYTES: Int = (
    NORMED_SLOT_BYTES
    + LOW_SLOT_BYTES
    + X_SLOT_BYTES
    + WIN_SLOT_BYTES
    + HCB_DOWN_SLOT_BYTES
    + ROUTER_SLOT_BYTES
    + NEXT_HCA_DOWN_SLOT_BYTES
    + TABLES_SLOT_BYTES
)
comptime RESIDENT_TOP: Int = align_down(
    DRAGONFLY_VTCM_BYTES - DRAGONFLY_STAMP_VTCM_RESERVE - LANE_N_PREFETCH_BYTES,
    RESIDENT_ALIGN,
)
comptime RESIDENT_BASE: Int = RESIDENT_TOP - RESIDENT_BYTES
"""The first resident byte: a stage's own VTCM must end at or below it."""

comptime NORMED_SLOT: Int = RESIDENT_BASE
comptime LOW_SLOT: Int = NORMED_SLOT + NORMED_SLOT_BYTES
comptime X_SLOT: Int = LOW_SLOT + LOW_SLOT_BYTES
comptime WIN_SLOT: Int = X_SLOT + X_SLOT_BYTES
comptime HCB_DOWN_SLOT: Int = WIN_SLOT + WIN_SLOT_BYTES
comptime ROUTER_SLOT: Int = HCB_DOWN_SLOT + HCB_DOWN_SLOT_BYTES
comptime NEXT_HCA_DOWN_SLOT: Int = ROUTER_SLOT + ROUTER_SLOT_BYTES
comptime HCS_SLOT: Int = NEXT_HCA_DOWN_SLOT
comptime TABLES_SLOT: Int = NEXT_HCA_DOWN_SLOT + NEXT_HCA_DOWN_SLOT_BYTES
"""The MoE half's routing tables, directly below `RESIDENT_TOP` and so below
the lane-N prefetch region; outside `NEXT_HCA_DOWN_SLOT` / `HCS_SLOT`."""


@always_inline
def vtcm_map_check():
    """Holds the map's invariants at compile time. Every accessor below calls
    it, so a build that uses a slot fails if one breaks."""
    comptime assert (
        TABLES_SLOT + TABLES_SLOT_BYTES == RESIDENT_TOP
        and NEXT_HCA_DOWN_SLOT + NEXT_HCA_DOWN_SLOT_BYTES == TABLES_SLOT
        and ROUTER_SLOT + ROUTER_SLOT_BYTES == NEXT_HCA_DOWN_SLOT
        and HCB_DOWN_SLOT + HCB_DOWN_SLOT_BYTES == ROUTER_SLOT
    ), "resident slots do not tile [RESIDENT_BASE, RESIDENT_TOP)"
    comptime assert (
        RESIDENT_TOP + LANE_N_PREFETCH_BYTES
        <= DRAGONFLY_VTCM_BYTES - DRAGONFLY_STAMP_VTCM_RESERVE
    ), "resident slots overlap lane N's prefetch region or the stamp reserve"
    comptime assert (
        RESIDENT_BASE % RESIDENT_ALIGN == 0
    ), "RESIDENT_BASE is not slot-aligned"
    comptime assert (
        RESIDENT_BASE >= QSHMEM_CORE0_TCM_BYTES
    ), "a resident slot falls in core 0's qshmem allreduce slots"
    comptime assert (
        RESIDENT_BYTES <= RESIDENT_BYTES_CAP
    ), "resident slots exceed the plan's budget"
    comptime assert (
        HCS_SLOT + HCS_SITE_BYTES <= TABLES_SLOT
        and TABLES_SLOT + TABLES_SLOT_BYTES + LANE_N_PREFETCH_BYTES
        <= DRAGONFLY_VTCM_BYTES - DRAGONFLY_STAMP_VTCM_RESERVE
        and HCS_SLOT >= ROUTER_SLOT + ROUTER_SLOT_BYTES
        and HCS_SLOT >= HCB_DOWN_SLOT + HCB_DOWN_SLOT_BYTES
    ), (
        "the HC stream's landing area overlaps HCB_DOWN_SLOT, ROUTER_SLOT or"
        " the lane-N region"
    )
    comptime assert (
        HCS_K_SLICE % 128 == 0
        and HCS_COLS % 32 == 0
        and _HIDDEN % HCS_K_SLICE == 0
    ), "the HC stream's slices must be whole chunks and row tiles"
    comptime assert (
        _DECODE_UNITS * _window_floats(_HEAD_DIM) * _F32
        + _DECODE_PAIRS * _window_floats(2 * _HEAD_DIM) * _F32
        <= WIN_SLOT_BYTES
    ), "WIN_SLOT is smaller than one core's conv windows at max rows"
    comptime assert (
        _T4_PAIRS * _window_floats(2 * _HEAD_DIM) * _F32 <= WIN_SLOT_BYTES
    ), "WIN_SLOT is smaller than the column-split core's key-head windows"
    comptime assert (
        decode_core_cols_vtcm_bytes[_HEAD_DIM, _HEAD_DIM](
            _T4_ITEMS, _T4_UNITS, _T4_PAIRS
        )
        <= RESIDENT_BASE
    ), "the column-split GDN decode core's VTCM reaches the resident slots"
    comptime assert (
        decode_core_vtcm_bytes[_HEAD_DIM, _HEAD_DIM](
            _DECODE_UNITS, _DECODE_PAIRS
        )
        <= RESIDENT_BASE
    ), "the GDN decode core's VTCM reaches the resident slots"
    comptime assert (
        gemv_mxfp6_vtcm_bytes[MXFP6_GEMV_WIN_CHUNKS](
            _HC * _HIDDEN, RESIDENT_MAX_ROWS
        )
        <= RESIDENT_BASE
    ), "the HC MXFP6 GEMV's VTCM reaches the resident slots"
    comptime assert (
        grouped_gemv_mxfp6_vtcm_bytes(
            max(_HIDDEN, _MOE_DIM), _NUM_EXPERTS, FFN_GEMV_ARM_MAX_ROWS
        )
        <= RESIDENT_BASE
    ), "the grouped MoE GEMV's VTCM reaches the resident slots"


@always_inline
def resident_slot[
    T: AnyType, slot: Int
]() -> Pointer[T, MutUnsafeUntrackedOrigin]:
    """The slot at offset `slot` of this core's VTCM (one of the `*_SLOT`
    constants)."""
    vtcm_map_check()
    comptime assert (
        slot >= RESIDENT_BASE and slot < RESIDENT_TOP
    ), "not a resident slot offset"
    debug_assert(
        Int(qshim_get_vtcm_size()) == DRAGONFLY_VTCM_BYTES,
        (
            "the mapped VTCM is not DRAGONFLY_VTCM_BYTES; the slot offsets"
            " assume it"
        ),
    )
    return (
        qshim_get_base_vtcm_addr()
        .unsafe_offset(slot)
        .unsafe_bitcast[T]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


@always_inline
def assert_below_resident(used: Int):
    """Checks a stage's VTCM high-water mark (`vtcm.used()`) against the
    resident slots. Compiles out at the default assert level."""
    vtcm_map_check()
    debug_assert(
        used <= RESIDENT_BASE, "a stage's VTCM reaches the resident slots"
    )
