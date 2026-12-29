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
"""Per-thread stage trace of the Dragonfly decode layer kernels (measurement build,
`-D DRAGONFLY_LAYER_STAMP=True`): one `id << 56 | PCYCLE` event per stage per thread
in a slot at the top of VTCM; the default build adds nothing."""

from std.sys import inlined_assembly
from std.sys.defines import get_defined_bool, get_defined_int

from qaic_max.qshim import qshim_get_base_vtcm_addr, qshim_get_vtcm_size
from qaic_max.target import (
    npu_core_idx,
    npu_thread_idx,
    NPU_NUM_THREADS,
)

from ..utils import (
    DRAGONFLY_NUM_CORES,
    DRAGONFLY_VTCM_BYTES,
    read_cycle_counter,
)

comptime GLM53_LAYER_STAMP: Bool = get_defined_bool[
    "GLM53_LAYER_STAMP", False
]()
comptime DRAGONFLY_LAYER_STAMP: Bool = get_defined_bool[
    "DRAGONFLY_LAYER_STAMP", GLM53_LAYER_STAMP
]()
"""The measurement flag of any Dragonfly layer kernel, the qwen4_exp MoE half and
GDN core included (`-D DRAGONFLY_LAYER_STAMP=True`; the GLM flag is the fallback,
so GLM builds are unchanged)."""

comptime GLM53_TRACE_SLOT_WORDS: Int = 512
comptime GLM53_TRACE_HDR_WORDS: Int = 8
comptime GLM53_TRACE_MAGIC: UInt64 = 0x47354C54
comptime GLM53_TRACE_SLOTS: Int = DRAGONFLY_NUM_CORES * NPU_NUM_THREADS
"""One slot per (core, thread), `core * NPU_NUM_THREADS + thread`."""
comptime GLM53_TRACE_BYTES: Int = GLM53_TRACE_SLOTS * GLM53_TRACE_SLOT_WORDS * 8
"""The DDR the host adds to the arena."""

comptime _STATE_LINE_BYTES: Int = 128
comptime _STATE_OFFSET: Int = get_defined_int[
    "GLM53_STATE_OFFSET",
    0 if (
        DRAGONFLY_LAYER_STAMP and not GLM53_LAYER_STAMP
    ) else DRAGONFLY_VTCM_BYTES
    * 3
    // 16,
]()
"""Bytes below the top of the VTCM at which the state lines sit. The GLM
default leaves the DSA layer's stages the top; a qwen4_exp build (only
`DRAGONFLY_LAYER_STAMP` set) has no such stage and uses the very top."""
comptime DRAGONFLY_STAMP_VTCM_RESERVE: Int = (
    _STATE_OFFSET
    + NPU_NUM_THREADS * _STATE_LINE_BYTES if DRAGONFLY_LAYER_STAMP else 0
)
"""VTCM bytes at the top that a stamped kernel must leave unallocated (the
state offset plus one 128-byte line per thread); zero when stamps are off.
A kernel that sizes its VTCM against `DRAGONFLY_VTCM_BYTES` subtracts it."""
comptime _STATE_WORD_COUNT: Int = 0
comptime _STATE_WORD_TAIL: Int = 1
comptime _STATE_WORD_LIVE: Int = 2
comptime _LIVE_KEY: UInt32 = 0x7E57AB1E
"""Set between `glm53_stamp_open` and `glm53_stamp_close`: the bodies the
layer kernels share also run as separate ops, whose stamps must do nothing."""

# Stage ids, 8 bits. The sequence of one decode launch is attention site
# (mHC mapping, norm, projections, KDA core, `o_proj`, all-reduce, write-back)
# then feed-forward site. Barrier ids name the barrier a stage ends with.
comptime ST_MHC_MAP_A: Int = 1
comptime ST_BAR_MHC_A: Int = 2
comptime ST_NORM_A: Int = 3
comptime ST_BAR_NORM_A: Int = 4
comptime ST_GEMV_PROJ: Int = 15
comptime ST_BAR_PROJ: Int = 16
comptime ST_GEMV_GATES: Int = 19
comptime ST_BAR_GATES: Int = 20
# Inside `kda_decode_core_body`: the DMA thread's issue of every load, the
# conv, the per-token scalars, the recurrence, the gated norm and the store.
comptime ST_KC_LOAD: Int = 21
comptime ST_KC_CONV: Int = 22
comptime ST_KC_PREP: Int = 23
comptime ST_KC_RECUR: Int = 24
comptime ST_KC_NORM: Int = 25
comptime ST_KC_STORE: Int = 26
comptime ST_BAR_CORE: Int = 27
comptime ST_GEMV_O: Int = 28
# `allreduce_phase`: three consecutive ids, `stamp_base + 0/1/2`.
comptime ST_AR_A: Int = 29
comptime ST_WB_A: Int = 32
comptime ST_BAR_WB_A: Int = 33
comptime ST_MHC_MAP_F: Int = 34
comptime ST_BAR_MHC_F: Int = 35
comptime ST_NORM_F: Int = 36
comptime ST_BAR_NORM_F: Int = 37
# `glm53_moe_decode_kernel`: each phase and the barrier after it.
comptime ST_MOE_ROUTER: Int = 38
comptime ST_BAR_MOE_ROUTER: Int = 39
comptime ST_MOE_ROUTE: Int = 40
comptime ST_BAR_MOE_ROUTE: Int = 41
comptime ST_MOE_PHASE1: Int = 42
comptime ST_BAR_MOE_PHASE1: Int = 43
comptime ST_MOE_PHASE2: Int = 44
comptime ST_BAR_MOE_PHASE2: Int = 45
comptime ST_MOE_COMBINE: Int = 46
# The dense feed-forward's stages, in place of the MoE's.
comptime ST_DENSE_GATE: Int = 47
comptime ST_DENSE_BAR_GATE: Int = 48
comptime ST_DENSE_UP: Int = 49
comptime ST_DENSE_BAR_UP: Int = 50
comptime ST_DENSE_SWIGLU: Int = 51
comptime ST_DENSE_BAR_SWIGLU: Int = 52
comptime ST_DENSE_DOWN: Int = 53
comptime ST_AR_F: Int = 54
comptime ST_WB_F: Int = 57

# Inside `mhc_mapping_body`, at each of its sites: the loads, the partial
# dots, the epilogue (sinkhorn) and the collapse.
comptime ST_MHC_LOAD: Int = 58
comptime ST_MHC_MIX: Int = 59
comptime ST_MHC_EPI: Int = 60
comptime ST_MHC_COLLAPSE: Int = 61
# The decode write-back's deferred `post` and `comb`, beside the all-reduce.
comptime ST_MHC_DEFER: Int = 66

# Inside `_route_phase`: the score load, the row routing, the counting sort and
# the routing tables' store; the gather is the rest of `ST_MOE_ROUTE`.
comptime ST_RT_LOAD: Int = 62
comptime ST_RT_ROUTE: Int = 63
comptime ST_RT_SORT: Int = 64
comptime ST_RT_TABLES: Int = 65

# The DSA layer's attention stages, in launch order, each stamped at its end
# (a barrier's id is the stage before it with `_BAR`): the projections of the
# normed input, the query side, the indexer's core, the output projection.
comptime ST_DSA_GEMV_QA: Int = 90
comptime ST_DSA_GEMV_LATENT: Int = 91
comptime ST_DSA_GEMV_K: Int = 92
comptime ST_DSA_GEMV_GATE: Int = 93
comptime ST_DSA_HEAD_LOGITS: Int = 94
comptime ST_DSA_BAR_PROJ: Int = 95
comptime ST_DSA_NORM_QA: Int = 96
comptime ST_DSA_INDEXER_SMALL: Int = 97
comptime ST_DSA_BAR_INDEXER: Int = 98
comptime ST_DSA_GEMV_INDEX_Q: Int = 99
comptime ST_DSA_GEMV_Q: Int = 100
comptime ST_DSA_BAR_Q: Int = 101
comptime ST_DSA_ABSORB_Q: Int = 102
comptime ST_DSA_BAR_ABSORB_Q: Int = 103
comptime ST_DSA_CORE: Int = 104
comptime ST_DSA_BAR_CORE: Int = 105
comptime ST_DSA_ABSORB_O: Int = 106
comptime ST_DSA_BAR_ABSORB_O: Int = 107
comptime ST_DSA_GEMV_O: Int = 108

# `qwen4_exp_moe_layer_kernel` stage ids, a separate id space from the GLM
# stages (a launch is one or the other); kept here so the routed-expert kernels
# need not import the layer module.
comptime ST_QE_GEMV: Int = 0
"""End of `_gemv_phase` (the fp16 GEMVs on `x`)."""
comptime ST_QE_BAR_GEMV: Int = 1
comptime ST_QE_TOPK: Int = 2
"""After `_topk_row` + softmax of every row (`_route_phase`)."""
comptime ST_QE_SORT: Int = 3
"""After `_counting_sort`."""
comptime ST_QE_TABLES: Int = 4
"""After the routing-table DMAs and the expert-order row gather."""
comptime ST_QE_BAR_ROUTE: Int = 5
comptime ST_QE_GUP_SCAN: Int = 6
"""Inside `grouped_gemv_mxfp6_kernel`: after the active-expert scan and the
tile walk, before the first weight wait."""
comptime ST_QE_GUP: Int = 7
"""End of the gate/up grouped GEMV."""
comptime ST_QE_BAR_GUP: Int = 8
comptime ST_QE_SLOTMAP: Int = 9
"""Inside `_gemv_arm_down_combine`: after the slot-map loops, past the arm's
rendezvous."""
comptime ST_QE_DOWN: Int = 10
"""End of down + combine."""
comptime ST_QE_BAR_DOWN: Int = 11
comptime ST_QE_SHARED: Int = 12
"""End of the shared expert's down stage (`_shared_down_phase`, or the MXFP6
shared path's epilogue)."""
comptime ST_QE_AR: Int = 13
"""`allreduce_phase[stamp_base=13]`: 13 pre-bar, 14 collective, 15 post-bar."""

# `qwen4_exp_gdn_layer_kernel` decode stage ids, 32 and up so the MoE half's
# `ST_QE_*` 0-15 share the trace; a barrier's id is the stage before it with
# `BAR`.
comptime ST_GL_HC_A_READ: Int = 32
"""End of `hc_read_decode_body` (site A): its five phases and the barriers
between them, ending with a global barrier, all inside the one stamp."""
comptime ST_GL_STAGE_X: Int = 34
"""`_stage_x`: `x` into the core's `X_SLOT` and the HVX sync, emitted before
`ST_GL_GEMV_QKV`. Ids 36, 38 and 39 (the three `core_barrier`s and the
separate `in_proj_b` GEMV before the prestaged projections) are retired."""
comptime ST_GL_GEMV_QKV: Int = 33
comptime ST_GL_GEMV_Z: Int = 35
comptime ST_GL_GEMV_AB: Int = 37
"""`in_proj_a` and `in_proj_b` side by side on the two core halves."""
comptime ST_GL_BAR_PROJ: Int = 40
"""`global_barrier` before the T4 stages."""
comptime ST_GL_LOAD: Int = 41
"""T4 `_stage_load` (the `ST_GDN_LOAD` stage, in this id space)."""
comptime ST_GL_BAR_LOAD: Int = 42
comptime ST_GL_CONV: Int = 43
comptime ST_GL_PREP: Int = 44
comptime ST_GL_RECUR: Int = 45
comptime ST_GL_STORE: Int = 46
comptime ST_GL_BAR_T4: Int = 47
"""`global_barrier` after the T4 store, before `out_proj`."""
comptime ST_GL_GEMV_OUT: Int = 48
comptime ST_GL_AR: Int = 49
"""`allreduce_phase[stamp_base=49]`: 49 pre-bar, 50 collective, 51 post-bar
(`ar_stage == 0`: one barrier, then 49-51 back to back)."""
comptime ST_GL_HC_A_WRITE: Int = 52
comptime ST_GL_BAR_HC_A_WRITE: Int = 53
comptime ST_GL_HC_B_READ: Int = 54
"""End of `hc_read_decode_body` (site B); the MoE half's `ST_QE_*` follow."""
comptime ST_GL_BAR_MOE: Int = 55
"""`global_barrier` after `moe_half_body`."""
comptime ST_GL_HC_B_WRITE: Int = 56

comptime ST_GL_HC_A_NORM: Int = 57
"""Site A sub-stamps (`hc_read_decode_body[stamp_base=57]`): 57-60 after each
barrier before `ST_GL_HC_A_READ`. The fused read emits only 57 and 58."""
comptime ST_GL_HC_A_DOWN: Int = ST_GL_HC_A_NORM + 1
comptime ST_GL_HC_A_SILU: Int = ST_GL_HC_A_NORM + 2
comptime ST_GL_HC_A_UP: Int = ST_GL_HC_A_NORM + 3
comptime ST_GL_HC_B_NORM: Int = 61
"""Site B sub-stamps, same layout as site A (`stamp_base=61`: 61-64)."""
comptime ST_GL_HC_B_DOWN: Int = ST_GL_HC_B_NORM + 1
comptime ST_GL_HC_B_SILU: Int = ST_GL_HC_B_NORM + 2
comptime ST_GL_HC_B_UP: Int = ST_GL_HC_B_NORM + 3
comptime ST_GL_PREFETCH_WAIT: Int = 66
"""Site B's resident `W_down` wait, between `ST_GL_HC_B_NORM` and
`ST_GL_HC_B_DOWN`: the DMA's exposed tail on the DMA thread. Absent without the
prefetch."""
comptime ST_GL_PREFETCH_WAIT_AR: Int = 67
"""`DRAGONFLY_HCB_PREFETCH=2` only: the prefetch waited inside the allreduce gap,
stamped between `ST_GL_AR + 1` and `ST_GL_AR + 2` (the placement of lane D's
shared-expert prefetch, kept as the K-e1 diagnostic arm)."""
comptime ST_GL_NEXT_HCA_WAIT: Int = 68
"""K-d2: after `ST_GL_HC_B_WRITE`, the DMA thread's wait for the next layer's
site-A `W_down` prefetch; empty on HVX threads. Absent without that prefetch."""

comptime GLM53_TRACE_STAGE_COUNT: Int = 109

# `qwen4_exp_qsa_layer_kernel` decode stage ids from 110 up, clear of 0-15 (MoE
# half `ST_QE_*`) and 57-64; a barrier's id is the stage before it with `BAR`.
comptime ST_QL_HC_A_NORM: Int = 110
"""Site A sub-stamps (`hc_read_decode_body[stamp_base=110]`), emitted before
`ST_QL_HC_A_READ`: same four-stage layout as the GDN layer's site stamps."""
comptime ST_QL_HC_A_DOWN: Int = ST_QL_HC_A_NORM + 1
comptime ST_QL_HC_A_SILU: Int = ST_QL_HC_A_NORM + 2
comptime ST_QL_HC_A_UP: Int = ST_QL_HC_A_NORM + 3
comptime ST_QL_HC_A_READ: Int = 114
"""End of `hc_read_decode_body` (site A)."""
comptime ST_QL_GEMV_Q: Int = 115
"""End of the `q|gate` GEMV (interleaved per head)."""
comptime ST_QL_GEMV_K: Int = 116
comptime ST_QL_GEMV_V: Int = 117
comptime ST_QL_GEMV_INDEX: Int = 118
"""End of the indexer's `index_qk_proj` GEMV."""
comptime ST_QL_BAR_PROJ: Int = 119
"""`global_barrier` after the four projections, before `qsa_qk_prep_stage`."""
comptime ST_QL_QK_PREP: Int = 120
"""End of `qsa_qk_prep_stage` (q/k head norms, lane permute, `[q|k|v]`)."""
comptime ST_QL_INDEX_Q_NORM: Int = 121
"""End of `qsa_index_q_norm_rope_stage` (the indexer's query norm and rope;
slow path only)."""
comptime ST_QL_INDEX_ROPE_STORE: Int = 122
"""End of the indexer's query rope followed by
`qsa_store_index_key_stage` (the raw key into the index cache): one stamp
for both, since nothing reads between them."""
comptime ST_QL_COMPRESS_KEYS: Int = 123
"""End of `qsa_compress_keys_pool_npu` (at decode only the blocks the step
completes: none on three steps in four)."""
comptime ST_QL_BLOCK_SCORE: Int = 124
"""End of `qsa_block_score_pool_npu_hmx`."""
comptime ST_QL_SELECT: Int = 125
"""End of `qsa_select_body`."""
comptime ST_QL_ROPE_STORE: Int = 126
"""End of `rope_split_store_paged_ragged_device` (roped q, K/V into the
paged KV cache)."""
comptime ST_QL_ATTENTION: Int = 127
"""End of `_attention_stage` (`_msa_selected_body` or `_qsa_msa_dense_body`),
stamped after the call returns so the threads outside `FA_THREAD_MASK_SB`,
which return at once inside the stage, still reach it in step."""
comptime ST_QL_GATE: Int = 128
"""End of `qsa_gate_stage`."""
comptime ST_QL_GEMV_O: Int = 129
"""End of the `o_proj` GEMV; this rank's partial `attn_out`."""
comptime ST_QL_AR_A: Int = 130
"""`allreduce_phase[stamp_base=130]`: 130 pre-bar, 131 collective, 132
post-bar (`ar_stage == 0`: one barrier, then 130-132 back to back)."""
comptime ST_QL_HC_A_WRITE: Int = 133
comptime ST_QL_BAR_HC_A_WRITE: Int = 134
comptime ST_QL_HC_B_NORM: Int = 135
"""Site B sub-stamps, same layout as site A (`stamp_base=135`: 135-138)."""
comptime ST_QL_HC_B_DOWN: Int = ST_QL_HC_B_NORM + 1
comptime ST_QL_HC_B_SILU: Int = ST_QL_HC_B_NORM + 2
comptime ST_QL_HC_B_UP: Int = ST_QL_HC_B_NORM + 3
comptime ST_QL_HC_B_READ: Int = 139
"""End of `hc_read_decode_body` (site B); the MoE half's `ST_QE_*` 0-15
follow, as in the GDN layer."""
comptime ST_QL_BAR_MOE: Int = 140
"""`global_barrier` after `moe_half_body`."""
comptime ST_QL_HC_B_WRITE: Int = 141
comptime ST_QL_BAR_COMPRESS: Int = 142
"""`global_barrier` after `qsa_compress_keys_pool_npu`: the next event on core 0
(`ST_QL_BLOCK_SCORE`) is block_score alone, without the compress wait."""
comptime ST_QL_SELECT_SORT: Int = 143
"""Inside `qsa_select_body`, per selected row: the ranking and expansion
are done, the selection's DMA copies follow. Only threads that own a row
emit it (an optional stage)."""
comptime ST_QL_BAR_SCORE: Int = 144
"""`global_barrier` after `qsa_block_score_pool_npu_hmx`: separates the cores'
wait for core 0's block_score from the select that follows."""
comptime ST_QL_ATTN_BLOCKS: Int = 145
"""Inside `_msa_selected_entry` at decode: this core's slice of the selected
key tiles is done (prologue, Q load and the block loop). Only the threads
in `FA_THREAD_MASK_SB` emit it (an optional stage)."""
comptime ST_QL_ATTN_MERGE: Int = 146
"""Inside `_msa_selected_entry` at decode: the cross-core reduction of the
key-split partials is done; the root's row store follows. Optional, as
`ST_QL_ATTN_BLOCKS`."""
comptime ST_QL_SELECT_BOUND: Int = 147
"""Inside `qsa_select_body` at decode (`QWEN4_EXP_QSA_SELECT_POSITIONAL`), per
row of more than 512 blocks: the score row is in VTCM and the exact top-512
bound is found and listed by position."""

comptime ST_QL_BAR_IDXK: Int = 148
"""`global_barrier` after the raw-key store and index rope, before compression: stage `ST_QL_COMPRESS_KEYS` no longer includes the wait for the slowest core of the stages before it."""
comptime ST_QL_CK_GAMMA: Int = 149
"""Inside `qsa_compress_keys_pool_npu` (core with a block to compress): the gamma DMA is waited and the team synced. Optional."""
comptime ST_QL_CK_FIRST: Int = 150
"""Inside compress: the first wave's raw keys and frequency rows have arrived (DMA waits and the wave barrier). Optional."""
comptime ST_QL_CK_MEAN: Int = 151
"""Inside compress, HVX lane: pooled mean and sum of squares done. Optional."""
comptime ST_QL_CK_NORM: Int = 152
"""Inside compress, HVX lane: RMS norm done. Optional."""
comptime ST_QL_CK_COMPUTE: Int = 153
"""Inside compress, HVX lane: rope and store of the block done. Optional."""
comptime ST_QL_CK_DRAIN: Int = 154
"""Inside compress: the lanes' stores are drained (`_syncht`). Optional."""

comptime ST_QL_INDEX_ROPE: Int = 155
"""The decode index-query rope is done and stored (before the raw-key store).
Optional."""


@always_inline
def _read_utimer() -> UInt64:
    """The 19.2 MHz UTIMER, which every core of the SoC reads alike."""
    return inlined_assembly[
        "$0=c31:30", UInt64, constraints="=r", has_side_effect=True
    ]()


@always_inline
def _slot_index() -> Int:
    return Int(npu_core_idx()) * NPU_NUM_THREADS + Int(npu_thread_idx())


@always_inline
def _state() -> Pointer[UInt32, MutUnsafeAnyOrigin]:
    """The calling thread's state line, at the top of the core's VTCM (or
    `GLM53_STATE_OFFSET` bytes below it: the DSA layer's stages use the top; by
    default 1.5 MiB on aic100, 3 MiB on aic200, an untuned guess)."""
    var top = qshim_get_base_vtcm_addr().unsafe_offset(
        Int(qshim_get_vtcm_size()) - _STATE_OFFSET
    )
    return top.unsafe_offset(
        -(NPU_NUM_THREADS - Int(npu_thread_idx())) * _STATE_LINE_BYTES
    ).unsafe_bitcast[UInt32]()


@always_inline
def _slot(tail: Int) -> Pointer[UInt64, MutUnsafeAnyOrigin]:
    return Pointer[UInt64, MutUnsafeAnyOrigin](
        unsafe_from_address=tail + _slot_index() * GLM53_TRACE_SLOT_WORDS * 8
    )


@always_inline
def glm53_stamp_open(tail: Pointer[UInt8, MutUnsafeAnyOrigin]):
    """Points this thread's trace at its slot of the DDR region `tail` and
    records the entry. Every thread calls it first thing."""
    comptime if DRAGONFLY_LAYER_STAMP:
        comptime assert (
            not GLM53_LAYER_STAMP
            or _STATE_OFFSET == DRAGONFLY_VTCM_BYTES * 3 // 16
            or get_defined_int["GLM53_STATE_OFFSET", -1]() >= 0
        ), (
            "a GLM53_LAYER_STAMP build must keep the state lines at the GLM"
            " offset (3/16 of the VTCM below the top) unless GLM53_STATE_OFFSET"
            " is given"
        )
        var cycle = read_cycle_counter()
        var utimer = _read_utimer()
        var state = _state()
        state.unsafe_offset(_STATE_WORD_COUNT)[] = 0
        state.unsafe_offset(_STATE_WORD_TAIL)[] = UInt32(Int(tail))
        state.unsafe_offset(_STATE_WORD_LIVE)[] = _LIVE_KEY
        var slot = _slot(Int(tail))
        slot.unsafe_offset(1)[] = cycle
        slot.unsafe_offset(3)[] = UInt64(Int(npu_core_idx())) | (
            UInt64(Int(npu_thread_idx())) << 16
        )
        slot.unsafe_offset(4)[] = GLM53_TRACE_MAGIC
        slot.unsafe_offset(5)[] = utimer


@always_inline
def glm53_stamp(id: Int):
    """Records that this thread has reached the end of stage `id`."""
    comptime if DRAGONFLY_LAYER_STAMP:
        var cycle = read_cycle_counter()
        var state = _state()
        if state.unsafe_offset(_STATE_WORD_LIVE)[] != _LIVE_KEY:
            return
        var n = Int(state.unsafe_offset(_STATE_WORD_COUNT)[])
        state.unsafe_offset(_STATE_WORD_COUNT)[] = UInt32(n + 1)
        if n < GLM53_TRACE_SLOT_WORDS - GLM53_TRACE_HDR_WORDS:
            _slot(Int(state.unsafe_offset(_STATE_WORD_TAIL)[])).unsafe_offset(
                GLM53_TRACE_HDR_WORDS + n
            )[] = (UInt64(id) << 56) | (cycle & 0x00FFFFFFFFFFFFFF)


@always_inline
def glm53_stamp_close():
    """Writes the slot header's end of the launch. Every thread calls it
    last."""
    comptime if DRAGONFLY_LAYER_STAMP:
        var cycle = read_cycle_counter()
        var utimer = _read_utimer()
        var state = _state()
        var slot = _slot(Int(state.unsafe_offset(_STATE_WORD_TAIL)[]))
        slot.unsafe_offset(0)[] = UInt64(
            state.unsafe_offset(_STATE_WORD_COUNT)[]
        )
        slot.unsafe_offset(2)[] = cycle
        slot.unsafe_offset(6)[] = utimer
        state.unsafe_offset(_STATE_WORD_LIVE)[] = 0
