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

"""Chunked Mamba-2 SSD prefill scan (varlen, in-place state pool).

The serial kernel in `mamba2_ssd_scan.mojo` walks every token of a sequence
one after another, which leaves a long prefill latency bound. This module
computes the same recurrence with the chunked state-space-duality algorithm of
the Mamba-2 paper (the same decomposition as `mamba_chunk_scan_combined`):

Each sequence is cut into chunks of `CHUNK = 256` tokens. For a chunk, with
`a_t = A * dt_t` and `cs_i = sum_{j <= i} a_j` (the within-chunk cumulative
log decay, in log2 units):

  1. `ssd_chunk_cumsum`: `dt_t` (softplus of `dt + dt_bias`) and `cs`.
  2. `ssd_chunk_state`: the state each chunk adds on its own,
     `S_c[p, n] = sum_t exp(cs_last - cs_t) * dt_t * x[t, p] * B[t, n]`.
  3. `ssd_state_passing`: a short serial scan over the chunks of a sequence,
     `S'_c = exp(cs_last_c) * S'_{c-1} + S_c`, seeded from the pool slot when
     the sequence has an initial state. It stores the state entering each
     chunk and writes the final state back to the pool.
  4. `ssd_chunk_output`: `y = exp(cs_i) * C_i S'_{c-1}`
     `+ sum_{j <= i} (C_i . B_j) exp(cs_i - cs_j) dt_j x_j + D x_i`.
     The first term is the carry from earlier chunks and the second is the
     masked-decay attention inside the chunk.

The GEMMs run on tensor cores (`m16n8k16`, bf16 operands, fp32 accumulation).
`x`, `B` and `C` are already bf16; the decayed score matrix and the chunk
states are rounded to bf16 for their GEMMs, as in the Triton reference
kernels. The decays, `dt`, the cumulative sums and the state-passing scan stay
in fp32, and the pool is rounded once at the final write-back like the serial
kernel. The serial kernel stays in charge of decode, verify and short
launches.

In-forward checkpoints (`state_space.mamba2_checkpoints`) cost no change to
any output or to the final state. The state after a row's first `t` tokens is
the state entering chunk `t / CHUNK` when `t` ends a chunk. Otherwise it is
what a forward cut at `t` computes for its last, partial chunk: the chunk
table gets one more slot per such checkpoint, the partial chunk
`[t - t % CHUNK, t)` with its owner -1, after the used slots. The cumsum and
chunk state kernels run it as any slot, the output kernels skip it, and the
state passing folds it into the state entering its chunk with the same fma a
cut forward ends on, so the checkpoint is that forward's final state bit for
bit.
"""

from max.gpu import WARP_SIZE, block_idx, thread_idx
from max.gpu.compute.mma import ld_matrix, mma
from max.gpu.host import DeviceContext, GridBlockLaunchConfig
from max.gpu.sync import barrier
from std.math import ceildiv, divmod, exp2, fma
from std.memory import unsafe_stack_allocation
from std.sys.info import align_of
from layout import (
    Coord,
    ImmTileTensor,
    TensorEngine,
    TensorLayout,
    TileTensor,
    row_major,
)
from state_space.mamba2_ssd_out_sm100 import (
    ssd_out_sm100,
    ssd_out_sm100_supported,
)
from state_space.mamba2_ssd_state_sm100 import ssd_state_sm100
from state_space.mamba2_ssd_out_mi355 import (
    ssd_out_mi355,
    ssd_out_mi355_supported,
)
from state_space.mamba2_ssd_state_mi355 import ssd_state_mi355
from state_space.mamba2_ssd_scan import (
    _HeadScalars,
    _use_initial_state,
    _write_final_state,
)
from state_space.mamba2_checkpoints import (
    Checkpoints,
    checkpoint_bound,
)
from state_space.row_rule import commit_len, is_prefill_row

comptime CHUNK = 256
"""Tokens per chunk."""
comptime TILE = 64
"""Head-dim and row tile of a thread block."""
comptime NUM_THREADS = 256
"""Threads of the state-passing kernel."""
comptime OUT_THREADS = 128
"""Threads of the tensor-core kernels (4 warps)."""
comptime NUM_WARPS = OUT_THREADS // WARP_SIZE
comptime MMA_M = 16
"""Rows of an `m16n8k16` MMA (and the rows of the tile each warp owns)."""
comptime MMA_N = 8
"""Columns of an `m16n8k16` MMA."""
comptime MMA_K = 16
"""Reduction depth of an `m16n8k16` MMA."""
comptime HALF = 8
"""Offset of the second half (rows `g + 8`, columns `+ 8`) of a fragment."""
comptime QUAD = 4
"""Lanes that share a fragment row; lane `l` holds row `l // QUAD`."""
comptime LDM_ROWS = 8
"""Rows of one 8x8 `ldmatrix` tile (lanes `l % 8` address its rows)."""
comptime VEC = 8
"""Elements of one 16-byte bf16 vector load or store."""
comptime F32_VEC = 4
"""Elements of one 16-byte fp32 vector load or store."""
comptime FRAG_C = 4
"""Accumulator values per lane of an `m16n8k16` MMA."""
comptime SMEM_PAD = 8
"""Row padding (bf16 elements) of the shared tiles, against bank conflicts."""
comptime MIN_AVG_SEQ_LEN = 128
"""Average sequence length from which the chunked scan beats the serial one."""
comptime GROUPED_CB_AUTO = 0
"""Selects grouped score reuse only for the validated amortization regime."""
comptime GROUPED_CB_OFF = 1
"""Disables grouped score precomputation."""
comptime GROUPED_CB_ON = 2
"""Forces grouped score precomputation for explicit comparisons."""
comptime SLAB_ALIGN = 256
"""Bytes between the regions of the scratch slab, the alignment of a fresh
allocation."""


def _slab_region(bytes: Int) -> Int:
    """Returns `bytes` rounded up to `SLAB_ALIGN`."""
    return ceildiv(bytes, SLAB_ALIGN) * SLAB_ALIGN


def chunked_slots(
    total_len: Int,
    batch: Int,
    checkpoint_slots: Int = 0,
    num_draft_tokens: Int = 0,
) -> Int:
    """Returns an upper bound on the number of chunk slots of a launch.

    Each sequence adds at most one partial chunk to `total_len / CHUNK`. Each
    in-forward checkpoint of a prefill row adds at most one more, and a
    prefill row has at least `num_draft_tokens + 2` tokens, so at most
    `total_len / (num_draft_tokens + 2)` rows take checkpoints.
    """
    var prefill_rows = min(batch, total_len // (num_draft_tokens + 2))
    return ceildiv(total_len, CHUNK) + batch + prefill_rows * checkpoint_slots


def chunk_table_len(slots: Int, batch: Int, checkpoint_slots: Int) -> Int:
    """Returns the int32 entries of a launch's chunk table (`ssd_chunk_map`)."""
    return 3 * slots + 2 * batch + 1 + 2 * batch * checkpoint_slots


def use_chunked_ssd(
    total_len: Int, batch: Int, head_dim: Int, min_tokens: Int
) -> Bool:
    """Returns whether a launch should take the chunked scan over the serial one.

    The chunk setup costs a fixed ~0.2 ms, so the launch needs at least
    `min_tokens` tokens in total and an average sequence of at least `MIN_AVG_SEQ_LEN` tokens:
    a batch of short verify or decode rows stays on the serial kernel.
    `head_dim` must be a multiple of `TILE`.
    """
    return head_dim % TILE == 0 and total_len >= max(
        min_tokens, MIN_AVG_SEQ_LEN * batch
    )


def use_grouped_cb_ssd(
    total_len: Int, batch: Int, nheads: Int, head_dim: Int, ngroups: Int
) -> Bool:
    """Returns shape eligibility for amortized grouped score precomputation.

    The caller separately gates the architecture, device name and dtypes.
    With head and state dimensions 128, eight heads per group bound the extra
    fp32 score scratch to half of the existing chunk-state scratch. Long
    average rows and sufficient head-token work amortize the additional
    allocation/launch.
    """
    if batch <= 0 or nheads <= 0 or ngroups <= 0 or head_dim != 2 * TILE:
        return False
    var heads_per_group, remainder = divmod(nheads, ngroups)
    return (
        remainder == 0
        and heads_per_group >= 8
        and total_len // batch >= 32 * CHUNK
        and total_len >= ceildiv(1024 * CHUNK, nheads)
    )


def ssd_chunk_map[
    SLT: TensorLayout,
    SEngine: TensorEngine,
    QLT: TensorLayout,
    QEngine: TensorEngine,
    ROW_RULE: Bool = False,
    CHECKPOINT: Bool = False,
](
    slots_i: Int32,
    batch_i: Int32,
    num_draft_tokens: Int32,
    info: TileTensor[.int32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    query_start_loc: TileTensor[
        .int32, QLT, ImmUnsafeUntrackedOrigin, Engine=QEngine
    ],
    checkpoint_slots: Int32,
    checkpoint_tokens_addr: Int64,
):
    """Builds the chunk table of the launch (one thread).

    `info` holds, in order: `slots` chunk start tokens, `slots` chunk
    lengths (0 for an unused slot), `slots` owning sequences, then `batch`
    first-chunk slots and `batch` chunk counts, the state slots (the used
    slots and the checkpoints' partial chunks after them), then `batch x C`
    checkpoint chunks (the chunk of the row each checkpoint lands in, -1 for
    none) and `batch x C` partial-chunk slots (-1 for a checkpoint that ends
    a chunk, or none). Under `ROW_RULE` a prefill row maps only its
    real tokens and a short row gets no chunk: a serial launch beside this
    one scans it, and checks and writes its checkpoints.

    Under `CHECKPOINT` each mapped row's checkpoint tokens are checked
    (`state_space.mamba2_checkpoints`), and a malformed request traps.
    """
    var slots = Int(slots_i)
    var batch = Int(batch_i)
    if thread_idx.x != 0:
        return
    var k = Int(num_draft_tokens)
    var next = 0
    for b in range(batch):
        var s = Int(query_start_loc[b])
        var e = Int(query_start_loc[b + 1])
        var row_len = e - s
        var real = (
            commit_len(row_len, k) if is_prefill_row(row_len, k) else 0
        ) if ROW_RULE else row_len
        var n = ceildiv(max(real, 0), CHUNK)
        info.store((3 * slots + b,), Int32(next))
        info.store((3 * slots + batch + b,), Int32(n))
        for c in range(n):
            var start = s + c * CHUNK
            info.store((next,), Int32(start))
            info.store((slots + next,), Int32(min(CHUNK, s + real - start)))
            info.store((2 * slots + next,), Int32(b))
            next += 1
    comptime if CHECKPOINT:
        var checkpoints = Checkpoints(
            Int(checkpoint_slots), 0, batch, Int(checkpoint_tokens_addr), 0
        )
        var cbase = 3 * slots + 2 * batch + 1
        for b in range(batch):
            var s = Int(query_start_loc[b])
            var row_len = Int(query_start_loc[b + 1]) - s
            var bound = checkpoint_bound(row_len, k)
            var mapped = True
            comptime if ROW_RULE:
                mapped = is_prefill_row(row_len, k)
            if mapped:
                checkpoints.check(b, bound)
            for c in range(checkpoints.slots):
                var t = checkpoints.token(b, c)
                var chunk = -1
                var entry = -1
                if mapped and t > 0 and t < bound:
                    var rem = t % CHUNK
                    chunk = t // CHUNK
                    if rem != 0:
                        entry = next
                        info.store((next,), Int32(s + t - rem))
                        info.store((slots + next,), Int32(rem))
                        # No sequence owns it: the output skips it.
                        info.store((2 * slots + next,), Int32(-1))
                        next += 1
                var at = cbase + b * checkpoints.slots + c
                info.store((at,), Int32(chunk))
                info.store((at + batch * checkpoints.slots,), Int32(entry))
    info.store((3 * slots + 2 * batch,), Int32(next))
    for slot in range(next, slots):
        info.store((slots + slot,), Int32(0))


def ssd_chunk_cumsum[
    kernel_dtype: DType,
    A_LT: TensorLayout,
    D_LT: TensorLayout,
    dt_bias_LT: TensorLayout,
    Engine: TensorEngine,
    SLT: TensorLayout,
    SEngine: TensorEngine,
    DtFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int) -> SIMD[kernel_dtype, width],
    dt_softplus: Bool,
](
    slots_i: Int32,
    A: TileTensor[kernel_dtype, A_LT, ImmUnsafeUntrackedOrigin, Engine=Engine],
    D: TileTensor[kernel_dtype, D_LT, ImmUnsafeUntrackedOrigin, Engine=Engine],
    dt_bias: TileTensor[
        kernel_dtype, dt_bias_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    info: TileTensor[.int32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    cs: TileTensor[.float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    delta_out: TileTensor[
        .float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine
    ],
    dt_fn: DtFn,
):
    """Writes `dt` and the inclusive cumulative log2 decay of every chunk.

    Grid `(slots, nheads)`, block `CHUNK` threads, one token each.
    """
    var slots = Int(slots_i)
    var slot = block_idx.x
    var h = block_idx.y
    var i = thread_idx.x
    var length = Int(info[slots + slot])
    if length == 0:
        return
    var start = Int(info[slot])
    var head = _HeadScalars.load(A, D, dt_bias, h)

    var scan = unsafe_stack_allocation[
        CHUNK, DType.float32, address_space=.shared, alignment=16
    ]()
    var delta = Float32(0)
    var a = Float32(0)
    if i < length:
        delta = head.delta[dt_softplus](
            dt_fn[1, 1](start + i, h).cast[.float32]()
        )
        a = head.A * delta
    scan.unsafe_offset(i)[] = a
    barrier()
    # Hillis-Steele inclusive scan over the chunk.
    var off = 1
    while off < CHUNK:
        var v = scan.unsafe_offset(i)[]
        if i >= off:
            v += scan.unsafe_offset(i - off)[]
        barrier()
        scan.unsafe_offset(i)[] = v
        barrier()
        off *= 2
    var base = (h * slots + slot) * CHUNK + i
    cs.store((base,), scan.unsafe_offset(i)[])
    delta_out.store((base,), delta)


def ssd_chunk_state[
    kernel_dtype: DType,
    SLT: TensorLayout,
    SEngine: TensorEngine,
    XFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    BFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    DSTATE: Int,
](
    slots_i: Int32,
    nheads_i: Int32,
    head_dim_i: Int32,
    ngroups_i: Int32,
    info: TileTensor[.int32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    cs: TileTensor[.float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    delta_in: TileTensor[
        .float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine
    ],
    states: TileTensor[.float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    x_fn: XFn,
    b_fn: BFn,
):
    """Computes the state each chunk contributes by itself, on tensor cores.

    `states[slot, h, p, n] = sum_t exp2(cs_last - cs_t) dt_t x[t, p] B[t, n]`.
    Grid `(slots, nheads, head_dim / TILE)`, block `OUT_THREADS` (4 warps, 16
    rows of `p` each). The reduction runs over `t` in tiles of 64 tokens that
    stay `[t][p]` and `[t][n]` in shared memory: `ldmatrix.trans` turns them
    into the MMA fragments.
    """
    comptime assert kernel_dtype == .bfloat16, "tensor-core path is bf16"
    comptime LDK = DSTATE + SMEM_PAD
    comptime LDX = TILE + SMEM_PAD
    comptime TT = 64
    comptime NT = DSTATE // MMA_N
    var slots = Int(slots_i)
    var nheads = Int(nheads_i)
    var head_dim = Int(head_dim_i)
    var ngroups = Int(ngroups_i)
    var slot = block_idx.x
    var h = block_idx.y
    var p_base = block_idx.z * TILE
    var tid = thread_idx.x
    var warp = tid // WARP_SIZE
    var lane = tid % WARP_SIZE
    var g = lane // QUAD
    var t4 = lane % QUAD
    var length = Int(info[slots + slot])
    if length == 0:
        return
    var start = Int(info[slot])
    var group_id = h // (nheads // ngroups)
    var sbase = (h * slots + slot) * CHUNK
    var cs_last = cs.load[width=1]((sbase + length - 1,))

    var Xs = unsafe_stack_allocation[
        TT * LDX,
        DType.bfloat16,
        address_space=.shared,
        alignment=16,
    ]()
    var Bs = unsafe_stack_allocation[
        TT * LDK,
        DType.bfloat16,
        address_space=.shared,
        alignment=16,
    ]()
    var scale_s = unsafe_stack_allocation[
        CHUNK, DType.float32, address_space=.shared, alignment=16
    ]()
    comptime for r in range(CHUNK // OUT_THREADS):
        var k = tid + r * OUT_THREADS
        scale_s.unsafe_offset(k)[] = exp2(
            cs_last - cs.load[width=1]((sbase + k,))
        ) * (delta_in.load[width=1]((sbase + k,)))
    barrier()

    var acc = Array[SIMD[.float32, FRAG_C], NT](fill=0)
    var m = lane // LDM_ROWS
    for t0 in range(0, length, TT):
        comptime for r in range(TT * TILE // VEC // OUT_THREADS):
            var e = tid + r * OUT_THREADS
            var t = e // (TILE // VEC)
            var p8 = (e % (TILE // VEC)) * VEC
            var v = SIMD[.float32, VEC](0)
            if t0 + t < length:
                v = (
                    x_fn[VEC, 1](start + t0 + t, h, p_base + p8).cast[
                        .float32
                    ]()
                    * scale_s.unsafe_offset(t0 + t)[]
                )
            Xs.unsafe_store[alignment=16](t * LDX + p8, v.cast[.bfloat16]())
        comptime for r in range(TT * DSTATE // VEC // OUT_THREADS):
            var e = tid + r * OUT_THREADS
            var t = e // (DSTATE // VEC)
            var n8 = (e % (DSTATE // VEC)) * VEC
            var v = SIMD[kernel_dtype, VEC](0)
            if t0 + t < length:
                v = b_fn[VEC, VEC](start + t0 + t, group_id, n8)
            Bs.unsafe_store[alignment=16](t * LDK + n8, v.cast[.bfloat16]())
        barrier()
        comptime for ks in range(TT // MMA_K):
            # A = X'^T (p x t) from the [t][p] tile.
            var a = ld_matrix[8, transpose=True](
                Xs.unsafe_offset(
                    (ks * MMA_K + lane % LDM_ROWS + (m // 2) * HALF) * LDX
                )
                .unsafe_offset(warp * MMA_M)
                .unsafe_offset((m % 2) * HALF)
            )
            comptime for np in range(NT // 2):
                # Two n8 tiles of B (t x n) per x4 load.
                var bq = ld_matrix[8, transpose=True](
                    Bs.unsafe_offset(
                        (ks * MMA_K + lane % LDM_ROWS + (m % 2) * HALF) * LDK
                    )
                    .unsafe_offset(np * MMA_K)
                    .unsafe_offset((m // 2) * HALF)
                )
                var b0 = SIMD[.bfloat16, 4](bq[0], bq[1], bq[2], bq[3])
                var b1 = SIMD[.bfloat16, 4](bq[4], bq[5], bq[6], bq[7])
                mma(acc[np * 2], a, b0, acc[np * 2])
                mma(acc[np * 2 + 1], a, b1, acc[np * 2 + 1])
        barrier()

    comptime for nt in range(NT):
        comptime for half in range(2):
            var p = p_base + warp * MMA_M + g + half * HALF
            states.store[alignment=8](
                (
                    ((slot * nheads + h) * head_dim + p) * DSTATE
                    + nt * MMA_N
                    + t4 * 2,
                ),
                SIMD[.float32, 2](acc[nt][half * 2], acc[nt][half * 2 + 1]),
            )


@no_inline
def _pass_checkpoint[
    state_dtype: DType,
    SLT: TensorLayout,
    SEngine: TensorEngine,
    //,
    DSTATE: Int,
    VPT: Int,
](
    checkpoints: Checkpoints,
    info: ImmTileTensor[.int32, SLT, _, Engine=SEngine],
    cs: ImmTileTensor[.float32, SLT, _, Engine=SEngine],
    states: ImmTileTensor[.float32, SLT, _, Engine=SEngine],
    ssm_pool: TileTensor[mut=True, state_dtype, ...],
    state: Array[SIMD[.float32, F32_VEC], VPT],
    slots: Int,
    b: Int,
    h: Int,
    ck: Int,
    e0: Int,
    pn: Int,
    base: Int,
    slot_stride: Int,
):
    """Stores row `b`'s checkpoint `ck` from `state`, the state entering the
    chunk it lands in: as it is when the checkpoint ends that chunk's
    predecessor, else folded with the checkpoint's partial chunk the way the
    last chunk of a forward cut there is, rounded as the final state is."""
    comptime VS = NUM_THREADS * F32_VEC
    comptime pool_align = align_of[SIMD[state_dtype, F32_VEC]]()
    var part = Int(
        info[
            3 * slots
            + 2 * checkpoints.batch
            + 1
            + (checkpoints.batch + b) * checkpoints.slots
            + ck
        ]
    )
    var row = checkpoints.row(b, ck)
    var decay = Float32(0)
    if part >= 0:
        decay = exp2(
            cs.load[width=1](
                ((h * slots + part) * CHUNK + Int(info[slots + part]) - 1,)
            )
        )
    comptime for v in range(VPT):
        var e = e0 + v * VS
        if e < pn:
            var value = state[v]
            if part >= 0:
                value = fma(
                    state[v],
                    SIMD[.float32, F32_VEC](decay),
                    states.load[width=4, alignment=16](
                        (part * slot_stride + base + e,)
                    ),
                )
            ssm_pool.store[alignment=pool_align](
                (row, h, e // DSTATE, e % DSTATE),
                value.cast[state_dtype](),
            )


def ssd_state_passing[
    kernel_dtype: DType,
    state_dtype: DType,
    SLT: TensorLayout,
    SEngine: TensorEngine,
    pool_LT: TensorLayout,
    has_initial_state_LT: TensorLayout,
    update_state_LT: TensorLayout,
    Engine: TensorEngine,
    SlotFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int) -> SIMD[.uint32, width],
    DSTATE: Int,
    VPT: Int = 1,
    entry_bf16: Bool = False,
    ROW_RULE: Bool = False,
    CHECKPOINT: Bool = False,
](
    slots_i: Int32,
    batch_i: Int32,
    nheads_i: Int32,
    head_dim_i: Int32,
    info: TileTensor[.int32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    cs: TileTensor[.float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    states: TileTensor[.float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    ssm_pool: TileTensor[
        state_dtype, pool_LT, MutUnsafeUntrackedOrigin, Engine=Engine
    ],
    has_initial_state: TileTensor[
        .bool, has_initial_state_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    update_state: TileTensor[
        .bool, update_state_LT, ImmUnsafeUntrackedOrigin, Engine=Engine
    ],
    entry_addr: Int64,
    checkpoint_slots: Int32,
    checkpoint_layer: Int32,
    checkpoint_tokens_addr: Int64,
    checkpoint_rows_addr: Int64,
    slot_fn: SlotFn,
):
    """Passes the state across the chunks of each sequence.

    Replaces `states[c]` with the state entering chunk `c` and writes the final
    state to the pool slot. Grid `(ceil(head_dim * DSTATE / F32_VEC /
    NUM_THREADS / VPT), nheads, batch)`, block `NUM_THREADS`; a thread owns
    `VPT` runs of four contiguous `n`, `NUM_THREADS * F32_VEC` apart.

    The pass is bound by DRAM once the states outgrow L2, so the block reads
    the sequence's chunk decays into shared memory once, and each thread has
    the next `PASS_U` chunks' loads in flight before the dependent chain uses
    them. `VPT` 4 gives each thread more independent loads when batch x heads
    fills the GPU; 1 keeps more blocks for a few long sequences.

    Under `CHECKPOINT` it also stores each checkpoint of the sequence to its
    pool row (`checkpoint_rows[layer, b, c]`): the state entering chunk
    `t / CHUNK` when `t` ends a chunk, else that state folded with the
    checkpoint's partial chunk the way the last chunk of a forward cut at `t`
    is, `fma(state, exp2(cs_last), S)`, rounded as the final state is.
    """
    comptime PASS_U = 4
    comptime VS = NUM_THREADS * F32_VEC
    var slots = Int(slots_i)
    var batch = Int(batch_i)
    var nheads = Int(nheads_i)
    var head_dim = Int(head_dim_i)
    comptime pool_align = align_of[SIMD[state_dtype, F32_VEC]]()
    var h = Int(block_idx.y)
    var b = Int(block_idx.z)
    var tid = Int(thread_idx.x)
    var pn = head_dim * DSTATE
    var e0 = Int(block_idx.x) * VPT * VS + tid * F32_VEC
    var nch = Int(info[3 * slots + batch + b])
    if nch == 0:
        return
    var first = Int(info[3 * slots + b])
    var pool_slot = Int(slot_fn[1, 1](b))
    # The decay across each chunk, shared by every thread of the block.
    var decay_s = unsafe_stack_allocation[
        NUM_THREADS, DType.float32, address_space=.shared, alignment=16
    ]()

    var state = Array[SIMD[.float32, F32_VEC], VPT](fill=0)
    if _use_initial_state(has_initial_state, b):
        comptime for v in range(VPT):
            var e = e0 + v * VS
            if e < pn:
                state[v] = ssm_pool.load[width=4, alignment=pool_align](
                    (pool_slot, h, e // DSTATE, e % DSTATE)
                ).cast[.float32]()
    var base = h * pn
    var slot_stride = nheads * pn
    # A checkpoint ends a segment of the chunks: the chunk loop runs up to
    # the chunk the checkpoint lands in, stores it from the state entering
    # that chunk, and goes on, so the loop holds no checkpoint code and
    # keeps the plain pass's registers.
    var lo = 0
    var ck = 0
    while True:
        var hi = nch
        comptime if CHECKPOINT:
            if ck < Int(checkpoint_slots):
                # -1: none (the map checked the request).
                var chunk = Int(
                    info[
                        3 * slots
                        + 2 * batch
                        + 1
                        + b * Int(checkpoint_slots)
                        + ck
                    ]
                )
                if chunk >= 0:
                    hi = chunk

        for c0 in range(lo, hi, NUM_THREADS):
            var n_here = min(NUM_THREADS, hi - c0)
            if tid < n_here:
                var slot = first + c0 + tid
                var length = Int(info[slots + slot])
                decay_s.unsafe_offset(tid)[] = exp2(
                    cs.load[width=1](((h * slots + slot) * CHUNK + length - 1,))
                )
            barrier()
            for c in range(0, n_here, PASS_U):
                # Issue the loads of PASS_U chunks before the dependent chain.
                var s_c = Array[SIMD[.float32, F32_VEC], PASS_U * VPT](fill=0)
                comptime for u in range(PASS_U):
                    if c + u < n_here:
                        var off = (first + c0 + c + u) * slot_stride + base
                        comptime for v in range(VPT):
                            var e = e0 + v * VS
                            if e < pn:
                                s_c[u * VPT + v] = states.load[
                                    width=4, alignment=16
                                ]((off + e,))
                comptime for u in range(PASS_U):
                    if c + u < n_here:
                        var off = (first + c0 + c + u) * slot_stride + base
                        var d = SIMD[.float32, F32_VEC](
                            decay_s.unsafe_offset(c + u)[]
                        )
                        comptime for v in range(VPT):
                            var e = e0 + v * VS
                            if e < pn:
                                comptime if entry_bf16:
                                    Pointer[BFloat16, MutUnsafeUntrackedOrigin](
                                        unsafe_from_address=Int(entry_addr)
                                    ).unsafe_offset(off + e).unsafe_store[
                                        alignment=8
                                    ](
                                        0, state[v].cast[.bfloat16]()
                                    )
                                else:
                                    states.store[alignment=16](
                                        (off + e,), state[v]
                                    )
                                state[v] = fma(state[v], d, s_c[u * VPT + v])
            barrier()
        comptime if CHECKPOINT:
            if hi < nch:
                _pass_checkpoint[DSTATE, VPT](
                    Checkpoints(
                        Int(checkpoint_slots),
                        Int(checkpoint_layer),
                        batch,
                        Int(checkpoint_tokens_addr),
                        Int(checkpoint_rows_addr),
                    ),
                    info.as_imm(),
                    cs.as_imm(),
                    states.as_imm(),
                    ssm_pool,
                    state,
                    slots,
                    b,
                    h,
                    ck,
                    e0,
                    pn,
                    base,
                    slot_stride,
                )
                ck += 1
                lo = hi
                continue
        break
    # Under ROW_RULE only a prefill row has chunks, and its last chunk
    # ends at the commit point, so the state lands there whatever the flag.
    var write_state = _write_final_state(update_state, b) or ROW_RULE
    if write_state:
        comptime for v in range(VPT):
            var e = e0 + v * VS
            if e < pn:
                ssm_pool.store[alignment=pool_align](
                    (pool_slot, h, e // DSTATE, e % DSTATE),
                    state[v].cast[state_dtype](),
                )


@always_inline
def _ld2(ptr: Pointer[Scalar[.bfloat16], ...], off: Int) -> SIMD[.bfloat16, 2]:
    return ptr.unsafe_load[width=2, alignment=4](off)


@always_inline
def _frag_a(
    ptr: Pointer[Scalar[.bfloat16], ...], row: Int, col: Int, ld: Int
) -> SIMD[.bfloat16, 8]:
    """Loads this lane's A fragment (16 x 16, row major) of an m16n8k16 MMA.

    `row` is the lane's group row (`lane // QUAD`) and `col` its first k column
    (`lane % QUAD * 2`), both already offset to the fragment's origin.
    """
    var a = SIMD[.bfloat16, 8](0)
    a = a.insert[offset=0](_ld2(ptr, row * ld + col))
    a = a.insert[offset=2](_ld2(ptr, (row + HALF) * ld + col))
    a = a.insert[offset=4](_ld2(ptr, row * ld + col + HALF))
    a = a.insert[offset=6](_ld2(ptr, (row + HALF) * ld + col + HALF))
    return a


@always_inline
def _frag_b(
    ptr: Pointer[Scalar[.bfloat16], ...], row: Int, col: Int, ld: Int
) -> SIMD[.bfloat16, 4]:
    """Loads this lane's B fragment (16 x 8) of an m16n8k16 MMA.

    The tile is stored `[n][k]` (k contiguous): `row` is the lane's n
    (`lane // QUAD`) and `col` its first k (`lane % QUAD * 2`).
    """
    var b = SIMD[.bfloat16, 4](0)
    b = b.insert[offset=0](_ld2(ptr, row * ld + col))
    b = b.insert[offset=2](_ld2(ptr, row * ld + col + HALF))
    return b


def ssd_chunk_cb[
    kernel_dtype: DType,
    SLT: TensorLayout,
    SEngine: TensorEngine,
    BFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    CFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    DSTATE: Int,
](
    slots_i: Int32,
    ngroups_i: Int32,
    info: TileTensor[.int32, SLT, ImmUnsafeUntrackedOrigin, Engine=SEngine],
    cb_out: TileTensor[.float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    b_fn: BFn,
    c_fn: CFn,
):
    """Computes undecayed fp32 `C B^T` once per chunk and B/C group.

    Grid `(slots, ngroups, CHUNK / TILE)`, block `OUT_THREADS`. The fragment
    traversal and increasing-k MMA order match `ssd_chunk_output` exactly;
    every fragment the consumer loads, including its masked lanes, is stored.
    """
    comptime assert kernel_dtype == .bfloat16, "tensor-core path is bf16"
    comptime LDK = DSTATE + SMEM_PAD
    comptime KSTEPS = DSTATE // MMA_K
    var slots = Int(slots_i)
    var ngroups = Int(ngroups_i)
    var slot = block_idx.x
    var group_id = block_idx.y
    var rt = block_idx.z
    var tid = thread_idx.x
    var warp, lane = divmod(tid, WARP_SIZE)
    var g, t4 = divmod(lane, QUAD)
    var length = Int(info.load[width=1]((slots + slot,)))
    var i0 = rt * TILE
    # A checkpoint's partial chunk (owner -1) has a state and no output.
    if i0 >= length or Int(info.load[width=1]((2 * slots + slot,))) < 0:
        return
    var start = Int(info.load[width=1]((slot,)))
    var base = (slot * ngroups + group_id) * CHUNK * CHUNK
    var Cs = unsafe_stack_allocation[
        TILE * LDK,
        DType.bfloat16,
        address_space=.shared,
        alignment=16,
    ]()
    var Bs = unsafe_stack_allocation[
        TILE * LDK,
        DType.bfloat16,
        address_space=.shared,
        alignment=16,
    ]()
    comptime for r in range(TILE * DSTATE // VEC // OUT_THREADS):
        var e = tid + r * OUT_THREADS
        var i, n8 = divmod(e, DSTATE // VEC)
        n8 *= VEC
        var v = SIMD[kernel_dtype, VEC](0)
        if i0 + i < length:
            v = c_fn[VEC, VEC](start + i0 + i, group_id, n8)
        Cs.unsafe_store[alignment=16](i * LDK + n8, v.cast[.bfloat16]())
    barrier()

    var r0 = warp * MMA_M
    var a_frag = Array[SIMD[.bfloat16, 8], KSTEPS](fill=0)
    comptime for ks in range(KSTEPS):
        a_frag[ks] = _frag_a(Cs, r0 + g, ks * MMA_K + t4 * 2, LDK)
    var n_jt = min(rt + 1, ceildiv(length, TILE))
    for jt in range(n_jt):
        var j0 = jt * TILE
        comptime for r in range(TILE * DSTATE // VEC // OUT_THREADS):
            var e = tid + r * OUT_THREADS
            var j, n8 = divmod(e, DSTATE // VEC)
            n8 *= VEC
            var v = SIMD[kernel_dtype, VEC](0)
            if j0 + j < length:
                v = b_fn[VEC, VEC](start + j0 + j, group_id, n8)
            Bs.unsafe_store[alignment=16](j * LDK + n8, v.cast[.bfloat16]())
        barrier()
        comptime for sub in range(TILE // MMA_K):
            if jt < rt or sub * MMA_K <= r0 + MMA_M - 1:
                var cb = Array[SIMD[.float32, FRAG_C], 2](fill=0)
                comptime for ks in range(KSTEPS):
                    comptime for n8 in range(MMA_K // MMA_N):
                        var bf = _frag_b(
                            Bs,
                            sub * MMA_K + n8 * MMA_N + g,
                            ks * MMA_K + t4 * 2,
                            LDK,
                        )
                        mma(cb[n8], a_frag[ks], bf, cb[n8])
                comptime for n8 in range(MMA_K // MMA_N):
                    comptime for half in range(2):
                        var i = i0 + r0 + g + half * HALF
                        var j = j0 + sub * MMA_K + n8 * MMA_N + t4 * 2
                        cb_out.store[width=2, alignment=8](
                            (base + i * CHUNK + j,),
                            SIMD[.float32, 2](
                                cb[n8][half * 2], cb[n8][half * 2 + 1]
                            ),
                        )
        barrier()


def ssd_chunk_output[
    kernel_dtype: DType,
    SLT: TensorLayout,
    SEngine: TensorEngine,
    A_LT: TensorLayout,
    D_LT: TensorLayout,
    dt_bias_LT: TensorLayout,
    y_LT: TensorLayout,
    Engine: TensorEngine,
    XFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    BFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    CFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    DSTATE: Int,
    use_grouped_cb: Bool = False,
](
    slots_i: Int32,
    nheads_i: Int32,
    head_dim_i: Int32,
    ngroups_i: Int32,
    D: TileTensor[kernel_dtype, D_LT, ImmUnsafeUntrackedOrigin, Engine=Engine],
    y: TileTensor[kernel_dtype, y_LT, MutUnsafeUntrackedOrigin, Engine=Engine],
    info: TileTensor[.int32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    cs: TileTensor[.float32, SLT, ImmUnsafeUntrackedOrigin, Engine=SEngine],
    delta_in: TileTensor[
        .float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine
    ],
    states: TileTensor[.float32, SLT, MutUnsafeUntrackedOrigin, Engine=SEngine],
    cb_in: TileTensor[.float32, SLT, ImmUnsafeUntrackedOrigin, Engine=SEngine],
    x_fn: XFn,
    b_fn: BFn,
    c_fn: CFn,
):
    """Computes `y` of one 64-row tile of a chunk for one head on tensor cores.

    Grid `(slots, nheads, (CHUNK / TILE) * head_dim / TILE)`, block
    `OUT_THREADS` (4 warps, 16 rows of the tile each). Operands are bf16 and
    accumulation is fp32 (`m16n8k16`). Each warp keeps its `C` fragments in
    registers: the carry-in term `C S'^T` and, per 16 columns, `C B^T` are
    MMAs, the decay mask is applied to the accumulator fragment, which is
    already the A-operand layout of the next MMA `M X`.
    """
    comptime assert kernel_dtype == .bfloat16, "tensor-core path is bf16"
    comptime LDK = DSTATE + SMEM_PAD
    comptime LDX = TILE + SMEM_PAD
    comptime KSTEPS = DSTATE // MMA_K
    comptime ROW_TILES = CHUNK // TILE
    var slots = Int(slots_i)
    var nheads = Int(nheads_i)
    var head_dim = Int(head_dim_i)
    var ngroups = Int(ngroups_i)
    var slot = block_idx.x
    var h = block_idx.y
    var rt = block_idx.z % ROW_TILES
    var p_base = (block_idx.z // ROW_TILES) * TILE
    var tid = thread_idx.x
    var warp = tid // WARP_SIZE
    var lane = tid % WARP_SIZE
    var g = lane // QUAD
    var t4 = lane % QUAD
    var length = Int(info[slots + slot])
    var i0 = rt * TILE
    # A checkpoint's partial chunk (owner -1) has a state and no output.
    if i0 >= length or Int(info[2 * slots + slot]) < 0:
        return
    var start = Int(info[slot])
    var group_id = h // (nheads // ngroups)
    var sbase = (h * slots + slot) * CHUNK
    var D_val = Float32(0)
    if Int(D.dim[0]()) > 0:
        D_val = D.load[width=1]((h,)).cast[.float32]()

    var Cs = unsafe_stack_allocation[
        TILE * LDK,
        DType.bfloat16,
        address_space=.shared,
        alignment=16,
    ]()
    var SBs = unsafe_stack_allocation[
        TILE * LDK,
        DType.bfloat16,
        address_space=.shared,
        alignment=16,
    ]()
    var Xt = unsafe_stack_allocation[
        TILE * LDX,
        DType.bfloat16,
        address_space=.shared,
        alignment=16,
    ]()
    var cs_s = unsafe_stack_allocation[
        CHUNK, DType.float32, address_space=.shared, alignment=16
    ]()
    var dl_s = unsafe_stack_allocation[
        CHUNK, DType.float32, address_space=.shared, alignment=16
    ]()

    # Per-chunk decay vectors, the C tile and the carry-in state tile.
    comptime for r in range(CHUNK // OUT_THREADS):
        var k = tid + r * OUT_THREADS
        cs_s.unsafe_offset(k)[] = cs.load[width=1]((sbase + k,))
        dl_s.unsafe_offset(k)[] = delta_in.load[width=1]((sbase + k,))
    comptime for r in range(TILE * DSTATE // VEC // OUT_THREADS):
        var e = tid + r * OUT_THREADS
        var i = e // (DSTATE // VEC)
        var n8 = (e % (DSTATE // VEC)) * VEC
        var v = SIMD[kernel_dtype, VEC](0)
        if i0 + i < length:
            v = c_fn[VEC, VEC](start + i0 + i, group_id, n8)
        Cs.unsafe_store[alignment=16](i * LDK + n8, v.cast[.bfloat16]())
    comptime for r in range(TILE * DSTATE // F32_VEC // OUT_THREADS):
        var e = tid + r * OUT_THREADS
        var p = e // (DSTATE // F32_VEC)
        var n4 = (e % (DSTATE // F32_VEC)) * F32_VEC
        var s4 = states.load[width=4, alignment=16](
            (((slot * nheads + h) * head_dim + p_base + p) * DSTATE + n4,)
        )
        SBs.unsafe_store[alignment=8](p * LDK + n4, s4.cast[.bfloat16]())
    barrier()

    var r0 = warp * MMA_M
    var acc = Array[SIMD[.float32, FRAG_C], TILE // MMA_N](fill=0)
    var a_frag = Array[SIMD[.bfloat16, 8], KSTEPS](fill=0)
    comptime for ks in range(KSTEPS):
        a_frag[ks] = _frag_a(Cs, r0 + g, ks * MMA_K + t4 * 2, LDK)
        comptime for nt in range(TILE // MMA_N):
            var bf = _frag_b(SBs, nt * MMA_N + g, ks * MMA_K + t4 * 2, LDK)
            mma(acc[nt], a_frag[ks], bf, acc[nt])
    var cs_lo = cs_s.unsafe_offset(i0 + r0 + g)[]
    var cs_hi = cs_s.unsafe_offset(i0 + r0 + g + HALF)[]
    var sc_lo = exp2(cs_lo)
    var sc_hi = exp2(cs_hi)
    comptime for nt in range(TILE // MMA_N):
        acc[nt][0] *= sc_lo
        acc[nt][1] *= sc_lo
        acc[nt][2] *= sc_hi
        acc[nt][3] *= sc_hi
    barrier()

    # Inside the chunk: 64-column tiles of B up to the row tile's diagonal.
    var n_jt = min(rt + 1, ceildiv(length, TILE))
    for jt in range(n_jt):
        var j0 = jt * TILE
        comptime if not use_grouped_cb:
            comptime for r in range(TILE * DSTATE // VEC // OUT_THREADS):
                var e = tid + r * OUT_THREADS
                var j = e // (DSTATE // VEC)
                var n8 = (e % (DSTATE // VEC)) * VEC
                var v = SIMD[kernel_dtype, VEC](0)
                if j0 + j < length:
                    v = b_fn[VEC, VEC](start + j0 + j, group_id, n8)
                SBs.unsafe_store[alignment=16](
                    j * LDK + n8, v.cast[.bfloat16]()
                )
        comptime for r in range(TILE * TILE // VEC // OUT_THREADS):
            var e = tid + r * OUT_THREADS
            var j = e // (TILE // VEC)
            var p8 = (e % (TILE // VEC)) * VEC
            var v = SIMD[kernel_dtype, VEC](0)
            if j0 + j < length:
                v = x_fn[VEC, 1](start + j0 + j, h, p_base + p8)
            comptime for q in range(VEC):
                Xt.unsafe_offset((p8 + q) * LDX + j)[] = v[q].cast[.bfloat16]()
        barrier()
        comptime for sub in range(TILE // MMA_K):
            # Columns past this warp's last row are fully masked.
            if jt < rt or sub * MMA_K <= r0 + MMA_M - 1:
                var cb = Array[SIMD[.float32, FRAG_C], 2](fill=0)
                comptime if use_grouped_cb:
                    comptime for n8 in range(MMA_K // MMA_N):
                        comptime for half in range(2):
                            var i = i0 + r0 + g + half * HALF
                            var j = j0 + sub * MMA_K + n8 * MMA_N + t4 * 2
                            var pair = cb_in.load[width=2, alignment=8](
                                (
                                    ((slot * ngroups + group_id) * CHUNK + i)
                                    * CHUNK
                                    + j,
                                )
                            )
                            cb[n8][half * 2] = pair[0]
                            cb[n8][half * 2 + 1] = pair[1]
                else:
                    comptime for ks in range(KSTEPS):
                        comptime for n8 in range(MMA_K // MMA_N):
                            var bf = _frag_b(
                                SBs,
                                sub * MMA_K + n8 * MMA_N + g,
                                ks * MMA_K + t4 * 2,
                                LDK,
                            )
                            mma(cb[n8], a_frag[ks], bf, cb[n8])
                var m = SIMD[.bfloat16, 8](0)
                comptime for n8 in range(MMA_K // MMA_N):
                    comptime for e in range(4):
                        var i_loc = i0 + r0 + g + (e // 2) * HALF
                        var j_loc = (
                            j0 + sub * MMA_K + n8 * MMA_N + t4 * 2 + (e % 2)
                        )
                        var v = Float32(0)
                        if j_loc <= i_loc:
                            v = (
                                cb[n8][e]
                                * exp2(
                                    cs_s.unsafe_offset(i_loc)[]
                                    - cs_s.unsafe_offset(j_loc)[]
                                )
                                * dl_s.unsafe_offset(j_loc)[]
                            )
                        m[n8 * 4 + e] = v.cast[.bfloat16]()
                comptime for nt in range(TILE // MMA_N):
                    var bf = _frag_b(
                        Xt, nt * MMA_N + g, sub * MMA_K + t4 * 2, LDX
                    )
                    mma(acc[nt], m, bf, acc[nt])
        barrier()

    comptime for half in range(2):
        var i = i0 + r0 + g + half * HALF
        if i < length:
            comptime for nt in range(TILE // MMA_N):
                var p = p_base + nt * MMA_N + t4 * 2
                var xv = x_fn[2, 1](start + i, h, p).cast[.float32]()
                var out = SIMD[.float32, 2](
                    acc[nt][half * 2], acc[nt][half * 2 + 1]
                )
                out = fma(SIMD[.float32, 2](D_val), xv, out)
                y.store[alignment=align_of[kernel_dtype]()](
                    Coord(start + i, h, p), out.cast[kernel_dtype]()
                )


def _use_sm100(
    ctx: DeviceContext,
    nheads: Int,
    ngroups: Int,
    head_dim: Int,
    y: TileTensor,
    D: TileTensor,
    x_addr: Int,
    x_ld: Int,
    b_addr: Int,
    c_addr: Int,
    bc_ld: Int,
) raises -> Bool:
    """Returns whether the sm100 chunk state and output kernels take this
    launch: a B200, P 64, N 128, an even number of heads per group, x, B and
    C as plain rows TMA can read (16-byte aligned, row strides a multiple of
    8 elements), a packed row-major y and a unit-stride (or empty) D. The
    sm100 kernels address y and D as dense arrays."""
    if x_addr == 0 or b_addr == 0 or c_addr == 0:
        return False
    if (
        Int(y.layout.stride[0]().value()) != nheads * head_dim
        or Int(y.layout.stride[1]().value()) != head_dim
        or Int(y.layout.stride[2]().value()) != 1
    ):
        return False
    if Int(D.dim[0]()) > 0 and Int(D.layout.stride[0]().value()) != 1:
        return False
    if not ssd_out_sm100_supported(nheads, ngroups, head_dim, 128):
        return False
    if x_ld % 8 != 0 or bc_ld % 8 != 0:
        return False
    if (x_addr | b_addr | c_addr | Int(y.unsafe_ptr())) % 16 != 0:
        return False
    return ctx.device().get_name() == "NVIDIA B200"


def use_mi355_ssd(
    nheads: Int,
    ngroups: Int,
    head_dim: Int,
    dstate: Int,
    y_addr: Int,
    x_addr: Int,
    x_ld: Int,
    b_addr: Int,
    c_addr: Int,
    bc_ld: Int,
    d_stride: Int,
    y_packed: Bool,
) -> Bool:
    """Returns whether the MI355 chunk state and output kernels can take a
    launch: P 64, N 128, an even number of heads per group, x, B, C and y as
    plain rows read and written 16 bytes a lane (16-byte aligned, row strides
    a multiple of 8 elements), a packed row-major y (`y_packed`: strides
    (H P, P, 1), since the output kernel writes y as dense [T, H, P]), and D,
    if any, contiguous (`d_stride` 1). They are the chunked scan's only path
    on AMD, so a launch they cannot take stays on the serial scan."""
    if x_addr == 0 or b_addr == 0 or c_addr == 0 or d_stride != 1:
        return False
    if not y_packed:
        return False
    if not ssd_out_mi355_supported(nheads, ngroups, head_dim, dstate):
        return False
    if x_ld % 8 != 0 or bc_ld % 8 != 0:
        return False
    return (x_addr | b_addr | c_addr | y_addr) % 16 == 0


def mamba2_ssd_chunked_fwd_inplace_gpu[
    kernel_dtype: DType,
    state_dtype: DType,
    XFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    DtFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int) -> SIMD[kernel_dtype, width],
    BFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    CFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int, Int, Int) -> SIMD[
        kernel_dtype, width
    ],
    SlotFn: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int](Int) -> SIMD[.uint32, width],
    //,
    DSTATE: Int,
    dt_softplus: Bool,
    grouped_cb_mode: Int = GROUPED_CB_AUTO,
    ROW_RULE: Bool = False,
    CHECKPOINT: Bool = False,
](
    ctx: DeviceContext,
    total_len: Int,
    batch: Int,
    ngroups: Int,
    A: TileTensor[mut=False, kernel_dtype, ...],
    D: TileTensor[mut=False, kernel_dtype, ...],
    dt_bias: TileTensor[mut=False, kernel_dtype, ...],
    y: TileTensor[mut=True, kernel_dtype, ...],
    ssm_pool: TileTensor[mut=True, state_dtype, ...],
    query_start_loc: TileTensor[mut=False, .int32, ...],
    has_initial_state: TileTensor[mut=False, .bool, ...],
    update_state: TileTensor[mut=False, .bool, ...],
    x_fn: XFn,
    dt_fn: DtFn,
    b_fn: BFn,
    c_fn: CFn,
    slot_fn: SlotFn,
    x_addr: Int = 0,
    x_ld: Int = 0,
    b_addr: Int = 0,
    c_addr: Int = 0,
    bc_ld: Int = 0,
    num_draft_tokens: Int = 0,
    checkpoints: Checkpoints = Checkpoints.none(),
) raises:
    """Runs the chunked SSD scan over a varlen batch.

    Same operands and semantics as the serial scan kernel, including
    `has_initial_state` and `update_state`. `head_dim` must be a multiple of
    `TILE` and `DSTATE` a multiple of 64.

    Parameters:
        kernel_dtype: Element type of `x`, `dt`, `A`, `B`, `C`, `D`,
            `dt_bias` and `y`.
        state_dtype: Storage dtype of `ssm_pool`.
        XFn: Reads `x`.
        DtFn: Reads `dt`.
        BFn: Reads `B`.
        CFn: Reads `C`.
        SlotFn: Reads the pool slot of each sequence.
        DSTATE: State dimension per head.
        dt_softplus: Whether to apply softplus to `dt + dt_bias`.
        grouped_cb_mode: `GROUPED_CB_OFF`, `GROUPED_CB_ON`, or
            `GROUPED_CB_AUTO`. AUTO selects only the validated B200 bf16
            kernel, fp32 state, dimension-128 amortization regime.
        ROW_RULE: Whether a prefill row (longer than one real token plus
            its drafts) maps only its real tokens and commits its state
            after them, whatever its `update_state` flag.
        CHECKPOINT: Whether the launch writes `checkpoints`, the in-forward
            checkpoints of the rows it maps (see the module docs).

    Args:
        ctx: Device context.
        total_len: Total tokens of the batch.
        batch: Number of sequences.
        ngroups: Number of `B`/`C` groups.
        A: Per-head scalar decay.
        D: Per-head skip connection, or empty.
        dt_bias: Per-head bias added to `dt`, or empty.
        y: Output of shape `(total_len, nheads, head_dim)`.
        ssm_pool: State pool, read and written in place.
        query_start_loc: Cumulative sequence offsets of shape `(batch + 1,)`.
        has_initial_state: Per-sequence flag, or empty.
        update_state: Per-sequence write-back flag, or empty. Under
            `ROW_RULE` a prefill row writes its state at its last real
            token whatever this flag.
        x_fn: Reads `x`.
        dt_fn: Reads `dt`.
        b_fn: Reads `B`.
        c_fn: Reads `C`.
        slot_fn: Reads the pool slot of each sequence.
        x_addr: The first element of x when it is a plain strided tensor (rows
            `x_ld` apart, unit stride inside a row), else 0. With `b_addr`,
            `c_addr` and `bc_ld` likewise, the scan takes the sm100 chunk
            state and output kernels (`mamba2_ssd_state_sm100`,
            `mamba2_ssd_out_sm100`) where they apply. On AMD (gfx950) the
            MI355 kernels (`mamba2_ssd_state_mi355`, `mamba2_ssd_out_mi355`)
            are the only chunk state and output, so there the caller checks
            `use_mi355_ssd` first.
        x_ld: Row stride of x in elements.
        b_addr: B's first element, or 0.
        c_addr: C's first element, or 0.
        bc_ld: Row stride of B and C in elements.
        num_draft_tokens: Draft tokens per row; a row longer than this
            plus one is a prefill row under `ROW_RULE`.
        checkpoints: The checkpoint operands, read only under `CHECKPOINT`.
    """
    comptime if not CHECKPOINT:
        # A table without CHECKPOINT would run the plain kernel and skip
        # every requested checkpoint without a trap.
        if checkpoints.slots != 0:
            raise Error(
                "mamba2_ssd_chunked_fwd_inplace_gpu: checkpoint tables passed"
                " without CHECKPOINT"
            )
    comptime assert DSTATE % 64 == 0, "the chunked scan needs DSTATE % 64 == 0"
    comptime assert grouped_cb_mode in (
        GROUPED_CB_AUTO,
        GROUPED_CB_OFF,
        GROUPED_CB_ON,
    ), "invalid grouped score precomputation mode"
    var nheads = Int(y.dim[1]())
    var head_dim = Int(y.dim[2]())
    var checkpoint_slots = checkpoints.slots if CHECKPOINT else 0
    var slots = chunked_slots(
        total_len, batch, checkpoint_slots, num_draft_tokens
    )

    # The five scratch tensors of the launch share one slab. Five stream-ordered
    # allocation round trips cost 10.5 us of host time a layer on their own and
    # one allocation of the summed size costs 2.0 us, and the host enqueue of a
    # layer is a large enough share of a served prefill step to be worth that.
    # Each region starts on a `SLAB_ALIGN` boundary, the alignment a fresh
    # allocation has, so every kernel sees the alignment it saw with its own
    # buffer. The regions are disjoint and the slab outlives every launch, so
    # sharing it changes no value the kernels read or write; the origin cast
    # tells the alias checker what the offsets make true, since it would
    # otherwise see one buffer passed both mutably and immutably.
    #
    # Only the sm100 and MI355 state passing takes the `entry` buffer; the
    # generic path passes `state_pass[False]` and never reads it, so the region
    # is sized only where it is used. It is half the `states` region, and
    # allocating it on every generic launch would grow those launches by half
    # for nothing.
    var uses_entry = False
    comptime if ctx.target.is_amd_gpu["gfx950"]():
        uses_entry = True
    else:
        comptime if (
            kernel_dtype == .bfloat16
            and state_dtype == .float32
            and DSTATE == 128
            and (
                ctx.target.is_nvidia_gpu["sm_100"]()
                or ctx.target.is_nvidia_gpu["sm_100a"]()
                or ctx.target.is_nvidia_gpu["sm_107a"]()
            )
        ):
            uses_entry = _use_sm100(
                ctx,
                nheads,
                ngroups,
                head_dim,
                y,
                D,
                x_addr,
                x_ld,
                b_addr,
                c_addr,
                bc_ld,
            )
    var states_n = slots * nheads * head_dim * DSTATE
    var chunked_n = nheads * slots * CHUNK
    var info_n = chunk_table_len(slots, batch, checkpoint_slots)
    var slab_states = 0
    var slab_cs = slab_states + _slab_region(states_n * 4)
    var slab_delta = slab_cs + _slab_region(chunked_n * 4)
    var slab_info = slab_delta + _slab_region(chunked_n * 4)
    var slab_entry = slab_info + _slab_region(info_n * 4)
    var slab_bytes = slab_entry + (
        _slab_region(states_n * 2) if uses_entry else 0
    )
    var slab_d = ctx.enqueue_create_buffer[.uint8](slab_bytes)
    var slab_base = Int(slab_d.unsafe_ptr())
    var states = TileTensor(
        ptr=slab_d.unsafe_ptr()
        .unsafe_offset(slab_states)
        .unsafe_bitcast[Scalar[.float32]](),
        layout=row_major(states_n),
    ).as_unsafe_any_origin()
    var cs = TileTensor(
        ptr=slab_d.unsafe_ptr()
        .unsafe_offset(slab_cs)
        .unsafe_bitcast[Scalar[.float32]](),
        layout=row_major(chunked_n),
    ).as_unsafe_any_origin()
    var delta = TileTensor(
        ptr=slab_d.unsafe_ptr()
        .unsafe_offset(slab_delta)
        .unsafe_bitcast[Scalar[.float32]](),
        layout=row_major(chunked_n),
    ).as_unsafe_any_origin()
    var info = TileTensor(
        ptr=slab_d.unsafe_ptr()
        .unsafe_offset(slab_info)
        .unsafe_bitcast[Scalar[.int32]](),
        layout=row_major(info_n),
    ).as_unsafe_any_origin()

    comptime map_kernel = ssd_chunk_map[
        info.LayoutType,
        info.Engine,
        query_start_loc.LayoutType,
        query_start_loc.Engine,
        ROW_RULE=ROW_RULE,
        CHECKPOINT=CHECKPOINT,
    ]
    ctx.enqueue_function[map_kernel](
        Int32(slots),
        Int32(batch),
        Int32(num_draft_tokens),
        info,
        query_start_loc,
        Int32(checkpoint_slots),
        Int64(checkpoints.tokens_addr),
        execution_config=GridBlockLaunchConfig(
            grid_dim=(1, 1, 1),
            block_dim=(1, 1, 1),
        ),
    )

    comptime cumsum_kernel = ssd_chunk_cumsum[
        kernel_dtype,
        A.LayoutType,
        D.LayoutType,
        dt_bias.LayoutType,
        A.Engine,
        cs.LayoutType,
        cs.Engine,
        type_of(dt_fn),
        dt_softplus,
    ]
    ctx.enqueue_function[cumsum_kernel](
        Int32(slots),
        A,
        D,
        dt_bias,
        info,
        cs,
        delta,
        execution_config=GridBlockLaunchConfig(
            grid_dim=(slots, nheads, 1),
            block_dim=(CHUNK, 1, 1),
        ),
        host_args=(dt_fn,),
    )

    @__allow_legacy_any_origin_fields
    def launch_pass[VPT: Int, entry_bf16: Bool](entry_addr: Int) raises {imm}:
        comptime pass_kernel = ssd_state_passing[
            kernel_dtype,
            state_dtype,
            cs.LayoutType,
            cs.Engine,
            ssm_pool.LayoutType,
            has_initial_state.LayoutType,
            update_state.LayoutType,
            ssm_pool.Engine,
            type_of(slot_fn),
            DSTATE,
            VPT,
            entry_bf16,
            ROW_RULE=ROW_RULE,
            CHECKPOINT=CHECKPOINT,
        ]
        ctx.enqueue_function[pass_kernel](
            Int32(slots),
            Int32(batch),
            Int32(nheads),
            Int32(head_dim),
            info,
            cs,
            states,
            ssm_pool,
            has_initial_state,
            update_state,
            Int64(entry_addr),
            Int32(checkpoint_slots),
            Int32(checkpoints.layer),
            Int64(checkpoints.tokens_addr),
            Int64(checkpoints.rows_addr),
            execution_config=GridBlockLaunchConfig(
                grid_dim=(
                    ceildiv(head_dim * DSTATE // F32_VEC, NUM_THREADS * VPT),
                    nheads,
                    batch,
                ),
                block_dim=(NUM_THREADS, 1, 1),
            ),
            host_args=(slot_fn,),
        )

    def state_pass[entry_bf16: Bool](entry_addr: Int) raises {imm}:
        # Four runs a thread once batch x heads blocks fill the GPU; one
        # keeps more blocks for a few long sequences.
        if batch * nheads >= 512:
            launch_pass[4, entry_bf16](entry_addr)
        else:
            launch_pass[1, entry_bf16](entry_addr)

    comptime if ctx.target.is_amd_gpu["gfx950"]():
        comptime assert (
            kernel_dtype == .bfloat16 and DSTATE == 128
        ), "the MI355 chunked scan is bf16 with DSTATE 128"
        if not use_mi355_ssd(
            nheads,
            ngroups,
            head_dim,
            DSTATE,
            Int(y.unsafe_ptr()),
            x_addr,
            x_ld,
            b_addr,
            c_addr,
            bc_ld,
            Int(D.dynamic_stride(0)) if Int(D.dim[0]()) > 0 else 1,
            Int(y.dynamic_stride(0)) == nheads * head_dim
            and Int(y.dynamic_stride(1)) == head_dim
            and Int(y.dynamic_stride(2)) == 1,
        ):
            raise Error(
                "the chunked SSD scan on AMD needs the MI355 kernels'"
                " shapes and rows; check use_mi355_ssd first"
            )
        ssd_state_mi355(
            ctx,
            batch,
            slots,
            nheads,
            ngroups,
            x_addr,
            b_addr,
            x_ld,
            bc_ld,
            slab_base + slab_delta,
            slab_base + slab_cs,
            slab_base + slab_states,
            slab_base + slab_info,
        )
        debug_assert(
            slab_bytes >= slab_entry + _slab_region(states_n * 2),
            "the MI355 state passing needs the entry region",
        )
        var entry_addr = slab_base + slab_entry
        state_pass[True](entry_addr)
        ssd_out_mi355(
            ctx,
            batch,
            slots,
            nheads,
            ngroups,
            x_addr,
            b_addr,
            c_addr,
            x_ld,
            bc_ld,
            Int(D.unsafe_ptr()) if Int(D.dim[0]()) > 0 else 0,
            slab_base + slab_delta,
            slab_base + slab_cs,
            entry_addr,
            Int(y.unsafe_ptr()),
            slab_base + slab_info,
        )
        _ = slab_d^
    else:
        comptime if (
            kernel_dtype == .bfloat16
            and state_dtype == .float32
            and DSTATE == 128
            and (
                ctx.target.is_nvidia_gpu["sm_100"]()
                or ctx.target.is_nvidia_gpu["sm_100a"]()
                or ctx.target.is_nvidia_gpu["sm_107a"]()
            )
        ):
            if uses_entry:
                debug_assert(
                    slab_bytes >= slab_entry + _slab_region(states_n * 2),
                    "the sm100 state passing needs the entry region",
                )
                ssd_state_sm100(
                    ctx,
                    total_len,
                    batch,
                    slots,
                    nheads,
                    ngroups,
                    x_addr,
                    b_addr,
                    x_ld,
                    bc_ld,
                    slab_base + slab_delta,
                    slab_base + slab_cs,
                    slab_base + slab_states,
                    slab_base + slab_info,
                )
                state_pass[True](slab_base + slab_entry)
                ssd_out_sm100(
                    ctx,
                    total_len,
                    batch,
                    slots,
                    nheads,
                    ngroups,
                    x_addr,
                    b_addr,
                    c_addr,
                    x_ld,
                    bc_ld,
                    Int(D.unsafe_ptr()) if Int(D.dim[0]()) > 0 else 0,
                    slab_base + slab_delta,
                    slab_base + slab_cs,
                    slab_base + slab_entry,
                    Int(y.unsafe_ptr()),
                    slab_base + slab_info,
                )
                _ = slab_d^
                return

        comptime state_kernel = ssd_chunk_state[
            kernel_dtype,
            cs.LayoutType,
            cs.Engine,
            type_of(x_fn),
            type_of(b_fn),
            DSTATE,
        ]
        ctx.enqueue_function[state_kernel](
            Int32(slots),
            Int32(nheads),
            Int32(head_dim),
            Int32(ngroups),
            info,
            cs,
            delta,
            states,
            execution_config=GridBlockLaunchConfig(
                grid_dim=(slots, nheads, head_dim // TILE),
                block_dim=(OUT_THREADS, 1, 1),
            ),
            host_args=(x_fn, b_fn),
        )

        state_pass[False](0)

        @__allow_legacy_any_origin_fields
        def launch_output[use_grouped_cb: Bool]() raises {imm}:
            comptime out_kernel = ssd_chunk_output[
                kernel_dtype,
                cs.LayoutType,
                cs.Engine,
                A.LayoutType,
                D.LayoutType,
                dt_bias.LayoutType,
                y.LayoutType,
                y.Engine,
                type_of(x_fn),
                type_of(b_fn),
                type_of(c_fn),
                DSTATE,
                use_grouped_cb,
            ]
            comptime if use_grouped_cb:
                var cb_d = ctx.enqueue_create_buffer[.float32](
                    slots * ngroups * CHUNK * CHUNK
                )
                var cb = TileTensor(
                    cb_d, row_major(slots * ngroups * CHUNK * CHUNK)
                )
                comptime cb_kernel = ssd_chunk_cb[
                    kernel_dtype,
                    cs.LayoutType,
                    cs.Engine,
                    type_of(b_fn),
                    type_of(c_fn),
                    DSTATE,
                ]
                ctx.enqueue_function[cb_kernel](
                    Int32(slots),
                    Int32(ngroups),
                    info.as_imm(),
                    cb,
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=(slots, ngroups, CHUNK // TILE),
                        block_dim=(OUT_THREADS, 1, 1),
                    ),
                    host_args=(b_fn, c_fn),
                )
                ctx.enqueue_function[out_kernel](
                    Int32(slots),
                    Int32(nheads),
                    Int32(head_dim),
                    Int32(ngroups),
                    D,
                    y,
                    info,
                    cs.as_imm(),
                    delta,
                    states,
                    cb.as_imm(),
                    execution_config=GridBlockLaunchConfig(
                        grid_dim=(
                            slots,
                            nheads,
                            (CHUNK // TILE) * (head_dim // TILE),
                        ),
                        block_dim=(OUT_THREADS, 1, 1),
                    ),
                    host_args=(x_fn, b_fn, c_fn),
                )
                return
            ctx.enqueue_function[out_kernel](
                Int32(slots),
                Int32(nheads),
                Int32(head_dim),
                Int32(ngroups),
                D,
                y,
                info,
                cs.as_imm(),
                delta,
                states,
                cs.as_imm(),
                execution_config=GridBlockLaunchConfig(
                    grid_dim=(
                        slots,
                        nheads,
                        (CHUNK // TILE) * (head_dim // TILE),
                    ),
                    block_dim=(OUT_THREADS, 1, 1),
                ),
                host_args=(x_fn, b_fn, c_fn),
            )

        comptime if grouped_cb_mode == GROUPED_CB_ON:
            launch_output[True]()
        elif grouped_cb_mode == GROUPED_CB_OFF:
            launch_output[False]()
        else:
            comptime if (
                kernel_dtype == .bfloat16
                and state_dtype == .float32
                and DSTATE == 128
                and (
                    ctx.target.is_nvidia_gpu["sm_100"]()
                    or ctx.target.is_nvidia_gpu["sm_100a"]()
                    or ctx.target.is_nvidia_gpu["sm_107a"]()
                )
            ):
                if (
                    use_grouped_cb_ssd(
                        total_len, batch, nheads, head_dim, ngroups
                    )
                    and ctx.device().get_name() == "NVIDIA B200"
                ):
                    launch_output[True]()
                else:
                    launch_output[False]()
            else:
                launch_output[False]()

        # The tensors above carry an untracked origin, so nothing borrows the
        # slab and this is the last use of `slab_d`: Mojo frees it here. The
        # free has to come after every launch that reads or writes a region,
        # because it is stream-ordered and a later allocation in this launch
        # (the grouped score buffer) would otherwise get the memory back while
        # the kernels still run.
        _ = slab_d^
