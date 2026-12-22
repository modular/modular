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
"""CPU row-wise reduction scaffolder.

Mirrors the body-facing surface of `algorithm.gpu.rowwise`
so the same `body[params: ContextParams](row_coords, mut ctx)` works
for both targets. Reuses GPU's `ContextParams` / `Context` types
verbatim; the GPU-only runtime fields (split-K pointers and counters)
get sentinels and are never read.

Tier mapping CPU ↔ GPU:

- **Inner-axis cooperative** (`emit_tile_width == 1`, `axis == rank - 1`):
  one worker per row, vectorize the row at `simd_width`. Mirrors the
  GPU block tier with `BLOCK_SIZE = 1`.
- **Inner-axis split-axis** (reduce-shaped, few long rows): each row
  splits across workers; the last to arrive joins the partials and
  emits. Mirrors the GPU single-state split-K tier.
- **Inner-axis pointwise split-axis** (normalize-shaped, one long row):
  the row splits across workers, one `sync_parallelize` per phase.
  Mirrors the GPU K+1-launch pointwise split-K tier.
- **Non-inner-axis tiled** (`emit_tile_width > 1`, `supports_tiled`):
  workers take slices, or column blocks of them when there are fewer
  slices than workers; tile the innermost-non-axis dim with
  `W = simd_width` independent accumulators. Mirrors the GPU tiled
  tier.
- **Non-inner-axis cooperative** (`emit_tile_width == 1`, `!supports_tiled`):
  one worker per output, scalar walk over the reduce axis. Mirrors
  the GPU cooperative-non-inner tier.

`pjoin` is a no-op on CPU and `once` runs unconditionally: one worker
owns each output, so the monoid state is already final after `reduce`.
"""

from std.atomic import Atomic
from std.math import align_down, align_up, ceildiv, gcd
from std.memory import alloc, Allocation, Layout, dealloc, unsafe_memset_zero
from std.sys import size_of

from std.utils.coord import Coord

from algorithm.rowwise_types import (
    Context,
    ContextParams,
    ReduceTier,
    RowBody,
    _SPLITK_STATE_BYTES,
    _num_outputs_excluding_axis,
)
from max.algorithm.backend.cpu.parallelize import (
    _get_num_workers,
    sync_parallelize,
)
from algorithm.reduce_op import ReduceOp, Reducer
from max.algorithm.reduction import _get_nd_indices_from_flat_index

# Each split-K slot holds one monoid state, so aligning the scratch to the slot
# size aligns every state it holds.
comptime _SplitkScratch = Layout[
    UInt8, alignment=.of_bytes[_SPLITK_STATE_BYTES]()
]


# Gating constants for the CPU axis-split tier. Enable only when the
# worker pool is significantly under-saturated (`num_outputs * 4 <
# num_workers`) AND the axis is large enough that a single-worker walk
# would exceed L2/L3 cache or take longer than the multi-worker fan-out
# overhead. Empirically a single-worker walk on a 128K-element row
# (~256KB bf16) is ~20μs, faster than spawning 7 workers + atomic
# finish; split-K only wins above that, so set the threshold there.
# `_CPU_SPLITK_MIN_AXIS_PER_SPLIT` caps the split factor so each split
# keeps enough work to amortize.
comptime _CPU_SPLITK_MIN_AXIS = 262144


@inline(.always)
def _splitk_stripe(
    axis_size: Int, num_splits: Int, split: Int, width: Int
) -> Tuple[Int, Int]:
    """Returns the `[lo, hi)` range of the reduce axis that `split` walks.

    Stripes are an even share rounded up to a multiple of `width`, so every
    vector starts on one: a fused concat keeps each vector inside one input
    only then. The stripes tile `[0, axis_size)`; the last ones may be empty.

    Args:
        axis_size: Length of the reduce axis.
        num_splits: The number of stripes.
        split: The stripe's number.
        width: The vector width.

    Returns:
        The stripe's bounds.
    """
    var stripe = align_up(ceildiv(axis_size, num_splits), width)
    return (
        min(split * stripe, axis_size),
        min((split + 1) * stripe, axis_size),
    )


comptime _CPU_SPLITK_MIN_AXIS_PER_SPLIT = 32768
comptime _CPU_SPLITK_MIN_SPLITS = 2
# Split cap for the pointwise (normalize-shaped) split-axis tier. Each phase
# is its own `sync_parallelize`, so more splits pay more launch overhead; past
# 8 the single-row gain flattens for f32 and run-to-run variance grows.
comptime _CPU_POINTWISE_SPLIT_MAX_SPLITS = 8


# Inner-axis cooperative tier, wide-accumulator (reduce-shaped bodies).
# The `reduce` else-branch issues `UNROLL` `state.accumulate` calls per block
# into ONE monoid state, forming a depth-`UNROLL` serial `acc += v_u`
# dependency chain (add-latency-bound → ~half bandwidth on large contiguous
# rows). Widening the monoid *width* (NOT its dtype — accumulation stays in the
# input dtype) to `_CPU_ILP_ACCUMULATORS * simd_width` makes each link
# `_CPU_ILP_ACCUMULATORS`-way lane-parallel, recovering the ILP the legacy
# inner reducer got from its `SIMD[dtype, UNROLL*simd_width]` fat vector. Every
# monoid is already reordered across its `simd_width` lanes, so a wider one
# reorders no differently. Row-size gated so small rows keep native width;
# decoupled from the non-inner tiled tier.
comptime _CPU_ILP_ACCUMULATORS = 4
# How much `launch` may widen a long row's accumulator; `_rowwise` reads it to
# tell when a width limit allows that widening.
comptime CPU_WIDE_ACCUMULATOR_FACTOR = _CPU_ILP_ACCUMULATORS
comptime _CPU_WIDE_ACC_MIN_ROW = 2048
# Non-inner tiers: the fewest output columns a worker takes from a slice when
# slices alone can't keep every worker busy.
comptime _CPU_NONINNER_MIN_BLOCK_COLUMNS = 64


# ===-----------------------------------------------------------------------===#
# `SerialReducer` — CPU single-participant `Reducer`.
# ===-----------------------------------------------------------------------===#


struct SerialReducer(Reducer, TrivialRegisterPassable):
    """Single-participant `Reducer` for CPU's serial / cooperative
    tier. Nothing to combine across (one worker per output), so
    `sum`/`max`/`min`/`generic` are identity. Routing
    `cpu_rowwise.pjoin` through it rather than skipping the call still
    invokes the monoid's own `pjoin` body, which may do per-state
    finalization (e.g. `ReduceSum` horizontally reducing its SIMD-wide
    accumulator into the scalar `acc` field exposed to bodies)."""

    @inline(.always)
    def __init__(out self):
        """Initializes the stateless single-participant reducer."""
        pass

    @inline(.always)
    def sum[dtype: DType](self, val: Scalar[dtype]) -> Scalar[dtype]:
        """Returns `val` unchanged — nothing to sum across on CPU.

        Parameters:
            dtype: The scalar dtype.

        Args:
            val: The participant's value.

        Returns:
            `val` unchanged.
        """
        return val

    @inline(.always)
    def max[dtype: DType](self, val: Scalar[dtype]) -> Scalar[dtype]:
        """Returns `val` unchanged — nothing to combine across on CPU.

        Parameters:
            dtype: The scalar dtype.

        Args:
            val: The participant's value.

        Returns:
            `val` unchanged.
        """
        return val

    @inline(.always)
    def min[dtype: DType](self, val: Scalar[dtype]) -> Scalar[dtype]:
        """Returns `val` unchanged — nothing to combine across on CPU.

        Parameters:
            dtype: The scalar dtype.

        Args:
            val: The participant's value.

        Returns:
            `val` unchanged.
        """
        return val

    @inline(.always)
    def generic[S: ReduceOp](self, mut state: S):
        """No-op cross-thread combine — one worker per output on CPU.

        Parameters:
            S: The monoid type.

        Args:
            state: The monoid state (left unchanged).
        """
        pass


# ===-----------------------------------------------------------------------===#
# Body-facing primitives: `reduce`, `pjoin`, `once`, `simd`.
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _simd_walk_unrolled[
    W: Int,
    //,
    axis: Int,
](
    mut coords: Coord,
    lo: Int,
    hi: Int,
    tile_fn: Some[ImplicitlyCopyable & (def[ws: Int](type_of(coords)) -> None)],
):
    """8-way-unrolled SIMD walk over `[lo, hi)` along `axis`, then SIMD
    and scalar tails. Shared by the split-axis tier (`[lo, hi)` a
    per-worker stripe) and the inner-axis cooperative tier
    (`[0, axis_size)`, the whole row) — the two tiers differ only in
    which interval they walk, not in how they walk it.
    """
    comptime UNROLL = 8
    comptime W_U = W * UNROLL
    var span = hi - lo
    var simd_unrolled = lo + align_down(span, W_U)
    var simd_aligned = lo + align_down(span, W)
    var k = lo
    while k < simd_unrolled:
        comptime for u in range(UNROLL):
            coords.replace_dynamic[axis](k + u * W)
            tile_fn[W](coords)
        k += W_U
    while k < simd_aligned:
        coords.replace_dynamic[axis](k)
        tile_fn[W](coords)
        k += W
    while k < hi:
        coords.replace_dynamic[axis](k)
        tile_fn[1](coords)
        k += 1


@inline(.always)
def _simd_walk_unrolled[
    State: ReduceOp,
    W: Int,
    //,
    axis: Int,
](
    mut coords: Coord,
    lo: Int,
    hi: Int,
    mut state: State,
    tile_fn: Some[
        ImplicitlyCopyable & (def[ws: Int](mut State, type_of(coords)) -> None)
    ],
):
    """State-carrying overload of `_simd_walk_unrolled` — see there for
    the tier-sharing rationale."""
    comptime UNROLL = 8
    comptime W_U = W * UNROLL
    var span = hi - lo
    var simd_unrolled = lo + align_down(span, W_U)
    var simd_aligned = lo + align_down(span, W)
    var k = lo
    while k < simd_unrolled:
        comptime for u in range(UNROLL):
            coords.replace_dynamic[axis](k + u * W)
            tile_fn[W](state, coords)
        k += W_U
    while k < simd_aligned:
        coords.replace_dynamic[axis](k)
        tile_fn[W](state, coords)
        k += W
    while k < hi:
        coords.replace_dynamic[axis](k)
        tile_fn[1](state, coords)
        k += 1


@inline(.always)
def reduce[
    params: ContextParams,
    //,
](
    row_coords: Coord,
    axis_size: Int,
    ctx: Context[params],
    tile_fn: Some[
        ImplicitlyCopyable & (def[ws: Int](type_of(row_coords)) -> None)
    ],
):
    """Drives `tile_fn` over the reduce axis, CPU-side, with no monoid
    state — pure per-tile iteration for map/emit terminals (see the
    state-carrying overload below for reduce phases).

    Tiers mirror the state-carrying overload; see there for the
    per-tier walk description.

    Parameters:
        params: Comptime dispatch parameters.

    Args:
        row_coords: The current row's coords.
        axis_size: Length of the reduce axis.
        ctx: The dispatch bundle (unused on CPU beyond comptime
            params reads).
        tile_fn: Per-tile callback; closes over input/output closures.
    """
    var coords = row_coords

    comptime if ctx._tier == ReduceTier.Splitk:
        var stripe = _splitk_stripe(
            axis_size,
            Int(ctx._blocks_per_row),
            Int(ctx._block_in_row),
            ctx.simd_width,
        )
        var lo = stripe[0]
        var hi = stripe[1]
        _simd_walk_unrolled[W=ctx.simd_width, axis=ctx.axis](
            coords, lo, hi, tile_fn
        )
    elif ctx.emit_tile_width > 1:
        comptime W = ctx.emit_tile_width
        for k in range(axis_size):
            coords.replace_dynamic[ctx.axis](k)
            tile_fn[W](coords)
    else:
        _simd_walk_unrolled[W=ctx.simd_width, axis=ctx.axis](
            coords, 0, axis_size, tile_fn
        )


@inline(.always)
def reduce[
    State: ReduceOp,
    params: ContextParams,
    //,
](
    row_coords: Coord,
    axis_size: Int,
    ctx: Context[params],
    mut state: State,
    tile_fn: Some[
        ImplicitlyCopyable
        & (def[ws: Int](mut State, type_of(row_coords)) -> None)
    ],
):
    """Drives `tile_fn` over the reduce axis, CPU-side.

    Two tiers, picked from `params.emit_tile_width`:

    - `emit_tile_width == 1`: walk axis in `simd_width` chunks, 8-way
      unrolled (matches legacy `_reduce_along_inner_dimension`), then
      SIMD and scalar tails. `tile_fn[ws]` is called with
      `ws ∈ {simd_width, 1}`; the monoid's width-polymorphic
      `reduce[w]` collapses each tile.
    - `emit_tile_width > 1`: scalar axis walk, `tile_fn[W]` per step. The
      body holds `W` parallel accumulators (the monoid `M` at width `W`); each step
      issues one SIMD load on the innermost-non-axis dim, spreading
      lanes across the accumulators.

    `tile_fn` is a value closure (its copy-captured state — input
    closures, side-loaded tensors — rides the value); it takes the
    caller's monoid `state` as a `mut` argument rather than capturing it,
    since a captured accumulator can't be mutated through a value
    closure (captures are immutable) but an `inout` argument can.

    Parameters:
        State: The monoid type being accumulated.
        params: Comptime dispatch parameters.

    Args:
        row_coords: The current row's coords.
        axis_size: Length of the reduce axis.
        ctx: The dispatch bundle (unused on CPU beyond comptime
            params reads).
        state: The caller's monoid accumulator, threaded through by
            `mut` reference and mutated in place by `tile_fn`.
        tile_fn: Per-tile callback; closes over input closures and
            folds each tile into `state`.
    """
    var coords = row_coords

    comptime if ctx._tier == ReduceTier.Splitk:
        # Split-axis tier: each worker walks ONE stripe of the reduce
        # axis, sized `ceildiv(axis_size, blocks_per_row)`. Stripes are
        # contiguous (not strided) on CPU — locality matters more than
        # the cross-worker cache-line interleave that helps GPU warps.
        # SIMD-vectorized within the stripe, 8-way unrolled like the
        # cooperative tier (`_simd_walk_unrolled` — shared with it).
        # A state too large for a partial slot can't be joined across
        # workers, so worker 0 walks the whole row alone (see `pjoin`).
        comptime fits = size_of[State.Single]() <= _SPLITK_STATE_BYTES
        var num_splits = Int(ctx._blocks_per_row) if fits else 1
        var stripe = _splitk_stripe(
            axis_size, num_splits, Int(ctx._block_in_row), ctx.simd_width
        )
        var lo = stripe[0]
        var hi = stripe[1]
        _simd_walk_unrolled[W=ctx.simd_width, axis=ctx.axis](
            coords, lo, hi, state, tile_fn
        )
    elif ctx.emit_tile_width > 1:
        comptime W = ctx.emit_tile_width
        for k in range(axis_size):
            coords.replace_dynamic[ctx.axis](k)
            tile_fn[W](state, coords)
    else:
        # 8-way unrolled SIMD walk along the whole axis (unroll factor
        # from `_reduce_along_inner_dimension`); the unroll lets the OoO
        # core overlap loads + reduces. Shared with the split-axis tier
        # above via `_simd_walk_unrolled` — same walk, `[0, axis_size)`.
        _simd_walk_unrolled[W=ctx.simd_width, axis=ctx.axis](
            coords, 0, axis_size, state, tile_fn
        )


@inline(.always)
def pjoin[
    State: ReduceOp,
    params: ContextParams,
    //,
](mut state: State, mut ctx: Context[params]):
    """CPU: drives the monoid's `pjoin` body via `SerialReducer` in the
    cooperative tier, or merges the cross-worker partials buffer in the
    split-axis tier.

    Three tiers, picked from `params`:

    - Cooperative (`emit_tile_width == 1`, `!is_splitk_tier`): call
      `state.pjoin(SerialReducer())`. No cross-worker combine (one
      worker per output), but monoids may carry per-state finalization
      in `pjoin` (e.g. `ReduceSum` horizontally reducing its SIMD
      accumulator into the scalar `acc` field).
    - Tiled (`emit_tile_width > 1`): per-output accumulators already final;
      each lane is a separate output; skip the cross-participant join.
    - Split-axis (`is_splitk_tier`): write this worker's width-1
      partial to its slot (`ctx.row_partial`), atomically increment
      `counters_base[row_idx]`, and — only the worker whose increment
      brings the counter to `blocks_per_row` — gather all partials,
      `join` them, run `join_parallel` once on the merged result, and
      set `ctx._is_last_block` so `rowwise.once` gates emission.

    Parameters:
        State: The monoid type being joined.
        params: Comptime dispatch parameters.

    Args:
        state: The body's monoid accumulator. On return, holds the
            finalized value.
        ctx: The dispatch bundle. Mutated in the split-axis tier so
            `rowwise.once` knows which worker emits.
    """
    comptime if ctx._tier == ReduceTier.Splitk:
        comptime if size_of[State.Single]() > _SPLITK_STATE_BYTES:
            # Worker 0 reduced the whole row (see `reduce`); it emits.
            var sc = state.reduce()
            sc.join_parallel(SerialReducer())
            state = State(sc)
            ctx._is_last_block = Int(ctx._block_in_row) == 0
        else:
            # Collapse this worker's lanes to width 1 and publish the raw
            # width-1 partial, so it stays `join`-able for the cross-worker
            # merge. Finalization happens once, on the fully merged state.
            var sc = state.reduce()
            var num_splits = Int(ctx._blocks_per_row)
            var split = Int(ctx._block_in_row)
            ctx.row_partial[State.Single](split)[0] = sc
            var counter_ptr = ctx._counters_base.unsafe_offset(
                Int(ctx._row_idx)
            )
            # `fetch_add` returns the prior value; `prev + 1 == num_splits`
            # means this worker arrived last.
            var prev = Atomic[Int32].fetch_add(counter_ptr, Int32(1))
            var is_last = Int(prev) + 1 == num_splits
            ctx._is_last_block = is_last
            if is_last:
                # Merge other workers' partials into self.
                for s in range(num_splits):
                    if s == split:
                        continue
                    sc.join(ctx.row_partial[State.Single](s)[0])
                sc.join_parallel(SerialReducer())
            state = State(sc)
    elif ctx.emit_tile_width == 1:
        # Cooperative: collapse lanes to a width-1 scalar, finalize, broadcast
        # back (branchless — identity at W == 1).
        var sc = state.reduce()
        sc.join_parallel(SerialReducer())
        state = State(sc)


@inline(.always)
def once[
    Emit: ImplicitlyCopyable & RegisterPassable & (def() -> None),
    params: ContextParams,
    //,
](emit: Emit, ctx: Context[params]):
    """CPU: runs `emit` unconditionally on the cooperative / tiled
    tiers (one worker per output), or gated on `ctx._is_last_block` on
    the split-axis tier (only the last-arriving worker emits).

    `emit` is a value closure (its copy-captured state rides the value).

    Parameters:
        Emit: The value-closure type of `emit`.
        params: Comptime dispatch parameters.

    Args:
        emit: Callback to run.
        ctx: The dispatch bundle.
    """
    comptime if ctx._tier == ReduceTier.Splitk:
        if ctx._is_last_block:
            emit()
    else:
        emit()


# ===-----------------------------------------------------------------------===#
# Per-element-output (pointwise) split-axis helpers.
#
# CPU counterpart of the GPU's K+1-launch pointwise split-K: `launch` runs one
# `sync_parallelize` per phase over `(row, split)` workers, and `Row` routes
# reduce `i` in phase `p` to combine (`i < p`), partial (`i == p`), or no-op
# (`i > p`). The `sync_parallelize` return between phases is the cross-worker
# sync, so no atomics. Scratch layout matches the GPU's (see
# `Context.phase_partial`).
# ===-----------------------------------------------------------------------===#


@inline(.always)
def pointwise_splitk_store_partial[
    State: ReduceOp, params: ContextParams, //
](mut state: State, ctx: Context[params], reduce_index: Int):
    """Stores this worker's raw width-1 partial for reduce `reduce_index`.

    Finalization (`join_parallel`) is deferred to the combine, which runs it
    once on the fully joined state, as the reduce-shaped split-axis tier does.

    Parameters:
        State: The monoid type being reduced.
        params: Comptime dispatch parameters.

    Args:
        state: This worker's stripe state; collapsed to width 1 on return.
        ctx: The dispatch bundle.
        reduce_index: Order index of the reduce within the body.
    """
    comptime assert (
        size_of[State.Single]() <= _SPLITK_STATE_BYTES
    ), "monoid state too large for per-element split-K; pass dtype_size=0"
    var s = state.reduce()
    ctx.phase_partial[State.Single](reduce_index, Int(ctx._block_in_row))[0] = s
    state = State(s)


@inline(.always)
def pointwise_splitk_combine[
    params: ContextParams, //, State: ReduceOp
](ctx: Context[params], reduce_index: Int) -> State:
    """Joins the row's `num_splits` partials for reduce `reduce_index` into
    the finalized global state. Every worker runs this independently.

    Parameters:
        params: Comptime dispatch parameters.
        State: The monoid type being combined.

    Args:
        ctx: The dispatch bundle.
        reduce_index: Order index of the reduce within the body.

    Returns:
        The finalized row-wide state.
    """
    var sc = ctx.phase_partial[State.Single](reduce_index, 0)[0]
    for s in range(1, Int(ctx._blocks_per_row)):
        sc.join(ctx.phase_partial[State.Single](reduce_index, s)[0])
    sc.join_parallel(SerialReducer())
    return State(sc)


# ===-----------------------------------------------------------------------===#
# `launch` — top-level CPU scaffolder.
# ===-----------------------------------------------------------------------===#


def launch[
    Body: RowBody,
    //,
    axis: Int,
    simd_width: Int,
    supports_tiled: Bool = False,
    reduce_shaped: Bool = False,
    supports_splitk: Bool = False,
    num_phases: Int = 0,
    max_simd_width: Int = 0,
](body: Body, shape: Coord) raises:
    """Top-level CPU scaffolder. Picks the tier from `axis` and
    `supports_tiled`, parallelizes over outputs (or output tiles), and
    invokes the body once per output (or tile).

    Tier choice:

    - **Inner axis** (`axis == rank - 1`) — one worker per row,
      vectorize within the row at `simd_width`. `emit_tile_width = 1`.
    - **Non-inner axis** with `supports_tiled` — workers take slices, or
      column blocks of them when there are fewer slices than workers;
      each walks its columns in `simd_width` tiles, with a scalar tail
      for the remainder. `emit_tile_width = simd_width`.
    - **Non-inner axis** without `supports_tiled` — one worker per
      output, scalar reduce. `emit_tile_width = 1`.

    Parameters:
        axis: Axis being reduced.
        simd_width: SIMD width for tile dispatch. Bodies compute it via
            `rowwise.pick_simd_width[...]` and pass it directly; the
            scaffolder no longer derives it from a dtype.
        supports_tiled: Whether the body can run in the tiled tier
            (`emit_tile_width > 1`). Single-output reductions (`reduce_sum`,
            …) set this `True`; multi-output kernels (softmax,
            layernorm) set it `False`.
        reduce_shaped: Whether the body is reduce-shaped (one output per
            row). Only then does the inner-axis cooperative tier widen the
            accumulator to `_CPU_ILP_ACCUMULATORS * simd_width` lanes for
            rows `>= _CPU_WIDE_ACC_MIN_ROW`, breaking the serial accumulate
            dependency chain.
        supports_splitk: Whether the body can run in the inner-axis
            split-axis tier, where only the last worker to arrive sees the
            joined state. Reduce-shaped bodies set this `True`;
            normalize-shaped bodies need the joined state in every worker.
        num_phases: Normalize-shaped opt-in for the pointwise split-axis
            tier: `num_phases - 1` dependent reduces, then the
            per-element write, each run as its own `sync_parallelize`.
            `<= 1` disables it.
        max_simd_width: The widest load the body may take, `0` for any;
            the wide-accumulator path widens only up to it.

    Args:
        body: The per-row computation. Receives a `Context` and the
            row's `Coord`; uses `reduce` / `pjoin` / `once` / `simd`
            to compose the algorithm.
        shape: Tensor shape.

    Raises:
        If a worker raises.
    """
    comptime rank = shape.rank
    comptime effective_simd = simd_width

    var axis_size = Int(shape[axis])
    var total_size = Int(shape.product())
    # `num_outputs` is the product of every dim other than `axis`, so it
    # stays well-defined when the reduce axis itself is empty
    # (`axis_size == 0`) — unlike `total_size // axis_size`, which is a
    # `0 // 0` form in that case. A reduce-shaped body still owns one
    # output per row when the axis is empty (the monoid identity), so
    # only `num_outputs == 0` (no rows at all) means there is truly
    # nothing to run.
    var num_outputs = _num_outputs_excluding_axis[axis](shape)
    if num_outputs == 0:
        return

    var num_workers = _get_num_workers(total_size)

    comptime params_scalar = ContextParams(
        axis=axis,
        emit_tile_width=1,
        BLOCK_SIZE=1,
        simd_width=effective_simd,
        target="cpu",
    )

    comptime if axis == rank - 1:
        # Inner-axis: pick between cooperative (one worker per row) and
        # split-axis (multiple workers per row, fanning out across the
        # axis) by how saturated the worker pool is. Require ≥4×
        # under-subscription before split-K fires, so its
        # sync_parallelize cost has idle workers to soak up. Then cap
        # the split factor at `axis_size / MIN_AXIS_PER_SPLIT` so each
        # split keeps enough work to amortize.
        var splits_pool = num_workers // num_outputs if num_outputs > 0 else 1
        var splits_axis = axis_size // _CPU_SPLITK_MIN_AXIS_PER_SPLIT
        var splits_per_row = min(splits_pool, splits_axis)

        comptime if num_phases > 1:
            # Only a single row splits: with two or more rows the
            # cooperative tier already runs rows in parallel, and the extra
            # phase launches plus the lost per-core cache locality between
            # phases outweigh the added parallelism (f32 measured 1.4-2x
            # slower from 4 rows up on a 2-socket, 192-thread host).
            var phased_splits = min(
                min(num_workers, axis_size // _CPU_SPLITK_MIN_AXIS_PER_SPLIT),
                _CPU_POINTWISE_SPLIT_MAX_SPLITS,
            )
            if (
                num_outputs == 1
                and phased_splits >= _CPU_SPLITK_MIN_SPLITS
                and axis_size >= _CPU_SPLITK_MIN_AXIS
            ):
                # ---- pointwise split-axis tier ----
                # One `sync_parallelize` per phase over `(row, split)`
                # workers; every worker sees each joined stat before the
                # final per-element write of its own stripe.
                comptime params_phased = ContextParams(
                    axis=axis,
                    emit_tile_width=1,
                    BLOCK_SIZE=1,
                    tier=ReduceTier.Splitk,
                    simd_width=effective_simd,
                    target="cpu",
                    num_phases=num_phases,
                )
                var num_splits = phased_splits
                var total_workers = num_outputs * num_splits
                # No memset: slot [row, reduce, split] is written in its
                # reduce's partial phase before any combine reads it.
                var phased_layout = _SplitkScratch(
                    length=num_outputs
                    * (num_phases - 1)
                    * num_splits
                    * _SPLITK_STATE_BYTES
                )
                # SAFETY: `Context` holds untracked pointers. The `dealloc`
                # after the phase loop frees this buffer once every worker
                # has joined.
                var phased_buf = alloc(phased_layout).unsafe_leak()

                for phase in range(num_phases):

                    @inline(.always)
                    def phase_worker(
                        w: Int,
                    ) {
                        var phased_buf, var num_splits, var phase, var body, imm
                    }:
                        var row_idx, split_idx = divmod(w, num_splits)
                        var row_coords = _get_nd_indices_from_flat_index(
                            row_idx, shape, axis
                        )
                        var ctx = Context[params_phased](
                            partials_base=phased_buf,
                            counters_base=MutPointer[
                                Int32, MutUnsafeUntrackedOrigin
                            ](unsafe_from_address=1),
                            blocks_per_row=Int32(num_splits),
                            block_in_row=Int32(split_idx),
                            row_idx=Int32(row_idx),
                            is_last_block=False,
                            phase=Int32(phase),
                        )
                        body[params_phased](row_coords, ctx)

                    sync_parallelize(phase_worker, total_workers)
                # SAFETY: `phased_buf` came from `alloc(phased_layout)`, and
                # every worker that used it has joined.
                dealloc(
                    Allocation(
                        unsafe_owned_ptr=phased_buf, layout=phased_layout
                    )
                )
                return

        if (
            supports_splitk
            and num_outputs * 4 <= num_workers
            and splits_per_row >= _CPU_SPLITK_MIN_SPLITS
            and axis_size >= _CPU_SPLITK_MIN_AXIS
        ):
            # ---- split-axis tier ----
            # Each `(row, split)` pair is one sync_parallelize worker.
            # Per-worker pjoin writes its partial to `partials_base`,
            # atomically increments `counters_base`; the last-arriving
            # worker gathers all partials, joins them, and triggers
            # `rowwise.once`'s emit gate.
            comptime params_splitk = ContextParams(
                axis=axis,
                emit_tile_width=1,
                BLOCK_SIZE=1,
                tier=ReduceTier.Splitk,
                simd_width=effective_simd,
                target="cpu",
            )
            var num_splits = splits_per_row
            var total_workers = num_outputs * num_splits
            # Heap scratch: per-row counter + per-(row,split) partial
            # slot. Both freed at the end of the function.
            var partials_size = num_outputs * num_splits * _SPLITK_STATE_BYTES
            var partials_layout = _SplitkScratch(length=partials_size)
            # SAFETY: `Context` holds untracked pointers. The `dealloc`s after
            # `sync_parallelize` free both buffers once every worker has
            # joined.
            var partials_buf = alloc(partials_layout).unsafe_leak()
            unsafe_memset_zero(partials_buf, partials_size)
            var counters_layout = Layout[Int32](length=num_outputs)
            var counters_buf = alloc(counters_layout).unsafe_leak()
            unsafe_memset_zero(counters_buf, num_outputs)

            @inline(.always)
            def split_worker(
                w: Int,
            ) {
                var partials_buf,
                var counters_buf,
                var num_splits,
                var body,
                imm,
            }:
                var row_idx, split_idx = divmod(w, num_splits)
                var row_coords = _get_nd_indices_from_flat_index(
                    row_idx, shape, axis
                )
                var ctx = Context[params_splitk](
                    partials_base=partials_buf,
                    counters_base=counters_buf,
                    blocks_per_row=Int32(num_splits),
                    block_in_row=Int32(split_idx),
                    row_idx=Int32(row_idx),
                    is_last_block=False,
                )
                body[params_splitk](row_coords, ctx)

            sync_parallelize(split_worker, total_workers)
            # SAFETY: Each buffer came from `alloc` with the layout it is
            # rebuilt with, and every worker that used them has joined.
            dealloc(
                Allocation(
                    unsafe_owned_ptr=partials_buf, layout=partials_layout
                )
            )
            dealloc(
                Allocation(
                    unsafe_owned_ptr=counters_buf, layout=counters_layout
                )
            )
        else:
            # ---- cooperative tier (one worker per row) ----
            # Clamp worker count to `num_outputs` to avoid paying
            # sync_parallelize per-worker setup for empty slots. Without
            # it, (32, 128256) on a 96-thread pool launches 96 workers, 64
            # of which return immediately — ~700μs of empty-worker setup,
            # larger than the reduction itself.
            var actual_workers = min(num_workers, num_outputs)
            var chunk = ceildiv(num_outputs, actual_workers)

            @inline(.always)
            def run_coop[params: ContextParams]() {imm}:
                @inline(.always)
                def row_worker(w: Int) {var body, imm}:
                    var start = w * chunk
                    var end = min((w + 1) * chunk, num_outputs)
                    if start >= end:
                        return
                    var ctx = Context[params].empty()
                    for flat_idx in range(start, end):
                        var row_coords = _get_nd_indices_from_flat_index(
                            flat_idx, shape, axis
                        )
                        body[params](row_coords, ctx)

                sync_parallelize(row_worker, actual_workers)

            # Wide-accumulator path for large rows: a
            # `_CPU_ILP_ACCUMULATORS * simd_width`-wide monoid (same dtype)
            # breaks the serial accumulate chain into lane-parallel steps,
            # recovering bandwidth. Small rows run the native width.
            # A width limit (`max_simd_width`) caps the widening too.
            comptime wide_simd = (
                effective_simd * _CPU_ILP_ACCUMULATORS if max_simd_width
                == 0 else min(
                    effective_simd * _CPU_ILP_ACCUMULATORS, max_simd_width
                )
            )
            comptime if (
                reduce_shaped
                and effective_simd > 1
                and wide_simd > effective_simd
            ):
                comptime params_wide = ContextParams(
                    axis=axis,
                    emit_tile_width=1,
                    BLOCK_SIZE=1,
                    simd_width=wide_simd,
                    target="cpu",
                )
                if axis_size >= _CPU_WIDE_ACC_MIN_ROW:
                    run_coop[params_wide]()
                    return
            run_coop[params_scalar]()
    else:
        comptime inner_axis = rank - 1
        var inner_dim = Int(shape[inner_axis])
        # `num_outputs // inner_dim` rather than `total_size // (axis_size *
        # inner_dim)`: the latter is `0 // 0` when `axis_size == 0`.
        # `inner_dim` is one of the dims `num_outputs` multiplies over (it
        # isn't `axis` in this non-inner-axis branch), so `num_outputs > 0`
        # (checked above) guarantees `inner_dim > 0` here.
        var slice_size = num_outputs // inner_dim
        comptime W = effective_simd
        # Work items are column blocks of slices. With fewer slices than
        # workers, as for a reduction over the outermost axis, each slice's
        # innermost dim splits into blocks of a multiple of `W` columns.
        var blocks_per_slice = 1
        if slice_size < num_workers:
            # `slice_size * blocks_per_slice` is then a multiple of the
            # workers, so each one walks the same share of a slice.
            blocks_per_slice = max(
                1,
                min(
                    num_workers // gcd(num_workers, slice_size),
                    inner_dim // _CPU_NONINNER_MIN_BLOCK_COLUMNS,
                ),
            )
        var block_columns = align_up(ceildiv(inner_dim, blocks_per_slice), W)
        blocks_per_slice = ceildiv(inner_dim, block_columns)
        var chunk = ceildiv(slice_size * blocks_per_slice, num_workers)

        # NON-inner axis. Two sub-tiers, mirroring the GPU non-inner split:
        #
        # - Tiled (`supports_tiled`, `W > 1`): the innermost-non-axis dim is
        #   contiguous, so vectorize ACROSS it — one thread owns `W` adjacent
        #   output columns. Each axis step issues one contiguous SIMD load of
        #   those `W` columns into `W` independent monoid lanes (scalar walk
        #   over the strided reduce axis), and the body's `emit` writes the `W`
        #   columns via `output_fn[W]`. Mirrors the GPU `_tiled_kernel` and the
        #   legacy `_reduce_along_outer_dimension`'s `vectorize[simd_width]`.
        #   `emit_tile_width = W` routes `reduce` through its tiled branch and makes
        #   `pjoin` a no-op (the `W` lanes are independent outputs). Only the
        #   aligned bulk `align_down(inner_dim, W)` is tiled; the odd remainder
        #   falls to the scalar tail.
        # - Scalar-strided (`!supports_tiled`, `W == 1`, or the remainder):
        #   `simd_width = 1`, one output column at a time. A SIMD-width
        #   contiguous load along the strided axis would span neighboring rows,
        #   so multi-output kernels (softmax / layernorm) stay here.
        comptime params_scalar_strided = ContextParams(
            axis=axis,
            emit_tile_width=1,
            BLOCK_SIZE=1,
            simd_width=1,
            target="cpu",
        )
        comptime params_tiled = ContextParams(
            axis=axis,
            emit_tile_width=W,
            BLOCK_SIZE=1,
            simd_width=W,
            target="cpu",
        )

        @inline(.always)
        def slice_worker(w: Int) {var body, imm}:
            var item_start = w * chunk
            var item_end = min((w + 1) * chunk, slice_size * blocks_per_slice)
            if item_start >= item_end:
                return
            var ctx_scalar = Context[params_scalar_strided].empty()
            for item in range(item_start, item_end):
                var s, block = divmod(item, blocks_per_slice)
                # Compute the slice's coords ONCE, then mutate
                # `coords[inner_axis]` per tile/column. Flat encoding matches
                # the legacy outer-dim reducer: `flat = s * inner_dim` with
                # skip_dim=axis decodes to `coords[axis] = 0`,
                # `coords[inner_axis] = 0`, other dims from the slice.
                var slice_coords = _get_nd_indices_from_flat_index[
                    out_dtype=DType.int
                ](s * inner_dim, shape, axis)
                var k = block * block_columns
                var k_end = min(k + block_columns, inner_dim)
                comptime if supports_tiled and W > 1:
                    var ctx_tiled = Context[params_tiled].empty()
                    var bulk = k + align_down(k_end - k, W)
                    while k < bulk:
                        slice_coords.replace_dynamic[inner_axis](
                            Scalar[DType.int](k)
                        )
                        body[params_tiled](slice_coords, ctx_tiled)
                        k += W
                # Scalar tail: the odd `inner_dim % W` remainder, or every
                # column when the tiled tier is comptime-disabled.
                while k < k_end:
                    slice_coords.replace_dynamic[inner_axis](
                        Scalar[DType.int](k)
                    )
                    body[params_scalar_strided](slice_coords, ctx_scalar)
                    k += 1

        sync_parallelize(slice_worker, num_workers)
