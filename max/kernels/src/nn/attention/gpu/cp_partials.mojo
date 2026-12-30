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
"""Packs and merges decode context-parallel partial attention, one launch each.

Under decode context parallelism (DCP) every rank of a group attends all the
group's heads over its own keys, and the group merges the ranks' partial
outputs by their log-sum-exp (LSE). The merge travels as one packed
all-to-all: each rank packs its partial output and per-head LSE into one chunk
per destination rank (`cp_pack_partials`), and merges the chunks it receives
into its own heads (`cp_merge_partials`). Each replaces a chain of permute,
cast, concat, sum and exp graph ops -- about ten small launches per layer at
batch 1.

The packed layout is `[T, dcp, (D + lanes) * h]`, `h = H / dcp`: chunk `r`
holds destination `r`'s `h` heads as `[D + lanes, h]` rows, the output's `D`
features then the LSE lanes, each row one value per head. A bfloat16 output
carries each float32 LSE as three bfloat16 lanes, `hi + mid + lo`: each lane
takes the next 8 of float32's 24 significand bits, each residual is exact in
float32, and the lanes sum back to the LSE exactly in any order. A float32
output carries it as one lane. Head-minor rows keep the pack a copy of whole
rows: the output moves as row vectors and each lane is one more row.

The merge is the exact log-sum-exp weighted sum: sum a chunk's lanes in
float32, take the peak LSE over the ranks, weight each
rank by `exp2(lse - peak)` over their sum, and sum the weighted outputs, in
float32, before the one cast to the output dtype.
"""

from std.math import ceildiv, exp, max
from std.memory import unsafe_stack_allocation
from std.utils.static_tuple import StaticTuple

from layout import Coord, TensorLayout
from layout.tile_tensor import ImmTileTensor, MutTileTensor

from nn.activations import sigmoid

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    block_idx,
    thread_idx,
)
from max.gpu.host import DeviceContext


comptime _THREADS = 256
"""Threads per block: one element per thread in the pack, a depth slice of
one (token, head) column in the merge."""

comptime _LSE_FLOOR = Float32(-1e30)
"""A finite stand-in for the `-inf` LSE of a rank with no keys. Weights stay
exactly 0 next to any real LSE, and a row no rank has keys for merges to 0
instead of NaN (`-inf - -inf`)."""

comptime _LN2 = Float32(0.6931471805599453)
"""`log(2)`: the LSE is base 2, `exp` is not."""

comptime _INT32_MAX = Int(Int32.max)
"""The kernels count and index elements in `Int32`; the host functions refuse
a shape past this rather than letting an offset wrap."""


@__name(t"cp_pack_partials_{dcp}x{lanes}x{dtype}")
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_THREADS))
)
def _cp_pack_partials_kernel[
    dcp: Int, lanes: Int, dtype: DType
](
    output: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    lse: ImmPointer[Scalar[.float32], ImmUnsafeUntrackedOrigin],
    packed: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    heads: Int32,
    depth: Int32,
    total: Int32,
):
    """Packs one rank's partials; see `cp_pack_partials`.

    One thread per packed element. Element `e` of the `[T, dcp, (D + lanes) *
    h]` result is head `j = e % h`, row `w = e / h % (D + lanes)` of chunk
    `s = e / (h * (D + lanes)) % dcp` of token `t`: the output feature
    `output[t, s * h + j, w]` below `w = D`, else lane `w - D` of the LSE
    `lse[t, s * h + j]`, clamped to `_LSE_FLOOR` and split as `dtype` lanes.

    The index math runs in 32-bit: the element count fits an `Int32` (the
    host checks), and the GPU has no integer divide, so each 64-bit div/mod
    is a long multiply-high sequence the 32-bit one roughly quarters.
    """
    var e = Int32(block_idx.x * _THREADS + thread_idx.x)
    var h = heads
    var dep = depth
    var width = dep + Int32(lanes)
    if e >= total:
        return
    var j = e % h
    var q = e // h
    var w = q % width
    var chunk = q // width
    if w < dep:
        packed.unsafe_offset(Int(e))[] = output.unsafe_offset(
            Int((chunk * h + j) * dep + w)
        )[]
    else:
        var l = max(lse.unsafe_offset(Int(chunk * h + j))[], _LSE_FLOOR)
        comptime for k in range(lanes):
            var lane = l.cast[dtype]()
            if w == dep + Int32(k):
                packed.unsafe_offset(Int(e))[] = lane
            l = l - lane.cast[.float32]()


@__name(t"cp_merge_partials_{dcp}x{lanes}x{dtype}x{has_gate}")
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(_THREADS))
)
def _cp_merge_partials_kernel[
    dcp: Int,
    lanes: Int,
    dtype: DType,
    gate_layout: TensorLayout,
    has_gate: Bool = False,
](
    received: ImmPointer[Scalar[dtype], ImmUnsafeUntrackedOrigin],
    merged: MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    gate: ImmTileTensor[dtype, gate_layout, ImmUnsafeUntrackedOrigin],
    heads: Int32,
    depth: Int32,
):
    """Merges the received chunks; see `cp_merge_partials`.

    One block per `ceil(D / _THREADS)`-deep slice of one (token, head)
    column, so every thread of the block shares the column's weights and
    each computes them redundantly: `dcp * lanes` loads, `dcp` exps and
    divs, all broadcast or L2-hit. The weight chain is exact: lanes summed
    in float32 in lane order, the peak over the ranks, `exp((lse - peak) * ln2)`
    per rank over their sum, and the weighted outputs summed in rank order.

    The index math runs in 32-bit, as the pack's: the GPU has no integer
    divide, and the 64-bit div/mod sequences the 32-bit ones replace are the
    kernel's longest pure-ALU stretches.

    Beside `has_gate` the store also scales the merged value by
    `sigmoid(gate)`: the gate the layer would otherwise apply in a launch of
    its own. `sigmoid` rounds as the graph's does (float32, one cast to
    `dtype`) and the product is the same `dtype * dtype` one, so the gated
    merge is bit-identical to the merge followed by
    `merged * sigmoid(gate)`. The gate is `[T, h * D]` in the output's
    dtype, in any row stride: consecutive threads hold consecutive `d`, so
    each row of the gate is one coalesced load. A caller that folds the gate
    into a fused input projection passes the projection itself, and the gate
    is then its row's last `h * D` columns: the operand is contiguous, so no
    copy of a column slice has to run ahead of this kernel.
    """
    var h = heads
    var dep = depth
    var slices = ceildiv(dep, Int32(_THREADS))
    var column = Int32(block_idx.x) // slices
    var d = (Int32(block_idx.x) % slices) * Int32(_THREADS) + Int32(
        thread_idx.x
    )
    if d >= dep:
        return
    var j = column % h
    var t = column // h
    var width = dep + Int32(lanes)
    # The gate is the suffix of the operand's row when the caller passes the
    # fused input projection rather than a column slice of it -- the
    # contiguous form, which needs no copy ahead of this kernel.
    var gate_shift = Int(0)
    comptime if has_gate:
        gate_shift = Int(gate.dim[1]()) - Int(h) * Int(dep)
    # The `s` loops are unrolled: `dcp` is at most 8, and a runtime index
    # into the register-resident LSE and weight arrays would lower to a
    # select chain per access. The rank order of the sums is part of the
    # exact arithmetic.
    var lse = unsafe_stack_allocation[dcp, Float32]()
    var weight = unsafe_stack_allocation[dcp, Float32]()
    comptime for s in range(dcp):
        var l = Float32(0)
        comptime for k in range(lanes):
            l += received.unsafe_offset(
                Int(
                    ((t * Int32(dcp) + Int32(s)) * width + dep + Int32(k)) * h
                    + j
                )
            )[].cast[.float32]()
        lse.unsafe_offset(s)[] = l
    var peak = lse.unsafe_offset(0)[]
    comptime for s in range(1, dcp):
        peak = max(peak, lse.unsafe_offset(s)[])
    var wsum = Float32(0)
    comptime for s in range(dcp):
        var w = exp((lse.unsafe_offset(s)[] - peak) * _LN2)
        weight.unsafe_offset(s)[] = w
        wsum += w
    comptime for s in range(dcp):
        weight.unsafe_offset(s)[] = weight.unsafe_offset(s)[] / wsum
    var acc = Float32(0)
    comptime for s in range(dcp):
        acc += (
            received.unsafe_offset(
                Int(((t * Int32(dcp) + Int32(s)) * width + d) * h + j)
            )[].cast[.float32]()
            * weight.unsafe_offset(s)[]
        )
    var out = Int((t * h + j) * dep + d)
    var value = acc.cast[dtype]()
    comptime if has_gate:
        var col = Int(j * dep + d)
        value = value * sigmoid(
            gate.load[width=1](Coord(Int(t), gate_shift + col))
        )
    merged.unsafe_offset(out)[] = value


def _check_packed_partials[dcp: Int, lanes: Int, dtype: DType]():
    """The format both host functions index: at least one rank, the LSE as
    itself or as 3 bfloat16 lanes, and a bfloat16 or float32 payload."""
    comptime assert dcp >= 1, "the DCP group is at least one rank"
    comptime assert (
        lanes == 1 or lanes == 3
    ), "the LSE travels as itself (float32) or as 3 bfloat16 lanes"
    comptime assert (
        dtype == .bfloat16 or dtype == .float32
    ), "the packed partials are bfloat16 or float32"
    # The pack kernel splits the LSE into `lanes` values of `dtype`, so the two
    # travel together: 3 lanes are the bfloat16 packing, 1 lane is f32 itself.
    comptime assert (lanes == 3) == (
        dtype == .bfloat16
    ), "3 LSE lanes are bfloat16; the float32 LSE is 1 lane"


def cp_pack_partials[
    packed_layout: TensorLayout,
    out_layout: TensorLayout,
    lse_layout: TensorLayout,
    //,
    dcp: Int,
    lanes: Int,
    dtype: DType,
](
    packed: MutTileTensor[dtype, packed_layout, _],
    output: ImmTileTensor[dtype, out_layout, _],
    lse: ImmTileTensor[.float32, lse_layout, _],
    ctx: DeviceContext,
) raises:
    """Packs one rank's partial attention and LSE per destination rank.

    Writes `packed` `[T, dcp, (D + lanes) * h]` from the partial output
    `output` `[T, H, D]` and its per-head base-2 LSE `lse` `[T, H]`, `h =
    H / dcp`: chunk `r` holds destination `r`'s heads as `[D + lanes, h]`
    rows, the output's `D` features and then the LSE lanes, each row one
    value per head. An LSE of `-inf` (a rank with no keys) is clamped to
    `-1e30` first, so the lanes stay finite and the rank's weight is 0.

    Parameters:
        packed_layout: Layout of `packed`.
        out_layout: Layout of the partial attention output.
        lse_layout: Layout of `lse`.
        dcp: Ranks in the group.
        lanes: LSE lanes per head: 3 beside a bfloat16 output, 1 beside a
            float32 one.
        dtype: The output's dtype, bfloat16 or float32.

    Args:
        packed: The packed partials, `[T, dcp, (D + lanes) * h]`.
        output: The partial attention output, `[T, H, D]`.
        lse: The per-head base-2 LSE, `[T, H]`, float32.
        ctx: Device context.
    """
    _check_packed_partials[dcp, lanes, dtype]()
    comptime assert output.flat_rank == 3, "output is [T, H, D]"
    comptime assert lse.flat_rank == 2, "lse is [T, H]"
    comptime assert packed.flat_rank == 3, "packed is [T, dcp, (D + lanes) * h]"
    var tokens = Int(output.dim[0]())
    var heads = Int(output.dim[1]())
    var depth = Int(output.dim[2]())
    var per_rank = heads // dcp
    if (
        heads % dcp != 0
        or Int(lse.dim[0]()) != tokens
        or Int(lse.dim[1]()) != heads
        or Int(packed.dim[0]()) != tokens
        or Int(packed.dim[1]()) != dcp
        or Int(packed.dim[2]()) != (depth + lanes) * per_rank
    ):
        raise Error(
            t"cp_pack_partials: expected output [T, H, D], lse [T, H] and"
            t" packed [T, dcp, (D + lanes) * H / dcp], got output"
            t" [{tokens}, {heads}, {depth}], lse"
            t" [{Int(lse.dim[0]())}, {Int(lse.dim[1]())}] and packed"
            t" [{Int(packed.dim[0]())}, {Int(packed.dim[1]())},"
            t" {Int(packed.dim[2]())}] with dcp={dcp}, lanes={lanes}"
        )
    if tokens == 0:
        return
    var total = tokens * dcp * (depth + lanes) * per_rank
    # The kernel counts elements in 32-bit, which every decode step's pack
    # is far under; a shape past it fails here rather than indexing wrong.
    if total > _INT32_MAX:
        raise Error(
            t"cp_pack_partials: {total} packed elements exceed the 32-bit"
            t" element count the kernel indexes in"
        )
    comptime kernel = _cp_pack_partials_kernel[dcp, lanes, dtype]
    ctx.enqueue_function[kernel](
        output.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        lse.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        packed.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int32(per_rank),
        Int32(depth),
        Int32(total),
        grid_dim=ceildiv(total, _THREADS),
        block_dim=_THREADS,
    )


def cp_merge_partials[
    merged_layout: TensorLayout,
    received_layout: TensorLayout,
    gate_layout: TensorLayout,
    //,
    dcp: Int,
    lanes: Int,
    dtype: DType,
    has_gate: Bool = False,
](
    merged: MutTileTensor[dtype, merged_layout, _],
    received: ImmTileTensor[dtype, received_layout, _],
    gate: ImmTileTensor[dtype, gate_layout, _],
    ctx: DeviceContext,
) raises:
    """Merges the `dcp` partials a rank received for its own heads.

    `received` is `[T, dcp, (D + lanes) * h]`: chunk `s` holds source rank
    `s`'s `[D + lanes, h]` partials for this rank's `h` heads, as
    `cp_pack_partials` packed them. Writes `merged` `[T, h, D]`: the
    log-sum-exp weighted sum of the chunks, in the output dtype.

    Parameters:
        merged_layout: Layout of `merged`.
        received_layout: Layout of `received`.
        gate_layout: Layout of `gate`.
        dcp: Ranks in the group.
        lanes: LSE lanes per head: 3 beside a bfloat16 output, 1 beside a
            float32 one.
        dtype: The output's dtype, bfloat16 or float32.
        has_gate: Whether the store also scales the merged value by
            `sigmoid(gate)`.

    Args:
        merged: The merged output, `[T, h, D]`.
        received: The received packed partials, `[T, dcp, (D + lanes) * h]`.
        gate: The per-token output gate, `[T, h * D]` in the output's dtype,
            or the wider row it ends, read only beside `has_gate`. A caller
            that folds no gate passes `received` here.
        ctx: Device context.
    """
    _check_packed_partials[dcp, lanes, dtype]()
    comptime assert (
        received.flat_rank == 3
    ), "received is [T, dcp, (D + lanes) * h]"
    comptime assert merged.flat_rank == 3, "merged is [T, h, D]"
    var tokens = Int(received.dim[0]())
    var heads = Int(merged.dim[1]())
    var depth = Int(merged.dim[2]())
    if (
        Int(received.dim[1]()) != dcp
        or Int(received.dim[2]()) != (depth + lanes) * heads
        or Int(merged.dim[0]()) != tokens
    ):
        raise Error(
            t"cp_merge_partials: expected received [T, dcp, (D + lanes) * h]"
            t" and merged [T, h, D], got received"
            t" [{tokens}, {Int(received.dim[1]())}, {Int(received.dim[2]())}]"
            t" and merged [{Int(merged.dim[0]())}, {heads}, {depth}] with"
            t" dcp={dcp}, lanes={lanes}"
        )
    if tokens == 0:
        return
    if has_gate and (
        gate.flat_rank != 2
        or Int(gate.dim[0]()) != tokens
        or Int(gate.dim[1]()) < heads * depth
    ):
        raise Error(
            t"cp_merge_partials: the gate is [T, h * D] or a wider row it"
            t" ends, got rank {gate.flat_rank} with {Int(gate.dim[0]())} rows"
            t" and {Int(gate.dim[1]())} columns for a"
            t" [{tokens}, {heads}, {depth}] output"
        )
    # As the pack's: the kernel indexes in 32-bit, and the received
    # partials a decode step merges are far under the bound.
    if tokens * dcp * (depth + lanes) * heads > _INT32_MAX:
        raise Error(
            t"cp_merge_partials: the received partials exceed the 32-bit"
            t" element count the kernel indexes in"
        )
    comptime kernel = _cp_merge_partials_kernel[
        dcp, lanes, dtype, gate_layout, has_gate
    ]
    ctx.enqueue_function[kernel](
        received.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        merged.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        gate,
        Int32(heads),
        Int32(depth),
        grid_dim=tokens * heads * ceildiv(depth, _THREADS),
        block_dim=_THREADS,
    )
