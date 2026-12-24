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
"""Sequence-parallel hyper-connection (HC) work in the prefill layer launchers."""

from std.math import ceildiv

from max.gpu.host import DeviceContext

from ..qccl_comms import _collective_group_base
from ..qshmem_allreduce import _qshmem_ready_set
from ..qshmem_sp import qshmem_sp_allgather_rank, qshmem_sp_reduce_scatter_rank

comptime SP_HC_MIN_ROWS: Int = 256
"""Fewest tokens of one sequence a prefill launch runs sequence-parallel."""
comptime SP_HC_BIT: Int = 1 << 20
"""The launch runs the sequence-parallel layout."""
comptime SP_PRE_BIT: Int = 1 << 21
"""With `SP_HC_BIT`: the slice-only HC stage (site A read in the prefill read half, site A write
and site B read in the prefill MoE half); without it the launch is the mixer or the MoE."""
comptime SP_LAST_BIT: Int = 1 << 22
"""The prefill write half writes the slice's last row to the staging region past the arena's
layout, for the final allgather of that row."""
comptime SP_RANK_SHIFT: Int = 24
comptime SP_RANK_MASK: Int = 0xF


@always_inline
def sp_hc_on(flags: Int) -> Bool:
    return (flags & SP_HC_BIT) != 0


@always_inline
def sp_hc_pre(flags: Int) -> Bool:
    return (flags & SP_HC_BIT) != 0 and (flags & SP_PRE_BIT) != 0


@always_inline
def sp_hc_last(flags: Int) -> Bool:
    return (flags & SP_LAST_BIT) != 0


@always_inline
def sp_hc_flags(pre: Bool, last: Bool, rank: Int) -> Int:
    """The bits of one launch of an active sequence-parallel layer."""
    return (
        SP_HC_BIT
        | (SP_PRE_BIT if pre else 0)
        | (SP_LAST_BIT if last else 0)
        | (rank << SP_RANK_SHIFT)
    )


@always_inline
def sp_hc_rows(tokens: Int, n_ranks: Int) -> Int:
    """`P`: the rows every rank's slice is padded to."""
    return ceildiv(tokens, n_ranks)


@always_inline
def sp_hc_stage_bytes(rows_cap: Int, n_ranks: Int, hc: Int, hidden: Int) -> Int:
    """The staging region past a prefill arena's layout, sized by the arena's
    row class so every length of a class shares one arena size."""
    return sp_hc_rows(rows_cap, n_ranks) * hc * hidden * 2


@always_inline
def sp_hc_arena_bytes(
    layout: Int,
    sp_graph: Bool,
    rows_cap: Int,
    n_ranks: Int,
    hc: Int,
    hidden: Int,
) -> Int:
    """A prefill arena's bytes: `layout`, plus in an SP graph the staging
    region for every launch of the class, SP or not, so a class has one arena
    (a second set costs ~2 GB at 8192 rows)."""
    if not sp_graph:
        return layout
    return layout + sp_hc_stage_bytes(rows_cap, n_ranks, hc, hidden)


@always_inline
def sp_hc_slice(flags: Int, tokens: Int, n_ranks: Int) -> Tuple[Int, Int]:
    """`(row0, valid)`: this launch's rank's first row and real row count."""
    var rank = (flags >> SP_RANK_SHIFT) & SP_RANK_MASK
    var p = ceildiv(tokens, n_ranks)
    var row0 = rank * p
    return (row0, max(0, min(p, tokens - row0)))


def qwen4_exp_sp_hc_active(
    ctx: DeviceContext,
    rank: Int,
    tokens: Int,
    batch: Int,
    row_elems: Int,
    n_ranks: Int,
) raises -> Bool:
    """Whether this prefill launch runs sequence-parallel: `SP_HC_MIN_ROWS`
    tokens of one sequence, and a `row_elems`-wide share that fits `sp_data`."""
    if tokens < SP_HC_MIN_ROWS or n_ranks < 2 or batch != 1:
        return False
    var base = _collective_group_base(ctx, UInt32(rank))
    if case .some(set) = _qshmem_ready_set(UInt32(n_ranks), base):
        if not set[].has_ep:
            raise Error(
                "sequence-parallel HC needs the qshmem SP regions"
                " (distributed.dragonfly.collectives.setup with an EP"
                " config) before the first collective"
            )
        return (
            sp_hc_rows(tokens, n_ranks) * row_elems * 2
            <= set[].ep_cfg.sp_block_bytes()
        )
    raise Error(
        "sequence-parallel HC needs the qshmem SP regions"
        " (distributed.dragonfly.collectives.setup with an EP config)"
        " before the first collective"
    )


def qwen4_exp_sp_allgather(
    ctx: DeviceContext,
    rank: Int,
    n_ranks: Int,
    output: Pointer[NoneType, MutUnsafeAnyOrigin],
    x_sp: Pointer[NoneType, MutUnsafeAnyOrigin],
    tokens: Int,
    width: Int,
) raises:
    """Enqueues this rank's allgather of its `[P, width]` share into
    `[tokens, width]`."""
    # On every core: the layer kernels' other cores must neither still be
    # writing `x_sp` when the gather starts nor run ahead of its landing.
    qshmem_sp_allgather_rank[DType.float16, True](
        output.unsafe_origin_cast[MutAnyOrigin](),
        x_sp.unsafe_origin_cast[MutAnyOrigin](),
        sp_hc_rows(tokens, n_ranks),
        tokens,
        width,
        UInt32(rank),
        UInt32(n_ranks),
        ctx,
    )


def qwen4_exp_sp_reduce_scatter(
    ctx: DeviceContext,
    rank: Int,
    n_ranks: Int,
    output: Pointer[NoneType, MutUnsafeAnyOrigin],
    x: Pointer[NoneType, MutUnsafeAnyOrigin],
    tokens: Int,
    width: Int,
) raises:
    """Enqueues this rank's reduce-scatter of `[tokens, width]` into its
    `[P, width]` share of the sum."""
    qshmem_sp_reduce_scatter_rank[DType.float16](
        output.unsafe_origin_cast[MutAnyOrigin](),
        x.unsafe_origin_cast[MutAnyOrigin](),
        sp_hc_rows(tokens, n_ranks),
        tokens,
        width,
        UInt32(rank),
        UInt32(n_ranks),
        ctx,
    )
