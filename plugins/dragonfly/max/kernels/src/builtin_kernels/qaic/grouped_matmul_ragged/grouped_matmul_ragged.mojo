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
"""QAIC matmul.grouped.ragged registration.

Implements the grouped matmul op for Mixture-of-Experts models. Tensor
conventions:

  A: [total_tokens, K]         — token activations, grouped by expert
  B: [num_total_experts, N, K] — expert weight matrices
  C: [total_tokens, N]         — output, same row grouping as A
  expert_start_indices: [num_total_experts + 1] — row boundaries in A/C
  expert_ids: [num_total_experts]               — maps slot -> B row index

Inactive expert slots carry expert_id = -1 and a zero-length span in
expert_start_indices. The scheduler skips them without emitting tiles.

Epilogue fusion mirrors `mo.matmul`'s exact mechanism (see
`matmul/registrations.mojo`): `c` is declared as a fused
`_LegacyComputeOutput` rather than a plain `Output & Tensor`, and
`has_epilogue_fusion` is a graph-compiler-supplied comptime parameter.
Whenever the compiler fuses an elementwise consumer onto this op's output,
`execute` detects it from whether `c` arrives `_LegacyComputable` (compute
lambda) or `Storable` (store fusion) and builds the closure itself — there is
no bias/epilogue input tensor, no second registration, and the
dispatch/kernel functions below never know what (if anything) is fused.

`matmul.grouped.ragged.mxfp6` (below) is the grouped-matmul analog of
`matmul.mxfp6` (`matmul/registrations.mojo`) — same naming relationship as
this module's own base op mirrors `mo.matmul`. It follows that op's exact
conventions (a `format` sub-format parameter, `b` byte-packed as `uint16`, a
`b_scale` placeholder accepted-but-unread for signature symmetry) with the
ragged/per-expert-group indexing this module already has grafted on; see that
struct's docstring for what stays intentionally unfused/unfolded.
`matmul.grouped.ragged.mxfp4` (below) mirrors it at MXFP4 — the
MiniMax-M3.1-Flash experts' format (`qaic/mxfp4.mojo`), decoded by the grouped
MXFP4 GEMV at decode shapes and by the tiled `b_form="mxfp4"` HMX path at
prefill ones.
"""

import extensibility
from extensibility import (
    Fused,
    Input,
    Output,
    Storable,
    Tensor,
    TileTensorable,
    UnsafeFusedView,
    unsafe_fused_view,
    _LegacyComputable,
    _LegacyComputeOutput,
)
from std.math import ceildiv
from std.utils.index import IndexList
from max.algorithm import elementwise
from max.gpu.host import DeviceContext
from std.utils.coord import Coord, coord_to_index_list

from .._device import DRAGONFLY
from ..mxfp4 import (
    MXFP4_BLOCK_SIZE,
    MXFP4_NUM_BYTES_PER_CHUNK,
    MXFP4_NUM_ELEMENTS_PER_CHUNK,
)
from ..mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)
from .grouped_gemv_mxfp4 import (
    grouped_gemv_mxfp4_applies,
    grouped_gemv_mxfp4_dispatch,
)
from .grouped_gemv_mxfp6 import (
    grouped_gemv_mxfp6_applies,
    grouped_gemv_mxfp6_dispatch,
)
from .grouped_matmul_ragged_kernel import (
    grouped_matmul_ragged_dispatch,
    _GROUPED_NUM_CORES,
    _GROUPED_SCHED_MC,
)


def _identity_epilogue[
    w: SIMDLength, ot: DType
](row: Int, col: Int, val: SIMD[ot, w]) -> SIMD[ot, w]:
    return val


# Why MC=512 is used unconditionally, even for decode (small M per expert):
#
# Smaller sched_mc creates more scheduler tiles (e.g. MC=64 doubles tile count
# for m_per_expert=128), which fills idle NSPs and looks better on paper.
# Benchmarks disprove this model: per-NSP HMX throughput degrades sharply at
# smaller tile M, and that efficiency loss more than cancels the 2x
# NSP-utilisation gain of MC=64. MC=512 is fastest across all measured
# shapes, from decode (M=1024, E=8) to prefill (M=32768, E=1).


@extensibility.register("matmul.grouped.ragged", DRAGONFLY)
struct GroupedMatmulRagged:
    """Registers the `matmul.grouped.ragged` graph op for Dragonfly.

    The output is a `_LegacyComputeOutput`, handled as in `mo.matmul`.
    """

    @inline(.always)
    @staticmethod
    def execute[
        has_epilogue_fusion: Bool,
        b_form: StaticString = "transposed",  # "packed" | "transposed" | "row_major"
    ](
        c: Some[Output & Fused & _LegacyComputeOutput & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime dtype = type_of(c).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).dtype == dtype
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).dtype == dtype
        comptime assert type_of(b).rank == 3
        comptime assert type_of(expert_start_indices).dtype == DType.uint32
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).dtype == DType.int32
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert (
            dtype == .float16
        ), "matmul.grouped.ragged on QAIC: fp16 only"
        comptime assert (
            b_form == "packed"
            or b_form == "transposed"
            or b_form == "row_major"
        ), (
            "matmul.grouped.ragged: b_form must be 'packed', 'transposed',"
            " or 'row_major'"
        )

        var K = Int(a.shape()[1].value())
        # b_form="row_major": b is [E, K, N] so N is dim 2.
        # b_form="packed"/"transposed": b is [E, N, ...] so N is dim 1.
        var N: Int
        comptime if b_form == "row_major":
            N = Int(b.shape()[2].value())
        else:
            N = Int(b.shape()[1].value())
        var num_total_experts = Int(expert_ids.shape()[0].value())

        var a_ptr = (
            a.to_tile_tensor[dtype]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )
        var b_ptr = (
            b.to_tile_tensor[dtype]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )
        var starts_ptr = (
            expert_start_indices.to_tile_tensor[DType.uint32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )
        var ids_ptr = (
            expert_ids.to_tile_tensor[DType.int32]()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
            .as_unsafe_any_origin()
        )

        comptime assert conforms_to(type_of(c), UnsafeFusedView)
        comptime if conforms_to(type_of(c), _LegacyComputable):
            var c_view = unsafe_fused_view(c)
            comptime assert (
                conforms_to(type_of(c_view), Output)
                and conforms_to(type_of(c_view), _LegacyComputable)
                and conforms_to(type_of(c_view), TileTensorable)
            )

            def epilogue[
                w: SIMDLength, ot: DType
            ](row: Int, col: Int, val: SIMD[ot, w]) {var c_view} -> SIMD[ot, w]:
                return rebind[SIMD[ot, w]](
                    c_view.compute[width=Int(w)](
                        Coord(row, col),
                        rebind[SIMD[type_of(c_view).dtype, Int(w)]](val),
                    )
                )

            grouped_matmul_ragged_dispatch[
                dtype,
                sched_mc=_GROUPED_SCHED_MC,
                num_cores=_GROUPED_NUM_CORES,
                b_form=b_form,
            ](
                ctx,
                a_ptr,
                b_ptr,
                c_view.to_tile_tensor[dtype]()
                .unsafe_ptr()
                .as_unsafe_any_origin(),
                starts_ptr,
                ids_ptr,
                num_total_experts,
                K,
                N,
                epilogue,
            )
        else:
            # Output-store fusion (no compute lambda): the result must be
            # written through the output's `store`, not a raw pointer (the
            # fusion has no buffer behind it). Dispatch into a scratch buffer,
            # then apply the store fusion via an elementwise pass.
            var out_c = unsafe_fused_view(c)
            comptime assert conforms_to(type_of(out_c), Storable)
            var total_tokens = Int(a.shape()[0].value())
            var c_scratch = ctx.enqueue_create_buffer[dtype](total_tokens * N)
            grouped_matmul_ragged_dispatch[
                dtype,
                sched_mc=_GROUPED_SCHED_MC,
                num_cores=_GROUPED_NUM_CORES,
                b_form=b_form,
            ](
                ctx,
                a_ptr,
                b_ptr,
                c_scratch.unsafe_ptr().as_unsafe_any_origin(),
                starts_ptr,
                ids_ptr,
                num_total_experts,
                K,
                N,
                _identity_epilogue,
            )
            var src = c_scratch.unsafe_ptr()
            var ncols = N

            def store_body[
                width: Int, alignment: Int = 1
            ](coord: Coord) {var src, var out_c, var ncols}:
                var idx = rebind[IndexList[2]](coord_to_index_list(coord))
                var flat = idx[0] * ncols + idx[1]
                var v = src.unsafe_load[width=width](flat)
                out_c.store[width=width](
                    coord, rebind[SIMD[type_of(out_c).dtype, width]](v)
                )

            elementwise[simd_width=1](
                store_body,
                Coord(total_tokens, N),
                ctx,
            )
            ctx.synchronize()
            _ = c_scratch^


@extensibility.register("matmul.grouped.ragged.mxfp6", DRAGONFLY)
struct GroupedMatmulRaggedMxfp6:
    """`C_e = A_e @ dequant(B_mxfp6_e).T` per expert group, where each expert's
    `B_mxfp6_e` is the real Gemma4-31B checkpoint's fixed, M-independent MXFP6
    grid -- the exact `matmul.mxfp6` format and byte contract (see
    `qaic.matmul.matmul_universal_impl._dma_b`'s `b_mxfp6_fixed_grid` docs),
    stacked one grid per expert. No MXFP6 decode math is reinvented here: this
    op is `matmul.mxfp6`'s exact conventions (a `format` sub-format
    parameter, `b` byte-packed as `uint16`, an accepted-but-unread `b_scale`
    placeholder) plus this module's ragged/per-expert-group indexing.

    `fold_gelu_gate_up` / an epilogue-fusion variant are NOT wired here (unlike
    `matmul.mxfp6.gelu_gate_up`'s gelu fold, or this module's base fp16 op's
    `has_epilogue_fusion`) -- follow-up work once the MoE-specific checkpoint
    converter and Python `MoE`-layer wiring exist (see
    `grouped_matmul_ragged_kernel.mojo`'s module docstring for what else is
    still needed for a working Gemma4 MoE + MXFP6 pipeline).
    """

    @staticmethod
    def execute[
        format: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(b).rank == 3
        comptime assert type_of(b).dtype == DType.uint16
        comptime assert type_of(b_scale).rank == 2
        comptime assert type_of(b_scale).dtype == DType.uint8
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_start_indices).dtype == DType.uint32
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_ids).dtype == DType.int32
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert (
            format == 0
        ), "matmul.grouped.ragged.mxfp6: only format=0 (E2M3) is supported"
        _ = b_scale

        var K = Int(a.shape()[1].value())
        var N = Int(c.shape()[1].value())
        var num_total_experts = Int(expert_ids.shape()[0].value())
        var total_rows = Int(a.shape()[0].value())

        # `b`'s fixed-grid contract, per expert: `ceildiv(N, 32)` row-tiles x
        # `ceildiv(K, 128)` chunks/tile x `MXFP6_NUM_BYTES_PER_CHUNK`
        # bytes/chunk -- identical check to `matmul.mxfp6`'s (registrations.
        # mojo), just multiplied by the expert count.
        comptime CHUNK_K: Int = MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE
        var num_tile_rows = ceildiv(N, MXFP6_BLOCK_SIZE)
        var num_chunks_per_tile = ceildiv(K, CHUNK_K)
        var expected_bytes_per_expert = (
            num_tile_rows * num_chunks_per_tile * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var expected_bytes = num_total_experts * expected_bytes_per_expert
        var b_bytes = (
            Int(b.shape()[0].value())
            * Int(b.shape()[1].value())
            * Int(b.shape()[2].value())
            * 2
        )
        if b_bytes != expected_bytes:
            raise Error(
                "matmul.grouped.ragged.mxfp6: b byte size must equal"
                " num_total_experts * ceildiv(N, 32) * ceildiv(K, 128) * 3200"
                " (checkpoint fixed MXFP6 grid), got "
                + String(b_bytes)
                + " expected "
                + String(expected_bytes)
            )

        # Decode routes to the GEMV-shaped kernel (grouped_gemv_mxfp6.mojo):
        # one active expert's tile is ~1/32 of the padded HMX crouton tile
        # this tiled path pads M up to. The gate is conservative (a shape it
        # accepts is always safe for the GEMV's fixed-size scratch), so this
        # is an if/else, not a perf heuristic over a separate safety check.
        if grouped_gemv_mxfp6_applies(
            _GROUPED_NUM_CORES, num_total_experts, total_rows, K, N
        ):
            grouped_gemv_mxfp6_dispatch[num_cores=_GROUPED_NUM_CORES](
                ctx,
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                a.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                b.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.uint8]](),
                expert_start_indices.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                expert_ids.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                num_total_experts,
                total_rows,
                K,
                N,
            )
        else:
            grouped_matmul_ragged_dispatch[
                DType.float16,
                sched_mc=_GROUPED_SCHED_MC,
                num_cores=_GROUPED_NUM_CORES,
                b_form="mxfp6",
            ](
                ctx,
                a.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                b.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.float16]](),
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                expert_start_indices.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                expert_ids.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                num_total_experts,
                K,
                N,
                _identity_epilogue,
            )


@extensibility.register("matmul.grouped.ragged.mxfp4", DRAGONFLY)
struct GroupedMatmulRaggedMxfp4:
    """`C_e = A_e @ dequant(B_mxfp4_e).T` per expert group, where each
    expert's `B_mxfp4_e` is the MiniMax-M3.1-Flash checkpoint's fixed,
    M-independent MXFP4 grid -- `qaic/mxfp4.mojo`'s layout contract: the
    MXFP6 fixed grid's geometry with 4-bit E2M1 values, so per expert
    `ceildiv(N, 32)` row-tiles x `ceildiv(K, 128)` chunks/tile x 2176
    bytes/chunk (2048 packed-E2M1 bytes + 128 E8M0 scale bytes), grids
    concatenated in `expert_ids` weight-index order. No MXFP4 decode math is
    reinvented here: this op is the MXFP6 registration's exact conventions (a
    `format` sub-format parameter, an accepted-but-unread `b_scale`
    placeholder) plus this module's ragged/per-expert-group indexing, with one
    deliberate dtype difference: `b` is `uint8` (MXFP4 packs two E2M1 codes
    per byte) where the MXFP6 op takes `uint16` for its byte-count arithmetic
    -- at one byte per element this op's byte contract is `b`'s element count
    itself, with no element-size multiplier to keep the two sides of the
    check in agreement.

    Dispatch mirrors the MXFP6 op's split, at this format's widths: a shape
    passing `grouped_gemv_mxfp4_applies` (small `total_rows` against the
    grouped GEMV's fixed-size scratch -- the decode band) routes to the HVX
    grouped MXFP4 GEMV; everything else -- prefill's per-expert M at 512 rows
    and beyond, which the tiled path has no small-M cap for -- routes to the
    tiled HMX backend (`b_form="mxfp4"` through
    `grouped_matmul_ragged_kernel.mojo`), which expands each chunk to the
    same fp16 crouton tile in VTCM. The gate is conservative, so a shape
    failing it falls to the tiled path and is still correct.

    As with the MXFP6 op, `fold_gelu_gate_up` / an epilogue-fusion variant are
    NOT wired here -- M3.1's MoE is SwiGLU and its epilogue fusion is follow-
    up work once the MoE checkpoint converter and Python layer wiring exist.
    """

    @staticmethod
    def execute[
        format: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(b).rank == 3
        comptime assert type_of(b).dtype == DType.uint8
        comptime assert type_of(b_scale).rank == 2
        comptime assert type_of(b_scale).dtype == DType.uint8
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_start_indices).dtype == DType.uint32
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_ids).dtype == DType.int32
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert type_of(expert_usage_stats).dtype == DType.uint32
        comptime assert (
            format == 0
        ), "matmul.grouped.ragged.mxfp4: only format=0 (E2M1) is supported"
        _ = b_scale

        var K = Int(a.shape()[1].value())
        var N = Int(c.shape()[1].value())
        var num_total_experts = Int(expert_ids.shape()[0].value())
        var total_rows = Int(a.shape()[0].value())

        # `b`'s fixed-grid contract, per expert: `ceildiv(N, 32)` row-tiles x
        # `ceildiv(K, 128)` chunks/tile x `MXFP4_NUM_BYTES_PER_CHUNK`
        # bytes/chunk. `b` is uint8, so its element count IS its byte count --
        # the MXFP6 op's check multiplied by its 2-byte element, this one
        # multiplied by nothing.
        comptime CHUNK_K: Int = MXFP4_NUM_ELEMENTS_PER_CHUNK // MXFP4_BLOCK_SIZE
        var num_tile_rows = ceildiv(N, MXFP4_BLOCK_SIZE)
        var num_chunks_per_tile = ceildiv(K, CHUNK_K)
        var expected_bytes_per_expert = (
            num_tile_rows * num_chunks_per_tile * MXFP4_NUM_BYTES_PER_CHUNK
        )
        var expected_bytes = num_total_experts * expected_bytes_per_expert
        var b_bytes = (
            Int(b.shape()[0].value())
            * Int(b.shape()[1].value())
            * Int(b.shape()[2].value())
        )
        if b_bytes != expected_bytes:
            raise Error(
                "matmul.grouped.ragged.mxfp4: b byte size must equal"
                " num_total_experts * ceildiv(N, 32) * ceildiv(K, 128) * 2176"
                " (checkpoint fixed MXFP4 grid), got "
                + String(b_bytes)
                + " expected "
                + String(expected_bytes)
            )

        # Decode routes to the GEMV-shaped kernel (grouped_gemv_mxfp4.mojo);
        # prefill falls to the tiled path, exactly as the MXFP6 op splits --
        # the gate is conservative, so the else arm is correctness, not a perf
        # heuristic.
        if grouped_gemv_mxfp4_applies(
            _GROUPED_NUM_CORES, num_total_experts, total_rows, K, N
        ):
            grouped_gemv_mxfp4_dispatch[num_cores=_GROUPED_NUM_CORES](
                ctx,
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                a.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                b.to_tile_tensor[DType.uint8]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                expert_start_indices.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                expert_ids.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                num_total_experts,
                total_rows,
                K,
                N,
            )
        else:
            grouped_matmul_ragged_dispatch[
                DType.float16,
                sched_mc=_GROUPED_SCHED_MC,
                num_cores=_GROUPED_NUM_CORES,
                b_form="mxfp4",
            ](
                ctx,
                a.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                b.to_tile_tensor[DType.uint8]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.float16]](),
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                expert_start_indices.to_tile_tensor[DType.uint32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                expert_ids.to_tile_tensor[DType.int32]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                num_total_experts,
                K,
                N,
                _identity_epilogue,
            )
