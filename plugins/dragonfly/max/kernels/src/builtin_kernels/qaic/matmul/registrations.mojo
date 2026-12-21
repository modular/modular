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
"""Dragonfly fp16 matmul registrations.

Part of the `matmul` package, whose other modules are the combined-kernel HMX
matmul. This module keeps the `mo.matmul` registration and points it at the
host wrapper `adapter.matmul`, which allocates its a/b/c_packed scratch
internally per call.

The host `matmul` is re-exported from the package `__init__` so existing
consumers (`from .matmul import matmul`) keep working unchanged.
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

# Re-export the new combined-kernel host matmul. Consumers that need the
# device-callable matmul (`matmul_impl`, `matmul_kernel`,
# `matmul_impl_with_rp_epi`, `matmul_scratch_sizes`) import them directly from
# `.matmul.device_adapter`.
from .._device import DRAGONFLY
from .adapter import (
    dispatch_gemv_mxfp6_batched_gelu_gate_up,
    gemv_mxfp6_batch_band_applies,
    matmul,
    rms_norm_matmul_mxfp8,
)
from .matmul_hmx import packed_kc_ok, packed_nc_ok
from ..elemwise import gelu_gate_up_prod
from ..gemv import gemv_gelu_gate_up
from ..gemv_mxfp6 import gemv_mxfp6_gelu_gate_up
from ..mxfp6 import (
    MXFP6_BLOCK_SIZE,
    MXFP6_NUM_BYTES_PER_CHUNK,
    MXFP6_NUM_ELEMENTS_PER_CHUNK,
)
from ..mxfp8 import (
    MXFP8_BLOCK_SIZE,
    MXFP8_NUM_BYTES_PER_CHUNK,
    MXFP8_NUM_ELEMENTS_PER_CHUNK,
)
from ..utils import DRAGONFLY_NUM_CORES


@extensibility.register("mo.matmul", DRAGONFLY)
struct Matmul:
    """Registers the `mo.matmul` graph op for Dragonfly.

    The output is a `_LegacyComputeOutput`: a compute epilogue, or the identity
    one for an output with no epilogue, runs inside the matmul over the output
    buffer, while a store epilogue has no buffer behind it, so the matmul writes
    a scratch buffer that an elementwise pass stores through the output.
    """

    @staticmethod
    def execute[
        transpose_b: Bool,
        packed_b: Bool,
        _trace_name: StaticString,
    ](
        c: Some[Output & Fused & _LegacyComputeOutput & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime dtype = type_of(c).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).dtype == dtype
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).dtype == dtype
        comptime assert type_of(b).rank == 2
        comptime assert not (packed_b and transpose_b), (
            "transpose_b and packed_b cannot both be true because"
            " pre-packing transposes B"
        )
        comptime assert (
            not packed_b
        ), "mo.matmul: packed_b not supported on QAIC"
        comptime assert dtype == .float16, "mo.matmul on QAIC: fp16 only"
        var m = Int32(a.shape()[0].value())
        var k = Int32(a.shape()[1].value())
        var n = Int32(c.shape()[1].value())
        var a_ptr = (
            a.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
        )
        var b_ptr = (
            b.to_tile_tensor[dtype]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True]()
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

            matmul[
                num_cores=DRAGONFLY_NUM_CORES,
                tile_mode=1,
                b_transposed=transpose_b,
            ](
                c_view.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                a_ptr,
                b_ptr,
                m,
                k,
                n,
                epilogue,
                ctx,
            )
        else:
            # Output-store fusion (no compute lambda): the matmul result must be
            # written through the output's `store`, not a raw pointer (the
            # fusion has no buffer behind it). Matmul into a scratch buffer,
            # then apply the store fusion via an elementwise pass.
            var out_c = unsafe_fused_view(c)
            comptime assert conforms_to(type_of(out_c), Storable)
            var mm = Int(m)
            var nn = Int(n)
            var scratch = ctx.enqueue_create_buffer[dtype](mm * nn)
            matmul[
                num_cores=DRAGONFLY_NUM_CORES,
                tile_mode=1,
                b_transposed=transpose_b,
            ](
                scratch.unsafe_ptr().as_unsafe_any_origin(),
                a_ptr,
                b_ptr,
                m,
                k,
                n,
                ctx,
            )
            var src = scratch.unsafe_ptr()
            var ncols = nn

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
                Coord(mm, nn),
                ctx,
            )
            _ = scratch^


# TODO(GEX-4660): Fold this into the device entry point of `matmul.mxfp6` once
# a declarative kernel can take a scratch operand (GEX-4476) for `prod`, and
# remove this host op.
@extensibility.register("matmul.mxfp6.gelu_gate_up", DRAGONFLY)
struct MatmulMxfp6GeluGateUp:
    """`C = prod @ dequant(B_mxfp6).T` with
    `prod = gelu(gate) * (up / loss_scale_recip)` folded in: Gemma4's MLP down
    projection over its `[M, 2*K]` `gate_up`, whose rows are `[gate | up]`.
    `B_mxfp6` is the fixed MXFP6 grid `matmul.mxfp6` reads (see
    `qaic.matmul.matmul_universal_impl._dma_b`'s `b_mxfp6_fixed_grid` docs
    for the byte contract).

    One row and the few-row band fold the activation into the GEMV's own
    staging. Larger M materializes `prod` in DDR and runs the tiled matmul
    over it, then synchronizes the device to free `prod`.

    `b_scale` is accepted for op-signature symmetry with `matmul.mxfp6` but
    never read: the grid holds each block's scale inline.
    """

    @staticmethod
    def execute[
        format: Int,
        loss_scale_recip: Int = 256,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(b).rank == 2
        comptime assert type_of(b).dtype == DType.uint16
        comptime assert type_of(b_scale).rank == 2
        comptime assert type_of(b_scale).dtype == DType.uint8
        comptime assert (
            format == 0
        ), "matmul.mxfp6.gelu_gate_up: only format=0 (E2M3) is supported"
        _ = b_scale
        var m = Int32(a.shape()[0].value())
        # `a` is the MLP's `gate_up` [M, 2*K], so the matmul's own K is half
        # of it.
        var k = Int32(a.shape()[1].value() // 2)
        var n = Int32(c.shape()[1].value())

        # `b`'s fixed-grid contract: `ceildiv(N, 32)` row-tiles x
        # `ceildiv(K, 128)` chunks/tile x 3200 bytes/chunk -- no natural
        # `[N, K]`-shaped 2D view, so this checks `b`'s TOTAL byte count
        # against that tile/chunk grid rather than a specific dim0/dim1
        # split. Catches a caller (or a converter drift) that hands this op
        # data packed under a different MXFP6 grid before it ever reaches
        # the kernel's own addressing.
        var num_tile_rows = ceildiv(Int(n), MXFP6_BLOCK_SIZE)
        var num_chunks_per_tile = ceildiv(
            Int(k), MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE
        )
        var expected_bytes = (
            num_tile_rows * num_chunks_per_tile * MXFP6_NUM_BYTES_PER_CHUNK
        )
        var b_bytes = Int(b.shape()[0].value()) * Int(b.shape()[1].value()) * 2
        if b_bytes != expected_bytes:
            raise Error(
                "matmul.mxfp6.gelu_gate_up: b byte size must equal"
                " ceildiv(N, 32) * ceildiv(K, 128) * 3200 (checkpoint fixed"
                " MXFP6 grid), got "
                + String(b_bytes)
                + " expected "
                + String(expected_bytes)
            )

        comptime gelu_scale = 1.0 / Float64(loss_scale_recip)
        if m == 1:
            gemv_mxfp6_gelu_gate_up[
                num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
            ](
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
                Int(k),
                Int(n),
                ctx,
            )
        elif gemv_mxfp6_batch_band_applies[fold_gelu_gate_up=True](
            Int(m), Int(k), Int(n)
        ):
            # A verify forward's few rows, folded the same way. Worth routing
            # separately rather than letting the branch below serve them:
            # that one materializes `prod` in DDR and has to drain the device
            # to free it, and a per-invocation drain is what stops a chain of
            # these layers pipelining.
            dispatch_gemv_mxfp6_batched_gelu_gate_up[
                num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
            ](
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
                Int(m),
                Int(k),
                Int(n),
                ctx,
            )
        else:
            var prod = ctx.enqueue_create_buffer[.float16](Int(m) * Int(k))
            gelu_gate_up_prod[
                num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
            ](
                prod.unsafe_ptr().as_unsafe_any_origin(),
                a.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                Int(m),
                Int(k),
                ctx,
            )
            matmul[
                num_cores=DRAGONFLY_NUM_CORES,
                tile_mode=1,
                b_transposed=True,
                b_mxfp6=True,
            ](
                c.to_tile_tensor[DType.float16]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                prod.unsafe_ptr().as_unsafe_any_origin(),
                b.to_tile_tensor[DType.uint16]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True]()
                .unsafe_bitcast[Scalar[.float16]](),
                m,
                k,
                n,
                ctx,
            )
            _ = prod^


@extensibility.register("matmul.mxfp8", DRAGONFLY)
struct MatmulMxfp8:
    """`C = A @ dequant(B_mxfp8).T` where `B_mxfp8` is the
    MiniMax-M3.1-Flash checkpoint's fixed, M-independent MXFP8 grid --
    `qaic.mxfp8`'s layout contract: the MXFP6 fixed grid with the value width
    widened to 8-bit E4M3 codes, one chunk per 32 rows (N) x 128 K values at
    4224 bytes (4096 code bytes + 128 inline E8M0 scale bytes). This is the
    format M3.1's attention, indexer, shared-expert and dense-MLP projections
    ship in -- plain per-SoC matmuls, so there is no grouped variant.

    `b_scale` is accepted for op-signature symmetry with other Dragonfly quantized
    matmuls but never read: this format embeds each block's scale inline in
    its own compressed chunk, so there is no separate scale tensor.

    M3.1's activations take no Gemma4-style gelu fold (M3.1 is SwiGLU), so
    this op has no `fold_gelu_gate_up`/`loss_scale_recip` parameters; a fused
    SwiGLU-epilogue variant is a follow-up.
    """

    @staticmethod
    def execute[
        format: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(b).rank == 2
        comptime assert type_of(b).dtype == DType.uint8
        comptime assert type_of(b_scale).rank == 2
        comptime assert type_of(b_scale).dtype == DType.uint8
        comptime assert (
            format == 0
        ), "matmul.mxfp8: only format=0 (E4M3) is supported"
        _ = b_scale
        var m = Int32(a.shape()[0].value())
        var k = Int32(a.shape()[1].value())
        var n = Int32(c.shape()[1].value())

        # `b`'s fixed-grid contract: `ceildiv(N, 32)` row-tiles x
        # `ceildiv(K, 128)` chunks/tile x 4224 bytes/chunk -- no natural
        # `[N, K]`-shaped 2D view, so this checks `b`'s TOTAL byte count
        # against that tile/chunk grid rather than a specific dim0/dim1
        # split, catching a caller (or converter drift) that hands this op
        # data packed under a different MXFP grid before it reaches the
        # kernel's own addressing. MXFP8 is one byte per value, so a uint8
        # `b` carries its byte count with no element-size multiplier.
        var num_tile_rows = ceildiv(Int(n), MXFP8_BLOCK_SIZE)
        var num_chunks_per_tile = ceildiv(
            Int(k), MXFP8_NUM_ELEMENTS_PER_CHUNK // MXFP8_BLOCK_SIZE
        )
        var expected_bytes = (
            num_tile_rows * num_chunks_per_tile * MXFP8_NUM_BYTES_PER_CHUNK
        )
        var b_bytes = Int(b.shape()[0].value()) * Int(b.shape()[1].value())
        if b_bytes != expected_bytes:
            raise Error(
                "matmul.mxfp8: b byte size must equal ceildiv(N, 32) *"
                " ceildiv(K, 128) * 4224 (checkpoint fixed MXFP8 grid), got "
                + String(b_bytes)
                + " expected "
                + String(expected_bytes)
            )

        # The adapter's `b_mxfp8` dispatch routes M=1 and the few-row decode
        # band to the HVX GEMV (`gemv_mxfp8.mojo`) and everything else to the
        # tiled fixed-grid decompress.
        matmul[
            num_cores=DRAGONFLY_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_mxfp8=True,
        ](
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
            .unsafe_mut_cast[True]()
            .unsafe_bitcast[Scalar[.float16]](),
            m,
            k,
            n,
            ctx,
        )


def check_packed_tile[kc: Int, nc: Int]():
    """Fails compilation for a `matmul.packed` tile size the matmul can't
    read.

    The limits are `packed_kc_ok` and `packed_nc_ok`, which the matmul also
    checks at run time.

    Parameters:
        kc: The K extent of one packed B tile.
        nc: The N extent of one packed B tile.
    """
    comptime assert packed_kc_ok(
        kc
    ), "matmul.packed: kc must be a multiple of 32, at most 2048"
    comptime assert packed_nc_ok(
        nc
    ), "matmul.packed: nc must be a multiple of 32, at most 256"


@extensibility.register("matmul.packed", DRAGONFLY)
struct MatmulPacked:
    """`C = A @ B.T` with the `[N, K]` fp16 weight `B` packed into the HMX
    tile grid.

    `b` holds `B` as `kc` x `nc` tiles. Tile `(p, j)` covers K rows
    `[p*kc, (p+1)*kc)` and N columns `[j*nc, (j+1)*nc)`, and starts at element
    `(p * N/nc + j) * kc * nc`. Inside a tile, the 32 x 32 blocks are ordered
    by N block and then by K block, and each block is in the HMX weight
    layout: element `(k, n)` of a block is at `(k // 2) * 64 + n * 2 + k % 2`.
    The shape of `b` is `[K/kc, N*kc]`, so axis 0 indexes K tiles and a slice
    of axis 1 in steps of `nc*kc` selects whole N tiles.

    The matmul reads the tiles as they are, and does not convert the layout
    of `B` on each call.
    """

    @staticmethod
    def execute[
        kc: Int,
        nc: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(b).rank == 2
        comptime assert type_of(b).dtype == DType.float16
        check_packed_tile[kc, nc]()
        var m = Int(a.shape()[0].value())
        var k = Int(a.shape()[1].value())
        var n = Int(c.shape()[1].value())
        if k % kc != 0 or n % nc != 0:
            raise Error(
                String(
                    (
                        "matmul.packed: K and N must be multiples of kc and nc,"
                        " got K="
                    ),
                    k,
                    " N=",
                    n,
                    " kc=",
                    kc,
                    " nc=",
                    nc,
                )
            )
        var b_rows = Int(b.shape()[0].value())
        var b_cols = Int(b.shape()[1].value())
        if b_rows != k // kc or b_cols != n * kc:
            raise Error(
                String(
                    "matmul.packed: b must have shape [K/kc, N*kc] = [",
                    k // kc,
                    ", ",
                    n * kc,
                    "], got [",
                    b_rows,
                    ", ",
                    b_cols,
                    "]",
                )
            )

        matmul[
            num_cores=DRAGONFLY_NUM_CORES,
            tile_mode=1,
            b_transposed=True,
            b_packed=True,
        ](
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            b.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            Int32(m),
            Int32(k),
            Int32(n),
            ctx,
            packed_kc=kc,
            packed_nc=nc,
        )


@extensibility.register("matmul.mxfp8_rms_norm", DRAGONFLY)
struct MatmulMxfp8RmsNorm:
    """`normed = rms_norm(A) * gamma` and `C = normed @ dequant(B_mxfp8).T`.

    The norm is `mo.composite.reduce.rms_norm` with no weight offset, rounded
    before the weight; `B` is `matmul.mxfp8`'s grid. A decode row takes one
    launch, as the MXFP8 GEMV norms the row it stages. `normed` is an output
    for the row's other consumers. Outputs `c [M, N]` and `normed [M, K]`,
    inputs `a [M, K]`, `gamma [K]` and `b`, fp16 but for `b`.
    """

    @staticmethod
    def execute[
        epsilon: Float32,
    ](
        c: Some[Output & Tensor],
        normed: Some[Output & Tensor],
        a: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime name = "matmul.mxfp8_rms_norm"
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(normed), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c).dtype == DType.float16
        comptime assert type_of(normed).rank == 2
        comptime assert type_of(normed).dtype == DType.float16
        comptime assert type_of(a).rank == 2
        comptime assert type_of(a).dtype == DType.float16
        comptime assert type_of(gamma).rank == 1
        comptime assert type_of(gamma).dtype == DType.float16
        comptime assert type_of(b).rank == 2
        comptime assert type_of(b).dtype == DType.uint8
        var m = Int(a.shape()[0].value())
        var k = Int(a.shape()[1].value())
        var n = Int(c.shape()[1].value())
        if (
            Int(gamma.shape()[0].value()) != k
            or Int(normed.shape()[0].value()) != m
            or Int(normed.shape()[1].value()) != k
            or Int(c.shape()[0].value()) != m
        ):
            raise Error(name, ": gamma must be [K], normed [M, K], c [M, N]")
        var expected_bytes = (
            ceildiv(n, MXFP8_BLOCK_SIZE)
            * ceildiv(k, MXFP8_NUM_ELEMENTS_PER_CHUNK // MXFP8_BLOCK_SIZE)
            * MXFP8_NUM_BYTES_PER_CHUNK
        )
        if (
            Int(b.shape()[0].value()) * Int(b.shape()[1].value())
            != expected_bytes
        ):
            raise Error(name, ": b is not the MXFP8 grid of [N, K]")
        rms_norm_matmul_mxfp8[num_cores=DRAGONFLY_NUM_CORES, norm_eps=epsilon](
            c.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            normed.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr(),
            a.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            gamma.to_tile_tensor[DType.float16]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            b.to_tile_tensor[DType.uint8]()
            .as_unsafe_any_origin()
            .unsafe_ptr()
            .unsafe_mut_cast[True](),
            m,
            k,
            n,
            ctx,
        )


# Hand-emitted (via `ops.custom`) fused MLP down-projection: folds the Gemma4
# `split -> gelu -> *(up*scale) -> down_proj` chain into one op. Values are
# `[gate_up, w_down]`; `gate_up` is `[M, 2*K] = [gate|up]`, `w_down` is `[N, K]`
# (transposed storage). The loss-scale is passed as its integer reciprocal
# because `ops.custom` parameters are int/bool/str/DType only (no float);
# `256 -> 1/256 == 2^-8` is exact in fp16. The Python `ops.custom` call MUST
# pass `values` in this order.
@extensibility.register("matmul.gelu_gate_up_down_gemv", DRAGONFLY)
struct GeluGateUpDownGemv:
    @staticmethod
    def execute[
        loss_scale_recip: Int = 256,
    ](
        output: Some[Output & Tensor],
        gate_up: Some[Input & Tensor],
        w_down: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(gate_up), TileTensorable)
        comptime assert conforms_to(type_of(w_down), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(gate_up).rank == 2
        comptime assert type_of(gate_up).dtype == dtype
        comptime assert type_of(w_down).rank == 2
        comptime assert type_of(w_down).dtype == dtype
        comptime if not ctx.target.is_accelerator():
            raise Error(
                "matmul.gelu_gate_up_down_gemv: unsupported target ",
                ctx.target.device_kind_label(),
            )
        comptime assert (
            dtype == .float16
        ), "matmul.gelu_gate_up_down_gemv on QAIC: fp16 only"

        var m = Int(gate_up.shape()[0].value())
        var k = Int(w_down.shape()[1].value())
        var n = Int(w_down.shape()[0].value())

        if Int(gate_up.shape()[1].value()) != 2 * k:
            raise Error("gate_up last dim must be 2*K (concatenated gate|up)")
        if Int(output.shape()[1].value()) != n:
            raise Error("output last dim must match w_down rows (N)")
        if k % 64 != 0:
            raise Error("K must be a multiple of 64 (HVX vector width)")

        comptime gelu_scale = 1.0 / Float64(loss_scale_recip)

        # Decode (M=1): fold the activation into the gemv A-staging so the
        # split/gelu/mul op and its intermediate buffer disappear (one submit).
        # Prefill (M>1): materialize `prod` then run the standard matmul (same
        # submit count as the unfused chain, still correct for the ragged graph).
        if m == 1:
            gemv_gelu_gate_up[
                num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
            ](
                output.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                gate_up.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                w_down.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                k,
                n,
                ctx,
            )
        else:
            var prod = ctx.enqueue_create_buffer[dtype](m * k)
            gelu_gate_up_prod[
                num_cores=DRAGONFLY_NUM_CORES, gelu_scale=gelu_scale
            ](
                prod.unsafe_ptr().as_unsafe_any_origin(),
                gate_up.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                m,
                k,
                ctx,
            )
            matmul[
                num_cores=DRAGONFLY_NUM_CORES,
                tile_mode=1,
                b_transposed=True,
            ](
                output.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr(),
                prod.unsafe_ptr().as_unsafe_any_origin(),
                w_down.to_tile_tensor[dtype]()
                .as_unsafe_any_origin()
                .unsafe_ptr()
                .unsafe_mut_cast[True](),
                Int32(m),
                Int32(k),
                Int32(n),
                ctx,
            )
            _ = prod^
