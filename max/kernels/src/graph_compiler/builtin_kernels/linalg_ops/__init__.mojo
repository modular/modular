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


# ===-----------------------------------------------------------------------===#
# General imports
# ===-----------------------------------------------------------------------===#

"""Registers matmul-family graph ops (matmul, grouped, batched, and quantized variants) and dispatches them to the `linalg` kernels."""

from std.collections import OptionalReg
from std.sys import align_of
from std.sys.info import (
    _accelerator_arch,
    simd_width_of,
    size_of,
)
import extensibility

# ===-----------------------------------------------------------------------===#
# Kernel imports
# ===-----------------------------------------------------------------------===#

from max.gpu.host import DeviceBuffer, DeviceContext
from layout.tile_tensor import row_major
from max.gpu.host.info import is_gpu, _is_sm10x_gpu
from layout import (
    Coord,
    Idx,
    DefaultEngine,
    TileTensor,
    UNKNOWN_VALUE,
    row_major,
)
from layout.coord import DynamicCoord
from linalg.bmm import batched_matmul, batched_matmul_shape
from linalg.grouped_matmul_mxfp8 import grouped_matmul_mxfp8
from linalg.grouped_matmul_nvfp4 import grouped_matmul_nvfp4
from linalg.fp8_quantization import matmul_dynamic_scaled_fp8
from linalg.block_scaled_quantization import block_scaled_matmul
from linalg.matmul.gpu.sm100.block_scaled_dispatch import (
    block_scaled_matmul_block_diagonal,
)
from linalg.arch.amd.block_scaled_mma import CDNA4F8F6F4MatrixFormat
from linalg.matmul.gpu.amd.block_scaled_matmul_amd import (
    mxfp6_block_scaled_matmul_amd,
)
from linalg.matmul.gpu.amd import (
    block_scaled_matmul_amd,
    block_scaled_grouped_matmul_amd,
    block_scaled_grouped_matmul_amd_preb,
)
from linalg.gemv import (
    mixed_gemv_store_epilogue,
    router_gate_mixed_gemv,
    router_gate_use_mixed_gemv,
)
from linalg.router_gate_gemm import router_gate_tf32_gemm
from linalg.matmul.gpu.amd.smallm_streaming_matmul import (
    smallm_streaming_matmul,
)
from linalg.matmul.gpu.apple.fp4_matmul import enqueue_apple_fp4_matmul
from linalg.matmul.gpu.apple.fp8_gemv import enqueue_apple_fp8_matmul
from linalg.matmul.gpu.apple.int8_matmul import (
    enqueue_apple_int8_matmul,
    enqueue_apple_int8_quantize_activation,
)
from linalg.grouped_matmul_sm100_blockwise_fp8 import (
    grouped_matmul_dynamic_scaled_fp8,
)
from linalg.grouped_matmul_block_scaled_dispatch import (
    grouped_matmul_block_scaled_dispatch,
)
from linalg.matmul.gpu.sm100_structured.grouped_block_scaled_1d1d import (
    grouped_matmul_block_scaled_swiglu_sm100_dispatch,
)
from linalg.matmul.gpu.sm100_structured.structured_kernels.row_scales import (
    RealRowScales,
)
from linalg.swiglu_activation import get_swiglu_activation
from linalg.matmul.gpu.sm100_structured.default.dispatch_fused_bias_residual import (
    fused_bias_residual_matmul_dispatch_sm100,
)
from linalg.matmul.gpu.sm100_structured.fused_swiglu import (
    matmul_swiglu_dispatch_sm100_bf16,
)
from linalg.bmm import batched_matmul_dynamic_scaled_fp8
from linalg.grouped_matmul import (
    grouped_matmul,
    grouped_matmul_rowwise_dynamic_scaled_fp8,
)
from linalg.lora import expand_qkv_sm100, shrink_qkv_permute_3mn_sm100
from linalg.matmul import matmul
from linalg.matmul.gpu import _matmul_gpu
from linalg.matrix_band_part import matrix_band_part
from linalg.packing import _pack_b_ndbuffer_impl, pack_matmul_b_shape_func
from nn._ragged_utils import merge_ragged_tensors
from nn.gemv_partial_norm import gemv_and_partial_norm
from extensibility import (
    Fused,
    Input,
    Loadable,
    LoadAccess,
    Output,
    Storable,
    StoreAccess,
    Tensor,
    TileTensorable,
    unsafe_fused_view,
    UnsafeFusedView,
)
from extensibility import (
    _LegacyComputable,
    _LegacyComputeOutput,
)
from std.logger import Logger

comptime logger = Logger()

from max.algorithm.functional import elementwise
from std.utils.numerics import get_accum_type

# ===-----------------------------------------------------------------------===#


@extensibility.register(
    "mo.composite.matmul_fused_partial_rms_norm",
    extensibility.CUDA | extensibility.HIP | extensibility.METAL,
)
struct MatmulFusedPartialRMSNorm:
    """Fuses GEMV (M=1 matmul) with partial RMS normalization.

    Computes y = x @ W.T, then applies RMS normalization to the first N_normed
    columns while passing the remaining columns through unchanged.
    """

    @staticmethod
    def execute[
        epsilon: Float32,
        weight_offset: Float32,
        transpose_b: Bool = True,
    ](
        normed_output: Some[Output & Tensor],
        unnormed_output: Some[Output & Tensor],
        input: Some[Input & Tensor],
        weight: Some[Input & Tensor],
        gamma: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        """Execute fused GEMV + partial RMS norm.

        Calls `gemv_and_partial_norm` from `nn.gemv_partial_norm` which
        computes y = x @ W.T, then partitions y into normed and
        unnormed outputs.

        Parameters:
            epsilon: Small constant added to the squared mean before
                the reciprocal square root for numerical stability.
            weight_offset: Reserved for API consistency with other RMS
                norm ops; not consumed by this kernel.
            transpose_b: Whether to transpose `weight` before the matmul
                (defaults to `True`).

        Args:
            normed_output: Output tensor holding the RMS-normalized
                leading columns of the matmul result.
            unnormed_output: Output tensor holding the trailing columns
                of the matmul result, passed through unchanged.
            input: Input activation tensor `x` of the GEMV.
            weight: Weight matrix `W` of shape `(N, K)` (rank 2).
            gamma: RMS normalization scale vector (rank 1).
            ctx: The device context used to enqueue the kernel.
        """
        comptime assert conforms_to(type_of(normed_output), TileTensorable)
        comptime assert conforms_to(type_of(unnormed_output), TileTensorable)
        comptime assert conforms_to(type_of(input), TileTensorable)
        comptime assert conforms_to(type_of(weight), TileTensorable)
        comptime assert conforms_to(type_of(gamma), TileTensorable)
        comptime dtype = type_of(normed_output).dtype
        comptime rank = type_of(normed_output).rank
        comptime assert type_of(unnormed_output).rank == rank
        comptime assert type_of(input).rank == rank
        comptime assert type_of(weight).rank == 2
        comptime assert type_of(gamma).rank == 1
        gemv_and_partial_norm[
            c_type=dtype,
            a_type=dtype,
            transpose_b=transpose_b,
            fused=True,
            eps=epsilon,
        ](
            normed_output.to_tile_tensor(),
            unnormed_output.to_tile_tensor[dtype](),
            input.to_tile_tensor[dtype](),
            weight.to_tile_tensor[dtype](),
            gamma.to_tile_tensor[dtype](),
            ctx,
        )


@extensibility.register_shape_function(
    "mo.composite.matmul_fused_partial_rms_norm"
)
def composite_matmul_fused_partial_rms_norm_shape(
    input: Some[Tensor],
    weight: Some[Tensor],
    gamma: Some[Tensor],
) -> type_of(input.shape()):
    """Computes the output shape for the `mo.composite.matmul_fused_partial_rms_norm` graph op.

    Args:
        input: Input activation tensor `x` of the GEMV.
        weight: Weight matrix `W` of shape `(N, K)` (rank 2).
        gamma: RMS normalization scale vector (rank 1).

    Returns:
        The output shape, which matches the `input` shape.
    """
    comptime assert (
        type_of(weight).dtype == type_of(input).dtype
    ), "weight and input must share a dtype"
    comptime assert (
        type_of(gamma).dtype == type_of(input).dtype
    ), "gamma and input must share a dtype"
    comptime assert type_of(weight).rank == 2, "weight must be rank 2"
    comptime assert type_of(gamma).rank == 1, "gamma must be rank 1"
    # Return the input shape for normed output
    # The actual shape split is handled by the op semantics
    return input.shape()


@extensibility.register("mo.matmul", extensibility.CPU)
struct MatmulCPU:
    """Registers the `mo.matmul` graph op for CPU devices.

    Two `execute` overloads under one registration: the graph compiler calls
    the fused one when the output has a fused epilogue and the plain one when
    it has none. The CPU kernel accumulates in its output buffer, so the fused
    form lends it a buffer of its own, or only the output's shape when a
    low-precision output accumulates in the kernel's f32 scratch, and the
    epilogue stores each finished tile into the fused output, while the plain
    form has the kernel write the output directly. The pair is
    grandfathered on the graph compiler's allow list; new kernels declare one
    `execute` with a `StoreAccess` output.
    """

    @staticmethod
    def execute[
        transpose_b: Bool,
        packed_b: Bool,
        _trace_name: StaticString,
    ](
        c: Some[Output & Fused & StoreAccess & Tensor],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime assert not (packed_b and transpose_b), (
            "transpose_b and b_packed cannot both be true because"
            " pre-packing transposes B"
        )
        comptime assert conforms_to(type_of(c), Storable)
        comptime assert type_of(c).rank == 2
        comptime dtype = type_of(c).dtype

        # The epilogue closure copies its capture into the kernel's loops, so
        # refine the output to the register-passable value it arrives as.
        comptime assert conforms_to(
            type_of(c), Deinitable & ImplicitlyCopyable & RegisterPassable
        )

        @inline(.always)
        def epilogue_fn[
            _dtype: DType, _width: SIMDLength, *, alignment: Int
        ](coords: Coord, val: SIMD[_dtype, _width]) {var c}:
            comptime assert (
                coords.rank == 2
            ), "the matmul epilogue contract is rank 2"
            c.store[width=Int(_width), element_alignment=alignment](
                coords, rebind[SIMD[dtype, Int(_width)]](val)
            )

        # The CPU matmul accumulates its result in `c` and then hands each
        # finished tile to `epilogue_fn`, which stores it into the fused
        # output. The fused output has no buffer the kernel may use as `c`
        # (writing through it would bypass the epilogue), so `c` is supplied
        # here, depending on the output dtype:
        #
        # - f16/bf16/f8: the kernel already accumulates in its own f32 scratch
        #   (KERN-2790 in `_matmul_cpu_dispatch`) and reads `c` only for its
        #   shape, so `c` is a dangling pointer with the output's layout and
        #   nothing is allocated. The condition below must stay in step with
        #   the kernel's: if the kernel ever writes `c` for these dtypes, the
        #   dangling pointer is undefined behavior.
        # - Every other dtype accumulates in `c`, so `c` is a buffer of the
        #   output's size from `ctx`, the allocator the graph's own output
        #   buffer came from. Unlike that buffer, it is allocated on every
        #   call and sits outside the graph's memory plan.
        #
        # TODO(GEX-4431): let kernels declare scratch to the graph so this
        # buffer is memory planned instead of allocated on every call.
        var c_layout = row_major(c.shape().tuple())
        var c_ptr = MutPointer[
            Scalar[dtype], MutUnsafeUntrackedOrigin
        ].unsafe_dangling()
        var c_buf = Optional[DeviceBuffer[dtype]]()
        comptime if get_accum_type[dtype]() == dtype:
            var buf = ctx.enqueue_create_buffer[dtype](c_layout.product())
            c_ptr = buf.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            c_buf = buf^
        matmul[
            transpose_a=False,
            transpose_b=transpose_b,
            b_packed=packed_b,
            _trace_description=_trace_name,
        ](
            TileTensor(c_ptr, c_layout),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            epilogue_fn,
            ctx,
        )
        _ = c_buf^

    @staticmethod
    def execute[
        transpose_b: Bool,
        packed_b: Bool,
        _trace_name: StaticString,
    ](
        c: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime assert not (packed_b and transpose_b), (
            "transpose_b and b_packed cannot both be true because"
            " pre-packing transposes B"
        )
        matmul[
            transpose_a=False,
            transpose_b=transpose_b,
            b_packed=packed_b,
            _trace_description=_trace_name,
        ](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            ctx,
        )


# Names the GPU APIs rather than using `ACCELERATOR`, which also matches
# accelerators that register their own `mo.matmul` kernels. The predicate
# has no negation, so the three GPU APIs are spelled out.
@extensibility.register(
    "mo.matmul",
    extensibility.CUDA | extensibility.HIP | extensibility.METAL,
)
struct MatmulGPU:
    """Registers the `mo.matmul` graph op for GPU devices.

    Two `execute` overloads under one registration: the graph compiler calls
    the fused one when the output has a fused epilogue and the plain one when
    it has none. The fused form takes a `_LegacyComputeOutput` because kernels
    that write output tiles with a bulk copy, such as TMA on SM100, apply the
    epilogue's value transform before the write; when the epilogue must own
    the store instead, the matmul gets only the output's shape. The plain form
    has the matmul write the output directly. The pair is grandfathered on the
    graph compiler's allow list; new kernels declare one `execute` with a
    `StoreAccess` output.
    """

    @staticmethod
    def execute[
        transpose_b: Bool,
        packed_b: Bool,
        _trace_name: StaticString,
    ](
        c: Some[Output & Fused & _LegacyComputeOutput & Tensor],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        # TODO(KERN-3837): The store-epilogue matmul has no output buffer to
        # write, yet every GPU matmul interface on its path still takes a
        # `c: TileTensor`, so the store branch below hands it a tile over a
        # null pointer (see the TODO there). Once that path takes the output
        # dtype and layout instead, pass `c`'s layout directly.
        comptime assert not packed_b, "packed B is only supported on CPU"
        comptime assert type_of(c).rank == 2
        comptime dtype = type_of(c).dtype

        # The epilogue runs in the kernels the matmul launches, so it
        # copy-captures the access-enabled view rather than the host proxy.
        comptime assert conforms_to(type_of(c), UnsafeFusedView)

        comptime if conforms_to(type_of(c), _LegacyComputable):
            var c_view = unsafe_fused_view(c)
            comptime assert (
                conforms_to(type_of(c_view), Output)
                and conforms_to(type_of(c_view), _LegacyComputable)
                and conforms_to(type_of(c_view), TileTensorable)
            )

            @inline(.always)
            def output_compute_fn[
                _dtype: DType, _width: SIMDLength, *, alignment: Int
            ](coords: Coord, val: SIMD[_dtype, _width]) {var c_view} -> SIMD[
                _dtype, _width
            ]:
                comptime assert (
                    coords.rank == 2
                ), "the matmul epilogue contract is rank 2"
                return rebind[SIMD[_dtype, _width]](
                    c_view.compute[
                        width=Int(_width), element_alignment=alignment
                    ](
                        coords,
                        rebind[SIMD[type_of(c_view).dtype, Int(_width)]](val),
                    )
                )

            matmul[
                transpose_a=False,
                transpose_b=transpose_b,
                _trace_description=_trace_name,
            ](
                c_view.to_tile_tensor(),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                output_compute_fn,
                ctx,
            )
        else:
            var c_view = unsafe_fused_view(c)
            comptime assert conforms_to(type_of(c_view), Storable)

            @inline(.always)
            def epilogue_fn[
                _dtype: DType, _width: SIMDLength, *, alignment: Int
            ](coords: Coord, val: SIMD[_dtype, _width]) {var c_view}:
                comptime assert (
                    coords.rank == 2
                ), "the matmul epilogue contract is rank 2"
                c_view.store[width=Int(_width), element_alignment=alignment](
                    coords,
                    rebind[SIMD[type_of(c_view).dtype, Int(_width)]](val),
                )

            # TODO(KERN-3837): `epilogue_fn` owns every output store, so the
            # matmul gets only `c`'s shape, over a null pointer it never
            # dereferences. Replace the null tile with the output layout once
            # the store-epilogue matmul takes one.
            var c_ptr: Optional[
                MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin]
            ] = None
            matmul[
                transpose_a=False,
                transpose_b=transpose_b,
                _trace_description=_trace_name,
            ](
                TileTensor(c_ptr._unsafe_nullable(), row_major(c.shape())),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                epilogue_fn,
                ctx,
            )

    @staticmethod
    def execute[
        transpose_b: Bool,
        packed_b: Bool,
        _trace_name: StaticString,
    ](
        c: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises where not conforms_to(type_of(c), Fused):
        comptime assert not packed_b, "packed B is only supported on CPU"
        matmul[
            transpose_a=False,
            transpose_b=transpose_b,
            _trace_description=_trace_name,
        ](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            ctx,
        )


@extensibility.register("mo.matmul.row_invariant")
struct MatmulRowInvariant:
    """Registers the `mo.matmul.row_invariant` graph op with the graph compiler.

    Computes `c = a @ b.T` for BF16 `a`, `b` and `c` as `mo.matmul` does,
    except that a one-row launch stays off the GEMV and runs the multi-row
    dispatch instead. A model whose decode step must match its multi-row
    speculative verify opts in per projection. Only the SM100 dispatch honors
    the opt-in, so another target fails to compile, and an `N = 1` output
    still takes the GEMV at every row count.

    That removes the GEMV arm and nothing else: the SM100 heuristic it lands on
    still picks its kernel and its `num_split_k` by the runtime row count, from
    tables bucketed in `m`. Two row counts in the same bucket reduce K in the
    same order and so agree bit for bit; two that straddle a bucket edge do
    not, and that edge is a property of the `(N, K)` shape, not of this op.
    Pinning one configuration across the whole range would give the bit
    identity the name suggests, at the cost of the decode bucket's tuned
    split-K geometry above it, so it is not what this op does; a caller that
    needs it for a shape whose buckets differ has to pin the split itself.
    """

    @staticmethod
    def execute[](
        c: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"
        comptime assert (
            ctx.target._has_blackwell_tcgen05()
        ), "mo.matmul.row_invariant is row-invariant only on SM100"
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        _matmul_gpu[use_tensor_core=True, transpose_b=True, row_invariant=True](
            c.to_tile_tensor(), a.to_tile_tensor(), b.to_tile_tensor(), ctx
        )


@extensibility.register("mo.batch_matmul", extensibility.CPU)
struct BatchMatmulCPU:
    """Registers the `mo.batch_matmul` graph op for CPU devices.

    Two `execute` overloads under one registration: the graph compiler calls
    the fused one when the output has a fused epilogue and the plain one when
    it has none. The fused form's epilogue stores each finished tile into the
    fused output, while the plain form has the kernel write the output
    directly. The pair is grandfathered on the graph compiler's allow list;
    new kernels declare one `execute` with a `StoreAccess` output.
    """

    @staticmethod
    def execute[
        transpose_b: Bool,
    ](
        c: Some[Output & Fused & StoreAccess & Tensor],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), Storable)
        comptime dtype = type_of(c).dtype

        # The epilogue closure copies its capture into the kernel's loops, so
        # refine the output to the register-passable value it arrives as.
        comptime assert conforms_to(
            type_of(c), Deinitable & ImplicitlyCopyable & RegisterPassable
        )

        @inline(.always)
        def epilogue_fn[
            _dtype: DType, _width: SIMDLength, *, alignment: Int
        ](coords: Coord, val: SIMD[_dtype, _width]) {var c}:
            c.store[width=Int(_width), element_alignment=alignment](
                coords, rebind[SIMD[dtype, Int(_width)]](val)
            )

        # As in `MatmulCPU`, the fused output has no buffer the kernel may use
        # as `c`, so `c` is supplied here. f16/bf16/f8 outputs accumulate in
        # registers and read `c` only for its shape, so `c` is a dangling
        # pointer with the output's layout; this must stay in step with
        # `_batched_matmul_cpu_impl`. Every other dtype accumulates in `c` (and
        # Apple Accelerate writes it before the epilogue reads it back), so `c`
        # is a buffer of the output's size from `ctx`.
        #
        # TODO(GEX-4431): take this buffer through an accumulator trait bound
        # the graph provides and memory plans, instead of allocating it on
        # every call.
        var c_layout = row_major(c.shape().tuple())
        var c_ptr = MutPointer[
            Scalar[dtype], MutUnsafeUntrackedOrigin
        ].unsafe_dangling()
        var c_buf = Optional[DeviceBuffer[dtype]]()
        comptime if get_accum_type[dtype]() == dtype:
            var buf = ctx.enqueue_create_buffer[dtype](c_layout.product())
            c_ptr = buf.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ]()
            c_buf = buf^
        batched_matmul[transpose_a=False, transpose_b=transpose_b](
            TileTensor(c_ptr, c_layout),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            epilogue_fn,
            context=ctx,
        )
        _ = c_buf^

    @staticmethod
    def execute[
        transpose_b: Bool,
    ](
        c: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises where not conforms_to(type_of(c), Fused):
        batched_matmul[transpose_a=False, transpose_b=transpose_b](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            context=ctx,
        )


@extensibility.register("mo.batch_matmul", extensibility.ACCELERATOR)
struct BatchMatmulGPU:
    """Registers the `mo.batch_matmul` graph op for GPU devices.

    Two `execute` overloads under one registration: the graph compiler calls
    the fused one when the output has a fused epilogue and the plain one when
    it has none. The fused form's epilogue stores each value into the fused
    output, while the plain form has the kernel write the output directly.
    The pair is grandfathered on the graph compiler's allow list; new kernels
    declare one `execute` with a `StoreAccess` output.
    """

    @staticmethod
    def execute[
        transpose_b: Bool,
    ](
        c: Some[Output & Fused & StoreAccess & Tensor],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises:
        comptime dtype = type_of(c).dtype

        # The epilogue runs in the kernels the matmul launches, so it
        # copy-captures the access-enabled view rather than the host proxy.
        comptime assert conforms_to(type_of(c), UnsafeFusedView)
        var c_view = unsafe_fused_view(c)
        comptime assert conforms_to(type_of(c_view), Storable)

        @inline(.always)
        def epilogue_fn[
            _dtype: DType, _width: SIMDLength, *, alignment: Int
        ](coords: Coord, val: SIMD[_dtype, _width]) {var c_view}:
            c_view.store[width=Int(_width), element_alignment=alignment](
                coords,
                rebind[SIMD[type_of(c_view).dtype, Int(_width)]](val),
            )

        # `epilogue_fn` owns every output store, so `c` supplies only the
        # shape: a dangling pointer with the output's layout. The batched
        # matmul never writes `c` under a store epilogue; the one path that
        # needs the product materialized stages it in its own scratch.
        var c_ptr = MutPointer[
            Scalar[dtype], MutUnsafeUntrackedOrigin
        ].unsafe_dangling()
        batched_matmul[transpose_a=False, transpose_b=transpose_b](
            TileTensor(c_ptr, row_major(c.shape().tuple())),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            epilogue_fn,
            context=ctx,
        )

    @staticmethod
    def execute[
        transpose_b: Bool,
    ](
        c: Some[Output & TileTensorable],
        a: Some[Input & TileTensorable],
        b: Some[Input & TileTensorable],
        ctx: DeviceContext,
    ) raises where not conforms_to(type_of(c), Fused):
        batched_matmul[transpose_a=False, transpose_b=transpose_b](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            context=ctx,
        )


@extensibility.register_shape_function("mo.batch_matmul")
def batch_matmul_shape(
    a: Some[TileTensorable], b: Some[TileTensorable]
) raises -> DynamicCoord[.int, type_of(a).rank]:
    """Computes the output shape for the `mo.batch_matmul` graph op.

    Args:
        a: Left-hand batched input tensor.
        b: Right-hand batched input tensor.

    Returns:
        The output shape of the batched matmul.
    """
    comptime assert (
        type_of(a).rank == type_of(b).rank
    ), "a and b must share a rank"
    return batched_matmul_shape[type_of(a).rank](
        a.to_tile_tensor(),
        b.to_tile_tensor(),
    )


@extensibility.register("mo.composite.matmul_add", extensibility.SM10X_NO_B300)
struct FusedMatmulAdd:
    """Registers the `mo.composite.matmul_add` graph op with the graph compiler.
    """

    @staticmethod
    def execute[
        transpose_b: Bool,
        _trace_name: StaticString,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        residual: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(residual), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert (
            type_of(residual).rank == 1 or type_of(residual).rank == 2
        ), "residual must be rank 1 (bias) or rank 2"
        comptime epilogue_is_1d = type_of(residual).rank == 1
        var epi_m: Int64
        var epi_n: Int64
        comptime if epilogue_is_1d:
            epi_m = 1
            epi_n = Int64(Int(residual.shape()[0].value()))
        else:
            epi_m = Int64(Int(residual.shape()[0].value()))
            epi_n = Int64(Int(residual.shape()[1].value()))
        # The epilogue views `residual` through its flat pointer; a non-pointer storage policy aborts here at run time.
        var epilogue = (
            residual.to_tile_tensor[type_of(c).dtype]()
            .as_imm()
            .reshape(row_major(epi_m, epi_n))
        )

        fused_bias_residual_matmul_dispatch_sm100[
            transpose_b=transpose_b,
            has_epilogue_tensor=True,
            epilogue_is_1d=epilogue_is_1d,
        ](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            epilogue,
            ctx,
        )


@extensibility.register("mo.linalg.band_part")
struct LinalgBandPart:
    """Registers the `mo.linalg.band_part` graph op with the graph compiler."""

    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        input: Some[Input & Fused & LoadAccess & Tensor],
        num_lower: Some[Input & Tensor],
        num_upper: Some[Input & Tensor],
        exclude: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(num_lower), TileTensorable)
        comptime assert conforms_to(type_of(num_upper), TileTensorable)
        comptime assert conforms_to(type_of(exclude), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime int_type = type_of(num_lower).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(input).dtype == dtype
        comptime assert type_of(input).rank == rank
        comptime assert type_of(num_lower).rank == 1
        comptime assert type_of(num_upper).rank == 1
        comptime assert type_of(exclude).rank == 1

        # Project the host proxy to its access-enabled view so the closure can
        # load on the GPU lane.
        comptime assert conforms_to(type_of(input), UnsafeFusedView)
        var input_view = unsafe_fused_view(input)
        comptime assert conforms_to(type_of(input_view), Loadable)

        @inline(.always)
        def input_fn[
            width: Int
        ](coords: Coord) {var input_view} -> SIMD[dtype, width]:
            return rebind[SIMD[dtype, width]](
                input_view.load[width=width](coords)
            )

        matrix_band_part[
            rank=rank,
            simd_width=simd_width_of[dtype](),
        ](
            input_fn,
            input.shape().flatten(),
            num_lower.to_tile_tensor(),
            num_upper.to_tile_tensor[int_type](),
            exclude.to_tile_tensor(),
            output.to_tile_tensor(),
            ctx,
        )


@extensibility.register("matmul.grouped.ragged")
struct Struct_grouped_matmul_ragged:
    """Registers the `matmul.grouped.ragged` graph op with the graph compiler.

    The output takes a fused elementwise epilogue, so a consumer such as an
    activation runs in the matmul's store instead of as its own kernel. A
    value-to-value consumer is applied before the matmul's own store, which
    keeps the SM100 kernel's TMA store.

    Two `execute` overloads under one registration: the graph compiler calls
    the fused one when the output has a fused epilogue and the plain one when
    it has none, in which case the matmul writes the output directly. The pair
    is grandfathered on the graph compiler's allow list; new kernels declare
    one `execute` with a `StoreAccess` output.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Fused & _LegacyComputeOutput & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime dtype = type_of(c).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped matmul only support GPUs"

        # The epilogue runs in the kernels the matmul launches, so it
        # copy-captures the access-enabled view rather than the host proxy.
        comptime assert conforms_to(type_of(c), UnsafeFusedView)

        # The compute form keeps the output's own buffer, while the store form
        # has none (a fused cast or reshape, or compute lambdas disabled), so
        # its epilogue owns every write and the kernel gets only the output's
        # shape.
        comptime if conforms_to(type_of(c), _LegacyComputable):
            var c_view = unsafe_fused_view(c)
            comptime assert (
                conforms_to(type_of(c_view), Output)
                and conforms_to(type_of(c_view), _LegacyComputable)
                and conforms_to(type_of(c_view), TileTensorable)
            )

            @inline(.always)
            def output_compute_fn[
                _dtype: DType, _width: SIMDLength, *, alignment: Int
            ](coords: Coord, val: SIMD[_dtype, _width]) {var c_view} -> SIMD[
                _dtype, _width
            ]:
                comptime assert (
                    coords.rank == 2
                ), "the matmul epilogue contract is rank 2"
                return rebind[SIMD[_dtype, _width]](
                    c_view.compute[
                        width=Int(_width), element_alignment=alignment
                    ](
                        coords,
                        rebind[SIMD[type_of(c_view).dtype, Int(_width)]](val),
                    )
                )

            grouped_matmul[has_epilogue_fn=False, has_compute_fn=True](
                c_view.to_tile_tensor(),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                expert_start_indices.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                expert_usage_stats.to_tile_tensor[.uint32](),
                context,
                compute_fn=output_compute_fn,
            )
        else:
            var c_view = unsafe_fused_view(c)
            comptime assert conforms_to(type_of(c_view), Storable)

            @inline(.always)
            def epilogue_fn[
                _dtype: DType, _width: SIMDLength, *, alignment: Int
            ](coords: Coord, val: SIMD[_dtype, _width]) {var c_view}:
                comptime assert (
                    coords.rank == 2
                ), "the matmul epilogue contract is rank 2"
                c_view.store[width=Int(_width), element_alignment=alignment](
                    coords,
                    rebind[SIMD[type_of(c_view).dtype, Int(_width)]](val),
                )

            # The grouped matmul accepts a dangling output when an epilogue
            # owns every store, as the LoRA grouped matmuls rely on.
            var c_ptr: Optional[
                MutPointer[Scalar[dtype], MutUnsafeUntrackedOrigin]
            ] = None
            grouped_matmul[has_epilogue_fn=True](
                TileTensor(c_ptr._unsafe_nullable(), row_major(c.shape())),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                expert_start_indices.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                expert_usage_stats.to_tile_tensor[.uint32](),
                context,
                epilogue_fn=epilogue_fn,
            )

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & TileTensorable],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_usage_stats: Some[Input & Tensor],
        context: DeviceContext,
    ) raises where not conforms_to(type_of(c), Fused):
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_usage_stats), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_usage_stats).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped matmul only support GPUs"

        grouped_matmul(
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            expert_start_indices.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            expert_usage_stats.to_tile_tensor[.uint32](),
            context,
        )


@extensibility.register("matmul.grouped.nvfp4_weight_only")
struct Struct_grouped_matmul_nvfp4_weight_only:
    """Registers the grouped NVFP4 weight matmul with the graph compiler.

    A device without tensor-core block scaling cannot run
    `mo.composite.grouped_matmul_block_scaled`, whose scales feed the SM100
    scale-factor path. This op reads the same packed checkpoint with bfloat16
    activations: the kernel unpacks the E2M1 nibbles, applies the
    `float8_e4m3fn` block scale over each 16-element K group and multiplies in
    the expert's outer scale.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        expert_scales: Some[Input & Tensor],
        num_active_experts: UInt32,
        context: DeviceContext,
    ) raises:
        """Runs the grouped NVFP4 weight matmul.

        Args:
            c: The output tensor of shape (total_tokens, N).
            a: The activation tensor of shape (total_tokens, K).
            b: The packed weight tensor of shape (num_experts, N, K // 2).
            b_scales: The weight block scales of shape
                (num_experts, N, K // 16), one per 16-element K group.
            expert_start_indices: The first token row of each group.
            expert_ids: The expert id of each group.
            expert_scales: The per-expert outer scale of shape
                (num_experts,).
            num_active_experts: The number of groups the grid covers.
            context: The device context.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(expert_scales), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(b_scales).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(expert_scales).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped NVFP4 matmul only supports GPUs"

        grouped_matmul_nvfp4(
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor[.uint8](),
            b_scales.to_tile_tensor[.float8_e4m3fn](),
            expert_start_indices.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            expert_scales.to_tile_tensor[.float32](),
            Int(num_active_experts),
            context,
        )


@extensibility.register("matmul.grouped.mxfp8_weight_only")
struct Struct_grouped_matmul_mxfp8_weight_only:
    """Registers the grouped MXFP8 weight matmul with the graph compiler.

    A checkpoint can mix expert formats, and the MXFP8 layers of a device
    without tensor-core block scaling cannot run
    `mo.composite.grouped_matmul_block_scaled`. This op reads those layers'
    `float8_e4m3fn` weights with their `float8_e8m0fnu` block scales in place
    instead of dequantizing them to bfloat16, with bfloat16 activations.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        num_active_experts: UInt32,
        context: DeviceContext,
    ) raises:
        """Runs the grouped MXFP8 weight matmul.

        Args:
            c: The output tensor of shape (total_tokens, N).
            a: The activation tensor of shape (total_tokens, K).
            b: The weight tensor of shape (num_experts, N, K).
            b_scales: The weight block scales of shape
                (num_experts, N, K // 32), one per 32-element K group.
            expert_start_indices: The first token row of each group.
            expert_ids: The expert id of each group.
            num_active_experts: The number of groups the grid covers.
            context: The device context.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(b_scales).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped MXFP8 matmul only supports GPUs"

        grouped_matmul_mxfp8(
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor[.float8_e4m3fn](),
            b_scales.to_tile_tensor[.float8_e8m0fnu](),
            expert_start_indices.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            Int(num_active_experts),
            context,
        )


@extensibility.register("mo.composite.grouped_matmul_block_scaled")
struct Struct_grouped_matmul_block_scaled:
    """MOGG wrapper for grouped block-scaled matrix multiplication.

    Provides graph compiler integration for block-scaled grouped matmul
    operations used in Mixture of Experts (MoE) layers on SM100 GPUs.
    """

    @inline(.always)
    @staticmethod
    def execute[
        has_a_row_scales: Bool,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        a_scale_offsets: Some[Input & Tensor],
        expert_scales: Some[Input & Tensor],
        a_row_scales: Some[Input & Tensor],
        estimated_total_m: UInt32,
        num_active_experts: UInt32,
        context: DeviceContext,
    ) raises:
        """Executes grouped block-scaled matrix multiplication.

        Computes C = A @ B^T for multiple expert groups where A and B are
        block-scaled. `uint8` operands are nibble-packed 4-bit E2M1, so their
        rows are `K // 2` wide; `float8_e4m3fn` operands are unpacked. The
        operand and scale dtypes together select the UMMA kind (see
        `block_scaled_umma_kind`): NVFP4, MXFP4, MXFP8, or the mixed W4A8 pair.

        Parameters:
            has_a_row_scales: Whether `a_row_scales` holds per-row input
                scales. Constraints: NVFP4 only.

        Args:
            c: The output tensor of shape (total_tokens, N).
            a: The input tensor of shape (total_tokens, K) for `float8_e4m3fn`
                or (total_tokens, K // 2) for packed `uint8`.
            b: The weight tensor of shape (num_experts, N, K) for
                `float8_e4m3fn` or (num_experts, N, K // 2) for packed `uint8`.
            a_scales: The A scale factors in tcgen05 5D layout.
            b_scales: The B scale factors in tcgen05 6D layout.
            expert_start_indices: The starting token index for each expert.
            expert_ids: The expert ID for each group.
            a_scale_offsets: The starting scale index for each expert.
            expert_scales: The per-expert scaling factors for the epilogue.
            a_row_scales: Per-row input scales of shape (total_tokens,),
                multiplied into each output row with its expert scale.
                Unread unless `has_a_row_scales`.
            estimated_total_m: The estimated total number of tokens.
            num_active_experts: The number of active experts.
            context: The device context pointer.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(a_scale_offsets), TileTensorable)
        comptime assert conforms_to(type_of(expert_scales), TileTensorable)
        comptime assert conforms_to(type_of(a_row_scales), TileTensorable)
        comptime c_type = type_of(c).dtype
        comptime a_type = type_of(a).dtype
        comptime b_type = type_of(b).dtype
        comptime scales_type = type_of(a_scales).dtype
        comptime row_scales_type = type_of(a_row_scales).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 5
        comptime assert type_of(b_scales).rank == 6
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(a_scale_offsets).rank == 1
        comptime assert type_of(expert_scales).rank == 1
        comptime assert type_of(a_row_scales).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped block-scaled matmul only supports GPUs"
        if num_active_experts == 0:
            return
        comptime if has_a_row_scales:
            comptime assert (
                row_scales_type == DType.bfloat16
            ), "per-row input scales must be bfloat16"
            grouped_matmul_block_scaled_dispatch[
                transpose_b=True,
                RowScalesT=RealRowScales,
            ](
                c.to_tile_tensor(),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                a_scales.to_tile_tensor(),
                b_scales.to_tile_tensor[scales_type](),
                expert_start_indices.to_tile_tensor[.uint32](),
                a_scale_offsets.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                expert_scales.to_tile_tensor[.float32](),
                Int(num_active_experts),
                Int(estimated_total_m),
                context,
                # The row scales are read through their flat pointer; a non-pointer
                # storage policy aborts here at run time.
                a_row_scales=RealRowScales(
                    rebind[Pointer[BFloat16, ImmAnyOrigin]](
                        a_row_scales.to_tile_tensor()
                        .as_unsafe_any_origin()
                        .unsafe_ptr()
                    )
                ),
            )
        else:
            _ = a_row_scales
            grouped_matmul_block_scaled_dispatch[transpose_b=True,](
                c.to_tile_tensor(),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                a_scales.to_tile_tensor(),
                b_scales.to_tile_tensor[scales_type](),
                expert_start_indices.to_tile_tensor[.uint32](),
                a_scale_offsets.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                expert_scales.to_tile_tensor[.float32](),
                Int(num_active_experts),
                Int(estimated_total_m),
                context,
            )


@extensibility.register("mo.composite.grouped_matmul_swiglu_nvfp4")
struct Struct_grouped_matmul_swiglu_nvfp4:
    """MOGG wrapper for fused grouped NVFP4 matmul + SwiGLU + NVFP4 quant.

    Fuses the MoE gate/up grouped matmul, SwiGLU activation, and per-block
    NVFP4 quantization into a single SM100 kernel. The caller must pre-permute
    the weight `b` and its scale tile `b_scales` on the N axis with
    `sigma(2i)=i, sigma(2i+1)=D+i` (where `D = moe_dim`, `N = 2D`).
    """

    @inline(.always)
    @staticmethod
    def execute[
        activation: StaticString,
        swiglu_alpha: Float32,
        swiglu_limit: Float32,
        has_a_row_scales: Bool,
        max_total_m: Int,
        prefill_dynamic_claim: Bool,
    ](
        c_packed: Some[Output & Tensor],
        c_swiglu_scales: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        a_scale_offsets: Some[Input & Tensor],
        expert_scales: Some[Input & Tensor],
        a_row_scales: Some[Input & Tensor],
        c_input_scales: Some[Input & Tensor],
        estimated_total_m: UInt32,
        num_active_experts: UInt32,
        context: DeviceContext,
    ) raises:
        """Executes fused grouped NVFP4 matmul + SwiGLU + NVFP4 quant.

        Computes `(c_packed, c_swiglu_scales) =
        quantize_nvfp4(silu(C[..., even]) * C[..., odd], c_input_scales)`
        where `C = A @ B^T` for multiple expert groups. Because `B` is
        sigma-permuted on N, adjacent matmul-output columns carry
        `(gate, up)` pairs that the epilogue consumes in-place.

        Parameters:
            activation: Activation name, bound from the op's same-named
                attribute; the activation is built at compile time.
            swiglu_alpha: The activation's alpha constant.
            swiglu_limit: The activation's clamp limit.
            has_a_row_scales: Whether `a_row_scales` holds per-row input
                scales.
            max_total_m: Upper bound on `a`'s row count for the MegaFFN
                fusion's arrival buffer, or 0; unused by this kernel.
            prefill_dynamic_claim: Whether a MegaFFN this op fuses into
                claims its prefill tiles from a shared counter; unused by
                this kernel.

        Args:
            c_packed: Packed NVFP4 output of shape (total_tokens, D // 2).
            c_swiglu_scales: 5D FP8 SF tile in tcgen05 layout for the output.
            a: The input tensor of shape (total_tokens, K // 2).
            b: The sigma-permuted weight of shape (num_experts, 2D, K // 2).
            a_scales: The A scale factors in tcgen05 5D layout.
            b_scales: The sigma-permuted B scale factors in tcgen05 6D layout.
            expert_start_indices: The starting token index for each expert.
            expert_ids: The expert ID for each group.
            a_scale_offsets: The starting scale index for each expert.
            expert_scales: The per-expert scaling factors for the epilogue.
            a_row_scales: Per-row input scales of shape (total_tokens,),
                multiplied into each row with its expert scale before the
                SwiGLU. Unread unless `has_a_row_scales`.
            c_input_scales: Per-expert SiLU input scale (= 1/output_inv_scale),
                read at the expert id of each group, shape (num_experts,).
            estimated_total_m: The estimated total number of tokens.
            num_active_experts: The number of active experts.
            context: The device context pointer.
        """
        comptime assert conforms_to(type_of(c_packed), TileTensorable)
        comptime assert conforms_to(type_of(c_swiglu_scales), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert conforms_to(type_of(a_scale_offsets), TileTensorable)
        comptime assert conforms_to(type_of(expert_scales), TileTensorable)
        comptime assert conforms_to(type_of(a_row_scales), TileTensorable)
        comptime assert conforms_to(type_of(c_input_scales), TileTensorable)
        comptime c_type = type_of(c_packed).dtype
        comptime a_type = type_of(a).dtype
        comptime b_type = type_of(b).dtype
        comptime scales_type = type_of(c_swiglu_scales).dtype
        comptime row_scales_type = type_of(a_row_scales).dtype
        comptime assert type_of(c_packed).rank == 2
        comptime assert type_of(c_swiglu_scales).rank == 5
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 5
        comptime assert type_of(b_scales).rank == 6
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert type_of(a_scale_offsets).rank == 1
        comptime assert type_of(expert_scales).rank == 1
        comptime assert type_of(a_row_scales).rank == 1
        comptime assert type_of(c_input_scales).rank == 1
        comptime assert (
            context.target._has_blackwell_tcgen05()
        ), "fused SwiGLU grouped matmul requires an NVIDIA GPU with tcgen05"
        if num_active_experts == 0:
            return
        comptime act = get_swiglu_activation[
            activation,
            swiglu_alpha,
            swiglu_limit,
        ]
        comptime if has_a_row_scales:
            comptime assert (
                row_scales_type == DType.bfloat16
            ), "per-row input scales must be bfloat16"
            grouped_matmul_block_scaled_swiglu_sm100_dispatch[
                transpose_b=True,
                activation=act,
                RowScalesT=RealRowScales,
            ](
                c_packed.to_tile_tensor(),
                c_swiglu_scales.to_tile_tensor(),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                a_scales.to_tile_tensor[scales_type](),
                b_scales.to_tile_tensor[scales_type](),
                expert_start_indices.to_tile_tensor[.uint32](),
                a_scale_offsets.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                expert_scales.to_tile_tensor[.float32](),
                c_input_scales.to_tile_tensor[.float32](),
                Int(num_active_experts),
                Int(estimated_total_m),
                context,
                # The row scales are read through their flat pointer; a non-pointer
                # storage policy aborts here at run time.
                RealRowScales(
                    rebind[Pointer[BFloat16, ImmAnyOrigin]](
                        a_row_scales.to_tile_tensor()
                        .as_unsafe_any_origin()
                        .unsafe_ptr()
                    )
                ),
            )
        else:
            _ = a_row_scales
            grouped_matmul_block_scaled_swiglu_sm100_dispatch[
                transpose_b=True,
                activation=act,
            ](
                c_packed.to_tile_tensor(),
                c_swiglu_scales.to_tile_tensor(),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                a_scales.to_tile_tensor[scales_type](),
                b_scales.to_tile_tensor[scales_type](),
                expert_start_indices.to_tile_tensor[.uint32](),
                a_scale_offsets.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                expert_scales.to_tile_tensor[.float32](),
                c_input_scales.to_tile_tensor[.float32](),
                Int(num_active_experts),
                Int(estimated_total_m),
                context,
            )


@extensibility.register("matmul.grouped.dynamic.scaled.fp8")
struct Struct_grouped_matmul_dynamic_scaled_fp8:
    """Registers the `matmul.grouped.dynamic.scaled.fp8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        input_scale_granularity: StaticString,
        weight_scale_granularity: StaticString,
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
        static_grid_z: Bool,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        max_num_tokens_per_expert: UInt32,
        num_active_experts: UInt32,
        decode_grid_m_cap: UInt32,
        estimated_total_m: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert context.target.is_gpu(), (
            "grouped dynamic scaled matmul only support GPUs with native"
            " FP8 support"
        )
        grouped_matmul_dynamic_scaled_fp8[
            input_scale_granularity,
            weight_scale_granularity,
            m_scale_granularity,
            n_scale_granularity,
            k_scale_granularity,
            transpose_b=True,
            static_grid_z=static_grid_z,
        ](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            a_scales.to_tile_tensor(),
            b_scales.to_tile_tensor(),
            expert_start_indices.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            Int(max_num_tokens_per_expert),
            Int(num_active_experts),
            context,
            Int(decode_grid_m_cap),
            Int(estimated_total_m),
        )


@extensibility.register("matmul.grouped.rowwise.dynamic.scaled.fp8")
struct Struct_grouped_matmul_rowwise_dynamic_scaled_fp8:
    """MOGG wrapper for grouped (ragged MoE) rowwise/per-token scaled FP8 matmul.

    Serves rowwise (per-output-channel) weight scales + per-token (colwise)
    dynamic activation scales - the compressed-tensors FP8 layout used by
    e.g. ``RedHatAI/Llama-4-Scout-17B-16E-Instruct-FP8-dynamic``. On NVIDIA
    SM100 (B200) with a bf16 output it runs the persistent tensor-core grouped
    GEMM and applies the scales in its epilogue; other cases use a naive
    CUDA-core kernel.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        max_num_tokens_per_expert: UInt32,
        num_active_experts: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert context.target.is_gpu(), (
            "grouped rowwise dynamic scaled matmul only supports GPUs with"
            " native FP8 support"
        )
        var cuda_ctx = context
        grouped_matmul_rowwise_dynamic_scaled_fp8[transpose_b=True,](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            a_scales.to_tile_tensor(),
            b_scales.to_tile_tensor(),
            expert_start_indices.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            Int(max_num_tokens_per_expert),
            Int(num_active_experts),
            cuda_ctx,
        )


@extensibility.register("matmul.grouped.block.scaled.mxfp6")
struct Struct_grouped_matmul_block_scaled_mxfp6[FP6_FORMAT: Int = 0]:
    """MOGG wrapper for the grouped MXFP6 block-scaled matmul.

    The FP6 sibling of `matmul.grouped.block.scaled.amd`, and a separate
    op for the same reason the dense one is: both FP6 encodings put 24 bytes in
    a lane, so `lane_bytes` cannot choose between them.

    Preshuffled-B only. FP6's 24-byte lane fragment is plane-split (see
    `Shuffler.b_plane_byte_off`), which the dense row-major
    `block_scaled_grouped_matmul_amd` kernel has no path for.

    Parameters:
        FP6_FORMAT: 0 selects E2M3, 1 selects E3M2, matching `FP6Format`.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        max_num_tokens_per_expert: UInt32,
        num_active_experts: UInt32,
        estimated_total_m: UInt32,
        decode_grid_m_cap: UInt32,
        decode_grid_m_rows: UInt32,
        context: DeviceContext,
    ) raises:
        """Computes C = A @ B^T over expert groups with MXFP6 operands.

        Args:
            c: The output tensor of shape (total_tokens, N).
            a: The packed activations, (total_tokens, K * 3 // 4).
            b: The plane-split preshuffled weights, (num_experts, N, K * 3//4).
            a_scales: The A scale factors, (total_tokens, K // 32).
            b_scales: The B scale factors, (num_experts, N, K // 32).
            expert_start_indices: The starting token index for each expert.
            expert_ids: The expert ID for each group.
            max_num_tokens_per_expert: The maximum token count for any expert.
            num_active_experts: The number of active experts.
            estimated_total_m: Estimated total received tokens for this GPU,
                used to pick the persistent vs direct kernel path.
            decode_grid_m_cap: Decode-band gate selecting the direct kernel
                over the persistent one; 0 disables.
            decode_grid_m_rows: Rows grid.y must cover per expert on the
                decode bands.
            context: The device context pointer.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime c_type = type_of(c).dtype
        comptime a_type = type_of(a).dtype
        comptime b_type = type_of(b).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped block-scaled matmul only supports GPUs"
        comptime assert (
            size_of[a_type]() == 1 and size_of[b_type]() == 1
        ), "MXFP6 operands are packed into uint8; four codes per three bytes"
        comptime assert Self.FP6_FORMAT in (
            0,
            1,
        ), "FP6_FORMAT must be 0 (E2M3) or 1 (E3M2)"
        if num_active_experts == 0:
            return

        block_scaled_grouped_matmul_amd_preb[
            lane_bytes=24, fp6_format=Self.FP6_FORMAT
        ](
            c.to_tile_tensor(),
            a.to_tile_tensor().bitcast[.uint8](),
            b.to_tile_tensor().bitcast[.uint8](),
            a_scales.to_tile_tensor[.float8_e8m0fnu](),
            b_scales.to_tile_tensor[.float8_e8m0fnu](),
            expert_start_indices.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            Int(max_num_tokens_per_expert),
            Int(num_active_experts),
            context,
            Int(estimated_total_m),
            -1 if decode_grid_m_cap == 0 else Int(decode_grid_m_cap),
            Int(decode_grid_m_rows),
        )


@extensibility.register("matmul.grouped.block.scaled.amd")
struct Struct_grouped_matmul_block_scaled_amd[
    preshuffled_b: Bool = False, lane_bytes: Int = 16
]:
    """MOGG wrapper for grouped block-scaled matrix multiplication.

    Provides graph compiler integration for block-scaled grouped matmul
    operations used in Mixture of Experts (MoE) layers on AMD GPUs.

    Parameters:
        preshuffled_b: When True, dispatches to `block_scaled_grouped_matmul_amd_preb`
            which expects B in the 5D preshuffled layout from
            `Shuffler.preshuffle_b_5d` (typically produced by the model's
            weight adapter at load time, e.g. Kimi K2.5). When False
            (default), dispatches to the dense `block_scaled_grouped_matmul_amd`
            kernel that reads B row-major. The caller is responsible for
            preparing B in the matching layout.
        lane_bytes: Element packing of A and B — 16 for MXFP4 (default) or 32
            for MXFP8. The kernel reads `a`/`b` as raw bytes, so this rather
            than the operand dtype selects the format, and with it the K extent
            (`K` at MXFP8, `K // 2` at MXFP4). Preshuffled-B path only.
            Dense mixed W4A8 derives independent formats from operand dtypes.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        max_num_tokens_per_expert: UInt32,
        num_active_experts: UInt32,
        estimated_total_m: UInt32,
        decode_grid_m_cap: UInt32,
        decode_grid_m_rows: UInt32,
        context: DeviceContext,
    ) raises:
        """Executes grouped block-scaled matrix multiplication.

        Computes C = A @ B^T for multiple expert groups where A and B are
        block-scaled (e.g. MXFP4: 4-bit floating point packed as uint8).

        Args:
            c: The output tensor of shape (total_tokens, N).
            a: The input tensor of shape (total_tokens, K // 2) as packed
                uint8 MXFP4, or (total_tokens, K) as float8_e4m3fn MXFP8 or
                W4A8 activations.
            b: The weight tensor of shape (num_experts, N, K // 2) as packed
                uint8 MXFP4 (W4A4 or W4A8), or (num_experts, N, K) as
                float8_e4m3fn MXFP8.
            a_scales: The A scale factors in 2D layout.
            b_scales: The B scale factors in 3D layout.
            expert_start_indices: The starting token index for each expert.
            expert_ids: The expert ID for each group.
            max_num_tokens_per_expert: The maximum token count for any expert.
            num_active_experts: The number of active experts.
            estimated_total_m: Estimated total received tokens for this GPU,
                used by the preb dispatcher to pick the persistent vs direct
                kernel path. Pass 0 to default to persistent. Ignored when
                `preshuffled_b == False`.
            decode_grid_m_cap: Decode-band gate selecting the direct kernel over
                the persistent one; 0 disables. Ignored unless `preshuffled_b`.
            decode_grid_m_rows: Rows grid.y must cover per expert on the
                decode bands. Ignored unless `preshuffled_b`.
            context: The device context pointer.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime a_type = type_of(a).dtype
        comptime b_type = type_of(b).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped block-scaled matmul only supports GPUs"
        # The kernel takes raw byte operands and derives the format from
        # `lane_bytes`, so view either dtype as `uint8`: both are one byte
        # wide, leaving the layout untouched.
        comptime assert size_of[a_type]() == 1 and size_of[b_type]() == 1, (
            "grouped block-scaled matmul operands must be one byte wide"
            " (uint8 for MXFP4, float8_e4m3fn for MXFP8)"
        )
        comptime mixed_w4a8 = (a_type == .float8_e4m3fn and b_type == .uint8)
        comptime assert (
            a_type == b_type and (a_type == .uint8 or a_type == .float8_e4m3fn)
        ) or mixed_w4a8, "unsupported AMD grouped block-scaled operand formats"
        comptime if Self.preshuffled_b:
            comptime assert (
                not mixed_w4a8
            ), "mixed AMD W4A8 requires dense row-major B"
            if num_active_experts == 0:
                return
            # Preshuffled-B kernel path (block_scaled_grouped_matmul_amd_preb).
            # Requires B in the 5D layout from `Shuffler.preshuffle_b_5d`,
            # typically produced by the model's weight adapter at load
            # time (e.g. kimik2_5/weight_adapters.py). Correctness
            # requires EP-MoE sharding (axis-0); TP-MoE is unsupported.
            block_scaled_grouped_matmul_amd_preb[lane_bytes=Self.lane_bytes](
                c.to_tile_tensor(),
                a.to_tile_tensor().bitcast[.uint8](),
                b.to_tile_tensor().bitcast[.uint8](),
                a_scales.to_tile_tensor[.float8_e8m0fnu](),
                b_scales.to_tile_tensor[.float8_e8m0fnu](),
                expert_start_indices.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                Int(max_num_tokens_per_expert),
                Int(num_active_experts),
                context,
                Int(estimated_total_m),
                -1 if decode_grid_m_cap == 0 else Int(decode_grid_m_cap),
                Int(decode_grid_m_rows),
            )
        else:
            # Dense row-major B path. Safe default for arbitrary callers.
            # MXFP8 is wired on the preshuffled-B path only; reject rather
            # than silently reinterpret the K extent as FP4-packed.
            comptime assert Self.lane_bytes == 16 or mixed_w4a8, (
                "lane_bytes=32 (MXFP8) requires preshuffled_b=True; the dense"
                " row-major B path is MXFP4-only"
            )
            comptime a_format = (
                CDNA4F8F6F4MatrixFormat.FLOAT8_E4M3 if mixed_w4a8 else CDNA4F8F6F4MatrixFormat.FLOAT4_E2M1
            )
            block_scaled_grouped_matmul_amd[
                matrix_format=a_format,
                b_matrix_format=CDNA4F8F6F4MatrixFormat.FLOAT4_E2M1,
            ](
                c.to_tile_tensor(),
                a.to_tile_tensor().bitcast[.uint8](),
                b.to_tile_tensor().bitcast[.uint8](),
                a_scales.to_tile_tensor[.float8_e8m0fnu](),
                b_scales.to_tile_tensor[.float8_e8m0fnu](),
                expert_start_indices.to_tile_tensor[.uint32](),
                expert_ids.to_tile_tensor[.int32](),
                Int(max_num_tokens_per_expert),
                Int(num_active_experts),
                context,
            )


@extensibility.register("matmul.grouped.block.scaled.amd.swiglu.quant")
struct Struct_grouped_matmul_block_scaled_amd_swiglu_quant[
    lane_bytes: Int = 32, scales_max_padded_m: Int = 0
]:
    """MOGG wrapper for grouped MXFP8 matmul with a fused SwiGLU epilogue.

    Runs gemm1 of an MoE FFN and folds the gated activation plus the MXFP8
    requantize into its epilogue, so the activation leaves the kernel already
    quantized and no standalone activation kernel is needed. AMD
    preshuffled-B only.

    Parameters:
        lane_bytes: Operand bytes per lane. MXFP8 only, so always 32.
        scales_max_padded_m: Per-expert slot stride for the emitted scales.
            Nonzero writes the 4D slot layout that gemm2 reads without a
            preshuffle; 0 writes plain row-major.
    """

    @inline(.always)
    @staticmethod
    def execute[
        activation: StaticString = "silu",
        swiglu_alpha: Float32 = 0.0,
        swiglu_limit: Float32 = 0.0,
    ](
        c: Some[Output & Tensor],
        c_scales: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        expert_start_indices: Some[Input & Tensor],
        expert_ids: Some[Input & Tensor],
        max_num_tokens_per_expert: UInt32,
        num_active_experts: UInt32,
        estimated_total_m: UInt32,
        decode_grid_m_cap: UInt32,
        decode_grid_m_rows: UInt32,
        context: DeviceContext,
    ) raises:
        """Executes gemm1 with the SwiGLU and MXFP8 requantize fused in.

        Parameters:
            activation: The gated activation the epilogue applies, built at
                compile time with `swiglu_alpha` and `swiglu_limit`.
            swiglu_alpha: The activation's alpha.
            swiglu_limit: The activation's clamp limit.

        Args:
            c: The MXFP8 activation, shape (total_tokens, N / 2).
            c_scales: The activation's E8M0 block scales.
            a: The input tensor of shape (total_tokens, K).
            b: Sigma-permuted weights, (num_experts, N, K).
            a_scales: The A scale factors in 2D layout.
            b_scales: Sigma-permuted B scale factors in 3D layout.
            expert_start_indices: The starting token index for each expert.
            expert_ids: The expert ID for each group.
            max_num_tokens_per_expert: The maximum token count for any expert.
            num_active_experts: The number of active experts.
            estimated_total_m: Estimated total received tokens for this GPU,
                used to pick the persistent vs direct kernel path.
            decode_grid_m_cap: Decode-band gate; 0 disables.
            decode_grid_m_rows: Rows grid.y must cover per expert at decode.
            context: The device context pointer.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(c_scales), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert conforms_to(
            type_of(expert_start_indices), TileTensorable
        )
        comptime assert conforms_to(type_of(expert_ids), TileTensorable)
        comptime a_type = type_of(a).dtype
        comptime b_type = type_of(b).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(c_scales).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 3
        comptime assert type_of(expert_start_indices).rank == 1
        comptime assert type_of(expert_ids).rank == 1
        comptime assert (
            context.target.is_gpu()
        ), "grouped block-scaled matmul only supports GPUs"
        comptime assert Self.lane_bytes == 32, (
            "the fused SwiGLU+MXFP8 epilogue is MXFP8-only, so a lane always"
            " covers 32 bytes"
        )
        comptime assert (
            size_of[a_type]() == 1 and size_of[b_type]() == 1
        ), "grouped block-scaled matmul operands must be one byte wide"
        if num_active_experts == 0:
            return
        comptime act = get_swiglu_activation[
            activation,
            swiglu_alpha,
            swiglu_limit,
        ]
        block_scaled_grouped_matmul_amd_preb[
            lane_bytes=Self.lane_bytes,
            fuse_swiglu_mxfp8=True,
            activation=act,
        ](
            c.to_tile_tensor[.float8_e4m3fn](),
            a.to_tile_tensor().bitcast[.uint8](),
            b.to_tile_tensor().bitcast[.uint8](),
            a_scales.to_tile_tensor[.float8_e8m0fnu](),
            b_scales.to_tile_tensor[.float8_e8m0fnu](),
            expert_start_indices.to_tile_tensor[.uint32](),
            expert_ids.to_tile_tensor[.int32](),
            Int(max_num_tokens_per_expert),
            Int(num_active_experts),
            context,
            Int(estimated_total_m),
            -1 if decode_grid_m_cap == 0 else Int(decode_grid_m_cap),
            Int(decode_grid_m_rows),
            c_scales.to_tile_tensor[.float8_e8m0fnu]()
            .unsafe_ptr()
            .unsafe_bitcast[UInt8]()
            .unsafe_origin_cast[MutAnyOrigin](),
            Self.scales_max_padded_m,
        )


@extensibility.register("matmul.batched.dynamic.scaled.fp8")
struct Struct_batched_matmul_dynamic_scaled_fp8:
    """Registers the `matmul.batched.dynamic.scaled.fp8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        input_scale_granularity: StaticString,
        weight_scale_granularity: StaticString,
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime assert type_of(c).rank == 3
        comptime assert type_of(a).rank == 3
        comptime assert type_of(b).rank == 3
        comptime assert type_of(a_scales).rank == 3
        comptime assert type_of(b_scales).rank == 3
        comptime assert context.target.is_gpu(), (
            "batched dynamic scaled matmul only support GPUs with native"
            " FP8 support"
        )

        if Int(a.shape()[1].value()) == 0:
            return
        batched_matmul_dynamic_scaled_fp8[
            input_scale_granularity,
            weight_scale_granularity,
            m_scale_granularity,
            n_scale_granularity,
            k_scale_granularity,
            transpose_b=True,
        ](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            a_scales.to_tile_tensor(),
            b_scales.to_tile_tensor(),
            context,
        )


@extensibility.register("matmul.dynamic.block.scaled")
struct Struct_matmul_dynamic_block_scaled:
    """Registers the `matmul.dynamic.block.scaled` graph op with the graph compiler.

    Two `execute` overloads under one registration: the graph compiler calls
    the fused one when the output has a fused epilogue and the plain one when
    it has none, in which case the matmul writes the output directly. The pair
    is grandfathered on the graph compiler's allow list; new kernels declare
    one `execute` with a `StoreAccess` output.
    """

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
    ](
        c: Some[Output & Fused & _LegacyComputeOutput & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime c_type = type_of(c).dtype
        comptime scales_type = type_of(a_scales).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(a_scales).rank == 5
        comptime assert type_of(b_scales).rank == 5
        comptime assert context.target.is_gpu(), (
            "dynamic block scaled matmul only support GPUs with native"
            " block scaled support"
        )

        # The epilogue runs in the kernels the matmul launches, so it
        # copy-captures the access-enabled view rather than the host proxy.
        comptime assert conforms_to(type_of(c), UnsafeFusedView)

        # The SM100 block-scaled matmul applies the epilogue on the f32
        # accumulator (`_dtype` may be f32), whereas the fusion lambdas operate
        # on the logical output dtype. Use `cast` rather than `rebind` so the
        # conversion is correct on both the structured Mojo path (f32
        # accumulator) and the vendor path (`_dtype == c_type`).
        comptime if conforms_to(type_of(c), _LegacyComputable):
            var c_view = unsafe_fused_view(c)
            comptime assert (
                conforms_to(type_of(c_view), Output)
                and conforms_to(type_of(c_view), _LegacyComputable)
                and conforms_to(type_of(c_view), TileTensorable)
            )

            @inline(.always)
            def output_compute_fn[
                _dtype: DType, _width: SIMDLength, *, alignment: Int
            ](coords: Coord, val: SIMD[_dtype, _width]) {var c_view} -> SIMD[
                _dtype, _width
            ]:
                comptime assert (
                    coords.rank == 2
                ), "the matmul epilogue contract is rank 2"
                return c_view.compute[
                    width=Int(_width), element_alignment=alignment
                ](coords, val.cast[type_of(c_view).dtype]()).cast[_dtype]()

            block_scaled_matmul[
                SF_VECTOR_SIZE=SF_VECTOR_SIZE,
                transpose_b=True,
                has_compute_fn=True,
            ](
                c_view.to_tile_tensor(),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                a_scales.to_tile_tensor(),
                b_scales.to_tile_tensor[scales_type](),
                tensor_sf,
                context,
                compute_fn=output_compute_fn,
            )
        else:
            var c_view = unsafe_fused_view(c)
            comptime assert conforms_to(type_of(c_view), Storable)

            @inline(.always)
            def epilogue_fn[
                _dtype: DType, _width: SIMDLength, *, alignment: Int
            ](coords: Coord, val: SIMD[_dtype, _width]) {var c_view}:
                comptime assert (
                    coords.rank == 2
                ), "the matmul epilogue contract is rank 2"
                c_view.store[width=Int(_width), element_alignment=alignment](
                    coords, val.cast[type_of(c_view).dtype]()
                )

            # `epilogue_fn` owns every output store, so the matmul gets only
            # `c`'s shape, over a null pointer; `block_scaled_matmul` stages
            # its vendor fallback through scratch when `c` is null.
            var c_ptr: Optional[
                MutPointer[Scalar[c_type], MutUnsafeUntrackedOrigin]
            ] = None
            block_scaled_matmul[
                SF_VECTOR_SIZE=SF_VECTOR_SIZE,
                transpose_b=True,
                has_epilogue_fn=True,
            ](
                TileTensor(c_ptr._unsafe_nullable(), row_major(c.shape())),
                a.to_tile_tensor(),
                b.to_tile_tensor(),
                a_scales.to_tile_tensor(),
                b_scales.to_tile_tensor[scales_type](),
                tensor_sf,
                context,
                epilogue_fn=epilogue_fn,
            )

    @inline(.always)
    @staticmethod
    def execute[
        SF_VECTOR_SIZE: Int,
    ](
        c: Some[Output & TileTensorable],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises where not conforms_to(type_of(c), Fused):
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime scales_type = type_of(a_scales).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(a_scales).rank == 5
        comptime assert type_of(b_scales).rank == 5
        comptime assert context.target.is_gpu(), (
            "dynamic block scaled matmul only support GPUs with native"
            " block scaled support"
        )

        block_scaled_matmul[SF_VECTOR_SIZE=SF_VECTOR_SIZE, transpose_b=True](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            a_scales.to_tile_tensor(),
            b_scales.to_tile_tensor[scales_type](),
            tensor_sf,
            context,
        )


@extensibility.register("matmul.dynamic.block.scaled.block.diagonal")
struct Struct_matmul_dynamic_block_scaled_block_diagonal:
    """Registers the `matmul.dynamic.block.scaled.block.diagonal` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        groups: Int,
        SF_VECTOR_SIZE: Int,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        tensor_sf: Float32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime scales_type = type_of(a_scales).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(a_scales).rank == 5
        comptime assert type_of(b_scales).rank == 5
        comptime assert context.target.is_gpu() and _is_sm10x_gpu(
            context.default_device_info
        ), "the block-diagonal block-scaled matmul runs on SM100 only"
        block_scaled_matmul_block_diagonal[
            groups=groups,
            SF_VECTOR_SIZE=SF_VECTOR_SIZE,
        ](
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            a_scales.to_tile_tensor(),
            b_scales.to_tile_tensor[scales_type](),
            tensor_sf,
            context,
        )


@extensibility.register("matmul.dynamic.block.scaled.amd")
struct Struct_matmul_dynamic_block_scaled_amd[lane_bytes: Int = 16]:
    """Registers the `matmul.dynamic.block.scaled.amd` graph op with the graph compiler.

    Parameters:
        lane_bytes: Operand bytes per lane per MFMA — 16 for MXFP4 (default) or
            32 for MXFP8. The kernel reads `a`/`b` as raw bytes, so this rather
            than the operand dtype selects the format, and with it the K extent
            (`K` at MXFP8, `K // 2` at MXFP4).
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime a_type = type_of(a).dtype
        comptime b_type = type_of(b).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 2
        comptime assert context.target.is_gpu(), (
            "dynamic block scaled matmul only support GPUs with native"
            " block scaled support"
        )
        # Both dtypes are one byte wide, so the raw-byte view is layout-neutral.
        comptime assert size_of[a_type]() == 1 and size_of[b_type]() == 1, (
            "dynamic block-scaled matmul operands must be one byte wide"
            " (uint8 for MXFP4, float8_e4m3fn for MXFP8)"
        )

        block_scaled_matmul_amd[lane_bytes=Self.lane_bytes](
            c.to_tile_tensor(),
            a.to_tile_tensor().bitcast[.uint8](),
            b.to_tile_tensor().bitcast[.uint8](),
            a_scales.to_tile_tensor[.float8_e8m0fnu](),
            b_scales.to_tile_tensor[.float8_e8m0fnu](),
            context,
        )


@extensibility.register("matmul.dynamic.block.scaled.mxfp6")
struct Struct_matmul_dynamic_block_scaled_mxfp6[
    FP6_FORMAT: Int = 0, preshuffled_b: Bool = False
]:
    """Registers the `matmul.dynamic.block.scaled.mxfp6` graph op.

    Separate from the MXFP4/MXFP8 op rather than another `lane_bytes` value:
    both FP6 encodings put 24 bytes in a lane, so the byte count cannot choose
    between them.

    Parameters:
        FP6_FORMAT: 0 selects E2M3, 1 selects E3M2, matching `FP6Format`.
        preshuffled_b: When True, `b` and `b_scales` must already be in the
            plane-split / packed-scale layouts from
            `Shuffler.preshuffle_b_planes` / `preshuffle_scale_4d` (a
            one-time cost for the static weight, which the graph applies
            with `preshuffle_block_scaled_b`). Ignored (falls back to the
            row-major dispatch) when `M` is within the decode range -- see
            `mxfp6_block_scaled_matmul_amd`.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime a_type = type_of(a).dtype
        comptime b_type = type_of(b).dtype
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 2
        comptime assert context.target.is_gpu(), (
            "MXFP6 block-scaled matmul requires a GPU with native block-scaled"
            " support"
        )
        comptime assert (
            size_of[a_type]() == 1 and size_of[b_type]() == 1
        ), "MXFP6 operands are packed into uint8; four elements per three bytes"
        comptime assert Self.FP6_FORMAT in (
            0,
            1,
        ), "FP6_FORMAT must be 0 (E2M3) or 1 (E3M2)"
        comptime fmt = (
            CDNA4F8F6F4MatrixFormat.FLOAT6_E2M3 if Self.FP6_FORMAT
            == 0 else CDNA4F8F6F4MatrixFormat.FLOAT6_E3M2
        )

        mxfp6_block_scaled_matmul_amd[fmt, preshuffled_b=Self.preshuffled_b](
            c.to_tile_tensor(),
            a.to_tile_tensor().bitcast[.uint8](),
            b.to_tile_tensor().bitcast[.uint8](),
            a_scales.to_tile_tensor[.float8_e8m0fnu](),
            b_scales.to_tile_tensor[.float8_e8m0fnu](),
            context,
        )


@extensibility.register("matmul.weight.only.block.scaled.apple")
struct Struct_matmul_weight_only_block_scaled_apple:
    """Apple M5 weight-only NVFP4 (W4A16) matmul: `out = a @ dequant(b)^T`.

    Unlike `matmul.dynamic.block.scaled` (the NVIDIA SM100 path), the
    activation `a` stays in bf16 (NOT dynamically quantized to FP4) and the
    weight block scales are PLAIN rank-2 `[N, K // 16]` (NOT the SM100 rank-5
    TCGEN05 interleave). The FP4 weight is dequantized to bf16 in-register at
    the MMA loader seam (`enqueue_apple_fp4_matmul`); weights stay packed in
    DRAM. The NVFP4 per-tensor `weight_scale_2` scalar is applied at the graph
    level by the caller (a post-matmul multiply), so it is NOT an input here.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime c_type = type_of(c).dtype
        comptime assert (
            context.target.is_gpu()
        ), "Apple weight-only block-scaled matmul only supports GPUs"
        comptime assert context.target.is_apple_gpu(), (
            "matmul.weight.only.block.scaled.apple requires an Apple"
            " (Metal) GPU accelerator"
        )

        enqueue_apple_fp4_matmul[c_type=c_type](
            c.to_tile_tensor(),
            a.to_tile_tensor[.bfloat16](),
            b.to_tile_tensor[.uint8](),
            b_scales.to_tile_tensor[.float8_e4m3fn](),
            context,
        )


@extensibility.register("matmul.weight.only.scaled.float8.apple")
struct Struct_matmul_weight_only_scaled_float8_apple:
    """Apple M5 weight-only FP8 (W8A16) matmul: `out = a @ dequant(b)^T`.

    The FP8 sibling of `matmul.weight.only.block.scaled.apple`. The activation
    `a` stays in bf16 (NOT dynamically quantized to FP8), and the FP8-E4M3 weight
    `b` is widened to f32/bf16 at the point of consumption (register-resident in
    the `M == 1` GEMV, or a transient bf16 buffer for the `M > 1` interim). Unlike
    the NVFP4 sibling there is NO per-block weight scale (modelopt static FP8
    carries one per-tensor scalar `weight_scale`); that scalar is applied at the
    graph level by the caller as a post-matmul multiply (the FP8 analog of NVFP4's
    `weight_scale_2`), so it is NOT an input here. `input_scale` cancels for a
    bf16 activation, so it is not an input either.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime c_type = type_of(c).dtype
        comptime assert (
            context.target.is_gpu()
        ), "Apple weight-only scaled FP8 matmul only supports GPUs"
        comptime assert context.target.is_apple_gpu(), (
            "matmul.weight.only.scaled.float8.apple requires an Apple"
            " (Metal) GPU accelerator"
        )

        enqueue_apple_fp8_matmul[c_type=c_type](
            c.to_tile_tensor(),
            a.to_tile_tensor[.bfloat16](),
            b.to_tile_tensor[.float8_e4m3fn](),
            context,
        )


@inline(.always)
def _apple_int8_w8a8_dispatch[
    c_type: DType,
    has_bias: Bool,
](
    c_tt: TileTensor[mut=True, c_type, ...],
    a_tt: TileTensor[DType.bfloat16, ...],
    b_tt: TileTensor[DType.int8, ...],
    bs_tt: TileTensor[DType.float32, ...],
    bias_tt: TileTensor[c_type, ...],
    context: DeviceContext,
) raises:
    """Fused int8 W8A8: online-quant A -> int8 widening-MMA GEMM -> dequant.

    Shared body for the bias / no-bias op registrations. The bf16 activation is
    dynamically quantized to int8 (symmetric per-token absmax/127) into KERNEL
    SCRATCH (not graph values -- fusing avoids the per-Linear dispatch overhead
    that made the FP4 path slower than bf16 on FLUX.2-Klein), matmul'd against
    the pre-quantized int8 weight on the M5 int8 widening-MMA datapath (int32
    accumulate), then dequantized by the per-token activation scale times the
    per-output-channel weight scale (+ bias iff `has_bias`). Both enqueue fns are
    tested at the Klein shapes in `test_apple_int8_matmul.mojo`.
    """
    comptime assert (
        context.target.is_gpu()
    ), "Apple int8 W8A8 matmul only supports GPUs"
    comptime assert (
        context.target.is_apple_gpu()
    ), "matmul.int8.w8a8.apple requires an Apple (Metal) GPU accelerator"

    var M = Int(a_tt.dim[0]())
    var K = Int(a_tt.dim[1]())

    # Kernel scratch: int8 quantized activation `[M, K]` + per-row fp32 scale
    # `[M]`, both dynamic-M/K. Freed at scope exit via the stream-ordered
    # `DeviceBuffer.__deinit__`; the `_ = ...^` pins them past the async enqueues
    # (same lifetime idiom as the FP4 materialize path).
    var aq_buf = context.enqueue_create_buffer[.int8](M * K)
    var asc_buf = context.enqueue_create_buffer[.float32](M)
    var aq_tt = TileTensor(aq_buf.unsafe_ptr(), row_major(Int64(M), Int64(K)))
    var asc_tt = TileTensor(asc_buf.unsafe_ptr(), row_major(Int64(M)))

    enqueue_apple_int8_quantize_activation[.bfloat16](
        aq_tt, a_tt.as_imm(), asc_tt, context
    )

    enqueue_apple_int8_matmul[c_type=c_type, has_bias=has_bias](
        c_tt,
        aq_tt.as_imm(),
        b_tt,
        asc_tt.as_imm(),
        bs_tt,
        bias_tt,
        context,
    )

    _ = aq_buf^
    _ = asc_buf^


@extensibility.register("matmul.int8.w8a8.apple")
struct Struct_matmul_int8_w8a8_apple:
    """Apple M5 int8 W8A8 matmul (no bias): `out = dequant(quant(a) @ b^T)`.

    A single FUSED graph op wrapping `int8_matmul.mojo` (online activation quant
    + int8 widening-MMA GEMM + dequant, all internal). Inputs (matching
    `nn/kernels.py::_apple_int8_w8a8_matmul` with `bias=None`): `a` bf16
    `[M, K]`; `b` int8 `[N, K]` (`transpose_b`); `b_scale` fp32 per-channel `[N]`
    (the Python squeezes the rowwise `[N, 1]`). Output `c_type` `[M, N]`. The
    bias variant is the sibling `matmul.int8.w8a8.apple.bias` op (custom-op
    input arity is fixed per registration, so the optional bias is a separate op
    name -- the same idiom as `kv_cache.fused_qkv_matmul.ragged.paged{,.bias}`).
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime c_type = type_of(c).dtype
        var c_tt = c.to_tile_tensor()
        # No bias: a length-1 dummy bias TileTensor (the `has_bias=False` GEMM
        # path ignores it). Reuse `b_scale` as the dummy source (same dtype is
        # not required -- it is never read -- but a valid 1-elem view is).
        var dummy_bias = c_tt.reshape(row_major(Int64(1))).as_imm()
        _apple_int8_w8a8_dispatch[c_type, has_bias=False](
            c_tt,
            a.to_tile_tensor[.bfloat16](),
            b.to_tile_tensor[.int8](),
            b_scale.to_tile_tensor[.float32](),
            dummy_bias,
            context,
        )


@extensibility.register("matmul.int8.w8a8.apple.bias")
struct Struct_matmul_int8_w8a8_apple_bias:
    """Apple M5 int8 W8A8 matmul WITH per-output-channel bias.

    The bias sibling of `matmul.int8.w8a8.apple`: identical fused body plus a
    `bias` input in `c_type` `[N]` added after dequant. Selected by
    `nn/kernels.py::_apple_int8_w8a8_matmul` (which appends `.bias` to the op
    name when a bias is provided, mirroring the FP8 fused-QKV op).
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_scale: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_scale), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime c_type = type_of(c).dtype
        _apple_int8_w8a8_dispatch[c_type, has_bias=True](
            c.to_tile_tensor(),
            a.to_tile_tensor[.bfloat16](),
            b.to_tile_tensor[.int8](),
            b_scale.to_tile_tensor[.float32](),
            bias.to_tile_tensor[c_type](),
            context,
        )


@extensibility.register("layout_transform_KN_to_KNkni")
struct LayoutTransformMatmulKN2KNkni:
    """Registers the `layout_transform_KN_to_KNkni` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        a_type: DType,
        a_shape: Coord,
        b_type: DType,
        b_shape: Coord,
        c_type: DType,
        c_shape: Coord,
    ](
        output_buffer: Some[Output & Tensor],
        b_input: Some[Input & Tensor],
    ) raises:
        comptime assert conforms_to(type_of(output_buffer), TileTensorable)
        comptime assert conforms_to(type_of(b_input), TileTensorable)
        comptime assert type_of(output_buffer).rank == 2
        comptime assert type_of(b_input).rank == 2

        # NOTE `get_kernel_type` expects `m == 0` for dynamic M.
        var kernel_type_m = 0

        comptime if a_shape.Ts[0].is_static_value:
            kernel_type_m = Int(a_shape[0])
        _pack_b_ndbuffer_impl[
            a_type=a_type,
            c_type=c_type,
            transposed=False,
        ](
            b_input.to_tile_tensor[b_type](),
            output_buffer.to_tile_tensor[b_type](),
            kernel_type_m,
        )


@extensibility.register("layout_transform_NK_to_KNkni")
struct LayoutTransformMatmulNK2KNkni:
    """Registers the `layout_transform_NK_to_KNkni` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        a_type: DType,
        a_shape: Coord,
        b_type: DType,
        b_shape: Coord,
        c_type: DType,
        c_shape: Coord,
    ](
        output_buffer: Some[Output & Tensor],
        b_input: Some[Input & Tensor],
    ) raises:
        comptime assert conforms_to(type_of(output_buffer), TileTensorable)
        comptime assert conforms_to(type_of(b_input), TileTensorable)
        comptime assert type_of(output_buffer).rank == 2
        comptime assert type_of(b_input).rank == 2

        # NOTE `get_kernel_type` expects `m == 0` for dynamic M.
        var kernel_type_m = 0

        comptime if a_shape.Ts[0].is_static_value:
            kernel_type_m = Int(a_shape[0])
        _pack_b_ndbuffer_impl[
            a_type=a_type,
            c_type=c_type,
            transposed=True,
        ](
            b_input.to_tile_tensor[b_type](),
            output_buffer.to_tile_tensor[b_type](),
            kernel_type_m,
        )


@extensibility.register("pack_matmul_b_shape_func")
struct PackMatmulBShapeFunc:
    """Registers the `pack_matmul_b_shape_func` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(b_input: Some[Input & Tensor]) raises:
        raise Error("Only meant to be used for shape function!")


@extensibility.register_shape_function("pack_matmul_b_shape_func")
def pack_matmul_b_shape_func_shape[
    a_type: DType,
    a_shape: Coord,
    b_shape: Coord,
    c_type: DType,
    c_shape: Coord,
    transpose_in_0: Bool,
](b_input: Some[TileTensorable]) -> DynamicCoord[.int, 2]:
    """Computes the output shape for the `pack_matmul_b_shape_func` graph op.

    Parameters:
        a_type: Element type of the A (activation) operand of the matmul
            the packed B will be used in.
        a_shape: Static shape of the A operand; `a_shape[0]` is the M
            dimension used to select the matmul kernel variant
            (dynamic for a runtime `Scalar[DType.int]` entry).
        b_shape: Static shape of the B operand.
        c_type: Element type of the C (output) operand of the matmul
            the packed B will be used in.
        c_shape: Static shape of the C (output) operand.
        transpose_in_0: True if the B operand is transposed, stored as
            `[N, K]` instead of `[K, N]`.

    Args:
        b_input: Rank-2 B input tensor whose packed output shape is
            computed.

    Returns:
        The packed output shape for the B operand.
    """
    comptime assert type_of(b_input).rank == 2, "b_input must be rank 2"
    var kernel_type_m = 0
    comptime if a_shape.Ts[0].is_static_value:
        kernel_type_m = Int(a_shape[0])
    return pack_matmul_b_shape_func[
        a_type,
        c_type,
        transpose_in_0,
    ](b_input.to_tile_tensor().as_imm(), kernel_type_m)


@extensibility.register("matmul.dynamic_scaled_fp8")
struct MatmulDynamicScaledFloat8:
    """Registers the `matmul.dynamic_scaled_fp8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        input_scale_granularity: StaticString,
        weight_scale_granularity: StaticString,
        m_scale_granularity: Int,
        n_scale_granularity: Int,
        k_scale_granularity: Int,
    ](
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        a_scales: Some[Input & Tensor],
        b_scales: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(a_scales), TileTensorable)
        comptime assert conforms_to(type_of(b_scales), TileTensorable)
        comptime input_type = type_of(a).dtype
        comptime scales_type = type_of(a_scales).dtype
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(a_scales).rank == 2
        comptime assert type_of(b_scales).rank == 2
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        matmul_dynamic_scaled_fp8[
            input_scale_granularity,
            weight_scale_granularity,
            m_scale_granularity,
            n_scale_granularity,
            k_scale_granularity,
            transpose_b=True,
        ](
            output.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor[input_type](),
            a_scales.to_tile_tensor(),
            b_scales.to_tile_tensor[scales_type](),
            ctx,
        )


@extensibility.register("matmul.static_scaled_float8")
struct MatmulStaticScaledFloat8:
    """Registers the `matmul.static_scaled_float8` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute[
        scale_type: DType,
    ](
        output_tensor: Some[Output & Tensor],
        input_tensor: Some[Input & Tensor],
        weight_tensor: Some[Input & Tensor],
        input_scale: Scalar[scale_type],
        weight_scale: Scalar[scale_type],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output_tensor), TileTensorable)
        comptime assert conforms_to(type_of(input_tensor), TileTensorable)
        comptime assert conforms_to(type_of(weight_tensor), TileTensorable)
        comptime output_type = type_of(output_tensor).dtype
        comptime input_dtype = type_of(input_tensor).dtype
        comptime assert type_of(output_tensor).rank == 2
        comptime assert type_of(input_tensor).rank == 2
        comptime assert type_of(weight_tensor).rank == 2
        comptime assert ctx.target.is_gpu(), "only valid on GPUs"

        var output_tt = output_tensor.to_tile_tensor()
        var input_tt = input_tensor.to_tile_tensor()
        var weight_tt = weight_tensor.to_tile_tensor[input_dtype]()

        comptime if _is_sm10x_gpu(ctx.default_device_info):
            # Fold the per-tensor scales into the SM100 compute epilogue and
            # write `output_type` (bf16) directly into the real output. This
            # presents c_type==bf16 + a_type==float8_e4m3fn to
            # `matmul_dispatch_sm100`, which routes the static-scaled FP8 GEMM
            # through the tuned tcgen05 Mojo SM100 FP8 pipeline
            # (`matmul_dispatch_sm100_fp8`) instead of DISPATCH_MISSing on the
            # fp32 accumulator dtype and falling back to vendor cuBLASLt for
            # all m>1. The compute lambda returns the value already cast to the
            # output dtype, as required by `_matmul_gpu`'s compute-lambda
            # wrapper (output.dtype must equal c_type).
            @inline(.always)
            def scaled_compute_fn[
                dtype: DType,
                width: SIMDLength,
                *,
                alignment: Int,
            ](idx: Coord, val: SIMD[dtype, width]) {
                var input_scale, var weight_scale
            } -> SIMD[dtype, width]:
                comptime assert (
                    idx.rank == 2
                ), "the matmul epilogue contract is rank 2"
                var scale = (
                    input_scale.cast[.float32]() * weight_scale.cast[.float32]()
                )
                var scaled_val = val.cast[.float32]() * scale
                return scaled_val.cast[dtype]()

            matmul[transpose_b=True](
                output_tt,
                input_tt,
                weight_tt,
                scaled_compute_fn,
                Optional(ctx),
            )
        else:

            @inline(.always)
            def scaled_output_fn[
                dtype: DType, width: SIMDLength, *, alignment: Int
            ](idx: Coord, val: SIMD[dtype, width]) {
                var output_tt, var input_scale, var weight_scale
            }:
                comptime assert (
                    idx.rank == 2
                ), "the matmul epilogue contract is rank 2"
                var scale = (
                    input_scale.cast[dtype]() * weight_scale.cast[dtype]()
                )
                var scaled_val = val * scale

                output_tt.store[alignment=alignment](
                    idx,
                    scaled_val.cast[output_type](),
                )

            # Allocate an fp32 scratch buffer for the matmul accumulator;
            # the epilogue lambda reads from it, applies scaling, and writes
            # the quantized result into the real output.
            comptime N = type_of(weight_tt).static_shape[0]
            var M = Int(input_tt.dim[0]())
            var device_ctx = ctx
            var scratch_buffer = device_ctx.enqueue_create_buffer[.float32](
                M * N
            )
            var output_scratch = TileTensor(
                scratch_buffer.unsafe_ptr(),
                row_major(Int64(M), Idx[N]),
            )

            matmul[transpose_b=True](
                output_scratch,
                input_tt,
                weight_tt,
                scaled_output_fn,
                Optional(device_ctx),
            )


@extensibility.register("ragged.merge_ragged_tensors")
struct MergeRaggedTensors:
    """Registers the `ragged.merge_ragged_tensors` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        output_row_offsets: Some[Output & Tensor],
        a: Some[Input & Tensor],
        a_row_offsets: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(output_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(a_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_row_offsets), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(output_row_offsets).rank == 1
        comptime assert type_of(a).rank == rank
        comptime assert type_of(a_row_offsets).rank == 1
        comptime assert type_of(b).rank == rank
        comptime assert type_of(b_row_offsets).rank == 1
        merge_ragged_tensors[rank=rank](
            output.to_tile_tensor(),
            output_row_offsets.to_tile_tensor[.uint32](),
            a.to_tile_tensor[dtype](),
            a_row_offsets.to_tile_tensor[.uint32](),
            b.to_tile_tensor[dtype](),
            b_row_offsets.to_tile_tensor[.uint32](),
            ctx,
        )


@extensibility.register("ragged.merge_ragged_tensors_padded_b")
struct MergeRaggedTensorsPaddedB:
    """Registers the `ragged.merge_ragged_tensors_padded_b` graph op with the graph compiler.

    Unlike `ragged.merge_ragged_tensors`, `b` may carry padding rows.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        output_row_offsets: Some[Output & Tensor],
        a: Some[Input & Tensor],
        a_row_offsets: Some[Input & Tensor],
        b: Some[Input & Tensor],
        b_row_offsets: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(output_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(a_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(b_row_offsets), TileTensorable)
        comptime dtype = type_of(output).dtype
        comptime rank = type_of(output).rank
        comptime assert type_of(output_row_offsets).rank == 1
        comptime assert type_of(a).rank == rank
        comptime assert type_of(a_row_offsets).rank == 1
        comptime assert type_of(b).rank == rank
        comptime assert type_of(b_row_offsets).rank == 1
        merge_ragged_tensors[rank=rank, padded_b=True](
            output.to_tile_tensor(),
            output_row_offsets.to_tile_tensor[.uint32](),
            a.to_tile_tensor[dtype](),
            a_row_offsets.to_tile_tensor[.uint32](),
            b.to_tile_tensor[dtype](),
            b_row_offsets.to_tile_tensor[.uint32](),
            ctx,
        )


@extensibility.register("matmul.lora_sgmv.ragged")
struct Struct_lora_sgmv_ragged:
    """Registers the `matmul.lora_sgmv.ragged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        lora_ids: Some[Input & Tensor],
        max_seq_length: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(lora_ids), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(lora_ids).rank == 1
        comptime assert context.target.is_gpu(), "SGMV only supported on GPUs"

        if Int(a.shape()[0].value()) == 0:
            return

        grouped_matmul(
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            lora_ids.to_tile_tensor[.int32](),
            min(Int(max_seq_length), Int(a.shape()[0].value())),
            Int(lora_ids.shape()[0].value()),
            context,
        )


@extensibility.register("matmul.lora_sgmv.qkv_shrink.ragged")
struct Struct_lora_sgmv_qkv_shrink_ragged:
    """Registers the `matmul.lora_sgmv.qkv_shrink.ragged` graph op with the graph compiler.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        input_row_offsets: Some[Input & Tensor],
        lora_ids: Some[Input & Tensor],
        max_seq_length: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(input_row_offsets), TileTensorable)
        comptime assert conforms_to(type_of(lora_ids), TileTensorable)
        comptime assert type_of(c).rank == 3
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 3
        comptime assert type_of(input_row_offsets).rank == 1
        comptime assert type_of(lora_ids).rank == 1
        comptime assert context.target.is_gpu(), "SGMV only supported on GPUs"

        if Int(a.shape()[0].value()) == 0:
            return

        shrink_qkv_permute_3mn_sm100(
            c.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            input_row_offsets.to_tile_tensor[.uint32](),
            lora_ids.to_tile_tensor[.int32](),
            min(Int(max_seq_length), Int(a.shape()[0].value())),
            Int(lora_ids.shape()[0].value()),
            context,
        )


@extensibility.register("matmul.swiglu", extensibility.ACCELERATOR)
struct MatmulSwiGLU:
    """Fused GEMM+SwiGLU on SM100 for BF16 inputs.

    Computes ``output[m, h] = silu(x @ W_gate[h, :]) * (x @ W_up[h, :])``
    in a single SM100 kernel. The weight ``b`` must be pre-permuted on its N
    axis so that gate/up column pairs are adjacent (sigma permutation:
    ``sigma(2i)=i, sigma(2i+1)=H+i`` where ``H=N/2``).

    Output shape is ``[M, H]`` where ``H = N/2``, saving the slice+silu+mul
    elementwise kernel entirely.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(output).dtype == DType.bfloat16
        comptime assert type_of(a).dtype == DType.bfloat16
        comptime assert type_of(b).dtype == DType.bfloat16
        matmul_swiglu_dispatch_sm100_bf16(
            output.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            ctx,
        )


@extensibility.register("matmul.swiglu_bias", extensibility.ACCELERATOR)
struct MatmulSwiGLUBias:
    """Fused GEMM+SwiGLU+bias on SM100 for BF16 inputs.

    Like ``matmul.swiglu`` but adds a 1D bias vector before the activation.
    The bias must be sigma-permuted to match the weight layout: even element
    ``bias[2h]`` is added to the gate column and odd element ``bias[2h+1]`` to
    the up column before ``silu(gate) * up`` is computed.
    """

    @inline(.always)
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(output), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(type_of(bias), TileTensorable)
        comptime assert type_of(output).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert type_of(bias).rank == 1
        comptime assert type_of(output).dtype == DType.bfloat16
        comptime assert type_of(a).dtype == DType.bfloat16
        comptime assert type_of(b).dtype == DType.bfloat16
        comptime assert type_of(bias).dtype == DType.bfloat16
        matmul_swiglu_dispatch_sm100_bf16[has_bias=True](
            output.to_tile_tensor(),
            a.to_tile_tensor(),
            b.to_tile_tensor(),
            ctx,
            OptionalReg(
                ImmPointer[BFloat16, ImmAnyOrigin](
                    unsafe_from_address=Int(bias.to_tile_tensor().unsafe_ptr())
                )
            ),
        )


@extensibility.register(
    "mo.composite.matmul_swiglu", extensibility.SM10X_NO_B300
)
struct CompositeMatmulSwiGLU:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        MatmulSwiGLU.execute(output, a, b, ctx)


@extensibility.register(
    "mo.composite.matmul_swiglu_bias", extensibility.SM10X_NO_B300
)
struct CompositeMatmulSwiGLUBias:
    @staticmethod
    def execute(
        output: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        bias: Some[Input & Tensor],
        ctx: DeviceContext,
    ) raises:
        MatmulSwiGLUBias.execute(output, a, b, bias, ctx)


@extensibility.register("matmul.lora_sgmv.qkv_expand.ragged")
struct Struct_lora_sgmv_qkv_expand_ragged:
    @inline(.always)
    @staticmethod
    def execute(
        q_out: Some[Output & Tensor],
        kv_out: Some[Output & Tensor],
        p: Some[Input & Tensor],
        b: Some[Input & Tensor],
        lora_grouped_offsets: Some[Input & Tensor],
        lora_ids: Some[Input & Tensor],
        max_seq_length: UInt32,
        context: DeviceContext,
    ) raises:
        comptime assert conforms_to(type_of(q_out), TileTensorable)
        comptime assert conforms_to(type_of(kv_out), TileTensorable)
        comptime assert conforms_to(type_of(p), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert conforms_to(
            type_of(lora_grouped_offsets), TileTensorable
        )
        comptime assert conforms_to(type_of(lora_ids), TileTensorable)
        comptime assert type_of(q_out).rank == 2
        comptime assert type_of(kv_out).rank == 2
        comptime assert type_of(p).rank == 3
        comptime assert type_of(b).rank == 3
        comptime assert type_of(lora_grouped_offsets).rank == 1
        comptime assert type_of(lora_ids).rank == 1
        comptime assert context.target.is_gpu(), "SGMV only supported on GPUs"

        if Int(p.shape()[1].value()) == 0:
            return

        expand_qkv_sm100(
            q_out.to_tile_tensor(),
            kv_out.to_tile_tensor(),
            p.to_tile_tensor(),
            b.to_tile_tensor(),
            lora_grouped_offsets.to_tile_tensor[.uint32](),
            lora_ids.to_tile_tensor[.int32](),
            min(Int(max_seq_length), Int(p.shape()[1].value())),
            Int(lora_ids.shape()[0].value()),
            context,
        )


# Smallest `M` that takes the SM100 split-bf16 router GEMM. Above `M = 8192` the
# fp32 matmul dispatch rounds the weight to TF32 to nearest, which the GEMM
# reproduces; at and below it the dispatch truncates, so those sizes (and decode)
# keep the GEMV and cast + matmul routes.
comptime _ROUTER_GATE_TF32_MIN_M = 8704


@extensibility.register("moe.router.gate.mixed.gemv")
struct Struct_router_gate_mixed_gemv:
    """MOGG wrapper for the mixed-input router-gate GEMV.

    Computes `c = a @ b^T` for a bf16 activation `a` and an fp32 or bf16
    router weight `b`, returning fp32 `c`. `M` is runtime-dynamic (one graph
    serves both decode and prefill), so the op branches on runtime `M`:

    - `M == 0` (graph-capture warmup): no launch.
    - tiny `M` (`M <= 64` on MI355X, `M <= 128` on SM100; decode): the fused
      mixed GEMV — `a` is dotted against the weight `b` in a SINGLE launch,
      fusing away the standalone bf16->fp32 activation cast that otherwise
      precedes the router GEMV. With an fp32 `b` the activation widens to
      fp32 in registers; with a bf16 `b` both operands feed the fused
      bf16 pair-dot (`v_dot2_f32_bf16`), which accumulates in fp32.
    - large `M` (prefill): the fused GEMV is catastrophically slow. On SM100
      from `M = 8704` the op runs `router_gate_tf32_gemm`, one bf16
      tensor-core GEMM that reads `a` once; elsewhere it falls back to the
      baseline chain — with a bf16 `b`, one bf16 x bf16 -> fp32 matmul; with
      an fp32 `b`, cast `a` to fp32 then an ordinary fp32 matmul (two
      launches, matching baseline).
      `precise_max_m` keeps that matmul on the IEEE-fp32 split-K GEMV up to
      that row count instead of crossing to the TF32 tile GEMM above 64 rows,
      so a caller can make the launch fp32-precise up to the batch it actually
      serves and leave larger (prefill) batches on the baseline's speed.

    Because bf16->fp32 widening is lossless, every route is fp32 arithmetic
    over exactly the widened bf16 values: at the same launch config the fused
    GEMV is bit-identical to the `gemv_split_k` of the same operand dtypes
    over a pre-cast activation. The MI355X decode bands with `act_wide_k`
    reorder the K summation (each lane folds 8 consecutive K through a SIMD
    accumulator),
    so those bands match the fp32 GEMV only to fp32 rounding, not
    bit-for-bit. On SM100 the baseline's fp32 matmul switches to TF32 tensor
    cores above `M = 64`, so the fused GEMV's IEEE-fp32 result there is the
    more precise of the two, not the same value.

    A caller whose own fp32 chain keeps the split-K GEMV above `M = 64` is
    unaffected, because both routes reduce identically. A caller that needs
    the fused route to stay bit-identical to the chain above that edge must
    cap it with `max_m`: Mistral Large 4's router is such a caller, and passes
    the 64 its chain's crossover sits at.

    A caller that needs one consistent precision up to some row count — not
    just bit-identity with a chain that itself changes precision at 64 rows —
    sets `precise_max_m`. Up to that count the fused window then only chooses
    between one launch and two, both of which compute the same IEEE-fp32
    product, so a row's result no longer depends on how many rows share the
    launch. That is Mistral Large 4's router: with speculative decoding a
    verify step and a context step run different row counts, and a precision
    change between them made a served answer depend on the scheduler's step
    mix. Past that count the route passes `matmul` its default
    `use_tf32=True`: the baseline's own call, at every row count. At 64 rows and
    below both routes run the IEEE split-K GEMV regardless of `use_tf32`, which
    only separates TF32 from IEEE above 64 rows, and there the route and the
    baseline cross together. The route is also fp32-weight only: a bf16 weight
    takes the bf16 matmul arm below before this one is reached, so a
    `precise_max_m` set for it has no effect at any row count.

    This is not part of generic matmul/GEMV dispatch. The MiniMax-M3 router
    emits this explicit graph op on MI355X and SM100, and the Kimi K3 router
    on gfx950 (MI355X); other architectures retain the standard router
    path.

    `N` (expert count) and `K` (hidden size) are read from the weight `b`'s
    static `[N, K]` layout at compile time — the op carries no redundant `N`/`K`
    custom-op parameters. `N` still selects the kernel's `check_bounds_n` guard.
    """

    @inline(.always)
    @staticmethod
    def execute[
        max_m: Int = 128,
        precise_max_m: Int = 0,
    ](
        c: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        """Executes the mixed bf16-A router-gate GEMV with an M-based route to
        the baseline matmuls for large (prefill) M.

        Parameters:
            max_m: The caller's cap on the fused launch's row count -- the
                largest M the fused path serves, since
                `router_gate_use_mixed_gemv` takes it as the window's last row.
                The effective window is the smaller of this and the target's
                tuned one (64 on MI355X, 128 on SM100), so the default of 128
                leaves every target at its own window. A graph staged before
                this parameter existed carries no `max_m` attribute and binds
                to that same default.
            precise_max_m: The last row count whose above-window fp32 matmul
                stays on the IEEE-fp32 split-K GEMV instead of truncating its
                operands to TF32 on tensor cores. `0`, the default, is the
                baseline at every row count. A positive value bounds the
                precise route: the row count is runtime-dynamic, so both
                matmuls are staged and `M` picks one per launch. It requires
                the shape that dispatch supports (`N` at most 256, `K` at
                least 2048 and a multiple of the fp32 SIMD width) and SM100's
                tcgen05 tensor cores; the op is a compile error otherwise. It
                also requires an fp32 weight: the op's bf16 matmul arm runs
                first for a bf16 weight and leaves this value unused.

        Constraints:
            The weight `b` must have a static `[N, K]` shape (both dims known at
            compile time).

        Args:
            c: Output `[M, N]` fp32 tensor.
            a: Activation `[M, K]` bf16 tensor.
            b: Weight `[N, K]` fp32 or bf16 tensor (transpose_b layout).
            context: The device context.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert (
            context.target.is_gpu()
        ), "router-gate mixed GEMV is GPU-only"

        var M = Int(c.shape()[0].value())
        # Empty-launch guard: a graph-capture warmup can call with M == 0.
        if M == 0:
            return

        # `b` carries the static `[N, K]` router-gate shape from the graph, so
        # the standard projection drives the compile-time N/K specialization the
        # kernels rely on (`N` picks the `check_bounds_n` guard). `c`/`a` stay
        # manual because their M dimension is runtime-dynamic. The weight is
        # fp32 (MiniMax-M3; the K3 legacy gate) or bf16 (the K3 checkpoint's
        # own gate storage); anything else fails the dtype assert below at
        # compile time.
        comptime b_type = type_of(b).dtype
        comptime assert (
            b_type == .float32 or b_type == .bfloat16
        ), "router-gate mixed GEMV binds an fp32 or bf16 weight only"
        var b_tt = b.to_tile_tensor[b_type]()
        comptime N = type_of(b_tt).static_shape[0]
        comptime K = type_of(b_tt).static_shape[1]
        comptime assert (
            N != UNKNOWN_VALUE and K != UNKNOWN_VALUE
        ), "router-gate mixed GEMV requires a static [N, K] weight shape"

        # The GEMV paths view `c` and `a` through their flat pointers; a
        # non-pointer storage policy aborts here at run time.
        var c_tt = c.to_tile_tensor[.float32]().reshape(row_major(M, Idx[N]))

        # SM100's fused window reaches M = 128 (c128 decode); above it the
        # TF32 tile GEMM below wins on weight reuse. `max_m` only narrows the
        # window: a caller whose chain still reduces with the fp32 GEMV further
        # up gets the same bits either way, but a caller whose chain crosses to
        # the TF32 tile GEMM at 64 pins the window there to stay bit-identical.
        # A positive `precise_max_m` widens it for an fp32 weight: the fused
        # GEMV is the same IEEE-fp32 split-K product the precise matmul route
        # runs, bit for bit, and it reads the weight once per row block where
        # that route also pays the activation widening launch.
        comptime precise_window = precise_max_m if b_type == .float32 else 0
        comptime window = max(
            min(max_m, 64 if context.target.is_amd_gpu() else 128),
            precise_window,
        )
        if router_gate_use_mixed_gemv(M, window):
            # Tiny-M decode: fused mixed bf16-A GEMV against the fp32 or
            # bf16 weight, one launch.
            var a_tt = a.to_tile_tensor[.bfloat16]().reshape(
                row_major(M, Idx[K])
            )
            router_gate_mixed_gemv[b_type, N](
                c_tt,
                a_tt.as_imm(),
                b_tt.as_imm(),
                M,
                N,
                K,
                context,
            )
            return

        # SM100 prefill: one bf16 tensor-core GEMM reads the activation once
        # instead of casting it to fp32 and streaming that copy.
        # The two-CTA MMA needs 2*N columns in [32, 256], in steps of 32.
        # TMA requires a 16-byte bf16 row stride.
        # fp32 weight only: `router_gate_tf32_gemm` binds an fp32 `b`; a
        # bf16 weight takes the plain bf16 matmul fallback below.
        # The precise route owns every row count it covers, so the TF32 arm
        # below must not fire inside it: the two windows are disjoint by
        # construction, and a caller that breaks that is a compile error rather
        # than a silent precision change.
        comptime assert precise_max_m == 0 or precise_max_m < (
            _ROUTER_GATE_TF32_MIN_M
        ), "precise_max_m must stay below _ROUTER_GATE_TF32_MIN_M"
        # The precise route is the SM100 fp32 split-K GEMV, and `use_tf32=False`
        # asserts that in the dispatch. Stating it here too keeps the refusal on
        # the op, which is where a caller reads the requirement.
        comptime assert (
            precise_max_m == 0 or context.target._has_blackwell_tcgen05()
        ), "precise_max_m requires SM100's tcgen05 tensor cores"
        comptime if (
            b_type == .float32
            and _is_sm10x_gpu(context.default_device_info)
            and 16 <= N <= 128
            and N % 16 == 0
            and K % 8 == 0
        ):
            if M >= _ROUTER_GATE_TF32_MIN_M:
                var a_gemm_tt = a.to_tile_tensor[.bfloat16]().reshape(
                    row_major(M, Idx[K])
                )
                var b_f32_tt = b.to_tile_tensor[.float32]()
                router_gate_tf32_gemm(
                    c_tt, a_gemm_tt.as_imm(), b_f32_tt.as_imm(), M, context
                )
                return

        # Large-M prefill. With a bf16 weight the matmul dispatch admits
        # bf16 x bf16 -> fp32 directly, so the activation cast launch is
        # skipped entirely (the standalone `elementwise` cast the fused
        # path avoids; the fp32-weight arm below still pays it, matching
        # the baseline). Routing large M through the tiny-M GEMV is
        # catastrophically slow.
        comptime if b_type == .bfloat16:
            var a_bf16_tt = a.to_tile_tensor[.bfloat16]().reshape(
                row_major(M, Idx[K])
            )
            matmul[transpose_b=True](
                c_tt, a_bf16_tt.as_imm(), b_tt.as_imm(), context
            )
        else:
            # Preserve the fp32 baseline's semantics and performance —
            # widen the bf16 activation to fp32, then run the ordinary
            # fp32 matmul against the fp32 weight.
            var a_f32 = context.enqueue_create_buffer[.float32](M * K)
            var a_bf16_tt = a.to_tile_tensor[.bfloat16]().reshape(
                row_major(M, Idx[K])
            )
            var a_f32_tt = TileTensor(a_f32, row_major(M, Idx[K]))

            @inline(.always)
            def _cast_bf16_to_fp32[
                width: Int, alignment: Int = 1
            ](idx: Coord) {var a_bf16_tt, var a_f32_tt}:
                var a_vec = a_bf16_tt.load[
                    width, alignment=align_of[SIMD[.bfloat16, width]]()
                ](idx)
                a_f32_tt.store[alignment=align_of[SIMD[.float32, width]]()](
                    idx, a_vec.cast[.float32]()
                )

            elementwise[
                simd_width_of[DType.bfloat16, target=context.target](),
            ](_cast_bf16_to_fp32, Coord(M, Idx[K]), context)

            comptime if precise_max_m > 0:
                if M <= precise_max_m:
                    matmul[transpose_b=True, use_tf32=False](
                        c_tt, a_f32_tt.as_imm(), b_tt.as_imm(), context
                    )
                else:
                    matmul[transpose_b=True, use_tf32=True](
                        c_tt, a_f32_tt.as_imm(), b_tt.as_imm(), context
                    )
            else:
                matmul[transpose_b=True](
                    c_tt, a_f32_tt.as_imm(), b_tt.as_imm(), context
                )
            _ = a_f32^


comptime _MIXED_GEMV_EPILOGUE_MAX_M = 64
"""The last row count `mo.mixed.gemv.epilogue` launches the fused GEMV at.

It is the SM100 fp32 dispatch's own crossover: `dispatch.mojo` keeps an fp32
`transpose_b` matmul on the split-K GEMV for `m <= 64` and crosses to the UMMA
tile GEMM above it, so 64 is the row count at which the fused launch stops
being the chain's launch. A caller passes the same number as its own
`max_m`; Mistral Large 4's wrapper names it `MIXED_GEMV_EPILOGUE_MAX_M`, which
ships with #110435. The two move together or the op's route changes under the
caller.
"""


@extensibility.register("mo.mixed.gemv.epilogue")
struct Struct_mixed_gemv_epilogue:
    """MOGG wrapper for the mixed GEMV whose store carries the graph's epilogue.

    Computes `c = a @ b^T` in fp32 for a bf16 activation `a` and an fp32 weight
    `b`, storing every output element through the epilogue the graph fused onto
    `c`. `moe.router.gate.mixed.gemv` does the same arithmetic but writes its
    result plainly, so it cannot serve a caller whose projection carries
    elementwise work: that work would become a launch of its own and the cast
    the fused form removes would be paid for by the chain it leaves behind.

    `M` is runtime-dynamic -- one graph serves both decode and prefill -- so the
    op branches on runtime `M`:

    - `M == 0` (graph-capture warmup): no launch.
    - tiny `M` (`M <= max_m`, at most SM100's window of 64; decode): one fused
      mixed GEMV, the activation read as bf16 and widened in registers, written
      through the epilogue.
    - large `M` (prefill): the chain the caller would otherwise have staged --
      the activation widened in a launch of its own, then the fp32 matmul, both
      storing through that same epilogue. Those two launches and the kernel the
      matmul picks at that row count are the baseline's.

    Because bf16->fp32 widening is lossless, every route is fp32 arithmetic over
    exactly the widened bf16, so at the default window the result is
    bit-identical to today's `cast` + fp32 `gemv_split_k_epilogue_fn` chain at
    every row count: inside the window the fused GEMV is that kernel with the
    cast folded into the load, and above it the op stages that chain. A caller
    narrowing `max_m` below the chain's 64-row crossover only shortens the fused
    window, and the rows it gives up take that staged chain.

    Only SM100 (Blackwell) is served, and the gate below says exactly that. Its
    launch table and the fp32 GEMV this launch must reproduce are that target's,
    so every other target -- AMD, and NVIDIA targets below SM100, whose fp32
    matmuls take a dispatch of their own -- gets an empty window and the staged
    chain below: today's launches, unchanged.

    `N` and `K` are read from the weight `b`'s static `[N, K]` layout at compile
    time -- the op carries no redundant `N`/`K` custom-op parameters.
    """

    @inline(.always)
    @staticmethod
    def execute[
        max_m: Int = _MIXED_GEMV_EPILOGUE_MAX_M
    ](
        c: Some[Output & Fused & StoreAccess & Tensor],
        a: Some[Input & Tensor],
        b: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        """Executes the mixed bf16-A x fp32-B GEMV through `c`'s epilogue.

        Parameters:
            max_m: The last row count the fused launch serves. SM100's own
                window is `_MIXED_GEMV_EPILOGUE_MAX_M` (64), the row count at
                which an fp32 matmul of this shape crosses to the TF32 tile
                GEMM, so the effective window is the smaller of this and 64.

        Constraints:
            The weight `b` must have a static `[N, K]` shape (both dims known at
            compile time).

        Args:
            c: Output `[M, N]` fp32 tensor; its fused epilogue owns the stores.
            a: Activation `[M, K]` bf16 tensor.
            b: Weight `[N, K]` fp32 tensor (transpose_b layout).
            context: The device context.
        """
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert context.target.is_gpu(), "mixed GEMV is GPU-only"

        var M = Int(c.shape()[0].value())
        # Empty-launch guard: a graph-capture warmup can call with M == 0.
        if M == 0:
            return

        # `b` carries the static `[N, K]` weight shape from the graph, so the
        # standard projection drives the compile-time N/K specialization.
        var b_tt = b.to_tile_tensor[.float32]()
        comptime N = type_of(b_tt).static_shape[0]
        comptime K = type_of(b_tt).static_shape[1]
        comptime assert (
            N != UNKNOWN_VALUE and K != UNKNOWN_VALUE
        ), "mixed GEMV requires a static [N, K] weight shape"

        # The epilogue owns every store, so the launches get only the output's
        # shape: a tile over a null pointer the kernels never read, as the
        # store-epilogue matmul does. The static `N` it carries is what the
        # GEMV's PDL peel and bounds guards are chosen from.
        var c_tt = TileTensor(
            MutPointer[
                Scalar[DType.float32], MutUnsafeUntrackedOrigin
            ].unsafe_dangling(),
            row_major(M, Idx[N]),
        )

        # The fused output's access-enabled view: `store` runs the graph's
        # epilogue, including the write. A projection whose epilogue changes
        # the store index (a fused reshape) or the dtype arrives this way, and
        # so does one with no fused epilogue at all.
        comptime assert conforms_to(type_of(c), UnsafeFusedView)
        var c_view = unsafe_fused_view(c)
        comptime assert conforms_to(type_of(c_view), Storable)

        @inline(.always)
        def epilogue_fn[
            val_dtype: DType, width: SIMDLength, *, alignment: Int
        ](coords: Coord, val: SIMD[val_dtype, width]) {var c_view}:
            comptime assert (
                coords.rank == 2
            ), "the mixed GEMV's epilogue contract is rank 2"
            c_view.store[width=Int(width), element_alignment=alignment](
                coords,
                rebind[SIMD[type_of(c_view).dtype, Int(width)]](val),
            )

        # SM100's fused window; `max_m` only narrows it. The gate is the
        # Blackwell check, not `is_nvidia_gpu()`: an NVIDIA target that is not
        # SM100 routes its fp32 matmuls to a dispatch of its own (sm90's
        # `matmul_dispatch_sm90_bf16_fp32`), so the fused launch is not that
        # target's chain and must not be reached there.
        comptime serves_fused = context.target._has_blackwell_tcgen05()
        comptime window = (
            min(max_m, _MIXED_GEMV_EPILOGUE_MAX_M) if serves_fused else 0
        )
        # `comptime if`: instantiating the launcher is what carries its
        # SM100-only assert, and a runtime `if` elaborates both arms, so a
        # target the launch does not serve must not elaborate it at all. Those
        # targets -- every non-SM100 one -- take the staged chain below.
        comptime if serves_fused:
            if router_gate_use_mixed_gemv(M, window):
                var a_tt = (
                    a.to_tile_tensor[.bfloat16]()
                    .as_unsafe_any_origin()
                    .reshape(row_major(M, Idx[K]))
                )
                mixed_gemv_store_epilogue[N](
                    c_tt,
                    a_tt.as_imm(),
                    b_tt.as_imm(),
                    M,
                    N,
                    K,
                    epilogue_fn,
                    context,
                )
                return

        # Above the window: the baseline's own chain, staging the widening it
        # stages and leaving the matmul to pick its kernel by row count. Both
        # store through the same epilogue, so the result is the chain's.
        var a_f32 = context.enqueue_create_buffer[.float32](M * K)
        var a_bf16_tt = (
            a.to_tile_tensor[.bfloat16]()
            .as_unsafe_any_origin()
            .reshape(row_major(M, Idx[K]))
        )
        var a_f32_tt = TileTensor(a_f32, row_major(M, Idx[K]))

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def _cast_bf16_to_fp32[
            width: Int, alignment: Int = 1
        ](idx: Coord) {var a_bf16_tt, var a_f32_tt}:
            var a_vec = a_bf16_tt.load[
                width, alignment=align_of[SIMD[.bfloat16, width]]()
            ](idx)
            a_f32_tt.store[alignment=align_of[SIMD[.float32, width]]()](
                idx, a_vec.cast[.float32]()
            )

        elementwise[simd_width_of[DType.bfloat16, target=context.target](),](
            _cast_bf16_to_fp32, Coord(M, Idx[K]), context
        )
        matmul[transpose_b=True, use_tf32=True](
            c_tt,
            a_f32_tt.as_imm(),
            b_tt.as_imm(),
            epilogue_fn,
            context,
        )
        _ = a_f32^


@extensibility.register("matmul.smallm.streaming")
struct Struct_smallm_streaming_matmul:
    """MOGG wrapper for the MI355X small-M streaming matmul.

    Computes ``c = a @ b^T`` where ``b`` is a bf16 weight ALREADY permuted
    into the fragment-major layout of ``smallm_preshuffle_b`` (done in the
    graph by the Python wrapper, once at model init). The layout is private
    to this op: reading a row-major weight here is silently wrong, so nothing
    routes here through generic dispatch; callers emit this op explicitly for
    decode-band vocab projections.

    ``N``/``K`` come from the weight's static ``[N, K]`` layout. The
    streaming kernel wins up to ``M == 32`` (measured on vocab-head shapes);
    larger runtime ``M`` falls back to generic matmul dispatch over ``b``, the
    row-major twin of the same weight, so a batch-config change can never turn
    into a regression or a failure.
    """

    @inline(.always)
    @staticmethod
    def execute(
        c: Some[Output & Tensor],
        a_scratch: Some[Output & Tensor],
        a: Some[Input & Tensor],
        b_shuffled: Some[Input & Tensor],
        b: Some[Input & Tensor],
        context: DeviceContext,
    ) raises:
        """Executes the streaming matmul over a preshuffled weight.

        Constraints:
            ``b_shuffled`` must have a static ``[N, K]`` shape with
            ``N % 16 == 0`` and ``K % 256 == 0``; ``b`` is the same weight
            in row-major ``[N, K]``.

        Args:
            c: Output ``[M, N]`` bf16 tensor.
            a_scratch: Graph-managed ``[32, K]`` bf16 workspace for the
                activation shuffle. Graph memory keeps the captured launches'
                pointers valid across device-graph replays; a transient
                buffer here is silently wrong under capture.
            a: Activation ``[M, K]`` bf16 tensor (row-major).
            b_shuffled: Weight in ``smallm_preshuffle_b`` layout.
            b: The same weight, row-major (the above-band fallback operand).
            context: The device context.
        """
        comptime assert conforms_to(type_of(c), TileTensorable)
        comptime assert conforms_to(type_of(a_scratch), TileTensorable)
        comptime assert conforms_to(type_of(a), TileTensorable)
        comptime assert conforms_to(type_of(b_shuffled), TileTensorable)
        comptime assert conforms_to(type_of(b), TileTensorable)
        comptime assert type_of(c).rank == 2
        comptime assert type_of(a_scratch).rank == 2
        comptime assert type_of(a).rank == 2
        comptime assert type_of(b_shuffled).rank == 2
        comptime assert type_of(b).rank == 2
        comptime assert (
            context.target.is_gpu()
        ), "smallm streaming matmul is GPU-only"

        var M = Int(c.shape()[0].value())
        if M == 0:
            return

        var b_tt = b_shuffled.to_tile_tensor[.bfloat16]()
        comptime N = type_of(b_tt).static_shape[0]
        comptime K = type_of(b_tt).static_shape[1]
        comptime assert (
            N != UNKNOWN_VALUE and K != UNKNOWN_VALUE
        ), "smallm streaming matmul requires a static [N, K] weight shape"

        if M <= 32:
            # The kernel takes raw addresses; a non-pointer storage policy
            # aborts here at run time.
            var b_ptr = ImmPointer[BFloat16, ImmAnyOrigin](
                unsafe_from_address=Int(
                    b_shuffled.to_tile_tensor[.bfloat16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                )
            )
            var c_tt = TileTensor(
                c.to_tile_tensor[.bfloat16]().unsafe_ptr(),
                row_major(M, Idx[N]),
            )
            var a_tt = TileTensor(
                a.to_tile_tensor[.bfloat16]().unsafe_ptr().as_imm(),
                row_major(M, Idx[K]),
            )
            var scratch_ptr = MutPointer[BFloat16, MutAnyOrigin](
                unsafe_from_address=Int(
                    a_scratch.to_tile_tensor[.bfloat16]()
                    .as_unsafe_any_origin()
                    .unsafe_ptr()
                )
            )
            smallm_streaming_matmul[k_static=K](
                c_tt, a_tt, b_ptr, scratch_ptr, M, N, context
            )
            return

        matmul[transpose_b=True](
            c.to_tile_tensor[.bfloat16](),
            a.to_tile_tensor[.bfloat16](),
            b.to_tile_tensor[.bfloat16](),
            context,
        )
