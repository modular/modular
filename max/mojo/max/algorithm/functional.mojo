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
"""Implements higher-order functions.

You can import these APIs from the `algorithm` package. For example:

```mojo
from max.algorithm import elementwise
```
"""

from max._plugin import MaxPluginForTarget
from std.collections.string.string_span import get_static_string
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import PDLLevel
from max.runtime.tracing import Trace, TraceLevel, get_safe_task_id, trace_arg
from std.sys.info import CompilationTarget, _accelerator_arch

from std.utils.coord import Coord, CoordLike, DynamicCoord
from std.utils.static_tuple import StaticTuple

# Re-export CPU implementations.
from .backend.cpu import (
    _elementwise_impl_cpu,
    _get_num_workers,
    _stencil_impl_cpu,
    parallelize,
    parallelize_over_rows,
    sync_parallelize,
)

# Re-export GPU implementations.
from .backend.gpu import (
    _dual_elementwise_impl_gpu,
    _elementwise_impl_gpu,
    _stencil_impl_gpu,
)


# ===-----------------------------------------------------------------------===#
# Shared Utilities
# ===-----------------------------------------------------------------------===#


@inline(.always)
def _get_start_indices_of_nth_subvolume[
    element_types: TypeList[Trait=CoordLike, ...], //, subvolume_rank: Int = 1
](n: Int, shape: Coord[*element_types]) -> DynamicCoord[DType.int, shape.rank]:
    """Converts a flat index into the starting ND indices of the nth subvolume
    with rank `subvolume_rank`.

    For example:
        - `_get_start_indices_of_nth_subvolume[0](n, shape)` will return
        the starting indices of the nth element in shape.
        - `_get_start_indices_of_nth_subvolume[1](n, shape)` will return
        the starting indices of the nth row in shape.
        - `_get_start_indices_of_nth_subvolume[2](n, shape)` will return
        the starting indices of the nth horizontal slice in shape.

    The ND indices will iterate from right to left. I.E

        shape = (20, 5, 2, N)
        _get_start_indices_of_nth_subvolume[1](1, shape) = (0, 0, 1, 0)
        _get_start_indices_of_nth_subvolume[1](5, shape) = (0, 2, 1, 0)
        _get_start_indices_of_nth_subvolume[1](50, shape) = (5, 0, 0, 0)
        _get_start_indices_of_nth_subvolume[1](56, shape) = (5, 1, 1, 0)

    Parameters:
        element_types: The element types of the flat `shape` `Coord`.
        subvolume_rank: The rank of the subvolume under consideration.

    Args:
        n: The flat index to convert (the nth subvolume to retrieve).
        shape: The shape of the ND space we are converting into.

    Returns:
        Constructed ND-index.
    """

    comptime rank = shape.rank
    comptime assert shape.is_flat, "shape must be flat"
    comptime assert (
        subvolume_rank <= rank
    ), "subvolume rank cannot be greater than indices rank"
    comptime assert subvolume_rank >= 0, "subvolume rank must be non-negative"

    var res = DynamicCoord[DType.int, rank]()

    comptime if rank == subvolume_rank:
        return res

    comptime if rank - 1 == subvolume_rank:
        res.replace_dynamic[0](n)
        return res

    var curr_index = n

    comptime for i in reversed(range(1, rank - subvolume_rank)):
        var remainder: Int
        curr_index, remainder = divmod(curr_index, Int(shape[i]))
        res.replace_dynamic[i](remainder)

    res.replace_dynamic[0](curr_index)
    return res


@inline(.always)
def _start_indices_of_nth_element[
    rank: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    use_32bit: Bool,
    subvolume_rank: Int = 0,
](n: Int, shape: Coord) -> StaticTuple[Int, rank]:
    """Converts a flat index into row-major ND start indices.

    Divides by a compile-time literal for every dimension whose extent
    `shape_types` knows statically, so those divisions strength-reduce instead
    of lowering to a runtime `div`.

    Matches `_get_start_indices_of_nth_subvolume[subvolume_rank]` exactly,
    including leftover-into-dim-0: the outermost coordinate is the undivided
    remainder, never reduced modulo `shape[0]`. Dimensions inside the trailing
    subvolume are left zeroed for the caller to fill in.

    Parameters:
        rank: The rank of the ND index.
        shape_types: The `Coord` element types of `shape`, carrying whichever
            extents are known at compile time.
        use_32bit: Divide in 32-bit when every extent fits in 32 bits. The
            narrowing keeps the runtime `divmod` off the 64-bit path.
        subvolume_rank: The rank of the trailing subvolume left untouched.

    Args:
        n: The flat index to convert.
        shape: The shape of the ND space we are converting into.

    Returns:
        The start indices.
    """
    comptime assert (
        subvolume_rank < rank
    ), "the trailing subvolume must be smaller than the index rank"

    var res = StaticTuple[Int, rank](0)
    comptime if use_32bit:
        _decompose_flat_index[rank, shape_types, .uint32, subvolume_rank](
            n, shape, res
        )
    else:
        _decompose_flat_index[rank, shape_types, .int, subvolume_rank](
            n, shape, res
        )
    return res


@inline(.always)
def _decompose_flat_index[
    rank: Int,
    shape_types: TypeList[Trait=CoordLike, ...],
    dtype: DType,
    subvolume_rank: Int,
](n: Int, shape: Coord, mut res: StaticTuple[Int, rank]):
    """Fills `res` with the row-major start indices of flat index `n`.

    The `dtype` accumulator keeps the runtime `divmod` in the caller's chosen
    arithmetic width; compile-time extents fold the division away entirely.

    Parameters:
        rank: The rank of the ND index.
        shape_types: The `Coord` element types of `shape`.
        dtype: The arithmetic type of the accumulator.
        subvolume_rank: The rank of the trailing subvolume left untouched.

    Args:
        n: The flat index to convert.
        shape: The shape of the ND space we are converting into.
        res: Receives the start indices.
    """
    comptime T = Scalar[dtype]
    var curr = T(n)

    comptime for i in reversed(range(1, rank - subvolume_rank)):
        comptime if shape_types[i].is_static_value:
            var quotient, remainder = divmod(
                curr, T(shape_types[i].static_value)
            )
            curr = quotient
            res[i] = Int(remainder)
        else:
            var quotient, remainder = divmod(curr, T(Int(shape[i])))
            curr = quotient
            res[i] = Int(remainder)

    res[0] = Int(curr)


@inline(.always)
def _index_coord[
    rank: Int
](flat: StaticTuple[Int, rank]) -> DynamicCoord[.int64, rank]:
    """Materializes a flat index tuple as the `Coord` an elementwise body takes.

    Indices are `int64` so bodies can do plain integer index arithmetic.

    Parameters:
        rank: The rank of the index space.

    Args:
        flat: The per-dimension indices.

    Returns:
        The same indices as a `Coord`.
    """
    var coord = DynamicCoord[.int64, rank]()
    comptime for i in range(rank):
        coord.replace_dynamic[i](Int64(flat[i]))
    return coord


# ===-----------------------------------------------------------------------===#
# Elementwise
# ===-----------------------------------------------------------------------===#


@inline(.always)
def elementwise[
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    //,
    simd_width: Int,
    *,
    _trace_description: StaticString = "elementwise",
    pdl_level: PDLLevel = PDLLevel.ON,
](func: FuncType, shape: Coord, context: DeviceContext) raises:
    """Unified-closure entry point for `elementwise` (DeviceContext).

    Accepts a parametric body (already in
    unified-closure form, with explicit captures) and dispatches to
    `_elementwise_impl`. `rank` and `FuncType` are inferred from the
    runtime `shape` and `func` arguments, so `simd_width` is the only
    explicit positional parameter — callers can write
    `elementwise[N](func, shape, ctx)`.

    Parameters:
        FuncType: A parametric callable taking an index `Coord` and template
            parameters `width` and `alignment`.
        simd_width: The SIMD vector width to use.
        _trace_description: Description of the trace.
        pdl_level: Programmatic dependent launch level of the GPU kernel.
            `OVERLAP_AT_BEGINNING` releases the dependent grids at entry,
            `OFF` launches without PDL, and every other level behaves like
            `ON`. The CPU and accelerator plugin paths ignore it.

    Args:
        func: The body closure value.
        shape: The shape of the buffer.
        context: The device context to use.

    Raises:
        If the operation fails.
    """
    _elementwise_impl[
        simd_width,
        trace_description=_trace_description,
        pdl_level=pdl_level,
    ](func, shape, context)


@inline(.always)
def _elementwise_impl[
    simd_width: Int,
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    /,
    *,
    trace_description: StaticString,
    pdl_level: PDLLevel = PDLLevel.ON,
](func: FuncType, shape: Coord, context: DeviceContext) raises:
    @inline(.always)
    def description_fn() {imm} -> String:
        var shape_str = trace_arg("shape", shape)
        var vector_width_str = String(t"vector_width={simd_width}")
        return ";".join([shape_str^, vector_width_str^])

    # Intern the kind string as a static string so we don't allocate.
    comptime d = trace_description
    comptime desc = String(t"({d})") if d else ""
    comptime kind = get_static_string["elementwise", desc]()

    # An accelerator that is not a SIMT GPU, such as an NPU, is traced on the
    # host, so `device_kind_label()` (which rejects such targets) can't be used.
    comptime trace_target = get_static_string[
        "gpu" if context.target.is_gpu() else "cpu"
    ]()

    with Trace[TraceLevel.OP, target=trace_target](
        kind,
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        # Check the host (CPU) path first: a CPU-targeted op must run on the
        # host even in an accelerator build. Only after ruling out CPU do we
        # consult the accelerator plugin, so host ops never touch
        # `MaxPluginForTarget`.
        # TODO(DRIV-186): GPUInfo should handle CPU device,
        # Should not need to additionally check accelerator arch here
        comptime if context.target.is_cpu():

            @inline(.always)
            def func_wrap_cpu[
                width: Int, alignment: Int = 1
            ](coords: Coord) {imm}:
                func[width, alignment](coords)

            _elementwise_impl_cpu[simd_width](
                func_wrap_cpu,
                shape=shape,
                ctx=Optional(context.assert_cpu_target()),
            )
        elif _accelerator_arch() != "" and MaxPluginForTarget[
            context.target
        ]._handles_elementwise:
            comptime plugin = MaxPluginForTarget[context.target]
            return plugin.elementwise_fn[shape.rank, simd_width](
                func,
                shape,
                context,
            )
        elif context.target.is_gpu():
            _elementwise_impl_gpu[
                simd_width=simd_width,
                trace_description=trace_description,
                pdl_level=pdl_level,
            ](
                func,
                shape=shape,
                ctx=context,
            )
        else:
            CompilationTarget.unsupported_target_error[
                operation=__get_current_function_name()
            ]()


# ===-----------------------------------------------------------------------===#
# Dual Elementwise (GPU only)
# ===-----------------------------------------------------------------------===#


@inline(.always)
def dual_elementwise[
    simd_width: Int,
    *,
    _trace_description: StaticString = "dual_elementwise",
](
    shape_0: Coord,
    shape_1: Coord,
    context: DeviceContext,
    func_0: Some[
        ImplicitlyCopyable
        & RegisterPassable
        & (def[width: Int, alignment: Int = 1](Coord) -> None)
    ],
    func_1: Some[
        ImplicitlyCopyable
        & RegisterPassable
        & (def[width: Int, alignment: Int = 1](Coord) -> None)
    ],
) raises:
    """Executes two elementwise functions over their respective shapes in a
    single GPU kernel launch. Each thread processes elements from both shapes,
    fusing two independent elementwise passes into one.

    Parameters:
        simd_width: The SIMD vector width to use.
        _trace_description: Description of the trace.

    Args:
        shape_0: The shape for the first function.
        shape_1: The shape for the second function.
        context: The device context to use.
        func_0: The first body function.
        func_1: The second body function.

    Raises:
        If the operation fails.
    """

    _dual_elementwise_impl[
        simd_width,
        trace_description=_trace_description,
    ](func_0, func_1, shape_0, shape_1, context)


@inline(.always)
def _dual_elementwise_impl[
    simd_width: Int,
    Func0Type: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    Func1Type: ImplicitlyCopyable
    & RegisterPassable
    & def[width: Int, alignment: Int = 1](Coord) -> None,
    /,
    *,
    trace_description: StaticString,
](
    func_0: Func0Type,
    func_1: Func1Type,
    shape_0: Coord,
    shape_1: Coord,
    context: DeviceContext,
) raises:
    comptime assert (
        context.target.is_gpu()
    ), "dual_elementwise only supports GPU target"

    @inline(.always)
    def description_fn() {imm} -> String:
        var s0 = trace_arg("shape_0", shape_0)
        var s1 = trace_arg("shape_1", shape_1)
        var vw = String(t"vector_width={simd_width}")
        return ";".join([s0^, s1^, vw^])

    comptime d = trace_description
    comptime desc = String(t"({d})") if d else ""
    comptime kind = get_static_string["dual_elementwise", desc]()

    with Trace[TraceLevel.OP, target=StaticString("gpu")](
        kind,
        Trace[TraceLevel.OP]._get_detail_str(description_fn),
        task_id=get_safe_task_id(context),
    ):
        _dual_elementwise_impl_gpu[
            simd_width=simd_width,
            trace_description=kind,
        ](
            func_0,
            func_1,
            shape_0=shape_0,
            shape_1=shape_1,
            ctx=context,
        )


# ===-----------------------------------------------------------------------===#
# stencil
# ===-----------------------------------------------------------------------===#

comptime stencil = _stencil_impl_cpu
"""Computes stencil operation in parallel.

Computes output as a function that processes input stencils, stencils are
computed as a continuous region for each output point that is determined
by map_fn : map_fn(y) -> lower_bound, upper_bound. The boundary conditions
for regions that fail out of the input domain are handled by load_fn.


Parameters:
    shape_types: The element types of the `shape` coordinate.
    input_shape_types: The element types of the `input_shape` coordinate.
    rank: Input and output domain rank.
    stencil_rank: Rank of stencil subdomain slice. Must be 2: the stencil
        covers the spatial axes 1 and 2.
    simd_width: The SIMD vector width to use.
    dtype: The input and output data dtype.
    map_fn: A function that a point in the output domain to the input co-domain.
    map_strides: A function that returns the stride for the dim.
    load_fn: A function that loads a vector of simd_width from input.
    compute_init_fn: A function that initializes vector compute over the stencil.
    compute_fn: A function the process the value computed for each point in the stencil.
    compute_finalize_fn: A function that finalizes the computation of a point in the output domain given a stencil.

Args:
    shape: The shape of the output buffer.
    input_shape: The shape of the input buffer.
    map_fn_closure: Closure mapping output points to input co-domain bounds.
    map_strides_closure: Closure returning the stride for a given dimension.
    load_fn_closure: Closure loading a SIMD vector from input.
    compute_init_fn_closure: Closure initializing the stencil accumulator.
    compute_fn_closure: Closure processing each stencil point.
    compute_finalize_fn_closure: Closure finalizing the output value.
"""

comptime stencil_gpu = _stencil_impl_gpu
"""(Naive implementation) Computes stencil operation in parallel on GPU.

Parameters:
    shape_types: The element types of the `shape` coordinate.
    input_shape_types: The element types of the `input_shape` coordinate.
    rank: Input and output domain rank.
    stencil_rank: Rank of stencil subdomain slice. Must be 2: the stencil
        covers the spatial axes 1 and 2.
    simd_width: The SIMD vector width to use.
    dtype: The input and output data dtype.
    MapFnType: A closure maps a point in the output domain to input co-domain bounds.
    MapStridesType: A closure returns the stride for each dimension.
    LoadFnType: A closure loads a SIMD vector from input.
    ComputeInitFnType: A closure initializes the stencil accumulator.
    ComputeFnType: A closure processes the value computed for each stencil point.
    ComputeFinalizeFnType: A closure finalizes the output value from the stencil result.

Args:
    ctx: The DeviceContext to use for GPU execution.
    shape: The shape of the output buffer.
    input_shape: The shape of the input buffer.
    map_func: Closure mapping output points to input co-domain bounds.
    map_strides_func: Closure returning the stride for a given dimension.
    load_func: Closure loading a SIMD vector from input.
    compute_init_func: Closure initializing the stencil accumulator.
    compute_func: Closure processing each stencil point.
    compute_finalize_func: Closure finalizing the output value.

Raises:
    If the GPU kernel launch fails.
"""
