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
"""`foreach` and the SIMD width and tile shape it and generated kernels use."""

from max.algorithm.functional import elementwise
from max.gpu.host import DeviceContext
from max.gpu.host.info import is_gpu as _is_gpu
from std.sys import align_of, simd_width_of, size_of
from std.sys.info import CompilationTarget
from std.utils import IndexList

from layout import Coord, CoordLike

from .tensor_arg_traits import Output, Storable, Tensor, TileTensorable


@doc_hidden
def get_kernel_simd_width[dtype: DType, target: CompilationTarget]() -> Int:
    """Get the simd width used in lambda functions.

    For non-simd arch like GPU, this is the width in terms of number of elements
    used per load/store instruction.
    """

    comptime if target.is_gpu():
        # We hardcode simd width to 16B for Nvidia GPUs but >= sm_100
        # arch support 32B load/store to global memory, see KERN-2037.
        comptime if (
            target.is_nvidia_gpu["sm_100a"]()
            or target.is_nvidia_gpu["sm_107a"]()
        ):
            return 32 // size_of[dtype]()

        return simd_width_of[dtype, target=target]()

    return simd_width_of[dtype, target=target]()


@doc_hidden
def get_kernel_tile_shape[dtype: DType, target: StaticString]() -> IndexList[2]:
    """Get the 2D tile shape used by tile-programming-model fusion kernels.

    The tile analog of `get_kernel_simd_width`: returns the `(rows, cols)` of
    the register / on-chip tile a tile-based kernel (e.g. `Add.elementwise` on a
    `TileTensor`) operates on for `target`. It is returned as an `IndexList[2]`
    so a driver can splat it into e.g. `row_major[s[0], s[1]]()`.

    Currently hardcoded for CPU/GPU; support for additional target devices will
    be added in a future update.
    """
    comptime if _is_gpu[target]():
        return IndexList[2](16, 16)

    return IndexList[2](8, 8)


def foreach[
    Z: Output & Tensor,
    ctx_target: CompilationTarget,
    FuncType: ImplicitlyCopyable
    & RegisterPassable
    & (def[width: Int](Coord) -> SIMD[Z.dtype, width]),
    //,
    *,
    simd_width: Int = get_kernel_simd_width[Z.dtype, ctx_target](),
    _trace_name: StaticString = "mogg.for_each",
](var func: FuncType, z: Z, ctx: DeviceContext[ctx_target]) raises:
    """Apply a `RegisterPassable` body to each element of a tensor-trait output.

    A dense output stores through its `TileTensor` projection. A fused output
    stores through `Storable.store`, which runs the fused consumer epilogue.

    Constraints:
        `Z` conforms to `TileTensorable`, or to `Storable`, `Deinitable`,
        `ImplicitlyCopyable` and `RegisterPassable`. A fused output runs only
        on the CPU, because its host proxy cannot store on a device.

    Parameters:
        Z: The type of the output tensor argument.
        ctx_target: The compilation target of `ctx` (inferred).
        FuncType: The type of the per-element body closure.
        simd_width: The SIMD width for the target (usually leave this as its default value).
        _trace_name: Name of the executed operation displayed in the trace_description.

    Args:
        func: The function to apply to each element of the output.
        z: The output tensor argument which receives the return values from `func`.
        ctx: The call context (forward this from the custom operation).
    """
    comptime if conforms_to(Z, TileTensorable):
        var zt = z.to_tile_tensor()

        def wrapper[
            width: Int, alignment: Int = 1
        ](idx: Coord) {var func^, var zt}:
            zt.store[
                width=width,
                alignment=min(Z.alignment, alignment * align_of[Z.dtype]()),
            ](idx, rebind[SIMD[zt.dtype, width]](func[width](idx)))

        elementwise[simd_width=simd_width, _trace_description=_trace_name](
            wrapper, z.shape(), ctx
        )
    else:
        comptime assert ctx_target.is_cpu(), (
            "foreach: a fused output that is not TileTensorable runs only on"
            " the CPU"
        )
        comptime assert conforms_to(
            Z, Storable & Deinitable & ImplicitlyCopyable & RegisterPassable
        )

        def fused_wrapper[
            width: Int, alignment: Int = 1
        ](idx: Coord) {var func^, var z}:
            z.store[width=width, element_alignment=alignment](
                idx, func[width](idx)
            )

        elementwise[simd_width=simd_width, _trace_description=_trace_name](
            fused_wrapper, z.shape(), ctx
        )


def _shape_types_compatible[
    x_types: TypeList[Trait=CoordLike, ...],
    y_types: TypeList[Trait=CoordLike, ...],
    rank: Int,
]() -> Bool:
    comptime for i in range(rank):
        comptime if x_types[i].is_static_value and y_types[i].is_static_value:
            comptime if x_types[i].static_value != y_types[i].static_value:
                return False
    return True
