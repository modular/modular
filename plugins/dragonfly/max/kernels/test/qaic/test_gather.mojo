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
# Device tests of `gather_slices`, the device body of the declarative
# `mo.gather`, launched on as many cores as that op asks for.
from extensibility import Loadable, Storable, Tensor
from layout.coord import Coord, CoordLike, DynamicCoord
from max.gpu.host import DeviceContext
from std.sys import exit
from std.utils import IndexList

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gather import gather_slices
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


@fieldwise_init
struct _RowMajor[elem_dtype: DType, buf_rank: Int](
    ImplicitlyCopyable, Loadable, RegisterPassable, Storable, Tensor
):
    """A row-major device buffer that `gather_slices` loads from and stores to
    as it does a fused operand."""

    comptime dtype: DType = Self.elem_dtype
    comptime rank: Int = Self.buf_rank
    comptime _shape_types = TypeList.Splat[
        Trait=CoordLike, Self.buf_rank, Scalar[.int]
    ]()
    comptime __shape_types = Self._shape_types.values

    var ptr: Pointer[Scalar[Self.elem_dtype], MutUnsafeUntrackedOrigin]
    var dims: DynamicCoord[.int, Self.buf_rank]

    def shape(self) -> Coord[*Self._shape_types]:
        return self.dims

    def _offset(self, idx: Coord) -> Int:
        var offset = 0
        comptime for i in range(Self.buf_rank):
            offset = offset * Int(self.dims[i].value()) + Int(idx[i].value())
        return offset

    def load[
        width: Int, element_alignment: Int = 1
    ](self, idx: Coord) -> SIMD[Self.dtype, width]:
        return self.ptr.unsafe_load[width=width](self._offset(idx))

    def store[
        width: Int, element_alignment: Int = 1
    ](self, idx: Coord, value: SIMD[Self.dtype, width]):
        self.ptr.unsafe_store[width=width](self._offset(idx), value)


@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def gather_kernel[
    dtype: DType,
    index_dtype: DType,
    axis: Int,
    in_rank: Int,
    indices_rank: Int,
](
    output: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    input: Pointer[Scalar[dtype], MutUnsafeUntrackedOrigin],
    indices: Pointer[Scalar[index_dtype], MutUnsafeUntrackedOrigin],
    out_shape: DynamicCoord[.int, in_rank + indices_rank - 1],
    in_shape: DynamicCoord[.int, in_rank],
    indices_shape: DynamicCoord[.int, indices_rank],
    num_cores: Int,
):
    gather_slices[axis](
        _RowMajor[dtype, in_rank + indices_rank - 1](output, out_shape),
        _RowMajor[dtype, in_rank](input, in_shape),
        _RowMajor[index_dtype, indices_rank](indices, indices_shape),
        num_cores,
    )


def check[
    dtype: DType,
    index_dtype: DType,
    axis: Int,
    in_rank: Int,
    indices_rank: Int,
](
    in_shape: IndexList[in_rank, element_type=.int],
    indices_shape: IndexList[indices_rank, element_type=.int],
    indices: List[Scalar[index_dtype]],
    seed: UInt32,
) raises -> Bool:
    """Gathers `indices` along `axis` of a random input on the device, and
    checks every element of the output."""
    comptime out_rank = in_rank + indices_rank - 1
    var out_shape = IndexList[out_rank, element_type=.int]()
    comptime for k in range(out_rank):
        comptime if k < axis:
            out_shape[k] = in_shape[k]
        elif k < axis + indices_rank:
            out_shape[k] = indices_shape[k - axis]
        else:
            out_shape[k] = in_shape[k - indices_rank + 1]
    var num_indices = indices_shape.flattened_length()
    var input_size = in_shape.flattened_length()
    var output_size = out_shape.flattened_length()
    var input = List(length=input_size, fill=Scalar[dtype](0))
    # The input is in [-1, 1), so an element no core wrote keeps a value no
    # slice holds.
    var output = List(length=output_size, fill=Scalar[dtype](-7.0))

    var rng = Rng(s=seed)
    for i in range(input_size):
        input[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))

    # One core per gathered slice, up to every core, as `GatherOp` launches.
    var outer = 1
    comptime for k in range(axis):
        outer *= in_shape[k]
    var num_cores = min(DRAGONFLY_NUM_CORES, max(1, outer * num_indices))
    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[dtype](input_size)
        var output_dev = ctx.enqueue_create_buffer[dtype](output_size)
        var indices_dev = ctx.enqueue_create_buffer[index_dtype](num_indices)
        ctx.enqueue_copy(input_dev, input)
        ctx.enqueue_copy(output_dev, output)
        ctx.enqueue_copy(indices_dev, indices)
        ctx.synchronize()

        comptime func = gather_kernel[
            dtype, index_dtype, axis, in_rank, indices_rank
        ]
        var compiled = ctx.compile_function[func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            output_dev.unsafe_ptr().as_unsafe_any_origin(),
            input_dev.unsafe_ptr().as_unsafe_any_origin(),
            indices_dev.unsafe_ptr().as_unsafe_any_origin(),
            Coord(out_shape),
            Coord(in_shape),
            Coord(indices_shape),
            num_cores,
        )
        ctx.synchronize()
        ctx.enqueue_copy(output, output_dev)
        ctx.synchronize()

    var mismatches = 0
    for dst in range(output_size):
        var rest = dst
        var out_coord = IndexList[out_rank, element_type=.int]()
        comptime for n in range(out_rank):
            comptime k = out_rank - 1 - n
            out_coord[k] = rest % out_shape[k]
            rest //= out_shape[k]
        var j = 0
        comptime for k in range(indices_rank):
            j = j * indices_shape[k] + out_coord[axis + k]
        var index = Int(indices[j])
        if index < 0:
            index += in_shape[axis]
        var src = 0
        comptime for k in range(in_rank):
            comptime if k < axis:
                src = src * in_shape[k] + out_coord[k]
            elif k == axis:
                src = src * in_shape[k] + index
            else:
                src = src * in_shape[k] + out_coord[k + indices_rank - 1]
        if output[dst] != input[src]:
            mismatches += 1

    print("  cores=", num_cores, " mismatches=", mismatches)
    return mismatches == 0


def test_token_embedding() raises -> Bool:
    """GPT-2's token embedding: int64 token ids, one of them negative."""
    print("== test_token_embedding: [1000, 768] fp16, int64 axis 0 ==")
    var ok = check[.float16, .int64, axis=0](
        IndexList[2, element_type=.int](1000, 768),
        IndexList[1, element_type=.int](7),
        [5, 0, 999, -1, 42, 5, 17],
        UInt32(0x6A7E0001),
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_position_embedding() raises -> Bool:
    """GPT-2's position embedding and last-token gather: uint32 indices."""
    print("== test_position_embedding: [64, 768] fp16, uint32 axis 0 ==")
    var ok = check[.float16, .uint32, axis=0](
        IndexList[2, element_type=.int](64, 768),
        IndexList[1, element_type=.int](5),
        [0, 1, 2, 63, 30],
        UInt32(0x6A7E0002),
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_middle_axis() raises -> Bool:
    """A middle axis, with [2, 4] indices and slices of 100 elements, which are
    not whole vectors."""
    print("== test_middle_axis: [3, 10, 100] fp16, int32 [2, 4] axis 1 ==")
    var ok = check[.float16, .int32, axis=1](
        IndexList[3, element_type=.int](3, 10, 100),
        IndexList[2, element_type=.int](2, 4),
        [9, 0, 3, -4, 1, 1, 2, 8],
        UInt32(0x6A7E0003),
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_last_axis() raises -> Bool:
    """The last axis, where each slice is one element."""
    print("== test_last_axis: [4, 50] fp32, int64 axis 1 ==")
    var ok = check[.float32, .int64, axis=1](
        IndexList[2, element_type=.int](4, 50),
        IndexList[1, element_type=.int](6),
        [49, 0, 7, 7, 25, 1],
        UInt32(0x6A7E0004),
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_inner_rows() raises -> Bool:
    """The first axis of a rank-4 input, so each slice is several rows of the
    last dimension, each 70 elements long."""
    print("== test_inner_rows: [6, 3, 5, 70] fp16, int64 [2, 2] axis 0 ==")
    var ok = check[.float16, .int64, axis=0](
        IndexList[4, element_type=.int](6, 3, 5, 70),
        IndexList[2, element_type=.int](2, 2),
        [5, -6, 2, 2],
        UInt32(0x6A7E0005),
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def test_scalar_index() raises -> Bool:
    """A rank-0 index, which drops the gathered axis from the output."""
    print("== test_scalar_index: [5, 64] fp16, int64 scalar axis 0 ==")
    var ok = check[.float16, .int64, axis=0](
        IndexList[2, element_type=.int](5, 64),
        IndexList[0, element_type=.int](),
        [-2],
        UInt32(0x6A7E0006),
    )
    print("  ->", "PASS" if ok else "FAIL")
    return ok


def main() raises:
    var t_token = test_token_embedding()
    var t_position = test_position_embedding()
    var t_middle = test_middle_axis()
    var t_last = test_last_axis()
    var t_rows = test_inner_rows()
    var t_scalar = test_scalar_index()

    print("")
    print("==== summary ====")
    print("  token_embedding    :", "PASS" if t_token else "FAIL")
    print("  position_embedding :", "PASS" if t_position else "FAIL")
    print("  middle_axis        :", "PASS" if t_middle else "FAIL")
    print("  last_axis          :", "PASS" if t_last else "FAIL")
    print("  inner_rows         :", "PASS" if t_rows else "FAIL")
    print("  scalar_index       :", "PASS" if t_scalar else "FAIL")

    if not (
        t_token and t_position and t_middle and t_last and t_rows and t_scalar
    ):
        exit(1)
