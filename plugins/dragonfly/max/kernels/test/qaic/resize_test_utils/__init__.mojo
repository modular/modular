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
"""Runs Dragonfly's `mo.resize.nearest` kernel on the device and compares it with
the stock kernel on the host."""

from layout import Coord, TileTensor, row_major
from layout.coord import DynamicCoord
from max.gpu.host import Dim
from nn.resize import resize_nearest_neighbor

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import NPU_ALL_THREADS
from std.testing import assert_equal
from std.utils.numerics import inf, neg_inf

from builtin_kernels.qaic.resize import resize_nearest_kernel
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

# Elements past the output that the kernel must leave alone.
comptime _GUARD = 256


@fieldwise_init
struct _RNG(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def check_resize[
    dtype: DType
](in_shape: Coord, scales: Coord, seed: UInt32) raises:
    """Resizes a random input by `scales` on the device, and checks every
    element of the output against the stock kernel's on the host, and the
    guard band after it.

    The kernel launches on as many cores as `mo.resize.nearest` asks for.

    Parameters:
        dtype: The element type.

    Args:
        in_shape: The input's shape.
        scales: The whole scale of each dimension.
        seed: The seed of the input's values.
    """
    comptime rank = type_of(in_shape).rank
    comptime assert (
        type_of(scales).rank == rank
    ), "one scale for each dimension of the input"
    var in_dims = DynamicCoord[.int, rank]()
    var out_dims = DynamicCoord[.int, rank]()
    var input_size = 1
    var output_size = 1
    var num_rows = 1
    comptime for i in range(rank):
        var in_dim = Int(in_shape[i].value())
        var out_dim = in_dim * Int(scales[i].value())
        in_dims.replace_dynamic[i](Scalar[.int](in_dim))
        out_dims.replace_dynamic[i](Scalar[.int](out_dim))
        input_size *= in_dim
        output_size *= out_dim
        comptime if i < rank - 1:
            num_rows *= out_dim

    var input = List[Scalar[dtype]](length=input_size, fill=0)
    # Opposite infinities mark what neither kernel wrote: the input is finite.
    var output = List[Scalar[dtype]](
        length=output_size + _GUARD, fill=inf[dtype]()
    )
    var rng = _RNG(s=seed)
    for i in range(input_size):
        input[i] = Scalar[dtype](rng.next_unit() * Float32(2.0) - Float32(1.0))

    # One core per output row, up to every core, as `ResizeNearest` launches.
    var num_cores = min(DRAGONFLY_NUM_CORES, num_rows)
    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[dtype](input_size)
        var output_dev = ctx.enqueue_create_buffer[dtype](output_size + _GUARD)
        ctx.enqueue_copy(input_dev, input.unsafe_ptr())
        ctx.enqueue_copy(output_dev, output.unsafe_ptr())
        ctx.synchronize()

        comptime kernel = resize_nearest_kernel[dtype, rank]
        var compiled = ctx.compile_function[kernel]()
        ctx.enqueue_function(
            compiled,
            output_dev.unsafe_ptr().unsafe_origin_cast[
                MutUnsafeUntrackedOrigin
            ](),
            input_dev.unsafe_ptr()
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            out_dims,
            in_dims,
            num_cores,
            grid_dim=Dim(num_cores),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        ctx.synchronize()
        # The kernel takes untracked pointers, which don't keep the input
        # buffer alive until the launch is done.
        _ = input_dev^
        ctx.enqueue_copy(output.unsafe_ptr(), output_dev)
        ctx.synchronize()

    # Filled with a value other than the output's, so an element that neither
    # kernel wrote is a mismatch.
    var expected = List[Scalar[dtype]](
        length=output_size, fill=neg_inf[dtype]()
    )
    resize_nearest_neighbor[.Asymmetric, .Floor](
        TileTensor(input.unsafe_ptr(), row_major(in_dims)),
        TileTensor(expected.unsafe_ptr(), row_major(out_dims)),
        DeviceContext.cpu(),
    )

    var mismatches = 0
    for i in range(output_size):
        if output[i] != expected[i]:
            mismatches += 1
    var overruns = 0
    for i in range(output_size, output_size + _GUARD):
        if output[i] != inf[dtype]():
            overruns += 1

    assert_equal(mismatches, 0)
    assert_equal(overruns, 0)
