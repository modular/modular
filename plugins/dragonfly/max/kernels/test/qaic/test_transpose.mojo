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
# Device tests of Dragonfly's `dragonfly.transpose`: whole tiles, overlapping end tiles,
# dimensions shorter than a tile, and buffers off the vector alignment, with
# guard bands on both sides of the output.
from max.gpu.host import Dim
from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.target import NPU_ALL_THREADS
from std.testing import TestSuite, assert_equal

from builtin_kernels.qaic.transpose import transpose_kernel
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime _GUARD = 256
comptime _MARK = Float16(-7.0)


def _value(i: Int) -> Float16:
    # A hash of the index, so a misplaced element matches only by chance;
    # never negative, so never `_MARK`.
    var x = (UInt32(i) * UInt32(2654435761)) >> 21
    return Float16(Float32(Int(x)) * Float32(0.25))


def _check(
    batch: Int, rows: Int, cols: Int, in_pad: Int = 0, out_pad: Int = _GUARD
) raises:
    """Transposes a `[batch, rows, cols]` input that starts `in_pad` elements
    into its buffer, into an output that starts `out_pad` elements into its
    buffer, and checks every element and both guard bands."""
    var size = batch * rows * cols
    var input = List[Float16](length=in_pad + size, fill=_MARK)
    for i in range(size):
        input[in_pad + i] = _value(i)
    var output = List[Float16](length=out_pad + size + _GUARD, fill=_MARK)

    with DeviceContext.qaic() as ctx:
        var input_dev = ctx.enqueue_create_buffer[DType.float16](len(input))
        var output_dev = ctx.enqueue_create_buffer[DType.float16](len(output))
        ctx.enqueue_copy(input_dev, input.unsafe_ptr())
        ctx.enqueue_copy(output_dev, output.unsafe_ptr())
        ctx.synchronize()
        ctx.enqueue_function(
            ctx.compile_function[transpose_kernel](),
            output_dev.unsafe_ptr()
            .unsafe_offset(out_pad)
            .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
            input_dev.unsafe_ptr()
            .unsafe_offset(in_pad)
            .unsafe_mut_cast[False]()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
            batch,
            rows,
            cols,
            DRAGONFLY_NUM_CORES,
            grid_dim=Dim(DRAGONFLY_NUM_CORES),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        ctx.synchronize()
        # The kernel takes untracked pointers, which don't keep the input
        # buffer alive until the launch is done.
        _ = input_dev^
        ctx.enqueue_copy(output.unsafe_ptr(), output_dev)
        ctx.synchronize()

    var mismatches = 0
    for b in range(batch):
        for r in range(rows):
            for c in range(cols):
                var got = output[out_pad + (b * cols + c) * rows + r]
                if got != _value((b * rows + r) * cols + c):
                    mismatches += 1
    var overruns = 0
    for i in range(out_pad):
        if output[i] != _MARK:
            overruns += 1
    for i in range(out_pad + size, len(output)):
        if output[i] != _MARK:
            overruns += 1
    if mismatches or overruns:
        print(
            "shape",
            batch,
            rows,
            cols,
            "pads",
            in_pad,
            out_pad,
            ":",
            mismatches,
            "mismatches,",
            overruns,
            "overruns",
        )
    assert_equal(mismatches, 0)
    assert_equal(overruns, 0)


def test_whole_tiles() raises:
    # A conv input of 128 channels at 64 x 64, both ways.
    _check(1, 128, 4096)
    _check(1, 4096, 128)


def test_end_tiles_overlap() raises:
    _check(2, 100, 70)
    _check(1, 130, 200)


def test_narrow_columns() raises:
    # The VAE's last conv: 3 channels out.
    _check(1, 4096, 3)
    _check(2, 70, 33)


def test_short_rows() raises:
    # The VAE's first conv: 32 latent channels in.
    _check(1, 32, 4096)
    _check(2, 33, 70)


def test_small_both() raises:
    _check(3, 5, 7)
    _check(1, 1, 1)
    _check(4, 64, 64)


def test_unaligned_buffers() raises:
    _check(1, 128, 256, in_pad=13, out_pad=37)
    _check(2, 33, 70, in_pad=1, out_pad=3)
    _check(1, 4096, 3, in_pad=5, out_pad=1)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
