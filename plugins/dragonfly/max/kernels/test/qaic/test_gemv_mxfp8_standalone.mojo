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
"""`gemv_mxfp8_kernel` with `standalone` against the kernel without it.

`standalone` only reorders the launch's first transfers and adds a code
prefetch, so every output must be bit-identical to the stage form, whose
values `test_matmul_mxfp8` checks against a host reference. Each standalone
launch writes over a poisoned output and runs three times, so a skipped tile
or a stale window shows. Shapes: one tile (15 idle cores), fewer tiles than
cores times threads, a ragged N with a K that does not fill its last chunk,
several tiles per thread, and the DeepSeek-V4.1-Flash `wq_a` projection.
"""

from std.math import ceildiv
from std.testing import TestSuite, assert_equal
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv_mxfp8 import gemv_mxfp8_kernel
from builtin_kernels.qaic.mxfp8 import MXFP8_NUM_BYTES_PER_CHUNK
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime CHUNK_BYTES = Int(MXFP8_NUM_BYTES_PER_CHUNK)
comptime REPEATS = 3


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _check[N: Int, K: Int](seed: UInt32) raises:
    comptime GRID_BYTES = ceildiv(N, 32) * ceildiv(K, 128) * CHUNK_BYTES
    var rng = seed
    var grid = List(length=GRID_BYTES, fill=UInt8(0))
    for i in range(GRID_BYTES):
        var r = _next_rand(rng)
        if i % CHUNK_BYTES < 128:
            grid[i] = UInt8(112 + Int(r % 10))
        else:
            # Any E4M3 code but the two NaN encodings.
            var code = UInt8(r & 0xFF)
            if (code & 0x7F) == 0x7F:
                code ^= 1
            grid[i] = code
    var a_host = List(length=K, fill=Float16(0))
    for k in range(K):
        var r = _next_rand(rng)
        a_host[k] = Float16((Float32(Int(r % 2001)) - 1000.0) / 2000.0)
    var poison = List(length=N, fill=Float16.max)
    var want = List(length=N, fill=Float16(0))
    var got = List(length=N, fill=Float16(0))

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](K)
        var b_d = ctx.enqueue_create_buffer[.uint8](GRID_BYTES)
        var c_d = ctx.enqueue_create_buffer[.float16](N)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
            ctx.compile_function[gemv_mxfp8_kernel[DRAGONFLY_NUM_CORES]](),
            c_d.unsafe_ptr().as_unsafe_any_origin(),
            a_d.unsafe_ptr().as_unsafe_any_origin(),
            b_d.unsafe_ptr().as_unsafe_any_origin(),
            K,
            N,
        )
        ctx.enqueue_copy(want, c_d)
        ctx.synchronize()
        var standalone = ctx.compile_function[
            gemv_mxfp8_kernel[DRAGONFLY_NUM_CORES, standalone=True]
        ]()
        for _ in range(REPEATS):
            ctx.enqueue_copy(c_d, poison)
            ctx.enqueue_function(
                NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
                standalone,
                c_d.unsafe_ptr().as_unsafe_any_origin(),
                a_d.unsafe_ptr().as_unsafe_any_origin(),
                b_d.unsafe_ptr().as_unsafe_any_origin(),
                K,
                N,
            )
            ctx.enqueue_copy(got, c_d)
            ctx.synchronize()
            var differing = 0
            for n in range(N):
                if got[n].to_bits() != want[n].to_bits():
                    differing += 1
            assert_equal(differing, 0, "standalone GEMV output differs")

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = grid^
    _ = a_host^
    _ = poison^


def test_one_tile() raises:
    _check[32, 1024](0x5A0001)


def test_fewer_tiles_than_workers() raises:
    _check[512, 5120](0x5A0002)


def test_ragged_n_partial_chunk() raises:
    _check[1000, 2000](0x5A0003)


def test_several_tiles_per_thread() raises:
    _check[5120, 1024](0x5A0004)


def test_dsv41_wq_a() raises:
    _check[1280, 5120](0x5A0005)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
