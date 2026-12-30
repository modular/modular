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
"""Runs the fp32 matmul body split over fewer cores than the launch runs.

`mo.matmul` splits over every core, so the graph tests reach neither a split
over fewer cores nor a core left without a slice. A closure launch runs every
core whatever its grid, so the test sets the body's `num_cores` instead: 3
cores get uneven slices of `b`, each too big for one VTCM chunk, and the
other cores must write nothing.
"""

from std.math import isnan, nan
from std.testing import TestSuite

from max.gpu.host import Dim

from qaic_max import DeviceContext  # extends DeviceContext with qaic()

from builtin_kernels.qaic.matmul.epilogue import (
    EpilogueStore,
    matmul_no_epilogue,
)
from builtin_kernels.qaic.matmul.matmul_f32 import matmul_f32_device
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.target import NPU_ALL_THREADS

# fp32 sums of K products in another order than the reference's.
comptime rel_tol: Float64 = 1e-5


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _uniform(mut rng: UInt32) -> Float32:
    """Returns a value in `[-0.5, 0.5)`."""
    return Float32(Int(_next_rand(rng) & 0xFFFF)) / 65536.0 - 0.5


def _check_split[split_cores: Int](m: Int, k: Int, n: Int) raises:
    """Runs the body split over `split_cores` cores on a full launch and checks
    every output against a float64 host reference."""
    var rng: UInt32 = UInt32(0x9E3779B9) ^ UInt32(m * 131 + n)
    var a_host = List[Float32](length=m * k, fill=0)
    var b_host = List[Float32](length=n * k, fill=0)
    for i in range(m * k):
        a_host[i] = _uniform(rng)
    for i in range(n * k):
        b_host[i] = _uniform(rng)

    var want = List[Float64](length=m * n, fill=0)
    var peak: Float64 = 0
    for r in range(m):
        for j in range(n):
            var acc: Float64 = 0
            for i in range(k):
                acc += Float64(a_host[r * k + i]) * Float64(b_host[j * k + i])
            want[r * n + j] = acc
            peak = max(peak, abs(acc))
    # An output the kernel never writes stays NaN and fails the check. The
    # extra row is a guard, which must stay NaN.
    var got = List[Float32](length=(m + 1) * n, fill=nan[DType.float32]())

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float32](m * k)
        var b_d = ctx.enqueue_create_buffer[.float32](n * k)
        var c_d = ctx.enqueue_create_buffer[.float32]((m + 1) * n)
        ctx.enqueue_copy(a_d, a_host)
        ctx.enqueue_copy(b_d, b_host)
        ctx.enqueue_copy(c_d, got)
        ctx.synchronize()

        # The buffers are kept to the end of the block, after the last
        # synchronize.
        var a_p = (
            a_d.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var b_p = (
            b_d.unsafe_ptr()
            .as_imm()
            .unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()
        )
        var c_p = c_d.unsafe_ptr().unsafe_origin_cast[
            MutUnsafeUntrackedOrigin
        ]()

        def kern() {var a_p, var b_p, var c_p, var m, var k, var n}:
            matmul_f32_device[split_cores](
                EpilogueStore(c_p, m, n, matmul_no_epilogue),
                a_p,
                b_p,
                m,
                k,
                n,
            )

        var compiled = ctx.compile_closure[type_of(kern)]()
        ctx.enqueue_closure(
            compiled,
            kern,
            grid_dim=Dim(DRAGONFLY_NUM_CORES),
            block_dim=Dim(NPU_ALL_THREADS),
        )
        ctx.synchronize()
        ctx.enqueue_copy(got, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^

    # `not (x <= tol)` also rejects a NaN, which every comparison fails.
    var tol = rel_tol * peak
    for i in range(m * n):
        var err = abs(Float64(got[i]) - want[i])
        if not (err <= tol):
            raise Error(
                split_cores,
                " cores: element ",
                i,
                " got ",
                got[i],
                " want ",
                want[i],
            )
    for i in range(m * n, (m + 1) * n):
        if not isnan(got[i]):
            raise Error(split_cores, " cores: wrote past the output at ", i)


def test_three_cores_uneven_chunked() raises:
    # Each core's slice holds at least as many rows of `b` as fill VTCM, so it
    # needs two chunks on any device; the extra row makes the slices uneven.
    comptime k = 16384
    comptime rows_per_vtcm = DRAGONFLY_VTCM_BYTES // (k * 4)
    _check_split[3](4, k, 3 * rows_per_vtcm + 1)


def test_one_core() raises:
    _check_split[1](5, 256, 40)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
