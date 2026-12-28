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
"""Device correctness for `matmul.mxfp8.grouped` (`matmul_mxfp8_grouped`), the
block-diagonal MXFP8 projection: group `g`'s output columns are its own input
columns times its own rows of one fixed MXFP8 grid.

Reference: a CPU matmul of each group's raw fp16 weights, tolerance `K *
0.01` as in `test_matmul_mxfp8.mojo`, and a relative RMS error. A negative
control checks that each group's output is far from its neighbour's. Cases, smallest
first: two small groups at one row, the one-group-per-SoC TP8 shape (1024 x
4096) at one row and at prime prefill rows 37 and 263, and the TP1 decode
shape (8 groups of 1024 x 4096, one row).

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_matmul_mxfp8_grouped.mojo.test
"""

from std.math import ceildiv
from layout import TileTensor, row_major
from linalg.matmul import matmul as max_matmul

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.matmul.mxfp8_grouped import matmul_mxfp8_grouped
from builtin_kernels.qaic.mxfp8 import (
    compress_fp16_d32_weights_tensor_to_mxfp8,
    get_compressed_tensor_size,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


# MXFP8 quantization of the weights against the raw fp16 reference: a few
# percent of the output's RMS; two unrelated outputs differ by about 1.4.
comptime _REL_RMS = 0.1


def _rand_fp16(mut rng: UInt32) -> Float16:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return Float16(Float64(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0) * 0.5


def _case[M: Int, K: Int, R: Int, G: Int](label: String) raises:
    comptime N = G * R
    comptime N_D32 = ceildiv(N, 32)
    comptime K_D32 = K * 32
    comptime num_scales_per_k_d32 = 32 * ceildiv(K, 32)
    comptime grid_bytes = get_compressed_tensor_size(1, N, K)
    var tol = Float64(K) * 0.01

    var A = List(length=M * G * K, fill=Float16(0))
    var B = List(length=N * K, fill=Float16(0))
    var A_g = List(length=M * K, fill=Float16(0))
    var C_g = List(length=M * R, fill=Float16(0))
    var C_dev = List(length=M * N, fill=Float16(0))
    var rng = UInt32(0x5EED_0A0A)
    for i in range(M * G * K):
        A[i] = _rand_fp16(rng)
    for i in range(N * K):
        B[i] = Float16(Float64(_rand_fp16(rng)) * 0.1)

    # The fixed grid: the [N, K] tensor in the crouton ("D32 weights") order,
    # compressed fiber by fiber (`test_matmul_mxfp8.mojo`'s packing).
    var crouton = List(length=N_D32 * K_D32, fill=Float16(0))
    for f in range(N_D32):
        for v in range(K_D32):
            var row = (v % 64) // 2
            var k = 2 * (v // 64) + v % 2
            var n = f * 32 + row
            crouton[f * K_D32 + v] = B[n * K + k] if n < N else Float16(0)
    var grid = List(length=grid_bytes, fill=UInt8(0))
    compress_fp16_d32_weights_tensor_to_mxfp8[
        1, N_D32, K_D32, num_scales_per_k_d32
    ](grid.unsafe_ptr(), crouton.unsafe_ptr())

    with DeviceContext.qaic() as ctx:
        var a_d = ctx.enqueue_create_buffer[.float16](M * G * K)
        var b_d = ctx.enqueue_create_buffer[.uint8](grid_bytes)
        var c_d = ctx.enqueue_create_buffer[.float16](M * N)
        ctx.enqueue_copy(a_d, A)
        ctx.enqueue_copy(b_d, grid)
        ctx.synchronize()
        matmul_mxfp8_grouped[DRAGONFLY_NUM_CORES](
            c_d.unsafe_ptr().as_unsafe_any_origin(),
            a_d.unsafe_ptr().as_unsafe_any_origin(),
            b_d.unsafe_ptr().as_unsafe_any_origin(),
            M,
            K,
            R,
            G,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_dev, c_d)
        ctx.synchronize()
        _ = a_d^
        _ = b_d^
        _ = c_d^

    var max_abs: Float64 = 0.0
    var err_sq: Float64 = 0.0
    var ref_sq: Float64 = 0.0
    var control_sq: Float64 = 0.0
    for g in range(G):
        for m in range(M):
            for k in range(K):
                A_g[m * K + k] = A[m * G * K + g * K + k]
        max_matmul[transpose_b=True](
            TileTensor(C_g, row_major(M, R)),
            TileTensor(A_g, row_major(M, K)),
            TileTensor(
                B.unsafe_ptr().unsafe_offset(g * R * K), row_major(R, K)
            ),
        )
        for m in range(M):
            for r in range(R):
                var d = abs(
                    Float64(C_dev[m * N + g * R + r]) - Float64(C_g[m * R + r])
                )
                if d > max_abs:
                    max_abs = d
                err_sq += d * d
                ref_sq += Float64(C_g[m * R + r]) ** 2
                # Negative control: the neighbouring group's output.
                var other = (g + 1) % G
                var dc = Float64(C_dev[m * N + other * R + r]) - Float64(
                    C_g[m * R + r]
                )
                control_sq += dc * dc
    var rel_rms = (err_sq / ref_sq) ** 0.5
    var control = (control_sq / ref_sq) ** 0.5
    print(
        label,
        "M=",
        M,
        " K=",
        K,
        " R=",
        R,
        " G=",
        G,
        " max_abs=",
        max_abs,
        " tol=",
        tol,
        " rel_rms=",
        rel_rms,
        " control_rel_rms=",
        control,
    )
    if max_abs > tol or rel_rms > _REL_RMS:
        raise Error(label + ": grouped mxfp8 matmul diverges from reference")
    if G > 1 and control <= 4 * _REL_RMS:
        raise Error(label + ": the check cannot tell the groups apart")

    # This list's last use is an async copy; keep it alive past the sync.
    _ = grid^


def main() raises:
    _case[1, 256, 64, 2]("small_two_groups")
    _case[1, 4096, 1024, 1]("tp8_decode")
    _case[37, 4096, 1024, 1]("tp8_prefill_37")
    _case[263, 4096, 1024, 1]("tp8_prefill_263")
    _case[1, 4096, 1024, 8]("tp1_decode")
    print("matmul mxfp8 grouped: PASS")
