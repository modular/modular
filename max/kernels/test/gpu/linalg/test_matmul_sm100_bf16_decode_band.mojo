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
"""The bf16 decode-band outlier rows of the SM100 matmul dispatch.

The rows hold the M < 32 swap-AB recipe with weight prefetch for M in
[32, 65) on the per-rank projections of a 3072-wide MLA model at tensor
parallel 4. Each shape runs through `_matmul_gpu` at M on both sides of every
row edge (31/32, 48/49, 64/65), against an fp32 CPU oracle of the bf16 inputs
on one seed, and twice for bit-equal output.
"""

from std.math import ceildiv

from internal_utils import CacheBustingBuffer
from layout import Idx, TileTensor, row_major
from linalg.matmul.gpu import _matmul_gpu
from max.gpu.host import DeviceContext

comptime dtype = DType.bfloat16
comptime MAX_M = 65


def _next(mut state: UInt32) -> Float32:
    state ^= state << 13
    state ^= state >> 17
    state ^= state << 5
    return Float32(Int(state & 0xFFFF)) / 32768.0 - 1.0


def _abs(x: Float32) -> Float32:
    return x if x >= 0 else -x


def check_shape[N: Int, K: Int](ctx: DeviceContext, name: String) raises:
    var a_dev = CacheBustingBuffer[dtype](MAX_M * K, ctx, False)
    var b_dev = CacheBustingBuffer[dtype](N * K, ctx, False)
    var c_dev = CacheBustingBuffer[dtype](MAX_M * N, ctx, False)
    var a_host = ctx.enqueue_create_host_buffer[dtype](MAX_M * K)
    var b_host = ctx.enqueue_create_host_buffer[dtype](N * K)
    var c_first = ctx.enqueue_create_host_buffer[dtype](MAX_M * N)
    var c_again = ctx.enqueue_create_host_buffer[dtype](MAX_M * N)
    ctx.synchronize()
    var a_f = List[Float32](unsafe_uninit_length=MAX_M * K)
    var b_f = List[Float32](unsafe_uninit_length=N * K)
    var want = List[Float32](unsafe_uninit_length=MAX_M * N)

    for seed in range(1, 2):
        var state = UInt32((seed * 2654435761 + N * 31 + K) % 4294967291 + 1)
        for i in range(MAX_M * K):
            var v = _next(state).cast[dtype]()
            a_host[i] = v
            a_f[i] = v.cast[DType.float32]()
        for i in range(N * K):
            var v = _next(state).cast[dtype]()
            b_host[i] = v
            b_f[i] = v.cast[DType.float32]()
        for r in range(MAX_M):
            for n in range(N):
                var acc = Float32(0)
                for k in range(K):
                    acc += a_f[r * K + k] * b_f[n * K + k]
                want[r * N + n] = acc
        ctx.enqueue_copy(a_dev.device_buffer(), a_host)
        ctx.enqueue_copy(b_dev.device_buffer(), b_host)

        for m in [31, 32, 33, 40, 48, 49, 56, 63, 64, 65]:
            for rep in range(2):
                # A sentinel no output can equal, so a launch that writes
                # nothing fails.
                c_dev.device_buffer().enqueue_fill(
                    Scalar[dtype](Float32(-12345))
                )
                _matmul_gpu[use_tensor_core=True, transpose_b=True](
                    TileTensor(c_dev.offset_ptr(0), row_major(m, Idx[N])),
                    TileTensor(a_dev.offset_ptr(0), row_major(m, Idx[K])),
                    TileTensor(b_dev.offset_ptr(0), row_major(Idx[N], Idx[K])),
                    ctx,
                )
                if rep == 0:
                    ctx.enqueue_copy(c_first, c_dev.device_buffer())
                else:
                    ctx.enqueue_copy(c_again, c_dev.device_buffer())
                ctx.synchronize()
            for i in range(m * N):
                var got = c_first[i].cast[DType.float32]()
                var tol = Float32(0.25) + Float32(0.02) * _abs(want[i])
                if not (_abs(got - want[i]) <= tol):
                    raise Error(
                        t"{name} M={m} seed {seed}: c[{i // N}, {i % N}] ="
                        t" {got}, want {want[i]}"
                    )
                if c_first[i] != c_again[i]:
                    raise Error(
                        t"{name} M={m} seed {seed}: two launches differ at {i}"
                    )
    print("PASS", name, "N", N, "K", K)


def main() raises:
    with DeviceContext() as ctx:
        check_shape[2048, 3072](ctx, "linear_gate_dsa")
        check_shape[4096, 3072](ctx, "linear_gate_swa")
        check_shape[1024, 3072](ctx, "q_a")
        check_shape[576, 3072](ctx, "kv_a")
        check_shape[1600, 3072](ctx, "q_a_kv_a")
        check_shape[2048, 1024](ctx, "q_b_dsa")
        check_shape[4096, 1024](ctx, "q_b_swa")
        check_shape[3072, 2048](ctx, "o_proj_dsa")
        check_shape[1536, 3072](ctx, "latent_in")
        check_shape[3072, 1536](ctx, "latent_out")
        check_shape[768, 3072](ctx, "shared_gate_up")
        check_shape[3072, 384](ctx, "shared_down")
