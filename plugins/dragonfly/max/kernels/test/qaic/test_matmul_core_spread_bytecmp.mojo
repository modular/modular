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
"""Byte-compare of the generic HMX matmul over every core with the same
matmul on one core.

On one core the matmul runs the `get_matmul_params_generic` tiles with the
k-slices in order. Over every core, `matmul_hmx_geometry(num_cores=...)`
narrows the tiles where cores would sit idle (`spread_tiling`) and each core
starts at its own k-slice, summing the per-slice products in k order
(`run_matmul_generic_batch`'s rotation). Neither changes the K tiling or the
fp16 sum order, so both runs must write the same bytes. The shapes are GLM-5.3-Flash
prefill projections that take each path: an M split with rotation, an N
split, rotation alone, the single-m-row narrowing, and an MXFP8 B.

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_matmul_core_spread_bytecmp.mojo.test
"""

from std.math import ceildiv

from max.gpu.host import DeviceBuffer, Dim

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import NPU_ALL_THREADS

from builtin_kernels.qaic.matmul.device_adapter import (
    matmul_hmx_body,
    matmul_hmx_geometry,
)
from builtin_kernels.qaic.matmul.epilogue import matmul_no_epilogue
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime U8P = Pointer[UInt8, MutUnsafeAnyOrigin]
comptime _MXFP8_CHUNK_BYTES = 4224
comptime _MXFP8_SCALE_BYTES = 128


@inline(.never)
def _body[
    mx: Bool, num_cores: Int
](c: U8P, a: U8P, w: U8P, M: Int, K: Int, N: Int):
    var g = matmul_hmx_geometry[.float16, mx](M, K, N, num_cores)
    matmul_hmx_body[.float16, num_cores, True, b_mxfp8=mx](
        c,
        a,
        w,
        Int32(M),
        Int32(K),
        Int32(N),
        g.M_pad,
        g.K_pad,
        g.N_pad,
        g.MC,
        g.KC,
        g.NC,
        matmul_no_epilogue,
    )


def _next(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _operand(
    ctx: DeviceContext, bytes: Int, mut rng: UInt32, mx_k: Int
) raises -> DeviceBuffer[.uint8]:
    """Random fp16 values in [-1, 1), or, when `mx_k > 0`, an MXFP8 grid with
    unit-range scales and random codes."""
    var host = ctx.enqueue_create_host_buffer[.uint8](bytes)
    ctx.synchronize()
    if mx_k > 0:
        for i in range(bytes):
            var r = _next(rng)
            if i % _MXFP8_CHUNK_BYTES < _MXFP8_SCALE_BYTES:
                host[i] = UInt8(120)
            else:
                host[i] = UInt8(Int(r % 0x7E)) | UInt8(Int(r >> 31) << 7)
    else:
        var h16 = host.unsafe_ptr().unsafe_bitcast[Float16]()
        for i in range(bytes // 2):
            var u = Float32(Int(_next(rng) & 0xFFFF)) / Float32(65536.0)
            h16.unsafe_offset(i)[] = ((u - 0.5) * 2.0).cast[.float16]()
    var dev = ctx.enqueue_create_buffer[.uint8](bytes)
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev^


def _case[mx: Bool](ctx: DeviceContext, M: Int, K: Int, N: Int) raises -> Bool:
    var rng: UInt32 = 0x9E3779B9 + UInt32(M * 31 + K * 7 + N)
    var w_bytes = N * K * 2
    comptime if mx:
        w_bytes = ceildiv(N, 32) * ceildiv(K, 128) * _MXFP8_CHUNK_BYTES
    var a = _operand(ctx, M * K * 2, rng, 0)
    var w = _operand(ctx, w_bytes, rng, K if mx else 0)
    var c_one = ctx.enqueue_create_buffer[.uint8](M * N * 2)
    var c_all = ctx.enqueue_create_buffer[.uint8](M * N * 2)
    var a8 = a.unsafe_ptr().as_unsafe_any_origin()
    var w8 = w.unsafe_ptr().as_unsafe_any_origin()
    var c1 = c_one.unsafe_ptr().as_unsafe_any_origin()
    var cn = c_all.unsafe_ptr().as_unsafe_any_origin()

    @__allow_legacy_any_origin_fields
    def one() {var c1, var a8, var w8, var M, var K, var N}:
        _body[mx, 1](c1, a8, w8, M, K, N)

    @__allow_legacy_any_origin_fields
    def spread() {var cn, var a8, var w8, var M, var K, var N}:
        _body[mx, DRAGONFLY_NUM_CORES](cn, a8, w8, M, K, N)

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(one)](),
        one,
        grid_dim=Dim(1),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.enqueue_closure(
        ctx.compile_closure[type_of(spread)](),
        spread,
        grid_dim=Dim(DRAGONFLY_NUM_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    var h1 = ctx.enqueue_create_host_buffer[.uint8](M * N * 2)
    var hn = ctx.enqueue_create_host_buffer[.uint8](M * N * 2)
    ctx.enqueue_copy(h1, c_one)
    ctx.enqueue_copy(hn, c_all)
    ctx.synchronize()
    var bad = 0
    for i in range(M * N * 2):
        if h1[i] != hn[i]:
            bad += 1
    var g = matmul_hmx_geometry[.float16, mx](M, K, N, DRAGONFLY_NUM_CORES)
    print(
        "PASS" if bad == 0 else "FAIL",
        "M",
        M,
        "K",
        K,
        "N",
        N,
        "mxfp8" if mx else "fp16",
        "MC/KC/NC",
        g.MC,
        g.KC,
        g.NC,
        "differing bytes",
        bad,
    )
    _ = a^
    _ = w^
    _ = c_one^
    _ = c_all^
    return bad == 0


def main() raises:
    with DeviceContext.qaic() as ctx:
        var ok = True
        ok = _case[False](ctx, 2500, 4096, 128) and ok
        ok = _case[False](ctx, 128, 4096, 128) and ok
        ok = _case[False](ctx, 128, 4096, 1024) and ok
        ok = _case[False](ctx, 128, 1024, 4096) and ok
        ok = _case[True](ctx, 2500, 4096, 512) and ok
        if not ok:
            raise Error("the matmul over every core differs from one core")
        print("All core-spread byte-compare cases passed.")
