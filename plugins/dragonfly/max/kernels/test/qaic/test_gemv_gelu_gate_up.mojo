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
# mojo --target-accelerator=qaic:aic100 \
#      -I ~/modular/plugins/dragonfly/max/kernels/src \
#      ~/modular/plugins/dragonfly/max/kernels/test/qaic/test_gemv_gelu_gate_up.mojo
#
# Verifies the folded decode op `gemv_gelu_gate_up` (used by
# `matmul.gelu_gate_up_down_gemv` when M=1): C[N] = prod @ W_down^T where
# prod[k] = gelu(gate_up[k]) * (gate_up[K+k] * scale).
#
# Two references:
#   1. DEVICE (bit-exact): compute `prod` with the standalone `gelu_gate_up_prod`
#      kernel (prod -> DDR), then the UNCHANGED `gemv_kernel` on it. Both this
#      and the folded op reuse `_gelu_gate_up_prod_row`, so the only difference
#      is whether `prod` is staged in VTCM (folded) or DDR (reference) — the
#      gemv reads identical fp16 values either way. This is the primary proof
#      that folding the activation into the A-staging changes nothing.
#   2. HOST (loose tol): host `gelu_op` + split + *scale -> prod, then a scalar
#      fp32-accumulate gemv. Sanity-checks overall correctness incl. gelu; a
#      small tolerance absorbs any host/device tanh ULP difference.
from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.gemv import gemv_gelu_gate_up, gemv_kernel
from builtin_kernels.qaic.elemwise import gelu_op, gelu_gate_up_prod
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from max.gpu.host import DeviceContext
from std.math import abs
from std.sys import exit


comptime LOSS_SCALE_RECIP: Int = 256
comptime GELU_SCALE: Float64 = 1.0 / Float64(LOSS_SCALE_RECIP)


def _host_ref[
    dtype: DType
](
    C: MutPointer[Scalar[dtype], _],
    gate_up: ImmPointer[Scalar[dtype], _],
    W: ImmPointer[Scalar[dtype], _],
    K: Int,
    N: Int,
):
    """Reference: prod[k] = gelu(gate_up[k]) * (gate_up[K+k] * scale) (fp16),
    then C[j] = sum_k prod[k] * W[j*K + k] (fp32 accumulate, like the gemv)."""
    var scale = Scalar[dtype](GELU_SCALE)
    var prod = List(length=K, fill=Scalar[dtype](0))
    for k in range(K):
        var g = gelu_op(gate_up.unsafe_offset(k)[])
        prod[k] = g * (gate_up.unsafe_offset(K + k)[] * scale)
    for j in range(N):
        var acc = Float32(0)
        for k in range(K):
            acc += Float32(prod[k]) * Float32(W.unsafe_offset(j * K + k)[])
        C.unsafe_offset(j)[] = Scalar[dtype](acc)


def check[
    dtype: DType,
    //,
    num_cores: Int,
](K: Int, N: Int, host_tol: Float32) raises -> Bool:
    var gate_up_host = List(length=2 * K, fill=Scalar[dtype](0))
    var W_host = List(length=N * K, fill=Scalar[dtype](0))
    var C_fold = List(length=N, fill=Scalar[dtype](0))
    var C_devref = List(length=N, fill=Scalar[dtype](0))
    var C_host = List(length=N, fill=Scalar[dtype](0))

    var rng = UInt32(0xC0FFEE)

    def next_rand() {mut rng} -> Float32:
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        return Float32(rng & 0xFFFF) / 65536.0 * 2.0 - 1.0

    # gate half: [-3, 3] (exercises gelu across sign); up half: [-2, 2].
    for k in range(K):
        gate_up_host[k] = Scalar[dtype](next_rand() * 3.0)
        gate_up_host[K + k] = Scalar[dtype](next_rand() * 2.0)
    for i in range(N * K):
        W_host[i] = Scalar[dtype](next_rand() * 0.05)

    _host_ref[dtype](
        C_host.unsafe_ptr(),
        gate_up_host.unsafe_ptr(),
        W_host.unsafe_ptr(),
        K,
        N,
    )

    with DeviceContext.qaic() as ctx:
        var gate_up_dev = ctx.enqueue_create_buffer[dtype](2 * K)
        var W_dev = ctx.enqueue_create_buffer[dtype](N * K)
        var C_fold_dev = ctx.enqueue_create_buffer[dtype](N)
        var C_ref_dev = ctx.enqueue_create_buffer[dtype](N)
        var prod_dev = ctx.enqueue_create_buffer[dtype](K)
        ctx.enqueue_copy(gate_up_dev, gate_up_host)
        ctx.enqueue_copy(W_dev, W_host)
        ctx.synchronize()

        # Folded op (prod staged in VTCM, single submit).
        gemv_gelu_gate_up[num_cores=num_cores, gelu_scale=GELU_SCALE](
            C_fold_dev.unsafe_ptr().as_unsafe_any_origin(),
            gate_up_dev.unsafe_ptr().as_unsafe_any_origin(),
            W_dev.unsafe_ptr().as_unsafe_any_origin(),
            K,
            N,
            ctx,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_fold, C_fold_dev)
        ctx.synchronize()

        # Device reference: prod -> DDR, then the UNCHANGED gemv on it.
        gelu_gate_up_prod[num_cores=num_cores, gelu_scale=GELU_SCALE](
            prod_dev.unsafe_ptr().as_unsafe_any_origin(),
            gate_up_dev.unsafe_ptr().as_unsafe_any_origin(),
            1,
            K,
            ctx,
        )
        ctx.synchronize()

        comptime npu_fn = gemv_kernel[dtype=dtype, num_cores=num_cores]
        var compiled = ctx.compile_function[npu_fn]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=num_cores),
            compiled,
            C_ref_dev,
            prod_dev,
            W_dev,
            K,
            N,
        )
        ctx.synchronize()
        ctx.enqueue_copy(C_devref, C_ref_dev)
        ctx.synchronize()

    # Bit-exact: folded op vs (DDR prod + stock gemv).
    var max_bit_diff = Float32(0)
    # Loose: folded op vs host math.
    var max_host_err = Float32(0)
    for j in range(N):
        var d = abs(Float32(C_fold[j]) - Float32(C_devref[j]))
        if d > max_bit_diff:
            max_bit_diff = d
        var h = abs(Float32(C_fold[j]) - Float32(C_host[j]))
        if h > max_host_err:
            max_host_err = h

    var bit_ok = max_bit_diff == Float32(0)
    var host_ok = max_host_err <= host_tol
    print(
        "K=",
        K,
        "N=",
        N,
        "cores=",
        num_cores,
        "| fold-vs-device bitdiff=",
        max_bit_diff,
        "(bit-exact)" if bit_ok else "(MISMATCH)",
        "| fold-vs-host err=",
        max_host_err,
        "->",
        "PASS" if (bit_ok and host_ok) else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = gate_up_host^
    _ = W_host^
    return bit_ok and host_ok


def main() raises:
    var ok = True
    # Small shape for a fast correctness smoke.
    ok = (
        check[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
            K=128, N=128, host_tol=0.05
        )
        and ok
    )
    # Gemma4 tp=4 decode down-projection: K = I_shard = 5376, N = E = 5376.
    ok = (
        check[dtype=DType.float16, num_cores=DRAGONFLY_NUM_CORES](
            K=5376, N=5376, host_tol=0.2
        )
        and ok
    )

    print("")
    print("==== summary ====")
    print("  gemv_gelu_gate_up : ", "PASS" if ok else "FAIL")
    if not ok:
        exit(1)
