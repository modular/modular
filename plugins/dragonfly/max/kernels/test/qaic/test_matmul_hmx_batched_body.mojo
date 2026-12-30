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
"""Device check of `matmul_hmx_batched_body`, the multi-batch HMX matmul stage
the whole-layer prefill composites call for the absorbed MLA products.

Each case runs the body in ONE launch over `batches` strided slices of one
weight buffer (the layout `kv_b_proj` gives the absorbed products: a per-batch
stride larger than the slice) and the host `matmul` launcher once per batch,
the path the body replaces, and requires the two outputs to be bit-identical.
The host launcher is itself checked against a CPU reference by
`test_matmul_hmx.mojo` and `test_matmul_mxfp8.mojo`.

Cases cover both B layouts, a ragged token count (M=100 pads inside one tile),
shapes that prepack B (M=8192 gives 16 m-tiles, so the batches share
`b_scratch` behind the inter-batch barrier) and shapes that do not.

Run with:
  ./bazelw test --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/test/qaic:test_matmul_hmx_batched_body.mojo.test
"""

from max.gpu.host import DeviceBuffer, Dim

from qaic_max import DeviceContext  # extend DeviceContext

from qaic_max.target import NPU_ALL_THREADS

from builtin_kernels.qaic.matmul.adapter import matmul
from builtin_kernels.qaic.matmul.device_adapter import (
    matmul_hmx_batched_body,
    matmul_scratch_sizes,
)
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


def _fill(
    ctx: DeviceContext, count: Int, mut rng: UInt32, amp: Float32
) raises -> DeviceBuffer[.float16]:
    var host = ctx.enqueue_create_host_buffer[.float16](count)
    ctx.synchronize()
    for i in range(count):
        rng ^= rng << 13
        rng ^= rng >> 17
        rng ^= rng << 5
        var u = Float32(Int(rng & 0xFFFF)) / Float32(65536.0)
        host[i] = ((u - 0.5) * 2.0 * amp).cast[.float16]()
    var device = ctx.enqueue_create_buffer[.float16](count)
    ctx.enqueue_copy(device, host)
    ctx.synchronize()
    return device^


def _case[
    transposed: Bool
](
    ctx: DeviceContext,
    name: StaticString,
    batches: Int,
    m: Int,
    k: Int,
    n: Int,
    b_stride: Int,
    b_offset: Int,
) raises:
    var rng: UInt32 = 0x9E3779B9 + UInt32(m * 31 + k * 7 + n)
    var a = _fill(ctx, batches * m * k, rng, 1.0)
    var b = _fill(ctx, batches * b_stride + b_offset, rng, 0.1)
    var c_loop = ctx.enqueue_create_buffer[.float16](batches * m * n)
    var c_body = ctx.enqueue_create_buffer[.float16](batches * m * n)
    var scratch = ctx.enqueue_create_buffer[.float16](
        matmul_scratch_sizes[.float16](m, k, n, DRAGONFLY_NUM_CORES)[1]
    )
    var b_base = b.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(b_offset)

    for i in range(batches):
        matmul[num_cores=DRAGONFLY_NUM_CORES, b_transposed=transposed](
            c_loop.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(i * m * n),
            a.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(i * m * k),
            b_base.unsafe_offset(i * b_stride),
            Int32(m),
            Int32(k),
            Int32(n),
            ctx,
        )

    var c_u8 = (
        c_body.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    )
    var a_u8 = a.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var b_u8 = b_base.unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    var scratch_u8 = (
        scratch.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin()
    )

    @__allow_legacy_any_origin_fields
    def kern() {
        var c_u8,
        var a_u8,
        var b_u8,
        var scratch_u8,
        var batches,
        var m,
        var k,
        var n,
        var b_stride,
    }:
        matmul_hmx_batched_body[.float16, DRAGONFLY_NUM_CORES, transposed](
            c_u8,
            a_u8,
            b_u8,
            batches,
            m,
            k,
            n,
            m * k,
            b_stride,
            m * n,
            scratch_u8,
        )

    ctx.enqueue_closure(
        ctx.compile_closure[type_of(kern)](),
        kern,
        grid_dim=Dim(DRAGONFLY_NUM_CORES),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    # The closure holds untracked pointers into these buffers, so without an
    # explicit last use they are freed as soon as the launch is enqueued, while
    # the kernel is still queued.
    _ = a^
    _ = b^
    _ = scratch^

    var host_loop = ctx.enqueue_create_host_buffer[.float16](batches * m * n)
    var host_body = ctx.enqueue_create_host_buffer[.float16](batches * m * n)
    ctx.enqueue_copy(host_loop, c_loop)
    ctx.enqueue_copy(host_body, c_body)
    ctx.synchronize()
    var bad = 0
    for i in range(batches * m * n):
        if host_loop[i] != host_body[i]:
            bad += 1
    if bad != 0:
        raise Error(
            String(name, ": ", bad, " of ", batches * m * n, " outputs differ")
        )
    print("PASS:", name)


def main() raises:
    with DeviceContext.qaic() as ctx:
        # `q @ W_UK`: B is [k, n], stride qk + v rows of `kv_b_proj`.
        _case[False](ctx, "absorb_q_T128", 4, 128, 256, 512, 512 * 512, 0)
        _case[False](ctx, "absorb_q_T1024", 4, 1024, 256, 512, 512 * 512, 0)
        # `o_latent @ W_UV^T`: B is [n, k], offset past the W_UK rows.
        _case[True](
            ctx, "absorb_o_T128", 4, 128, 512, 256, 512 * 512, 256 * 512
        )
        _case[True](
            ctx, "absorb_o_T1024", 4, 1024, 512, 256, 512 * 512, 256 * 512
        )
        # 16 m-tiles: B is prepacked into the shared scratch for every batch.
        _case[False](
            ctx, "absorb_q_T8192_prepack", 2, 8192, 256, 512, 512 * 512, 0
        )
        _case[True](
            ctx,
            "absorb_o_T8192_prepack",
            2,
            8192,
            512,
            256,
            512 * 512,
            256 * 512,
        )
        # Ragged token count and a tail N.
        _case[True](ctx, "ragged_M100_N150", 3, 100, 512, 150, 150 * 512, 0)
        print("All matmul_hmx_batched_body tests passed.")
