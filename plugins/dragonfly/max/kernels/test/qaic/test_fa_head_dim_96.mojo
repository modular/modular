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

# Non-causal dense FlashAttention at head_dim 96, the padded vision head width.
# The fp32 host reference covers a strided subset of query rows per shape.

from max.gpu.host import Dim
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.attention.mha import flash_attention
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qaic_max.target import NPU_ALL_THREADS

comptime H = 16
comptime D = 96


@fieldwise_init
struct Rng(Copyable, Movable):
    var state: UInt32

    def next_u32(mut self) -> UInt32:
        self.state ^= self.state << 13
        self.state ^= self.state >> 17
        self.state ^= self.state << 5
        return self.state

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


def fa_kernel[
    num_cores: Int, rows: Int, nq: Int, interleaved: Bool, bn: Int
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_len: Int,
    kv_len: Int,
    current_t: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(D)))
    flash_attention[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=H,
        head_dim=D,
        seq_len=rows,
        local_window=0,
        causal=False,
        interleaved_softmax=interleaved,
        n_q_tile=nq,
        bn_override=bn,
    ](q, k, v, output, q_len, kv_len, current_t, scale)


def run_shape[
    num_cores: Int, rows: Int, nq: Int, interleaved: Bool, bn: Int
](
    ctx: DeviceContext, seed: UInt32, row_stride: Int, label: String
) raises -> Bool:
    var elems = rows * H * D
    var q_host = List(length=elems, fill=Float16(0))
    var k_host = List(length=elems, fill=Float16(0))
    var v_host = List(length=elems, fill=Float16(0))
    var out_host = List(length=elems, fill=Float16(0))
    var scores = List(length=rows, fill=Float32(0))

    var rng = Rng(state=seed)
    for i in range(elems):
        q_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)
        k_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)
        v_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)

    var q_dev = ctx.enqueue_create_buffer[.float16](elems)
    var k_dev = ctx.enqueue_create_buffer[.float16](elems)
    var v_dev = ctx.enqueue_create_buffer[.float16](elems)
    var out_dev = ctx.enqueue_create_buffer[.float16](elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(out_dev, out_host)
    ctx.synchronize()

    comptime kernel = fa_kernel[
        num_cores=num_cores,
        rows=rows,
        nq=nq,
        interleaved=interleaved,
        bn=bn,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        compiled,
        q_dev,
        k_dev,
        v_dev,
        out_dev,
        rows,
        rows,
        0,
        grid_dim=Dim(num_cores),
        block_dim=Dim(NPU_ALL_THREADS),
    )
    ctx.synchronize()
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(D))
    var max_err = Float32(0.0)
    for h in range(H):
        for qr in range(0, rows, row_stride):
            var max_score = Float32(-1.0e30)
            for c in range(rows):
                var s = Float32(0.0)
                for d in range(D):
                    s += (
                        q_host[qr * H * D + h * D + d].cast[.float32]()
                        * k_host[c * H * D + h * D + d].cast[.float32]()
                    )
                s *= inv_sqrt_d
                scores[c] = s
                if s > max_score:
                    max_score = s
            var sum_exp = Float32(0.0)
            for c in range(rows):
                scores[c] = std_exp(scores[c] - max_score)
                sum_exp += scores[c]
            for d in range(D):
                var acc = Float32(0.0)
                for c in range(rows):
                    acc += (
                        scores[c]
                        * v_host[c * H * D + h * D + d].cast[.float32]()
                    )
                var want = acc / sum_exp
                var got = out_host[qr * H * D + h * D + d].cast[.float32]()
                var err = abs(got - want)
                if err > max_err:
                    max_err = err

    var passed = max_err <= Float32(2.0e-3)
    print(
        "  ",
        label,
        " max_err=",
        max_err,
        " -> ",
        "PASS" if passed else "FAIL",
    )
    return passed


def main() raises:
    print("== test_fa_head_dim_96: non-causal dense FlashAttention ==")
    comptime num_cores = DRAGONFLY_NUM_CORES // 2
    with DeviceContext.qaic() as ctx:
        var tile = run_shape[
            num_cores=num_cores,
            rows=1024,
            nq=16,
            interleaved=True,
            bn=512,
        ](ctx, UInt32(0xCA051D01), 16, String("H16 D96 tile"))
        var bulk = run_shape[
            num_cores=num_cores,
            rows=1024,
            nq=2,
            interleaved=True,
            bn=512,
        ](ctx, UInt32(0xCA051D02), 8, String("H16 D96 bulk"))
        print("")
        print("==== summary ====")
        print("  D96 tile : ", "PASS" if tile else "FAIL")
        print("  D96 bulk : ", "PASS" if bulk else "FAIL")
        if not (tile and bulk):
            exit(1)
