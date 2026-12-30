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

# Synthetic GQA correctness test for the FA kernel.
# Covers group sizes {1, 2, 4, 8, 16}.

from max.gpu.host import DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha import flash_attention


comptime DTYPE = DType.float16


# xorshift PRNG (self-contained).
@fieldwise_init
struct Rng(Copyable, Movable):
    var s: UInt32

    def next_u32(mut self) -> UInt32:
        self.s ^= self.s << 13
        self.s ^= self.s >> 17
        self.s ^= self.s << 5
        return self.s

    def next_unit(mut self) -> Float32:
        return Float32(Int(self.next_u32() & 0xFFFF)) / Float32(65536.0)


# Wrapper forwarding into flash_attention; grid = num_cores NSPs, block_dim = 0x1F
# so all 5 threads participate (HMX+DMA on T4, HVX on T0..T3).
def fa_gqa_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    q_len: Int,
    kv_len: Int,
    current_t: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        n_kv_heads=n_kv_heads,
    ](
        q,
        k,
        v,
        o,
        q_len,
        kv_len,
        current_t,
        scale,
    )


# fp32 reference: O[h] = softmax(Q[h] @ K[kv_h]^T / sqrt(D)) @ V[kv_h] with causal mask.
def fa_reference_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    o_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    q_len: Int,
    kv_len: Int,
):
    var group_size = n_heads // n_kv_heads
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))

    var H = n_heads
    var Hkv = n_kv_heads
    var D = head_dim
    # BSHD indexing: tensor at [s, h, d] = base + s * H * D + h * D + d.

    var scores = List(length=seq_len, fill=Float32(0))

    for h in range(H):
        var kv_h = h // group_size

        for qr in range(q_len):
            var max_s = Float32(-1.0e30)
            for c in range(kv_len):
                if c > qr:
                    scores[c] = Float32(-1.0e30)
                else:
                    var acc = Float32(0.0)
                    for d in range(D):
                        var qv = q.unsafe_offset(qr * H * D + h * D + d)[].cast[
                            .float32
                        ]()
                        var kv = k.unsafe_offset(
                            c * Hkv * D + kv_h * D + d
                        )[].cast[DType.float32]()
                        acc += qv * kv
                    scores[c] = acc * inv_sqrt_d
                    if scores[c] > max_s:
                        max_s = scores[c]

            var ssum = Float32(0.0)
            for c in range(kv_len):
                if c > qr:
                    scores[c] = Float32(0.0)
                else:
                    scores[c] = std_exp(scores[c] - max_s)
                    ssum += scores[c]
            var inv_sum = Float32(1.0) / ssum
            for c in range(kv_len):
                scores[c] = scores[c] * inv_sum

            for d in range(D):
                var acc = Float32(0.0)
                for c in range(kv_len):
                    var vv = v.unsafe_offset(c * Hkv * D + kv_h * D + d)[].cast[
                        .float32
                    ]()
                    acc += scores[c] * vv
                o_ref.unsafe_offset(qr * H * D + h * D + d)[] = acc


# Max abs error between fp16 device output and fp32 reference over q_len rows.
def max_abs_err(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float32, MutUnsafeAnyOrigin],
    n_heads: Int,
    head_dim: Int,
    seq_len: Int,
    q_len: Int,
) -> Float32:
    # BSHD: element (h, qr, d) at offset qr * H * D + h * D + d.
    var max_err = Float32(0.0)
    var H = n_heads
    var D = head_dim
    for h in range(H):
        for qr in range(q_len):
            for d in range(D):
                var off = qr * H * D + h * D + d
                var g = got.unsafe_offset(off)[].cast[.float32]()
                var w = want.unsafe_offset(off)[]
                var e = abs(g - w)
                if e > max_err:
                    max_err = e
    return max_err


# Run one (H, Hkv, D, S, q_len, kv_len) shape and compare against the fp32 reference.
def run_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
](
    ctx: DeviceContext,
    q_len: Int,
    kv_len: Int,
    seed: UInt32,
    label: String,
) raises -> Bool:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime S = seq_len
    comptime group_size = H // Hkv

    var q_elems = H * S * D
    var kv_elems = Hkv * S * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var k_host = List(length=kv_elems, fill=Float16(0))
    var v_host = List(length=kv_elems, fill=Float16(0))
    var o_host = List(length=q_elems, fill=Float16(0))
    var o_ref = List(length=q_elems, fill=Float32(0))

    var rng = Rng(s=seed)
    # ~Uniform[-0.5, 0.5] keeps fp16 QK^T accumulation in range.
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5) * 1.0)
    for i in range(kv_elems):
        k_host[i] = Float16((rng.next_unit() - 0.5) * 1.0)
        v_host[i] = Float16((rng.next_unit() - 0.5) * 1.0)

    fa_reference_fp32(
        q_host.unsafe_ptr(),
        k_host.unsafe_ptr(),
        v_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        H,
        Hkv,
        D,
        S,
        q_len,
        kv_len,
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var k_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var v_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(o_dev, o_host)
    ctx.synchronize()

    comptime kernel_func = fa_gqa_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        seq_len=S,
    ]
    var compiled = ctx.compile_function[kernel_func]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q_dev,
        k_dev,
        v_dev,
        o_dev,
        q_len,
        kv_len,
        0,
    )
    ctx.synchronize()
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    var err = max_abs_err(
        o_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        H,
        D,
        S,
        q_len,
    )
    # 2e-3 matches the model's `rms_norm fp16` atol.
    var tol = Float32(2.0e-3)
    var passed = err <= tol
    print(
        "  ",
        label,
        " H=",
        H,
        " Hkv=",
        Hkv,
        " group=",
        group_size,
        " D=",
        D,
        " q_len=",
        q_len,
        " kv_len=",
        kv_len,
        " max_err=",
        err,
        " ->",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = k_host^
    _ = v_host^
    return passed


def main() raises:
    print("== test_fa_gqa: FA on synthetic GQA shapes ==")

    comptime num_cores = 16
    comptime D = 64
    comptime S = 128
    var q_len = 64
    var kv_len = 128

    with DeviceContext.qaic() as ctx:
        # group=1: MHA sanity.
        var t_mha = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=D,
            seq_len=S,
        ](ctx, q_len, kv_len, UInt32(0xC0FFEE01), String("MHA grp=1   "))

        # group=2: Llama-3 8B.
        var t_g2 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=4,
            head_dim=D,
            seq_len=S,
        ](ctx, q_len, kv_len, UInt32(0xC0FFEE02), String("GQA grp=2   "))

        var t_g4 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=2,
            head_dim=D,
            seq_len=S,
        ](ctx, q_len, kv_len, UInt32(0xC0FFEE04), String("GQA grp=4   "))

        # group=8: Gemma-4 31B global.
        var t_g8 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=D,
            seq_len=S,
        ](ctx, q_len, kv_len, UInt32(0xC0FFEE08), String("GQA grp=8   "))

        # group=16: Llama-3 70B / Gemma-4 27B sliding.
        var t_g16 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=2,
            head_dim=D,
            seq_len=S,
        ](ctx, q_len, kv_len, UInt32(0xC0FFEE16), String("GQA grp=16  "))

        var all_ok = t_mha and t_g2 and t_g4 and t_g8 and t_g16
        print("")
        print("==== summary ====")
        print("  MHA   group=1  : ", "PASS" if t_mha else "FAIL")
        print("  GQA   group=2  : ", "PASS" if t_g2 else "FAIL")
        print("  GQA   group=4  : ", "PASS" if t_g4 else "FAIL")
        print("  GQA   group=8  : ", "PASS" if t_g8 else "FAIL")
        print("  GQA   group=16 : ", "PASS" if t_g16 else "FAIL")

        if not all_ok:
            exit(1)
