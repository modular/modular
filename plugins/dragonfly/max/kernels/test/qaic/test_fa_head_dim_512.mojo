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

# Head_dim correctness at Gemma 4 31B configs (D=256 sliding, D=512 global),
# and at D=512 with a key length long enough for the tile path.
#
# HMX deep instruction at D=512 sees D/32 = 16 input croutons (limit is 32).

from max.gpu.host import DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha import flash_attention


comptime DTYPE = DType.float16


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


def fa_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    n_q_tile: Int = 4,
    bn_override: Int = 0,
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
        n_q_tile=n_q_tile,
        bn_override=bn_override,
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
    # BSHD indexing: tensor at [s, h, d] = s * H * D + h * D + d.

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


def run_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    n_q_tile: Int = 4,
    bn_override: Int = 0,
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
    # ~Uniform[-0.5, 0.5]; 1/sqrt(D) keeps post-scale score std constant across D.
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

    comptime kernel_func = fa_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
        seq_len=S,
        n_q_tile=n_q_tile,
        bn_override=bn_override,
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
    print("== test_fa_head_dim_512: FA at Gemma 4 31B head_dim configs ==")

    comptime num_cores = 16
    comptime S = 128
    var q_len = 64
    var kv_len = 128

    with DeviceContext.qaic() as ctx:
        # Gemma 4 31B sliding: H=32, Hkv=4, group_size=8, D=256.
        var t_d256 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=256,
            seq_len=S,
        ](ctx, q_len, kv_len, UInt32(0xD256BEEF), String("D=256 (sliding)"))

        # Gemma 4 31B global: H=32, Hkv=4, group_size=8, D=512.
        var t_d512 = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
            seq_len=S,
        ](ctx, q_len, kv_len, UInt32(0xD512BEEF), String("D=512 (global) "))

        # D=512 causal at the FLUX.2 VAE 384x384 length: the K/V do not stay
        # resident, so the tile path runs.
        comptime S2304 = 2304
        var t_d512_long = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=512,
            seq_len=S2304,
        ](ctx, S2304, S2304, UInt32(0xD512CAFE), String("D=512 q2304/kv2304"))

        # FLUX.2 Mistral3 text encoder TP4: causal D=128 at S=512 with the
        # production BN256/NQ32 tiling.
        comptime S512 = 512
        var t_d128_text = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=128,
            seq_len=S512,
            n_q_tile=32,
            bn_override=256,
        ](ctx, S512, S512, UInt32(0xD128CAFE), String("D=128 text causal"))

        var all_ok = t_d256 and t_d512 and t_d512_long and t_d128_text
        print("")
        print("==== summary ====")
        print("  D=256 sliding : ", "PASS" if t_d256 else "FAIL")
        print("  D=512 global  : ", "PASS" if t_d512 else "FAIL")
        print("  D=512 long    : ", "PASS" if t_d512_long else "FAIL")
        print("  D=128 text    : ", "PASS" if t_d128_text else "FAIL")

        if not all_ok:
            exit(1)
