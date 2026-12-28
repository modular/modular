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

# Synthetic non-causal correctness test for the QAIC FlashAttention kernel.
# Covers full attention for MHA and GQA, including q_len < kv_len.

from max.gpu.host import DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit
from std.sys.defines import get_defined_bool

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.mha import flash_attention
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES

comptime FLUX_SHAPES = get_defined_bool["FA_FLUX_SHAPES", False]()
"""Runs the FLUX.2 VAE attention shapes instead of the default set."""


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


def fa_noncausal_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    local_window: Int,
    n_q_tile: Int = 4,
    bn_override: Int = 0,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    q_len: Int,
    kv_len: Int,
    current_t: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    flash_attention[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        local_window=local_window,
        causal=False,
        n_q_tile=n_q_tile,
        bn_override=bn_override,
    ](
        q,
        k,
        v,
        output,
        q_len,
        kv_len,
        current_t,
        scale,
    )


def noncausal_reference_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    output: Pointer[Float32, MutUnsafeAnyOrigin],
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    current_t: Int,
    local_window: Int,
    q_len: Int,
    kv_len: Int,
):
    var group_size = n_heads // n_kv_heads
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))
    var scores = List(length=seq_len, fill=Float32(0))

    for h in range(n_heads):
        var kv_h = h // group_size
        for qr in range(q_len):
            var q_global = current_t + qr
            var window_start = q_global - local_window + 1
            if window_start < 0:
                window_start = 0
            var max_score = Float32(-1.0e30)
            for c in range(kv_len):
                if local_window > 0 and c < window_start:
                    scores[c] = Float32(-1.0e30)
                    continue
                var score = Float32(0.0)
                for d in range(head_dim):
                    var qv = q.unsafe_offset(
                        qr * n_heads * head_dim + h * head_dim + d
                    )[].cast[.float32]()
                    var kv = k.unsafe_offset(
                        c * n_kv_heads * head_dim + kv_h * head_dim + d
                    )[].cast[.float32]()
                    score += qv * kv
                scores[c] = score * inv_sqrt_d
                if scores[c] > max_score:
                    max_score = scores[c]

            var sum_exp = Float32(0.0)
            for c in range(kv_len):
                scores[c] = std_exp(scores[c] - max_score)
                sum_exp += scores[c]
            var inv_sum = Float32(1.0) / sum_exp

            for d in range(head_dim):
                var value = Float32(0.0)
                for c in range(kv_len):
                    var probability = scores[c] * inv_sum
                    var vv = v.unsafe_offset(
                        c * n_kv_heads * head_dim + kv_h * head_dim + d
                    )[].cast[.float32]()
                    value += probability * vv
                output.unsafe_offset(
                    qr * n_heads * head_dim + h * head_dim + d
                )[] = value


def max_abs_error(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float32, MutUnsafeAnyOrigin],
    n_heads: Int,
    head_dim: Int,
    q_len: Int,
) -> Float32:
    var result = Float32(0.0)
    for qr in range(q_len):
        for h in range(n_heads):
            for d in range(head_dim):
                var offset = qr * n_heads * head_dim + h * head_dim + d
                var error = abs(
                    got.unsafe_offset(offset)[].cast[.float32]()
                    - want.unsafe_offset(offset)[]
                )
                if error > result:
                    result = error
    return result


def run_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    seq_len: Int,
    local_window: Int = 0,
    n_q_tile: Int = 4,
    bn_override: Int = 0,
](
    ctx: DeviceContext,
    q_len: Int,
    kv_len: Int,
    seed: UInt32,
    label: String,
    current_t: Int = 0,
) raises -> Bool:
    var q_elems = n_heads * seq_len * head_dim
    var kv_elems = n_kv_heads * seq_len * head_dim
    var q_host = List(length=q_elems, fill=Float16(0))
    var k_host = List(length=kv_elems, fill=Float16(0))
    var v_host = List(length=kv_elems, fill=Float16(0))
    var output_host = List(length=q_elems, fill=Float16(0))
    var reference = List(length=q_elems, fill=Float32(0))

    var rng = Rng(state=seed)
    for i in range(q_elems):
        q_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)
    for i in range(kv_elems):
        k_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)
        v_host[i] = Float16(rng.next_unit() * 2.0 - 1.0)

    noncausal_reference_fp32(
        q_host.unsafe_ptr(),
        k_host.unsafe_ptr(),
        v_host.unsafe_ptr(),
        reference.unsafe_ptr(),
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        current_t,
        local_window,
        q_len,
        kv_len,
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var k_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var v_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var output_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(output_dev, output_host)
    ctx.synchronize()

    comptime kernel = fa_noncausal_kernel[
        num_cores=num_cores,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        seq_len=seq_len,
        local_window=local_window,
        n_q_tile=n_q_tile,
        bn_override=bn_override,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q_dev,
        k_dev,
        v_dev,
        output_dev,
        q_len,
        kv_len,
        current_t,
    )
    ctx.synchronize()
    ctx.enqueue_copy(output_host, output_dev)
    ctx.synchronize()

    var error = max_abs_error(
        output_host.unsafe_ptr(),
        reference.unsafe_ptr(),
        n_heads,
        head_dim,
        q_len,
    )
    var passed = error <= Float32(2.0e-3)
    print(
        "  ",
        label,
        " H=",
        n_heads,
        " Hkv=",
        n_kv_heads,
        " q_len=",
        q_len,
        " kv_len=",
        kv_len,
        " max_err=",
        error,
        " -> ",
        "PASS" if passed else "FAIL",
    )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = k_host^
    _ = v_host^
    return passed


def run_flux_shapes() raises:
    """Runs the FLUX.2 VAE mid-block attention: 1 head, D=512, q = kv =
    (side / 8)^2. 496x496 ends on a partial K/V tile; at 1024x1024 only the
    key length is checked, as its full fp32 reference would take hours."""
    print("== test_fa_noncausal: FLUX.2 VAE attention shapes ==")
    comptime num_cores = DRAGONFLY_NUM_CORES // 2
    comptime D512 = 512
    comptime S3844 = 3844
    comptime S4096 = 4096
    comptime S16384 = 16384

    with DeviceContext.qaic() as ctx:
        var t_496 = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=D512,
            seq_len=S3844,
        ](
            ctx,
            S3844,
            S3844,
            UInt32(0xCA051A0A),
            String("MHA D512 q3844/kv3844"),
        )
        var t_512 = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=D512,
            seq_len=S4096,
        ](
            ctx,
            S4096,
            S4096,
            UInt32(0xCA051A0B),
            String("MHA D512 q4096/kv4096"),
        )
        var t_1024 = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=D512,
            seq_len=S16384,
        ](
            ctx,
            128,
            S16384,
            UInt32(0xCA051A0C),
            String("MHA D512 q128/kv16384"),
        )

        print("")
        print("==== summary ====")
        print("  MHA D512 q3844/kv3844 : ", "PASS" if t_496 else "FAIL")
        print("  MHA D512 q4096/kv4096 : ", "PASS" if t_512 else "FAIL")
        print("  MHA D512 q128/kv16384: ", "PASS" if t_1024 else "FAIL")
        if not (t_496 and t_512 and t_1024):
            exit(1)


def main() raises:
    comptime if FLUX_SHAPES:
        run_flux_shapes()
        return
    print("== test_fa_noncausal: full non-causal FlashAttention ==")

    # The local Dragonfly device is half-width; keep the launch grid within the
    # physical core count so the kernel does not need runtime clamping.
    comptime num_cores = DRAGONFLY_NUM_CORES // 2
    comptime D = 64
    comptime S = 128

    with DeviceContext.qaic() as ctx:
        # q_len < kv_len ensures keys after the query positions contribute.
        var t_short_mha = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=D,
            seq_len=S,
        ](ctx, 64, 128, UInt32(0xCA051A01), String("MHA q64/kv128 "))

        var t_short_gqa = run_shape[
            num_cores=num_cores,
            n_heads=32,
            n_kv_heads=4,
            head_dim=D,
            seq_len=S,
        ](ctx, 64, 128, UInt32(0xCA051A02), String("GQA q64/kv128 "))

        var t_full_mha = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=D,
            seq_len=S,
        ](ctx, 128, 128, UInt32(0xCA051A03), String("MHA q128/kv128"))

        comptime D128 = 128
        comptime S1536 = 1536
        var t_bulk_tile = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=D128,
            seq_len=S1536,
        ](ctx, 64, 1536, UInt32(0xCA051A04), String("MHA D128 q64/kv1536"))

        var t_d128_nq16_bn512 = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=D128,
            seq_len=S1536,
            n_q_tile=16,
            bn_override=512,
        ](
            ctx,
            64,
            1536,
            UInt32(0xCA051A08),
            String("MHA D128 nq16 bn512"),
        )

        comptime sliding_window = 256
        var t_sliding = run_shape[
            num_cores=num_cores,
            n_heads=8,
            n_kv_heads=8,
            head_dim=D,
            seq_len=S1536,
            local_window=sliding_window,
        ](
            ctx,
            64,
            1536,
            UInt32(0xCA051A06),
            String("MHA noncausal D64 q64/kv1536 W256"),
            1024,
        )

        # D=512: the decode-shaped q1/kv4096, and the FLUX.2 VAE mid-block
        # attention (1 head, q = kv = (side / 8)^2) at 384x384. Both take the
        # tile path: at D=512 K/V stays resident only up to kv_len 2048.
        comptime D512 = 512
        comptime S2304 = 2304
        comptime S4096 = 4096
        var t_d512_q1 = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=D512,
            seq_len=S4096,
        ](ctx, 1, S4096, UInt32(0xCA051A05), String("MHA D512 q1/kv4096"))
        var t_d512_vae_384 = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=D512,
            seq_len=S2304,
        ](
            ctx,
            S2304,
            S2304,
            UInt32(0xCA051A07),
            String("MHA D512 q2304/kv2304"),
        )
        # 2308 keys: nine full 256-row K/V tiles and a 4-row one.
        comptime S2308 = 2308
        var t_d512_ragged = run_shape[
            num_cores=num_cores,
            n_heads=1,
            n_kv_heads=1,
            head_dim=D512,
            seq_len=S2308,
        ](ctx, 64, S2308, UInt32(0xCA051A09), String("MHA D512 q64/kv2308"))

        var all_ok = (
            t_short_mha
            and t_short_gqa
            and t_full_mha
            and t_bulk_tile
            and t_d128_nq16_bn512
            and t_sliding
            and t_d512_q1
            and t_d512_vae_384
            and t_d512_ragged
        )
        print("")
        print("==== summary ====")
        print("  MHA q64/kv128  : ", "PASS" if t_short_mha else "FAIL")
        print("  GQA q64/kv128  : ", "PASS" if t_short_gqa else "FAIL")
        print("  MHA q128/kv128 : ", "PASS" if t_full_mha else "FAIL")
        print("  MHA D128 q64/kv1536: ", "PASS" if t_bulk_tile else "FAIL")
        print(
            "  MHA D128 nq16 bn512: ",
            "PASS" if t_d128_nq16_bn512 else "FAIL",
        )
        print(
            "  MHA noncausal D64 q64/kv1536 W256: ",
            "PASS" if t_sliding else "FAIL",
        )
        print("  MHA D512 q1/kv4096: ", "PASS" if t_d512_q1 else "FAIL")
        print("  MHA D512 q2304/kv2304: ", "PASS" if t_d512_vae_384 else "FAIL")
        print("  MHA D512 q64/kv2308: ", "PASS" if t_d512_ragged else "FAIL")
        if not all_ok:
            exit(1)
