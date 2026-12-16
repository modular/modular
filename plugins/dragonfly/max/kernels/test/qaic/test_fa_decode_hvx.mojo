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

# Correctness for fa_decode_hvx vs fp32 SDPA reference at Gemma 4 decode
# shapes (D=256 kv=4096, D=512 kv=2048), GPT-2 D=64, plus the interleaved
# [Q|K|V] stride-3*e layout used by fused_layer.mojo.
#
# Tolerance: 1e-2 abs (fp16 noise floor at decode shape).

from max.gpu.host import DeviceContext
from std.math import exp as std_exp, sqrt as std_sqrt
from std.sys import exit

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.attention.fa_decode_hvx import fa_decode_hvx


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


def fa_decode_hvx_kernel[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_len: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        q_row_stride_elems=n_heads * head_dim,
        kv_row_stride_elems=n_kv_heads * head_dim,
        o_row_stride_elems=n_heads * head_dim,
    ](q, k, v, o, kv_len, scale)


# Interleaved [Q | K | V] layout matching `fused_layer.mojo` (GPT-2 path).
# Q, K, V live in a single buffer with row stride 3*e and offsets 0, e, 2e.
def fa_decode_hvx_kernel_interleaved[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
](
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    o: Pointer[Float16, MutUnsafeAnyOrigin],
    kv_len: Int,
):
    var scale = Float16(1.0) / Float16(std_sqrt(Float32(head_dim)))
    fa_decode_hvx[
        num_cores=num_cores,
        n_heads=n_heads,
        head_dim=head_dim,
        n_kv_heads=n_kv_heads,
        q_row_stride_elems=3 * n_heads * head_dim,
        kv_row_stride_elems=3 * n_kv_heads * head_dim,
        o_row_stride_elems=n_heads * head_dim,
    ](q, k, v, o, kv_len, scale)


def fa_decode_ref_fp32(
    q: Pointer[Float16, MutUnsafeAnyOrigin],
    k: Pointer[Float16, MutUnsafeAnyOrigin],
    v: Pointer[Float16, MutUnsafeAnyOrigin],
    o_ref: Pointer[Float32, MutUnsafeAnyOrigin],
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
    kv_len: Int,
):
    var H = n_heads
    var Hkv = n_kv_heads
    var D = head_dim
    var group_size = H // Hkv
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))
    var scores = List(length=kv_len, fill=Float32(0))
    for h in range(H):
        var kv_h = h // group_size
        var max_s = Float32(-1.0e30)
        for c in range(kv_len):
            var acc = Float32(0.0)
            for d in range(D):
                var qv = q.unsafe_offset(h * D + d)[].cast[.float32]()
                var kv = k.unsafe_offset(c * Hkv * D + kv_h * D + d)[].cast[
                    .float32
                ]()
                acc += qv * kv
            scores[c] = acc * inv_sqrt_d
            if scores[c] > max_s:
                max_s = scores[c]
        var ssum = Float32(0.0)
        for c in range(kv_len):
            scores[c] = std_exp(scores[c] - max_s)
            ssum += scores[c]
        var inv_sum = Float32(1.0) / ssum
        for d in range(D):
            var acc = Float32(0.0)
            for c in range(kv_len):
                var vv = v.unsafe_offset(c * Hkv * D + kv_h * D + d)[].cast[
                    .float32
                ]()
                acc += scores[c] * vv * inv_sum
            o_ref.unsafe_offset(h * D + d)[] = acc


def max_abs_err(
    got: Pointer[Float16, MutUnsafeAnyOrigin],
    want: Pointer[Float32, MutUnsafeAnyOrigin],
    n: Int,
) -> Float32:
    var max_err = Float32(0.0)
    for i in range(n):
        var e = abs(
            got.unsafe_offset(i)[].cast[.float32]() - want.unsafe_offset(i)[]
        )
        if e > max_err:
            max_err = e
    return max_err


def run_shape[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
](ctx: DeviceContext, kv_len: Int, seed: UInt32, label: String,) raises -> Bool:
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim

    var q_elems = H * D
    var kv_elems = kv_len * Hkv * D
    var o_elems = H * D

    var q_host = List(length=q_elems, fill=Float16(0))
    var k_host = List(length=kv_elems, fill=Float16(0))
    var v_host = List(length=kv_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var o_ref = List(length=o_elems, fill=Float32(0))

    var rng = Rng(s=seed)
    for i in range(q_elems):
        q_host[i] = Float16((rng.next_unit() - 0.5))
    for i in range(kv_elems):
        k_host[i] = Float16((rng.next_unit() - 0.5))
        v_host[i] = Float16((rng.next_unit() - 0.5))

    fa_decode_ref_fp32(
        q_host.unsafe_ptr(),
        k_host.unsafe_ptr(),
        v_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        H,
        Hkv,
        D,
        kv_len,
    )

    var q_dev = ctx.enqueue_create_buffer[.float16](q_elems)
    var k_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var v_dev = ctx.enqueue_create_buffer[.float16](kv_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    ctx.enqueue_copy(q_dev, q_host)
    ctx.enqueue_copy(k_dev, k_host)
    ctx.enqueue_copy(v_dev, v_host)
    ctx.enqueue_copy(o_dev, o_host)

    comptime kernel = fa_decode_hvx_kernel[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q_dev,
        k_dev,
        v_dev,
        o_dev,
        kv_len,
    )
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    var err = max_abs_err(
        o_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        o_elems,
    )
    print("  ", label, " D=", D, " kv=", kv_len, " max_abs_err=", err)
    var ok = err < Float32(1.0e-2)

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = q_host^
    _ = k_host^
    _ = v_host^
    return ok


def run_shape_interleaved[
    num_cores: Int,
    n_heads: Int,
    n_kv_heads: Int,
    head_dim: Int,
](ctx: DeviceContext, kv_len: Int, seed: UInt32, label: String,) raises -> Bool:
    """Run the GPT-2 production layout: a single interleaved buffer
    `[kv_len, 3, n_heads * head_dim]` (Q at offset 0, K at offset e,
    V at offset 2*e), passed to fa_decode_hvx with row stride `3 * e`.
    Mirrors the call shape in `fused_layer.mojo`.
    """
    comptime H = n_heads
    comptime Hkv = n_kv_heads
    comptime D = head_dim
    comptime e = H * D  # MHA: Hkv == H, so K and V also have size e per row
    comptime row_elems = 3 * e

    var buf_elems = kv_len * row_elems
    var o_elems = H * D

    var buf_host = List(length=buf_elems, fill=Float16(0))
    var o_host = List(length=o_elems, fill=Float16(0))
    var o_ref = List(length=o_elems, fill=Float32(0))

    var rng = Rng(s=seed)
    for i in range(buf_elems):
        buf_host[i] = Float16((rng.next_unit() - 0.5))

    # Reference: Q at the LAST row's Q slot; K/V at every row's K/V slots.
    # This matches the fused_layer convention where Q for the new token sits
    # at `current_t * 3 * e` (here current_t = kv_len - 1).
    var H_r = n_heads
    var Hkv_r = n_kv_heads
    var D_r = head_dim
    var group_size = H_r // Hkv_r
    var inv_sqrt_d = Float32(1.0) / std_sqrt(Float32(head_dim))
    var scores_ref = List(length=kv_len, fill=Float32(0))
    var q_row_base = (kv_len - 1) * row_elems  # Q slot in last row
    for h in range(H_r):
        var kv_h = h // group_size
        var max_s = Float32(-1.0e30)
        for c in range(kv_len):
            var acc = Float32(0.0)
            for d in range(D_r):
                var qv = buf_host[q_row_base + h * D_r + d].cast[
                    DType.float32
                ]()
                # K segment: row c, K at offset e + kv_h*D
                var kv = buf_host[c * row_elems + e + kv_h * D_r + d].cast[
                    DType.float32
                ]()
                acc += qv * kv
            scores_ref[c] = acc * inv_sqrt_d
            if scores_ref[c] > max_s:
                max_s = scores_ref[c]
        var ssum = Float32(0.0)
        for c in range(kv_len):
            scores_ref[c] = std_exp(scores_ref[c] - max_s)
            ssum += scores_ref[c]
        var inv_sum = Float32(1.0) / ssum
        for d in range(D_r):
            var acc2 = Float32(0.0)
            for c in range(kv_len):
                # V segment: row c, V at offset 2e + kv_h*D
                var vv = buf_host[c * row_elems + 2 * e + kv_h * D_r + d].cast[
                    DType.float32
                ]()
                acc2 += scores_ref[c] * vv * inv_sum
            o_ref[h * D_r + d] = acc2

    var buf_dev = ctx.enqueue_create_buffer[.float16](buf_elems)
    var o_dev = ctx.enqueue_create_buffer[.float16](o_elems)
    ctx.enqueue_copy(buf_dev, buf_host)
    ctx.enqueue_copy(o_dev, o_host)

    comptime kernel = fa_decode_hvx_kernel_interleaved[
        num_cores=num_cores,
        n_heads=H,
        n_kv_heads=Hkv,
        head_dim=D,
    ]
    var compiled = ctx.compile_function[kernel]()
    # Q ptr: last row's Q slot. K ptr: row 0's K slot. V ptr: row 0's V slot.
    # `unsafe_ptr()` now ties the pointer origin to the buffer borrow; erase it
    # so the three slices of `buf_dev` don't pass as aliased mutable arguments
    # that the enqueue aliasing check rejects.
    var q_ptr = (
        buf_dev.unsafe_ptr()
        .as_unsafe_any_origin()
        .unsafe_offset((kv_len - 1) * row_elems)
    )
    var k_ptr = buf_dev.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(e)
    var v_ptr = buf_dev.unsafe_ptr().as_unsafe_any_origin().unsafe_offset(2 * e)
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=num_cores),
        compiled,
        q_ptr,
        k_ptr,
        v_ptr,
        o_dev,
        kv_len,
    )
    ctx.enqueue_copy(o_host, o_dev)
    ctx.synchronize()

    var err = max_abs_err(
        o_host.unsafe_ptr(),
        o_ref.unsafe_ptr(),
        o_elems,
    )
    var ok = err < Float32(1.0e-2)
    print(
        "  ",
        label,
        " D=",
        D,
        " kv=",
        kv_len,
        " max_abs_err=",
        err,
        " PASS" if ok else " FAIL",
    )

    # This list's last use is an async copy; keep it alive past the sync.
    _ = buf_host^
    return ok


def main() raises:
    print("== test_fa_decode_hvx: tiled FA decode (HVX, q=1, GQA) ==")
    var all_ok = True
    with DeviceContext.qaic() as ctx:
        # Gemma 4 sliding-ish: D=256, GQA group=4, kv=4096 (within VTCM at
        # BN=64 P_STAGES=4 ring footprint ~128 KB).
        var ok_local = run_shape[
            num_cores=16,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
        ](ctx, 4096, UInt32(0xDEC04256), String("g4 dec local "))
        all_ok = all_ok and ok_local

        # Gemma 4 global: D=512, GQA group=8, kv=2048.
        var ok_global = run_shape[
            num_cores=16,
            n_heads=32,
            n_kv_heads=4,
            head_dim=512,
        ](ctx, 2048, UInt32(0xDEC04512), String("g4 dec global"))
        all_ok = all_ok and ok_global

        # Long-context decode stress: D=256, group=4, kv=8192 (still
        # bounded by VTCM ring footprint, not VTCM total).
        var ok_long = run_shape[
            num_cores=16,
            n_heads=32,
            n_kv_heads=8,
            head_dim=256,
        ](ctx, 8192, UInt32(0xDEC07F00), String("g4 dec long  "))
        all_ok = all_ok and ok_long

        # GPT-2 small: MHA (group_size=1), D=64, kv=1024. Validates the
        # degenerate-group code path and the small-D case.
        var ok_gpt2 = run_shape[
            num_cores=16,
            n_heads=12,
            n_kv_heads=12,
            head_dim=64,
        ](ctx, 1024, UInt32(0x6712DEC0), String("gpt2 small mha"))
        all_ok = all_ok and ok_gpt2

        # GPT-2 production layout: interleaved [Q | K | V] in one buffer,
        # row stride 3*e, K at offset e, V at offset 2*e. This is what
        # fused_layer.mojo feeds to flash_attention at decode (q_len=1).
        # The compact-layout cases above do NOT exercise this stride.
        var ok_gpt2_il_337 = run_shape_interleaved[
            num_cores=16,
            n_heads=12,
            n_kv_heads=12,
            head_dim=64,
        ](ctx, 337, UInt32(0x67120337), String("gpt2 mha kv=337 interleaved"))
        all_ok = all_ok and ok_gpt2_il_337

        var ok_gpt2_il_1024 = run_shape_interleaved[
            num_cores=16,
            n_heads=12,
            n_kv_heads=12,
            head_dim=64,
        ](ctx, 1024, UInt32(0x67121024), String("gpt2 mha kv=1024 interleaved"))
        all_ok = all_ok and ok_gpt2_il_1024

    if not all_ok:
        raise Error("fa_decode_hvx correctness failed")
