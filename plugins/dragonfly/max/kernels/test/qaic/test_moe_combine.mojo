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
#
# Device-dispatch correctness tests for the `moe.combine` (V1) kernel.
#
# Each case builds `expert_out [seq, top_k, hidden]` and
# `router_weight [seq, top_k]` (fp16), runs an INDEPENDENT float32 reference
# `out[t, h] = sum_k router_weight[t, k] * expert_out[t, k, h]` (cast to fp16 on
# store, matching the kernel's acc_dtype), dispatches the kernel to the device,
# copies the output back, and compares within an fp16 rel+abs tolerance.
#
# Cases span the kernel's three per-token loop paths (scalar-only, width+tail,
# unrolled+width+tail), the core-partition remainder, and the flagged shapes:
# the real gemma4 dims (top_k 8 / hidden 2816) at both seq_len=1 (decode) and a
# 128-token prefill.
#
# The `zero_*` cases zero some router weights and fill those experts' rows
# with NaN. Under expert parallelism the rows of experts a device does not
# own are never written and carry a zero weight, so the kernel must skip a
# zero-weight term rather than add `0 * row`, which is NaN for such a row.
#
# Run:
#   ./bazelw test --config=local-ai100 --local_test_jobs=1 \
#     //plugins/dragonfly/max/kernels/test/qaic:test_moe_combine.mojo.test
from max.gpu.host import DeviceContext
from std.sys import exit
from std.utils.numerics import isfinite, nan

from qaic_max import NPUExecutionConfiguration

from builtin_kernels.qaic.moe_combine import combine_kernel
from qaic_max.target import NPU_NUM_CORES


# ===--------------------------------------------------------------------------===
# Utilities
# ===--------------------------------------------------------------------------===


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


# ===--------------------------------------------------------------------------===
# Independent float32 reference (cast to fp16 on store, like the kernel).
# ===--------------------------------------------------------------------------===


def ref_combine(
    expert: ImmPointer[Float16, _],
    weights: ImmPointer[Float16, _],
    out_ref: MutPointer[Float16, _],
    seq: Int,
    top_k: Int,
    hidden: Int,
):
    for t in range(seq):
        for h in range(hidden):
            var acc = Float32(0)
            for k in range(top_k):
                if weights.unsafe_offset(t * top_k + k)[] == 0:
                    continue
                acc += (
                    weights.unsafe_offset(t * top_k + k)[].cast[.float32]()
                    * expert.unsafe_offset((t * top_k + k) * hidden + h)[].cast[
                        .float32
                    ]()
                )
            out_ref.unsafe_offset(t * hidden + h)[] = acc.cast[.float16]()


# ===--------------------------------------------------------------------------===
# Device dispatch check
# ===--------------------------------------------------------------------------===


def check(
    label: String, seq: Int, top_k: Int, hidden: Int, zero_every: Int = 0
) raises -> Bool:
    """`zero_every > 0` zeroes router weight `i` for `i % zero_every == 0`
    and fills that expert row with NaN; the output must stay finite."""
    var n_expert = seq * top_k * hidden
    var n_weight = seq * top_k
    var n_out = seq * hidden

    var expert_host = List(length=n_expert, fill=Float16(0))
    var weight_host = List(length=n_weight, fill=Float16(0))
    var out_host = List(length=n_out, fill=Float16(0))
    var out_ref = List(length=n_out, fill=Float16(0))

    var rng = Rng(s=UInt32(0xDEADBEEF) ^ UInt32(seq))
    # expert_out in [-1, 1); router_weight in [0, 1).
    for i in range(n_expert):
        expert_host[i] = Float16(rng.next_unit() * Float32(2.0) - Float32(1.0))
    for i in range(n_weight):
        weight_host[i] = Float16(rng.next_unit())
    if zero_every > 0:
        for i in range(0, n_weight, zero_every):
            weight_host[i] = Float16(0.0)
            for h in range(hidden):
                expert_host[i * hidden + h] = nan[.float16]()

    ref_combine(
        expert_host.unsafe_ptr(),
        weight_host.unsafe_ptr(),
        out_ref.unsafe_ptr(),
        seq,
        top_k,
        hidden,
    )

    with DeviceContext.qaic() as ctx:
        var expert_dev = ctx.enqueue_create_buffer[.float16](n_expert)
        var weight_dev = ctx.enqueue_create_buffer[.float16](n_weight)
        var out_dev = ctx.enqueue_create_buffer[.float16](n_out)
        ctx.enqueue_copy(expert_dev, expert_host)
        ctx.enqueue_copy(weight_dev, weight_host)
        ctx.synchronize()

        comptime func = combine_kernel[
            dtype=DType.float16,
            acc_dtype=DType.float32,
            num_cores=NPU_NUM_CORES,
        ]
        var compiled = ctx.compile_function[func]()
        ctx.enqueue_function(
            NPUExecutionConfiguration(num_cores=NPU_NUM_CORES),
            compiled,
            expert_dev,
            weight_dev,
            out_dev,
            seq,
            top_k,
            hidden,
        )
        ctx.synchronize()
        ctx.enqueue_copy(out_host, out_dev)
        ctx.synchronize()

    # fp16 rel+abs tolerance: both sides accumulate fp32 in the same k-order,
    # so this only absorbs the final fp16 cast (and any HVX FMA contraction).
    var max_abs_err = Float32(0.0)
    var passed = True
    var non_finite = 0
    for i in range(n_out):
        var got = out_host[i].cast[.float32]()
        var expected = out_ref[i].cast[.float32]()
        # A NaN fails every comparison, so the tolerance below cannot see it.
        if not isfinite(got):
            non_finite += 1
            passed = False
            continue
        var err = abs(got - expected)
        if err > max_abs_err:
            max_abs_err = err
        if err > Float32(1e-2) + Float32(1e-2) * abs(expected):
            passed = False

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = expert_host^
    _ = weight_host^

    print(
        "== ",
        label,
        " seq=",
        seq,
        "top_k=",
        top_k,
        "hidden=",
        hidden,
        "zero_every=",
        zero_every,
    )
    print(
        "   max_abs_err=",
        max_abs_err,
        " non_finite=",
        non_finite,
        " ->",
        "PASS" if passed else "FAIL",
    )
    return passed


# ===--------------------------------------------------------------------------===
# Individual test cases
# ===--------------------------------------------------------------------------===


def test_scalar_only() raises -> Bool:
    # hidden < width(64): the whole per-token core is the scalar tail path.
    return check("scalar_only    ", seq=4, top_k=2, hidden=8)


def test_width_tail() raises -> Bool:
    # hidden = 70 = 64 + 6: one full width block plus a 6-element scalar tail.
    return check("width_tail     ", seq=3, top_k=3, hidden=70)


def test_unroll_paths() raises -> Bool:
    # hidden = 200 = 128 (one unrolled step, width*unroll) + 64 (width) + 8
    # (scalar tail): exercises all three per-token loop paths.
    return check("unroll_paths   ", seq=6, top_k=4, hidden=200)


def test_core_remainder() raises -> Bool:
    # seq = 17 is not a multiple of the core count: remainder-spread
    # partition. hidden = 64 is an exact single width block (no tail).
    return check("core_remainder ", seq=17, top_k=6, hidden=64)


def test_single_token_real() raises -> Bool:
    # Decode: seq_len == 1 at the real gemma4 dims (top_k 8 / hidden 2816).
    return check("single_token   ", seq=1, top_k=8, hidden=2816)


def test_real_prefill() raises -> Bool:
    # Prefill: 128 tokens (8 per core) at the real gemma4 dims.
    return check("real_prefill   ", seq=128, top_k=8, hidden=2816)


def test_zero_scalar_only() raises -> Bool:
    return check("zero_scalar    ", seq=4, top_k=2, hidden=8, zero_every=3)


def test_zero_width_tail() raises -> Bool:
    return check("zero_width_tail", seq=3, top_k=3, hidden=70, zero_every=3)


def test_zero_unroll_paths() raises -> Bool:
    return check("zero_unroll    ", seq=6, top_k=4, hidden=200, zero_every=3)


def test_zero_real_prefill() raises -> Bool:
    return check("zero_prefill   ", seq=128, top_k=8, hidden=2816, zero_every=3)


# ===--------------------------------------------------------------------------===
# Main
# ===--------------------------------------------------------------------------===


def main() raises:
    var t_scalar = test_scalar_only()
    var t_width = test_width_tail()
    var t_unroll = test_unroll_paths()
    var t_rem = test_core_remainder()
    var t_single = test_single_token_real()
    var t_prefill = test_real_prefill()
    var t_z_scalar = test_zero_scalar_only()
    var t_z_width = test_zero_width_tail()
    var t_z_unroll = test_zero_unroll_paths()
    var t_z_prefill = test_zero_real_prefill()

    var all_ok = (
        t_scalar
        and t_width
        and t_unroll
        and t_rem
        and t_single
        and t_prefill
        and t_z_scalar
        and t_z_width
        and t_z_unroll
        and t_z_prefill
    )

    print("")
    print("==== summary ====")
    print("  scalar_only     :", "PASS" if t_scalar else "FAIL")
    print("  width_tail      :", "PASS" if t_width else "FAIL")
    print("  unroll_paths    :", "PASS" if t_unroll else "FAIL")
    print("  core_remainder  :", "PASS" if t_rem else "FAIL")
    print("  single_token    :", "PASS" if t_single else "FAIL")
    print("  real_prefill    :", "PASS" if t_prefill else "FAIL")
    print("  zero_scalar     :", "PASS" if t_z_scalar else "FAIL")
    print("  zero_width_tail :", "PASS" if t_z_width else "FAIL")
    print("  zero_unroll     :", "PASS" if t_z_unroll else "FAIL")
    print("  zero_prefill    :", "PASS" if t_z_prefill else "FAIL")

    if not all_ok:
        exit(1)
