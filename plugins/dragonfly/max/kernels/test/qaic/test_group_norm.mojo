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

# Correctness test for the multicore Dragonfly GroupNorm kernel that backs
# `mo.reduce.group_norm`, including FLUX.2-dev decoder geometries.
#
# The oracle uses the canonical CPU GroupNorm implementation. FLUX.2-dev uses
# 32 groups across decoder channels [128, 256, 512, 512]. Large activations
# test selected complete group rows at production row sizes to keep the test
# practical while preserving the kernel geometry and affine indexing.

from layout import Coord, TileTensor, row_major
from nn.normalization import group_norm_cpu
from std.sys import exit

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.group_norm import group_norm
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES


comptime DTYPE = DType.float16
comptime EPS = Float32(1.0e-6)  # vae/config.json-adjacent; FLUX2_EPS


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


def run_group_norm_cpu_reference(
    input: Pointer[Float64, MutUnsafeAnyOrigin],
    gamma: Pointer[Float64, MutUnsafeAnyOrigin],
    beta: Pointer[Float64, MutUnsafeAnyOrigin],
    output: Pointer[Float64, MutUnsafeAnyOrigin],
    num_rows: Int,
    c: Int,
    spatial: Int,
    num_groups: Int,
) raises:
    var channels_per_group = c // num_groups
    var group_size = channels_per_group * spatial
    var shape = Coord(1, channels_per_group, spatial)
    var parameter_shape = Coord(channels_per_group)

    # Some production-sized cases retain only a prefix of the complete group
    # rows. Each group row is an independent GroupNorm with one group; selecting
    # its absolute-channel parameter slice preserves the full-tensor semantics.
    for row in range(num_rows):
        var row_offset = row * group_size
        var channel_offset = (row % num_groups) * channels_per_group
        var input_tensor = TileTensor(
            input.unsafe_offset(row_offset), row_major(shape)
        )
        var output_tensor = TileTensor(
            output.unsafe_offset(row_offset), row_major(shape)
        )
        var gamma_tensor = TileTensor(
            gamma.unsafe_offset(channel_offset), row_major(parameter_shape)
        )
        var beta_tensor = TileTensor(
            beta.unsafe_offset(channel_offset), row_major(parameter_shape)
        )

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def input_fn[
            width: Int
        ](coords: Coord) {var input_tensor} -> SIMD[DType.float64, width]:
            return input_tensor.load[width=width](coords)

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def gamma_fn[
            width: Int
        ](coords: Coord) {var gamma_tensor} -> SIMD[DType.float64, width]:
            return gamma_tensor.load[width=width](coords)

        @inline(.always)
        @__allow_legacy_any_origin_fields
        def beta_fn[
            width: Int
        ](coords: Coord) {var beta_tensor} -> SIMD[DType.float64, width]:
            return beta_tensor.load[width=width](coords)

        group_norm_cpu[dtype=DType.float64, rank=3](
            input_fn,
            gamma_fn,
            beta_fn,
            shape,
            EPS,
            output_tensor,
            1,
        )


def run_shape(
    ctx: DeviceContext,
    label: String,
    n: Int,
    c: Int,
    spatial: Int,
    num_groups: Int,
    dc_offset: Float32 = Float32(0.0),
    rows_to_test: Int = 0,
) raises -> Bool:
    var total_rows = n * num_groups
    var tested_rows = total_rows
    if rows_to_test > 0 and rows_to_test < tested_rows:
        tested_rows = rows_to_test

    # Each `(batch, group)` row is contiguous and independent, so a prefix of
    # real rows has the same per-row shape and parameter indexing as the full
    # tensor. Keep `num_groups` unchanged so gamma/beta slices remain realistic.
    var channels_per_group = c // num_groups
    var n_elems = tested_rows * channels_per_group * spatial

    var in_host_f16 = List(length=n_elems, fill=Float16(0))
    var out_host_f16 = List(length=n_elems, fill=Float16(0))
    var gamma_host_f16 = List(length=c, fill=Float16(0))
    var beta_host_f16 = List(length=c, fill=Float16(0))
    var out_ref_f16 = List(length=n_elems, fill=Float16(0))

    var rng = Rng(s=0xA5A5_1234)
    for i in range(n_elems):
        # `dc_offset` shifts the data off zero mean. With zero-mean inputs the
        # per-lane partial sums cancel and stay small, which hides accumulator
        # precision entirely; a DC offset makes them grow monotonically, which
        # is both the stress case and the realistic one (VAE activations are
        # post-SiLU, hence non-negative).
        in_host_f16[i] = Float16((rng.next_unit() - 0.5) * 2.0 + dc_offset)
    # Non-trivial gamma/beta: gamma=1,beta=0 would hide any channel-indexing
    # bug in the affine pass, which is the most likely place to get it wrong.
    for ch in range(c):
        gamma_host_f16[ch] = Float16(0.5 + rng.next_unit())
        beta_host_f16[ch] = Float16((rng.next_unit() - 0.5) * 0.5)

    var in_dev = ctx.enqueue_create_buffer[DTYPE](n_elems)
    var out_dev = ctx.enqueue_create_buffer[DTYPE](n_elems)
    var gamma_dev = ctx.enqueue_create_buffer[DTYPE](c)
    var beta_dev = ctx.enqueue_create_buffer[DTYPE](c)
    ctx.enqueue_copy(in_dev, in_host_f16)
    ctx.enqueue_copy(out_dev, out_host_f16)
    ctx.enqueue_copy(gamma_dev, gamma_host_f16)
    ctx.enqueue_copy(beta_dev, beta_host_f16)
    ctx.synchronize()

    var in_host_f64 = List(
        length=n_elems,
        fill_with=lambda (i: Int) {imm in_host_f16} -> Float64: Float64(
            in_host_f16[i]
        ),
    )
    var gamma_host_f64 = List(
        length=c,
        fill_with=lambda (ch: Int) {imm gamma_host_f16} -> Float64: Float64(
            gamma_host_f16[ch]
        ),
    )
    var beta_host_f64 = List(
        length=c,
        fill_with=lambda (ch: Int) {imm beta_host_f16} -> Float64: Float64(
            beta_host_f16[ch]
        ),
    )
    var out_ref_f64 = List(length=n_elems, fill=Float64(0))

    run_group_norm_cpu_reference(
        in_host_f64.unsafe_ptr(),
        gamma_host_f64.unsafe_ptr(),
        beta_host_f64.unsafe_ptr(),
        out_ref_f64.unsafe_ptr(),
        tested_rows,
        c,
        spatial,
        num_groups,
    )

    group_norm[num_cores=DRAGONFLY_NUM_CORES](
        in_dev.unsafe_ptr().as_unsafe_any_origin(),
        out_dev.unsafe_ptr().as_unsafe_any_origin(),
        gamma_dev.unsafe_ptr().as_unsafe_any_origin(),
        beta_dev.unsafe_ptr().as_unsafe_any_origin(),
        tested_rows,
        num_groups,
        channels_per_group,
        spatial,
        EPS,
        ctx,
    )
    ctx.synchronize()
    ctx.enqueue_copy(out_host_f16, out_dev)
    ctx.synchronize()

    for i in range(n_elems):
        out_ref_f16[i] = Float16(out_ref_f64[i])

    # Bare `if e > max_err` swallows NaN (IEEE: NaN > x is false); check
    # explicitly so a NaN cannot masquerade as max_err = 0.
    var max_err = Float32(0.0)
    var saw_nan = False
    for i in range(n_elems):
        var got = Float32(out_host_f16[i])
        if got != got:
            saw_nan = True
        var e = abs(got - Float32(out_ref_f16[i]))
        if e > max_err:
            max_err = e

    # 2e-3 matches the tolerance the other fp16 QAIC norm/attention tests use.
    var tol = Float32(2.0e-3)
    var passed = (max_err <= tol) and not saw_nan
    print(
        "  ",
        label,
        " N=",
        n,
        " C=",
        c,
        " spatial=",
        spatial,
        " groups=",
        num_groups,
        " rows=",
        tested_rows,
        "/",
        total_rows,
        " max_err=",
        max_err,
        " nan=",
        saw_nan,
        " ->",
        "PASS" if passed else "FAIL",
    )

    return passed


def main() raises:
    print("== test_group_norm: mo.reduce.group_norm on Dragonfly ==")

    with DeviceContext.qaic() as ctx:
        # The 512x512 decoder starts at 64x64 with C=512.
        var t_512_mid = run_shape(
            ctx, String("dev512 C512 64x64 "), 1, 512, 64 * 64, 32
        )
        # Later stages exercise production-sized rows without allocating every
        # independent batch/group row.
        var t_512_up1 = run_shape(
            ctx,
            String("dev512 C512 128  "),
            1,
            512,
            128 * 128,
            32,
            rows_to_test=1,
        )
        var t_512_c256 = run_shape(
            ctx,
            String("dev512 C256 256  "),
            1,
            256,
            256 * 256,
            32,
            rows_to_test=1,
        )
        # The configured 1024 decoder begins with this same row geometry. The
        # offset stresses fp32 accumulation on realistic nonzero activations.
        var t_1024_first = run_shape(
            ctx,
            String("dev1024 first row"),
            1,
            512,
            128 * 128,
            32,
            Float32(8.0),
            rows_to_test=1,
        )
        var t_batch = run_shape(
            ctx,
            String("batch2 C512 64x64"),
            2,
            512,
            64 * 64,
            32,
            rows_to_test=33,
        )
        # Production spatial sizes are vector-aligned, so retain synthetic
        # tails to cover masked statistics and affine paths. The single-group
        # case also checks the general whole-channel reduction geometry.
        var t_tail = run_shape(
            ctx, String("tail sp=100      "), 1, 128, 100, 32
        )
        var t_single_group = run_shape(
            ctx, String("single group      "), 1, 8, 100, 1
        )

        # Large rows that exceed tile region, including a boundary case
        # The remaining cases cover 2 MiB through 16 MiB rows.
        var t_boundary_over = run_shape(
            ctx,
            String("boundary C128 512  "),
            1,
            128,
            512 * 512,
            32,
            rows_to_test=1,
        )
        var t_row_2mib = run_shape(
            ctx,
            String("row2mib C512 256   "),
            1,
            512,
            256 * 256,
            32,
            rows_to_test=1,
        )
        var t_row_4mib = run_shape(
            ctx,
            String("row4mib C256 512   "),
            1,
            256,
            512 * 512,
            32,
            rows_to_test=17,
        )
        var t_row_8mib = run_shape(
            ctx,
            String("row8mib C128 1024 "),
            1,
            128,
            1024 * 1024,
            32,
            rows_to_test=1,
        )
        var t_row_16mib = run_shape(
            ctx,
            String("row16mib C256 1024 "),
            1,
            256,
            1024 * 1024,
            32,
            rows_to_test=1,
        )

        var all_ok = (
            t_512_mid
            and t_512_up1
            and t_512_c256
            and t_1024_first
            and t_batch
            and t_tail
            and t_single_group
            and t_boundary_over
            and t_row_2mib
            and t_row_4mib
            and t_row_8mib
            and t_row_16mib
        )
        print("")
        print("==== summary ====")
        print("  dev512 C512 64x64       : ", "PASS" if t_512_mid else "FAIL")
        print("  dev512 C512 128         : ", "PASS" if t_512_up1 else "FAIL")
        print("  dev512 C256 256         : ", "PASS" if t_512_c256 else "FAIL")
        print(
            "  dev1024 first row       : ", "PASS" if t_1024_first else "FAIL"
        )
        print("  batch2 C512 64x64       : ", "PASS" if t_batch else "FAIL")
        print("  tail sp=100             : ", "PASS" if t_tail else "FAIL")
        print(
            "  single group            : ", "PASS" if t_single_group else "FAIL"
        )
        print(
            "  boundary C128 512x512   : ",
            "PASS" if t_boundary_over else "FAIL",
        )
        print("  row2mib C512 256x256    : ", "PASS" if t_row_2mib else "FAIL")
        print("  row4mib C256 512x512    : ", "PASS" if t_row_4mib else "FAIL")
        print("  row8mib C128 1024x1024  : ", "PASS" if t_row_8mib else "FAIL")
        print("  row16mib C256 1024x1024 : ", "PASS" if t_row_16mib else "FAIL")

        if not all_ok:
            exit(1)
