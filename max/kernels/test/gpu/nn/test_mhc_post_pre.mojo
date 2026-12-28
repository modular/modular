# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from std.math import ceildiv, sqrt
from std.random import randn, random_float64, seed

from layout import Idx, TileTensor, row_major
from max.gpu.host import DeviceContext
from nn.mhc import (
    mhc_post,
    mhc_post_block_size,
    mhc_post_pre,
    mhc_pre,
    mhc_pre_launch_config,
)
from std.testing import assert_true
from std.utils.numerics import nan

comptime hc = 4
comptime mix_width = 2 * hc + hc * hc
comptime sinkhorn_iters = 20
comptime hc_eps = Float32(1e-6)
comptime rms_eps = Float32(1e-5)
comptime norm_eps = Float32(1e-5)


def _fused(num_rows: Int, hidden: Int, force_k_splits: Int) raises -> Bool:
    """Mirrors `mhc_post_pre`'s choice of the fused launch."""
    var ks = mhc_pre_launch_config(num_rows, hidden, force_k_splits)[1]
    return ks > 1 and ceildiv(hc * hidden // ks // 64, hc) <= 2


def check_post_pre[
    hidden: Int, fn_dtype: DType, has_norm: Bool
](ctx: DeviceContext, num_rows: Int, force_k_splits: Int = 0) raises -> Bool:
    """Checks `mhc_post_pre` against `mhc_post` then `mhc_pre`, bit for bit.

    Every output starts as NaN, so a store the fused launch skips cannot pass.
    Returns whether the fused launch ran.
    """
    comptime K = hc * hidden
    var n_streams = num_rows * hc * hidden
    var n_gate = num_rows * hc
    var n_comb = num_rows * hc * hc
    var n_coll = num_rows * hidden

    var streams_h = ctx.enqueue_create_host_buffer[.bfloat16](n_streams)
    var y_h = ctx.enqueue_create_host_buffer[.bfloat16](n_coll)
    var post_prev_h = ctx.enqueue_create_host_buffer[.float32](n_gate)
    var comb_prev_h = ctx.enqueue_create_host_buffer[.float32](n_comb)
    var fn_h = ctx.enqueue_create_host_buffer[fn_dtype](mix_width * K)
    var base_h = ctx.enqueue_create_host_buffer[.float32](mix_width)
    var scale_h = ctx.enqueue_create_host_buffer[.float32](3)
    var gamma_h = ctx.enqueue_create_host_buffer[.bfloat16](hidden)
    randn[.bfloat16](streams_h.unsafe_ptr(), n_streams, 0.0, 3.0)
    randn[.bfloat16](y_h.unsafe_ptr(), n_coll, 0.0, 1.0)
    randn[fn_dtype](
        fn_h.unsafe_ptr(), mix_width * K, 0.0, 1.0 / sqrt(Float64(K))
    )
    for i in range(n_gate):
        post_prev_h[i] = Float32(random_float64(0, 2))
    for i in range(n_comb):
        comb_prev_h[i] = Float32(random_float64(0.01, 1)) / 2
    for i in range(mix_width):
        base_h[i] = Float32(0.5 * random_float64(-1.7, 1.7))
    scale_h[0] = 0.5
    scale_h[1] = 0.5
    scale_h[2] = 1.0
    for i in range(hidden):
        gamma_h[i] = Float32(1 + 0.05 * random_float64(-1.7, 1.7)).cast[
            .bfloat16
        ]()

    var streams_d = ctx.enqueue_create_buffer[.bfloat16](n_streams)
    var y_d = ctx.enqueue_create_buffer[.bfloat16](n_coll)
    var post_prev_d = ctx.enqueue_create_buffer[.float32](n_gate)
    var comb_prev_d = ctx.enqueue_create_buffer[.float32](n_comb)
    var fn_d = ctx.enqueue_create_buffer[fn_dtype](mix_width * K)
    var base_d = ctx.enqueue_create_buffer[.float32](mix_width)
    var scale_d = ctx.enqueue_create_buffer[.float32](3)
    comptime gamma_size = hidden if has_norm else 1
    var gamma_d = ctx.enqueue_create_buffer[.bfloat16](hidden)
    ctx.enqueue_copy(streams_d, streams_h)
    ctx.enqueue_copy(y_d, y_h)
    ctx.enqueue_copy(post_prev_d, post_prev_h)
    ctx.enqueue_copy(comb_prev_d, comb_prev_h)
    ctx.enqueue_copy(fn_d, fn_h)
    ctx.enqueue_copy(base_d, base_h)
    ctx.enqueue_copy(scale_d, scale_h)
    ctx.enqueue_copy(gamma_d, gamma_h)

    # Outputs of the reference (`_a`) and the fused op (`_b`).
    var out_a = ctx.enqueue_create_buffer[.bfloat16](n_streams)
    var out_b = ctx.enqueue_create_buffer[.bfloat16](n_streams)
    var post_a = ctx.enqueue_create_buffer[.float32](n_gate)
    var post_b = ctx.enqueue_create_buffer[.float32](n_gate)
    var pre_a = ctx.enqueue_create_buffer[.float32](n_gate)
    var pre_b = ctx.enqueue_create_buffer[.float32](n_gate)
    var comb_a = ctx.enqueue_create_buffer[.float32](n_comb)
    var comb_b = ctx.enqueue_create_buffer[.float32](n_comb)
    var coll_a = ctx.enqueue_create_buffer[.bfloat16](n_coll)
    var coll_b = ctx.enqueue_create_buffer[.bfloat16](n_coll)
    out_a.enqueue_fill(nan[.bfloat16]())
    out_b.enqueue_fill(nan[.bfloat16]())
    post_a.enqueue_fill(nan[.float32]())
    post_b.enqueue_fill(nan[.float32]())
    pre_a.enqueue_fill(nan[.float32]())
    pre_b.enqueue_fill(nan[.float32]())
    comb_a.enqueue_fill(nan[.float32]())
    comb_b.enqueue_fill(nan[.float32]())
    coll_a.enqueue_fill(nan[.bfloat16]())
    coll_b.enqueue_fill(nan[.bfloat16]())

    var streams_t = TileTensor(
        streams_d, row_major((num_rows, Idx[hc], Idx[hidden]))
    ).as_imm()
    var y_t = TileTensor(y_d, row_major((num_rows, Idx[hidden]))).as_imm()
    var post_prev_t = TileTensor(
        post_prev_d, row_major((num_rows, Idx[hc]))
    ).as_imm()
    var comb_prev_t = TileTensor(
        comb_prev_d, row_major((num_rows, Idx[hc], Idx[hc]))
    ).as_imm()
    var fn_t = TileTensor(fn_d, row_major((Idx[mix_width], Idx[K]))).as_imm()
    var base_t = TileTensor(base_d, row_major((Idx[mix_width],))).as_imm()
    var scale_t = TileTensor(scale_d, row_major((Idx[3],))).as_imm()
    var gamma_t = TileTensor(gamma_d, row_major((Idx[gamma_size],))).as_imm()

    mhc_post[
        hc_mult=hc,
        hidden_size=hidden,
        block_size=mhc_post_block_size[.bfloat16, hidden](),
    ](
        TileTensor(out_a, row_major((num_rows, Idx[hc], Idx[hidden]))),
        streams_t,
        y_t,
        post_prev_t,
        comb_prev_t,
        ctx,
    )
    mhc_pre[
        hc_mult=hc,
        hidden_size=hidden,
        hc_sinkhorn_iters=sinkhorn_iters,
        has_norm=has_norm,
    ](
        TileTensor(post_a, row_major((num_rows, Idx[hc]))),
        TileTensor(comb_a, row_major((num_rows, Idx[hc], Idx[hc]))),
        TileTensor(coll_a, row_major((num_rows, Idx[hidden]))),
        TileTensor(pre_a, row_major((num_rows, Idx[hc]))),
        TileTensor(out_a, row_major((num_rows, Idx[hc], Idx[hidden]))).as_imm(),
        fn_t,
        base_t,
        scale_t,
        gamma_t,
        rms_eps,
        hc_eps,
        norm_eps,
        ctx,
        force_k_splits=force_k_splits,
    )
    mhc_post_pre[
        hc_mult=hc,
        hidden_size=hidden,
        hc_sinkhorn_iters=sinkhorn_iters,
        has_norm=has_norm,
    ](
        TileTensor(out_b, row_major((num_rows, Idx[hc], Idx[hidden]))),
        TileTensor(post_b, row_major((num_rows, Idx[hc]))),
        TileTensor(comb_b, row_major((num_rows, Idx[hc], Idx[hc]))),
        TileTensor(coll_b, row_major((num_rows, Idx[hidden]))),
        TileTensor(pre_b, row_major((num_rows, Idx[hc]))),
        streams_t,
        y_t,
        post_prev_t,
        comb_prev_t,
        fn_t,
        base_t,
        scale_t,
        gamma_t,
        rms_eps,
        hc_eps,
        norm_eps,
        ctx,
        force_k_splits=force_k_splits,
    )

    var oa = ctx.enqueue_create_host_buffer[.bfloat16](n_streams)
    var ob = ctx.enqueue_create_host_buffer[.bfloat16](n_streams)
    var pa = ctx.enqueue_create_host_buffer[.float32](n_gate)
    var pb = ctx.enqueue_create_host_buffer[.float32](n_gate)
    var ra = ctx.enqueue_create_host_buffer[.float32](n_gate)
    var rb = ctx.enqueue_create_host_buffer[.float32](n_gate)
    var ca = ctx.enqueue_create_host_buffer[.float32](n_comb)
    var cb = ctx.enqueue_create_host_buffer[.float32](n_comb)
    var la = ctx.enqueue_create_host_buffer[.bfloat16](n_coll)
    var lb = ctx.enqueue_create_host_buffer[.bfloat16](n_coll)
    ctx.enqueue_copy(oa, out_a)
    ctx.enqueue_copy(ob, out_b)
    ctx.enqueue_copy(pa, post_a)
    ctx.enqueue_copy(pb, post_b)
    ctx.enqueue_copy(ra, pre_a)
    ctx.enqueue_copy(rb, pre_b)
    ctx.enqueue_copy(ca, comb_a)
    ctx.enqueue_copy(cb, comb_b)
    ctx.enqueue_copy(la, coll_a)
    ctx.enqueue_copy(lb, coll_b)
    ctx.synchronize()

    var ok = True
    for i in range(n_streams):
        ok = ok and oa[i].to_bits() == ob[i].to_bits()
    for i in range(n_gate):
        ok = ok and pa[i].to_bits() == pb[i].to_bits()
        ok = ok and ra[i].to_bits() == rb[i].to_bits()
    for i in range(n_comb):
        ok = ok and ca[i].to_bits() == cb[i].to_bits()
    for i in range(n_coll):
        ok = ok and la[i].to_bits() == lb[i].to_bits()
    assert_true(
        ok,
        String(
            "mhc_post_pre differs from mhc_post + mhc_pre: hidden=",
            hidden,
            " rows=",
            num_rows,
            " force_k_splits=",
            force_k_splits,
        ),
    )
    return _fused(num_rows, hidden, force_k_splits)


def main() raises:
    seed(0)
    var fused_runs = 0
    with DeviceContext() as ctx:
        # Decode-sized batches at the default split, where Mach's one-row and
        # MTP verify steps land, and a tail block of 16 rows.
        for num_rows in [1, 2, 6, 15, 16, 17, 33, 128]:
            if check_post_pre[4096, .float32, True](ctx, num_rows):
                fused_runs += 1
            if check_post_pre[4096, .bfloat16, True](ctx, num_rows):
                fused_runs += 1
            if check_post_pre[4096, .bfloat16, False](ctx, num_rows):
                fused_runs += 1
        # Forced splits across the fused band (one and two steps per wave) and
        # the unfused neighbours.
        for k_splits in [1, 2, 16, 32, 64, 128, 256]:
            for num_rows in [1, 7, 17]:
                if check_post_pre[4096, .float32, True](
                    ctx, num_rows, k_splits
                ):
                    fused_runs += 1
        # A slice with an odd step count masks its last step.
        for num_rows in [1, 17]:
            if check_post_pre[5120, .float32, True](ctx, num_rows, 64):
                fused_runs += 1
            if check_post_pre[5120, .bfloat16, False](ctx, num_rows, 64):
                fused_runs += 1
        for num_rows in [1, 17]:
            if check_post_pre[3072, .float32, True](ctx, num_rows, 64):
                fused_runs += 1
            if check_post_pre[8192, .bfloat16, True](ctx, num_rows, 256):
                fused_runs += 1
            if check_post_pre[1024, .bfloat16, False](ctx, num_rows, 16):
                fused_runs += 1
        # Large batches take the unfused sequence.
        for num_rows in [256, 1024, 3000]:
            _ = check_post_pre[4096, .bfloat16, True](ctx, num_rows)
    assert_true(fused_runs > 40, "the fused launch did not run")
    print("PASS fused_runs=", fused_runs)
