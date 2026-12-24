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
"""Column-parallel TP linear across 4 ranks: matmul + all-gather (TP=4).

Same Megatron `ColumnParallelLinear` pattern as the 2-rank test, scaled to 4
devices. The input `X [M, K]` is replicated; the weight `W [K, N]` is sharded
along its columns into 4 pieces (`W_r = W[:, r*N/4:(r+1)*N/4]`). Each rank
computes `Y_r = X @ W_r` ([M, N/4]) locally, then a discrete `all_gather`
distributes every shard to every rank.

The discrete (per-peer-buffer) all-gather is the form this SDK build supports:
each rank's matmul writes `Y_r` into its own slot `dst_bufs[rank]` (`src_buf`
aliases it), peer slots start zeroed, and after the call every rank holds
`dst_bufs[i] = Y_i` for all `i`. The gathered output is `[P, M, N/P]` block
layout (rank-major column shards). We verify each block `r` against the CPU
column-slice matmul `X @ W[:, r-slice]`.
"""

from common import print_separator, print_test_header
from qaic_test_utils import (
    TPRankArgs,
    run_n_ranks_raw,
    fill_fp16_seeded,
    extract_col_block,
    alloc_dev_fp16,
    compile_and_load_hmx_matmul,
    run_hmx_matmul,
    cpu_matmul_f16,
    verify_matmul_f16,
    print_verify_result,
)

from std.testing import TestSuite, assert_true

from qaic_max.host.qccl import (
    QAicSemaphoreWaitList,
    QCCL_DTYPE_FLOAT16,
    QAIC_SEM_CHK_GE,
    qaic_jit_semaphore_wait,
    qccl_all_gather_discrete,
)
from qaic_max.host.qaic import (
    QAicBuf,
    qaic_copy_jit_buffer,
    qaic_release_jit_buffer,
    qaic_release_jit_function,
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
)

# LLM-tile shapes: M tokens x K hidden -> N output cols, sharded across P=4.
comptime N_RANKS: Int = 4
comptime M: Int = 32  # tokens (sequence length)
comptime K: Int = 128  # input hidden dim (replicated)
comptime N: Int = 256  # output dim (sharded across ranks)
comptime N_SHARD: Int = N // N_RANKS  # 64 (>= 32, crouton-aligned)

comptime SEED_X: UInt32 = 0x0BAD_CAFE
comptime SEED_W: UInt32 = 0x5EED_1234
comptime X_SCALE: Float64 = 1.0
comptime W_SCALE: Float64 = 1.0

# Pure data movement after a single matmul (no reduction) — only the matmul's
# FP16-output rounding contributes error.
comptime REL_TOL: Float32 = 0.05


def rank_fn(args: TPRankArgs) raises -> Int:
    var ctx = args.ctx
    var rank = Int(args.rank)

    # Full inputs, materialized identically on every rank via fixed seeds.
    var x_full = List(length=M * K, fill=Float16(0))
    var w_full = List(length=K * N, fill=Float16(0))
    fill_fp16_seeded(x_full.unsafe_ptr(), M * K, SEED_X, X_SCALE)
    fill_fp16_seeded(w_full.unsafe_ptr(), K * N, SEED_W, W_SCALE)

    # This rank's output-column weight shard, carved contiguous.
    var w_shard = List(length=K * N_SHARD, fill=Float16(0))
    extract_col_block(
        w_full.unsafe_ptr(), w_shard.unsafe_ptr(), K, N, rank * N_SHARD, N_SHARD
    )

    var jit_func = compile_and_load_hmx_matmul(ctx)
    var x_buf = alloc_dev_fp16(ctx, args.jit_device, M * K)
    var w_buf = alloc_dev_fp16(ctx, args.jit_device, K * N_SHARD)

    # One gather slot per rank; this rank's matmul writes its own slot in place,
    # the SDK fills the peer slots.
    var dst_bufs = List(
        length=N_RANKS,
        fill_with=lambda (_r: Int) raises {ctx, args} -> QAicBuf: (
            alloc_dev_fp16(ctx, args.jit_device, M * N_SHARD)
        ),
    )
    var src_buf = dst_bufs[rank]

    qaic_copy_jit_buffer(
        x_buf,
        x_full.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(M * K * 2),
        QAIC_COPY_TO_DEVICE,
    )
    qaic_copy_jit_buffer(
        w_buf,
        w_shard.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(K * N_SHARD * 2),
        QAIC_COPY_TO_DEVICE,
    )

    # Zero every peer slot so it cleanly receives the peer's contribution.
    var zeros = List(length=M * N_SHARD, fill=Float16(0))
    for r in range(N_RANKS):
        if r != rank:
            qaic_copy_jit_buffer(
                dst_bufs[r],
                zeros.unsafe_ptr().unsafe_bitcast[UInt8](),
                UInt64(M * N_SHARD * 2),
                QAIC_COPY_TO_DEVICE,
            )

    # Local output shard: Y_r = X @ W_r  ([M, N/P]) into this rank's slot.
    run_hmx_matmul(
        ctx, args.jit_device, jit_func, src_buf, x_buf, w_buf, M, K, N_SHARD
    )

    var dst_offsets = List(length=N_RANKS, fill=UInt64(0))

    var null_wait = Optional[
        Pointer[QAicSemaphoreWaitList, ImmUnsafeAnyOrigin]
    ]()
    qccl_all_gather_discrete(
        args.stream,
        src_buf,
        0,
        dst_bufs.unsafe_ptr().as_unsafe_any_origin(),
        dst_offsets.unsafe_ptr().as_unsafe_any_origin(),
        QCCL_DTYPE_FLOAT16,
        UInt64(M * N_SHARD),
        args.comm,
        null_wait,
        args.signal_list_ptr,
    )
    qaic_jit_semaphore_wait(args.done_sem, QAIC_SEM_CHK_GE, 1)

    # Verify each gathered block r against the CPU column-slice X @ W[:, r-slice].
    var errors = 0
    var gathered = List(length=M * N_SHARD, fill=Float16(0))
    var expected = List(length=M * N_SHARD, fill=Float16(0))
    var w_r = List(length=K * N_SHARD, fill=Float16(0))
    for r in range(N_RANKS):
        qaic_copy_jit_buffer(
            dst_bufs[r],
            gathered.unsafe_ptr().unsafe_bitcast[UInt8](),
            UInt64(M * N_SHARD * 2),
            QAIC_COPY_FROM_DEVICE,
        )
        extract_col_block(
            w_full.unsafe_ptr(), w_r.unsafe_ptr(), K, N, r * N_SHARD, N_SHARD
        )
        cpu_matmul_f16(
            x_full.unsafe_ptr(),
            w_r.unsafe_ptr(),
            expected.unsafe_ptr(),
            M,
            K,
            N_SHARD,
        )
        var res = verify_matmul_f16(
            gathered.unsafe_ptr(),
            expected.unsafe_ptr(),
            M * N_SHARD,
            rel_tol=REL_TOL,
        )
        print("[rank", args.rank, "] TP=4 gathered block", r, "vs X@W shard", r)
        print_verify_result(res, M * N_SHARD)
        errors += res.errors

    for r in range(N_RANKS):
        qaic_release_jit_buffer(ctx, dst_bufs[r])
    # The submitted all-gather holds an untracked pointer to dst_offsets.
    _ = dst_offsets^
    qaic_release_jit_buffer(ctx, x_buf)
    qaic_release_jit_buffer(ctx, w_buf)
    qaic_release_jit_function(jit_func)
    return errors


def test_qaic_tp4_column_parallel_all_gather() raises:
    print_test_header(
        "TP=4 Column-Parallel Linear + AllGather (FP16, M=32 K=128 N=256, 4"
        " ranks)"
    )
    print()
    var ok = run_n_ranks_raw[rank_fn](
        "column-parallel linear: X@W_shard + all_gather_discrete",
        N_RANKS,
    )
    print()
    print_separator()
    if ok:
        print("TEST PASSED!")
    else:
        print("TEST FAILED!")
    assert_true(ok)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
