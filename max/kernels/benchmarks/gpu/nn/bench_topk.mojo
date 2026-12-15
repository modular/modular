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

from std.math import ceildiv, cos, log, pi, sin
from std.random import random_float64

from max.algorithm.reduction import max as reduce_max
from max.benchmark import bencher_iter_custom
from std.benchmark import (
    Bench,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
)
from max.gpu.host import DeviceContext, FuncAttribute, default_accelerator
from max.gpu.primitives.grid_controls import PDLLevel, pdl_launch_attributes
from std.collections import OptionalReg
from internal_utils import arg_parse

from layout import Coord, Idx, TileTensor, row_major

from nn.topk import (
    _top_k_cpu,
    _topk_gpu,
    _topk_stage2,
    _topk_stage2_smem_budget,
    _topk_stage2_smem_bytes,
    _topk_topp_sampling_fi,
    topk_gpu,
)
from nn.sampling import topk_topp_masked_probs, topk_topp_sampling_from_prob
from nn.topk_bitonic import (
    PERSISTENT_TOPK_MAX_N,
    persistent_topk_block,
)
from std.testing import assert_almost_equal, assert_equal

from std.utils import IndexList
from std.sys import (
    size_of,
    get_defined_int,
    get_defined_bool,
    get_defined_dtype,
)


def bench_topk_batched[
    dtype: DType, out_idx_type: DType, rank: Int
](
    ctx: DeviceContext[],
    mut m: Bench,
    test_case: TestCase,
    fill_fn_name: String,
    top_p: Float32 = 1.0,
    dispatch: Int = 0,
) raises:
    """Benchmarks a rank-2 top-k selection.

    `dispatch` selects the entry point, so the single-warp fast path and the
    two-stage path can be A/B'd at one shape without rebuilding:

    - 0: `_topk_gpu`, the two-stage kernels directly. The historical behavior.
    - 1: the public `topk_gpu` with the partitioning left to its dispatch, so
      a short row with a small k reaches `_topk_warp`.
    - 2: the public `topk_gpu` with `num_blocks_per_input` pinned, which the
      dispatch honors by staying on the two-stage path. This is the control
      arm for 1: same entry point, same temporary allocations, old kernels.
    """
    # Fetch arguments

    var batch_size = test_case.batch_size
    var N = test_case.N
    var K = test_case.K
    var block_size = test_case.block_size
    var num_blocks_per_input = test_case.num_blocks_per_input
    comptime largest = test_case.largest
    comptime sampling = test_case.sampling
    # Instantiate data in host memory
    var out_idx_len = 1 if sampling else K

    var in_size = batch_size * N
    var topk_vals_size = batch_size * K
    var topk_idxs_size = batch_size * out_idx_len

    var in_buffer_ptr = List(length=in_size, fill=Scalar[dtype](0))
    var topk_vals_ptr = List(length=topk_vals_size, fill=Scalar[dtype](0))
    var topk_idxs_ptr = List(
        length=topk_idxs_size, fill=Scalar[out_idx_type](0)
    )

    var in_buffer = TileTensor(
        in_buffer_ptr,
        row_major(batch_size, N),
    )
    var topk_vals = TileTensor(
        topk_vals_ptr,
        row_major(batch_size, K),
    )
    var topk_idxs = TileTensor(
        topk_idxs_ptr, row_major(batch_size, out_idx_len)
    )

    # Fill the buffer
    fill_buffer[rank, dtype](in_buffer, fill_fn_name)

    # Move data to device
    var device_in_buffer = ctx.enqueue_create_buffer[dtype](in_size)
    var device_out_vals_buffer = ctx.enqueue_create_buffer[dtype](
        topk_vals_size
    )
    var device_out_idxs_buffer = ctx.enqueue_create_buffer[out_idx_type](
        topk_idxs_size
    )

    var device_in = TileTensor(device_in_buffer, row_major(batch_size, N))
    var device_out_vals = TileTensor(
        device_out_vals_buffer,
        row_major(batch_size, K),
    )
    var device_out_idxs = TileTensor(
        device_out_idxs_buffer, row_major(batch_size, out_idx_len)
    )

    if not num_blocks_per_input:
        num_blocks_per_input = min(ceildiv(N, block_size), 8)

    var local_topk_size = batch_size * num_blocks_per_input * K
    var device_local_topk_vals_buffer = ctx.enqueue_create_buffer[dtype](
        local_topk_size
    )
    var device_local_topk_idxs_buffer = ctx.enqueue_create_buffer[out_idx_type](
        local_topk_size
    )

    var device_local_topk_vals = TileTensor(
        device_local_topk_vals_buffer,
        row_major(batch_size, num_blocks_per_input * K),
    )
    var device_local_topk_idxs = TileTensor(
        device_local_topk_idxs_buffer,
        row_major(batch_size, num_blocks_per_input * K),
    )

    ctx.enqueue_copy(device_in_buffer, in_buffer_ptr)

    var K_dev_buffer = ctx.enqueue_create_buffer[.int64](batch_size)
    var k = TileTensor(K_dev_buffer, row_major(batch_size))
    var K_host_ptr = List(length=batch_size, fill=Int64(K))
    var K_host_buffer = TileTensor(K_host_ptr, row_major(batch_size))

    var max_k = Int(reduce_max(K_host_buffer.as_span()))

    ctx.enqueue_copy(K_dev_buffer, K_host_ptr)

    # Top-p buffer.
    var top_p_dev_buffer = ctx.enqueue_create_buffer[.float32](batch_size)
    var top_p_host_ptr = List(length=batch_size, fill=top_p)
    ctx.enqueue_copy(top_p_dev_buffer, top_p_host_ptr)
    var top_p_tt = TileTensor(top_p_dev_buffer, row_major(batch_size))

    ctx.synchronize()

    @inline(.always)
    def bench_func(
        mut b: Bencher,
    ) {var K_dev_buffer, var top_p_dev_buffer, imm,}:
        @inline(.always)
        def kernel_launch(ctx: DeviceContext[]) raises {imm}:
            var k_imm = (
                k.reshape(row_major(Int64(batch_size)))
                .as_unsafe_any_origin()
                .as_imm()
            )
            var top_p_imm = top_p_tt.as_unsafe_any_origin().as_imm()
            if dispatch == 0:
                _topk_gpu[sampling=sampling, largest=largest](
                    ctx,
                    max_k,
                    device_in,
                    device_local_topk_vals,
                    device_local_topk_idxs,
                    device_out_vals,
                    device_out_idxs,
                    k=k_imm,
                    block_size=block_size,
                    num_blocks_per_input=num_blocks_per_input,
                    top_p=top_p_imm,
                )
            else:
                var pinned = (
                    Optional[Int](num_blocks_per_input) if dispatch
                    == 2 else Optional[Int]()
                )
                topk_gpu[sampling=sampling, largest=largest](
                    ctx,
                    max_k,
                    device_in.as_unsafe_any_origin().as_imm(),
                    device_out_vals,
                    device_out_idxs,
                    block_size=block_size,
                    num_blocks_per_input=pinned,
                    k=k_imm,
                    top_p=top_p_imm,
                )

        bencher_iter_custom(b, kernel_launch, ctx)

    var kernel_name = String(
        "bench-topk",
        "/N=",
        N,
        "/K=",
        K,
        "/batch_size=",
        batch_size,
        "/dispatch=",
        dispatch,
    )

    var num_bytes = device_in.num_elements() * size_of[dtype]()
    m.bench_function(
        bench_func,
        BenchId(kernel_name),
        [ThroughputMeasure(BenchMetric.bytes, num_bytes)],
    )

    # Copy results back to host
    ctx.enqueue_copy(topk_vals_ptr, device_out_vals_buffer)
    ctx.enqueue_copy(topk_idxs_ptr, device_out_idxs_buffer)
    ctx.synchronize()

    # ASSERT equality with CPU topk kernel reference
    comptime if not sampling:
        var topk_vals_cpu_ptr = List(
            length=topk_vals_size, fill=Scalar[dtype](0)
        )
        var topk_idxs_cpu_ptr = List(length=topk_vals_size, fill=Int64(0))
        var topk_vals_cpu = TileTensor(
            topk_vals_cpu_ptr, row_major(batch_size, K)
        )
        var topk_idxs_cpu = TileTensor(
            topk_idxs_cpu_ptr, row_major(batch_size, K)
        )

        _top_k_cpu[dtype=dtype, out_idx_type=DType.int64, largest=largest](
            in_buffer,
            max_k,
            rank - 1,
            topk_vals_cpu,
            topk_idxs_cpu,
            1,
            True,
            k=K_host_buffer.as_unsafe_any_origin().as_imm(),
        )

        for i in range(topk_vals.num_elements()):
            assert_almost_equal(
                topk_vals_ptr[i],
                topk_vals_cpu_ptr[i],
            )

            comptime if dtype == .float32:
                assert_equal(
                    topk_idxs_ptr[i],
                    topk_idxs_cpu_ptr[i].cast[out_idx_type](),
                )
        _ = topk_idxs_cpu_ptr^
        _ = topk_vals_cpu_ptr^

    # Consume device buffers
    _ = device_in_buffer^
    _ = device_out_vals_buffer^
    _ = device_out_idxs_buffer^
    _ = device_local_topk_vals_buffer^
    _ = device_local_topk_idxs_buffer^
    _ = K_dev_buffer^
    _ = top_p_dev_buffer^
    _ = top_p_host_ptr^
    _ = K_host_ptr^
    _ = topk_idxs_ptr^
    _ = topk_vals_ptr^
    _ = in_buffer_ptr^


def bench_topk_stage2[
    dtype: DType, out_idx_type: DType
](ctx: DeviceContext[], mut m: Bench, test_case: TestCase) raises:
    """Benchmarks `_topk_stage2` alone, on stage-1-shaped candidate buffers.

    The entries above time stage 1, stage 2 and both launches together. This one
    launches the merge kernel by itself, which is what a change to the candidate
    ordering moves, so the two arms separate the kernel's own cost from the
    stage-1 scan it is paired with.

    The candidates are filled the way stage 1 leaves them: `num_blocks_per_input`
    runs of `K` non-increasing values per row.
    """
    comptime sampling = test_case.sampling
    comptime largest = test_case.largest
    var batch_size = test_case.batch_size
    var K = test_case.K
    var block_size = test_case.block_size
    var num_blocks_per_input = test_case.num_blocks_per_input
    if not num_blocks_per_input:
        num_blocks_per_input = min(ceildiv(test_case.N, block_size), 8)
    var num_cand = num_blocks_per_input * K

    var local_vals_host = List(
        length=batch_size * num_cand, fill=Scalar[dtype](0)
    )
    var local_idxs_host = List(
        length=batch_size * num_cand, fill=Scalar[out_idx_type](0)
    )
    for b in range(batch_size):
        for block in range(num_blocks_per_input):
            for i in range(K):
                var at = (b * num_blocks_per_input + block) * K + i
                # Each block's run is non-increasing, as stage 1 emits it.
                local_vals_host[at] = Scalar[dtype](
                    Float32(1_000_000 - (block * K + i))
                )
                local_idxs_host[at] = Scalar[out_idx_type](block * K + i)

    var local_vals_buf = ctx.enqueue_create_buffer[dtype](batch_size * num_cand)
    var local_idxs_buf = ctx.enqueue_create_buffer[out_idx_type](
        batch_size * num_cand
    )
    ctx.enqueue_copy(local_vals_buf, local_vals_host)
    ctx.enqueue_copy(local_idxs_buf, local_idxs_host)

    var out_len = 1 if sampling else K
    var out_vals_buf = ctx.enqueue_create_buffer[dtype](batch_size * K)
    var out_idxs_buf = ctx.enqueue_create_buffer[out_idx_type](
        batch_size * out_len
    )

    var smem_bytes = _topk_stage2_smem_bytes[dtype](K, num_blocks_per_input)
    var func_attr = OptionalReg[FuncAttribute]()
    comptime if ctx.target.is_nvidia_gpu():
        func_attr = FuncAttribute.MAX_DYNAMIC_SHARED_SIZE_BYTES(
            UInt32(max(_topk_stage2_smem_budget[dtype](ctx), smem_bytes))
        )
    ctx.synchronize()

    @inline(.always)
    def bench_func(mut b: Bencher) raises {imm}:
        @inline(.always)
        def kernel_launch(dctx: DeviceContext[]) raises {imm}:
            comptime kernel = _topk_stage2[
                dtype, out_idx_type, sampling, largest
            ]
            dctx.enqueue_function[kernel](
                Optional[ImmPointer[Int64, ImmAnyOrigin]](),
                Int32(K),
                Int32(num_blocks_per_input),
                local_vals_buf,
                local_idxs_buf,
                out_vals_buf,
                out_idxs_buf,
                Optional[ImmPointer[Float32, ImmAnyOrigin]](),
                Optional[ImmPointer[Float32, ImmAnyOrigin]](),
                Optional[ImmPointer[Float32, ImmAnyOrigin]](),
                Optional[ImmPointer[UInt64, ImmAnyOrigin]](),
                Optional[MutPointer[Int8, MutAnyOrigin]](),
                grid_dim=batch_size,
                block_dim=block_size,
                shared_mem_bytes=smem_bytes,
                func_attribute=func_attr,
                attributes=pdl_launch_attributes(PDLLevel.ON),
            )

        bencher_iter_custom(b, kernel_launch, ctx)

    m.bench_function(
        bench_func,
        BenchId(
            String(
                "bench-topk-stage2",
                "/N=",
                test_case.N,
                "/K=",
                K,
                "/batch_size=",
                batch_size,
                "/dispatch=3",
            )
        ),
    )

    _ = local_vals_host^
    _ = local_idxs_host^
    _ = local_vals_buf^
    _ = local_idxs_buf^
    _ = out_vals_buf^
    _ = out_idxs_buf^


def bench_topk_multi_rank[
    dtype: DType,
    rank: Int,
    out_idx_type: DType = .int,
](
    ctx: DeviceContext[],
    mut m: Bench,
    input_shape: IndexList[rank],
    test_case: TestCase,
    fill_fn_name: String,
) raises:
    # Fetch arguments
    # var input_shape = test_case.input_shape
    var K = test_case.K
    var block_size = test_case.block_size
    var num_blocks_per_input: Int = min(
        ceildiv(input_shape.flattened_length(), block_size), 8
    ) if not test_case.num_blocks_per_input else test_case.num_blocks_per_input

    comptime largest = test_case.largest
    comptime sampling = test_case.sampling
    # Instantiate data in host memory
    var out_idx_len = 1 if sampling else K
    var out_vals_shape = input_shape
    out_vals_shape[rank - 1] = K
    var out_idxs_shape = input_shape
    out_idxs_shape[rank - 1] = out_idx_len

    var in_size = input_shape.flattened_length()
    var out_vals_size = out_vals_shape.flattened_length()
    var out_idxs_size = out_idxs_shape.flattened_length()

    var in_buffer_ptr = List(length=in_size, fill=Scalar[dtype](0))
    var topk_vals_ptr = List(length=out_vals_size, fill=Scalar[dtype](0))
    var topk_idxs_ptr = List(length=out_idxs_size, fill=Scalar[out_idx_type](0))

    var in_buffer = TileTensor(in_buffer_ptr, row_major(Coord(input_shape)))
    var topk_vals = TileTensor(topk_vals_ptr, row_major(Coord(out_vals_shape)))
    var topk_idxs = TileTensor(topk_idxs_ptr, row_major(Coord(out_idxs_shape)))

    # Fill the buffer
    fill_buffer[rank, dtype](in_buffer, fill_fn_name)

    # Move data to device
    var device_in_buffer = ctx.enqueue_create_buffer[dtype](in_size)
    var device_out_vals_buffer = ctx.enqueue_create_buffer[dtype](out_vals_size)
    var device_out_idxs_buffer = ctx.enqueue_create_buffer[out_idx_type](
        out_idxs_size
    )

    var device_in = TileTensor(device_in_buffer, row_major(Coord(input_shape)))
    var device_out_vals = TileTensor(
        device_out_vals_buffer, row_major(Coord(out_vals_shape))
    )
    var device_out_idxs = TileTensor(
        device_out_idxs_buffer, row_major(Coord(out_idxs_shape))
    )

    ctx.enqueue_copy(device_in_buffer, in_buffer_ptr)
    var batch_size: Int

    comptime if rank == 1:
        batch_size = 1
    elif rank == 2:
        batch_size = input_shape[0]
    else:  # rank > 2
        var last_dim = input_shape[rank - 1]
        batch_size = input_shape.flattened_length() // last_dim

    var K_host_ptr = List(length=batch_size, fill=Int64(K))
    var K_host_buffer = TileTensor(K_host_ptr, row_major(batch_size))

    var K_dev_buffer = ctx.enqueue_create_buffer[.int64](batch_size)
    var k = TileTensor(K_dev_buffer, row_major(batch_size))
    ctx.enqueue_copy(K_dev_buffer, K_host_ptr)
    ctx.synchronize()
    var max_k = Int(reduce_max(K_host_buffer.as_span()))

    @inline(.always)
    def bench_func(mut b: Bencher) {var k, imm}:
        @inline(.always)
        def kernel_launch(ctx: DeviceContext[]) raises {imm}:
            topk_gpu[sampling=sampling, largest=largest](
                ctx,
                max_k,
                device_in,
                device_out_vals,
                device_out_idxs,
                k=k.reshape(row_major(Int64(batch_size)))
                .as_unsafe_any_origin()
                .as_imm(),
                block_size=block_size,
                num_blocks_per_input=num_blocks_per_input,
            )

        bencher_iter_custom(b, kernel_launch, ctx)

    var kernel_name = "topk-multirank"
    var num_bytes = device_in.num_elements() * size_of[dtype]()
    m.bench_function(
        bench_func,
        BenchId(kernel_name),
        [ThroughputMeasure(BenchMetric.bytes, num_bytes)],
    )

    # Copy results back to host
    ctx.enqueue_copy(topk_vals_ptr, device_out_vals_buffer)
    ctx.enqueue_copy(topk_idxs_ptr, device_out_idxs_buffer)
    ctx.synchronize()

    # ASSERT equality with CPU topk kernel reference
    comptime if not sampling:
        var topk_vals_cpu_ptr = List(
            length=out_vals_size, fill=Scalar[dtype](0)
        )
        var topk_idxs_cpu_ptr = List(length=out_vals_size, fill=Int64(0))
        var topk_vals_cpu = TileTensor(
            topk_vals_cpu_ptr, row_major(Coord(out_vals_shape))
        )
        var topk_idxs_cpu = TileTensor(
            topk_idxs_cpu_ptr, row_major(Coord(out_idxs_shape))
        )

        _top_k_cpu[dtype=dtype, out_idx_type=DType.int64, largest=largest](
            in_buffer,
            max_k,
            rank - 1,
            topk_vals_cpu,
            topk_idxs_cpu,
            1,
            True,
            k=K_host_buffer.as_unsafe_any_origin().as_imm(),
        )

        for i in range(topk_vals.num_elements()):
            assert_almost_equal(
                topk_vals_ptr[i],
                topk_vals_cpu_ptr[i],
            )

            comptime if dtype == .float32:
                assert_equal(
                    topk_idxs_ptr[i],
                    topk_idxs_cpu_ptr[i].cast[out_idx_type](),
                )
        _ = topk_idxs_cpu_ptr^
        _ = topk_vals_cpu_ptr^

    # Consume device buffers
    _ = device_in_buffer^
    _ = device_out_vals_buffer^
    _ = device_out_idxs_buffer^
    _ = K_dev_buffer^
    _ = K_host_ptr^
    _ = topk_idxs_ptr^
    _ = topk_vals_ptr^
    _ = in_buffer_ptr^


def bench_topk_fi[
    dtype: DType,
    out_idx_type: DType,
](
    ctx: DeviceContext[],
    mut m: Bench,
    test_case: TestCase,
    fill_fn_name: String,
    top_p: Float32 = 1.0,
    temperature: Float32 = 1.0,
) raises:
    var batch_size = test_case.batch_size
    var N = test_case.N
    var K = test_case.K

    var in_size = batch_size * N

    var in_buffer_ptr = List(length=in_size, fill=Scalar[dtype](0))
    var in_buffer = TileTensor(
        in_buffer_ptr,
        row_major(batch_size, N),
    )
    fill_buffer[2, dtype](in_buffer, fill_fn_name)

    # Device buffers.
    var device_in_buffer = ctx.enqueue_create_buffer[dtype](in_size)
    var device_out_idxs_buffer = ctx.enqueue_create_buffer[out_idx_type](
        batch_size
    )
    var device_temp_buffer = ctx.enqueue_create_buffer[.float32](batch_size)

    var device_in = TileTensor(device_in_buffer, row_major(batch_size, N))
    var device_out_idxs = TileTensor(
        device_out_idxs_buffer,
        row_major(batch_size, Idx[1]),
    )
    var temp_tt = TileTensor(device_temp_buffer, row_major(batch_size))

    ctx.enqueue_copy(device_in_buffer, in_buffer_ptr)

    # Fill temperature on device.
    var temp_host_ptr = List(length=batch_size, fill=temperature)
    ctx.enqueue_copy(device_temp_buffer, temp_host_ptr)

    # Create per-row seed buffer on device.
    var seed_device_buffer = ctx.enqueue_create_buffer[.uint64](batch_size)
    var seed_host_ptr = List(length=batch_size, fill=UInt64(0))
    for i in range(batch_size):
        seed_host_ptr[i] = UInt64(42 + i)
    ctx.enqueue_copy(seed_device_buffer, seed_host_ptr)
    ctx.synchronize()
    var seed_tt = TileTensor(seed_device_buffer, row_major(batch_size))

    @inline(.always)
    def bench_func(mut b: Bencher) {imm}:
        @inline(.always)
        def kernel_launch(ctx: DeviceContext[]) raises {imm}:
            _topk_topp_sampling_fi[dtype, out_idx_type](
                ctx,
                K,
                top_p,
                device_in,
                device_out_idxs,
                temperature=temp_tt.as_unsafe_any_origin().as_imm(),
                rng_seed=seed_tt.as_unsafe_any_origin().as_imm(),
            )

        bencher_iter_custom(b, kernel_launch, ctx)

    var kernel_name = String(
        "bench-topk-fi",
        "/N=",
        N,
        "/K=",
        K,
        "/batch_size=",
        batch_size,
        "/top_p=",
        top_p,
    )

    var num_bytes = device_in.num_elements() * size_of[dtype]()
    m.bench_function(
        bench_func,
        BenchId(kernel_name),
        [ThroughputMeasure(BenchMetric.bytes, num_bytes)],
    )

    _ = device_in_buffer^
    _ = device_out_idxs_buffer^
    _ = device_temp_buffer^
    _ = seed_device_buffer^
    _ = seed_host_ptr^
    _ = temp_host_ptr^
    _ = in_buffer_ptr^


def bench_topk_topp_dist[
    dtype: DType,
    out_idx_type: DType,
    emit_dist: Bool,
](
    ctx: DeviceContext[],
    mut m: Bench,
    test_case: TestCase,
    fill_fn_name: String,
    top_p: Float32 = 0.95,
    temperature: Float32 = 1.0,
    logit_sigma: Float64 = 2.0,
    num_coop_blocks: Int = 0,
    deterministic: Bool = False,
) raises:
    """Benchmarks the fused softmax + top-k/top-p sampler that spec decode uses.

    Shapes the run like `sampler.fused_token_sampling_with_dist`: raw logits in,
    per-row temperature / top-k / top-p, and (under `emit_dist`) the masked
    renormalized distribution written back alongside the sampled token. Running
    the same shape with `emit_dist` off isolates what the distribution costs,
    which is the cutoff search rather than the [batch, vocab] store.

    With `emit_dist` off the launch is the one-CTA-per-row sampler, which
    splits a row across `num_coop_blocks` blocks when the device has
    multiprocessors to spare. `num_coop_blocks=1` pins it back to one block per
    row, and 0 lets the launch size the group from the device.

    How many iterations the searches take depends on the shape of the softmax,
    so a fill that collapses it (iota puts all the mass on one token) measures
    nothing. `fill_normal` with `logit_sigma` is the realistic one.
    """
    var batch_size = test_case.batch_size
    var d = test_case.N
    var k = test_case.K

    var in_size = batch_size * d
    var in_buffer_ptr = List(length=in_size, fill=Scalar[dtype](0))
    var in_buffer = TileTensor(in_buffer_ptr, row_major(batch_size, d))
    fill_buffer[2, dtype](in_buffer, fill_fn_name, logit_sigma)

    var logits_dev = ctx.enqueue_create_buffer[dtype](in_size)
    ctx.enqueue_copy(logits_dev, in_buffer_ptr)

    var tokens_dev = ctx.enqueue_create_buffer[out_idx_type](batch_size)
    # Kept allocated but unused when `emit_dist` is off, so the two variants
    # differ only in the kernel's work.
    var dist_dev = ctx.enqueue_create_buffer[.float32](in_size)

    var temp_host = ctx.enqueue_create_host_buffer[.float32](batch_size)
    var top_p_host = ctx.enqueue_create_host_buffer[.float32](batch_size)
    var top_k_host = ctx.enqueue_create_host_buffer[out_idx_type](batch_size)
    var seed_host = ctx.enqueue_create_host_buffer[.uint64](batch_size)
    for row in range(batch_size):
        temp_host[row] = temperature
        top_p_host[row] = top_p
        top_k_host[row] = Scalar[out_idx_type](k)
        seed_host[row] = UInt64(42 + row)

    var temp_dev = ctx.enqueue_create_buffer[.float32](batch_size)
    var top_p_dev = ctx.enqueue_create_buffer[.float32](batch_size)
    var top_k_dev = ctx.enqueue_create_buffer[out_idx_type](batch_size)
    var seed_dev = ctx.enqueue_create_buffer[.uint64](batch_size)
    ctx.enqueue_copy(temp_dev, temp_host)
    ctx.enqueue_copy(top_p_dev, top_p_host)
    ctx.enqueue_copy(top_k_dev, top_k_host)
    ctx.enqueue_copy(seed_dev, seed_host)
    ctx.synchronize()

    @inline(.always)
    def bench_func(mut b: Bencher) {mut tokens_dev, mut dist_dev, imm}:
        @inline(.always)
        def kernel_launch(
            ctx: DeviceContext[],
        ) raises {mut tokens_dev, mut dist_dev, imm}:
            topk_topp_sampling_from_prob[
                from_logits=True, emit_dist=emit_dist, dist_dtype=DType.float32
            ](
                ctx,
                TileTensor(logits_dev, row_major(batch_size, d)),
                TileTensor(tokens_dev, row_major(batch_size)),
                d,
                deterministic=deterministic,
                rng_seed=TileTensor(seed_dev, row_major(batch_size))
                .as_unsafe_any_origin()
                .as_imm(),
                top_k_arr=TileTensor(top_k_dev, row_major(batch_size))
                .as_unsafe_any_origin()
                .as_imm(),
                top_p_arr=TileTensor(top_p_dev, row_major(batch_size))
                .as_unsafe_any_origin()
                .as_imm(),
                temperature=TileTensor(temp_dev, row_major(batch_size))
                .as_unsafe_any_origin()
                .as_imm(),
                out_dist=TileTensor(
                    dist_dev,
                    row_major(batch_size, d) if emit_dist else row_major(1, 1),
                ).as_unsafe_any_origin(),
                num_coop_blocks=num_coop_blocks,
            )

        bencher_iter_custom(b, kernel_launch, ctx)

    var kernel_name = String(
        "bench-topk-topp-dist",
        "/dtype=",
        dtype,
        "/N=",
        d,
        "/K=",
        k,
        "/batch_size=",
        batch_size,
        "/top_p=",
        top_p,
        "/emit_dist=",
        emit_dist,
        "/coop=",
        num_coop_blocks,
        "/deterministic=",
        deterministic,
    )

    var num_bytes = in_size * size_of[dtype]()
    m.bench_function(
        bench_func,
        BenchId(kernel_name),
        [ThroughputMeasure(BenchMetric.bytes, num_bytes)],
    )

    _ = logits_dev^
    _ = tokens_dev^
    _ = dist_dev^
    _ = temp_dev^
    _ = top_p_dev^
    _ = top_k_dev^
    _ = seed_dev^
    _ = temp_host^
    _ = top_p_host^
    _ = top_k_host^
    _ = seed_host^
    _ = in_buffer_ptr^


def bench_topk_topp_masked[
    dtype: DType
](
    ctx: DeviceContext[],
    mut m: Bench,
    test_case: TestCase,
    fill_fn_name: String,
    top_p: Float32 = 0.95,
    temperature: Float32 = 1.0,
    logit_sigma: Float64 = 2.0,
) raises:
    """Benchmarks the target-side masked-probability kernel of spec decode.

    Shares `_topk_topp_cutoff_search` with the sampler benchmarked above, so it
    is here to confirm the search's cost moves for both callers, not just the
    one the sampler exercises.
    """
    var batch_size = test_case.batch_size
    var d = test_case.N
    var k = test_case.K

    var in_size = batch_size * d
    var in_buffer_ptr = List(length=in_size, fill=Scalar[dtype](0))
    var in_buffer = TileTensor(in_buffer_ptr, row_major(batch_size, d))
    fill_buffer[2, dtype](in_buffer, fill_fn_name, logit_sigma)

    var logits_dev = ctx.enqueue_create_buffer[dtype](in_size)
    ctx.enqueue_copy(logits_dev, in_buffer_ptr)
    var probs_dev = ctx.enqueue_create_buffer[.float32](in_size)

    var temp_host = ctx.enqueue_create_host_buffer[.float32](batch_size)
    var top_p_host = ctx.enqueue_create_host_buffer[.float32](batch_size)
    var top_k_host = ctx.enqueue_create_host_buffer[.int64](batch_size)
    for row in range(batch_size):
        temp_host[row] = temperature
        top_p_host[row] = top_p
        top_k_host[row] = Int64(k)
    var temp_dev = ctx.enqueue_create_buffer[.float32](batch_size)
    var top_p_dev = ctx.enqueue_create_buffer[.float32](batch_size)
    var top_k_dev = ctx.enqueue_create_buffer[.int64](batch_size)
    ctx.enqueue_copy(temp_dev, temp_host)
    ctx.enqueue_copy(top_p_dev, top_p_host)
    ctx.enqueue_copy(top_k_dev, top_k_host)
    ctx.synchronize()

    @inline(.always)
    def bench_func(mut b: Bencher) {mut probs_dev, imm}:
        @inline(.always)
        def kernel_launch(ctx: DeviceContext[]) raises {mut probs_dev, imm}:
            topk_topp_masked_probs[dtype](
                ctx,
                TileTensor(logits_dev, row_major(batch_size, d)),
                TileTensor(probs_dev, row_major(batch_size, d)),
                d,
                top_k_arr=TileTensor(top_k_dev, row_major(batch_size))
                .as_unsafe_any_origin()
                .as_imm(),
                top_p_arr=TileTensor(top_p_dev, row_major(batch_size))
                .as_unsafe_any_origin()
                .as_imm(),
                temperature=TileTensor(temp_dev, row_major(batch_size))
                .as_unsafe_any_origin()
                .as_imm(),
            )

        bencher_iter_custom(b, kernel_launch, ctx)

    m.bench_function(
        bench_func,
        BenchId(
            String(
                "bench-topk-topp-masked",
                "/dtype=",
                dtype,
                "/N=",
                d,
                "/K=",
                k,
                "/batch_size=",
                batch_size,
                "/top_p=",
                top_p,
            )
        ),
        [ThroughputMeasure(BenchMetric.bytes, in_size * size_of[dtype]())],
    )

    _ = logits_dev^
    _ = probs_dev^
    _ = temp_dev^
    _ = top_p_dev^
    _ = top_k_dev^
    _ = temp_host^
    _ = top_p_host^
    _ = top_k_host^
    _ = in_buffer_ptr^


def fill_random[
    rank: Int, dtype: DType
](mut buffer: TileTensor[mut=True, dtype, ...]):
    comptime min_val = -1e9
    comptime max_val = 1e9
    var total_elements = buffer.num_elements()
    var flat = buffer.reshape(row_major(total_elements))
    for i in range(total_elements):
        var random_value = random_float64(min_val, max_val)
        flat.store((i,), random_value.cast[dtype]())


def fill_normal[
    rank: Int, dtype: DType
](mut buffer: TileTensor[mut=True, dtype, ...], sigma: Float64):
    """Fills with N(0, sigma) logits, the shape a trained LM actually emits.

    Box-Muller off the uniform generator. The softmax of these decides how many
    tokens the nucleus holds, and therefore how many passes the pivot and cutoff
    searches need -- the quantity this benchmark exists to measure.
    """
    var total_elements = buffer.num_elements()
    var flat = buffer.reshape(row_major(total_elements))
    var i = 0
    while i < total_elements:
        var u1 = max(random_float64(0.0, 1.0), 1e-12)
        var u2 = random_float64(0.0, 1.0)
        var r = sigma * (-2.0 * log(u1)) ** 0.5
        flat.store((i,), (r * cos(2.0 * pi * u2)).cast[dtype]())
        if i + 1 < total_elements:
            flat.store((i + 1,), (r * sin(2.0 * pi * u2)).cast[dtype]())
        i += 2


@inline(.always)
def _hash_unit(i: Int) -> Float64:
    """A deterministic uniform in (0, 1) for one element index."""
    var h = (i * 1_000_003 + 7919) % 1_000_000_007
    h = (h * 1_000_003 + 7919) % 1_000_000_007
    return (Float64(h) + 0.5) / 1_000_000_007.0


def fill_normal_hash[
    rank: Int, dtype: DType
](mut buffer: TileTensor[mut=True, dtype, ...], sigma: Float64):
    """`fill_normal`, but from a hash of the element index instead of the RNG.

    The number of passes the searches need follows the shape of the softmax, so
    two arms of an A/B benchmark have to see the same logits or they are
    measuring different amounts of work. A random fill makes that a different
    number every process.
    """
    var total_elements = buffer.num_elements()
    var flat = buffer.reshape(row_major(total_elements))
    var i = 0
    while i < total_elements:
        var u1 = max(_hash_unit(i), 1e-12)
        var u2 = _hash_unit(i + 1)
        var r = sigma * (-2.0 * log(u1)) ** 0.5
        flat.store((i,), (r * cos(2.0 * pi * u2)).cast[dtype]())
        if i + 1 < total_elements:
            flat.store((i + 1,), (r * sin(2.0 * pi * u2)).cast[dtype]())
        i += 2


def fill_constant[
    rank: Int, dtype: DType
](mut buffer: TileTensor[mut=True, dtype, ...]):
    var total_elements = buffer.num_elements()
    var flat = buffer.reshape(row_major(total_elements))
    for i in range(total_elements):
        if i % 3 == 1:
            flat.store((i,), Scalar[dtype](1.0))
        else:
            flat.store((i,), Scalar[dtype](0.0))


def fill_iota[
    rank: Int, dtype: DType
](mut buf: TileTensor[mut=True, dtype, ...]):
    var flat = buf.reshape(row_major(buf.num_elements()))
    for i in range(buf.num_elements()):
        flat.store((i,), Scalar[dtype](i))


def fill_buffer[
    rank: Int, dtype: DType
](
    mut buffer: TileTensor[mut=True, dtype, ...],
    mode: String,
    sigma: Float64 = 2.0,
) raises:
    if mode == "fill_constant":
        fill_constant[rank, dtype](buffer)
    elif mode == "fill_random":
        fill_random[rank, dtype](buffer)
    elif mode == "fill_iota":
        fill_iota[rank, dtype](buffer)
    elif mode == "fill_normal":
        fill_normal[rank, dtype](buffer, sigma)
    elif mode == "fill_normal_hash":
        fill_normal_hash[rank, dtype](buffer, sigma)
    else:
        raise Error("fill mode not found")


@fieldwise_init
struct TestCase[_sampling: Bool, _largest: Bool = True](ImplicitlyCopyable):
    comptime sampling = Self._sampling
    comptime largest = Self._largest
    var N: Int
    var K: Int
    var block_size: Int
    var batch_size: Int
    var num_blocks_per_input: Int


def main() raises:
    # If no N was provided (kbench env args or --N= on the CLI), run the
    # built-in dispatch grid instead of the parameterized benchmark.
    var N = arg_parse("N", -1)
    var gumbel_from_probs = arg_parse("gumbel_from_probs", 0)
    if N < 0:
        if gumbel_from_probs > 0:
            bench_gumbel_from_probs()
            return
        bench_dispatch_all()
        return

    var K = arg_parse("K", 50)
    var block_size = arg_parse("block_size", 256)
    var batch_size = arg_parse("batch_size", 8)
    var num_blocks_per_input = arg_parse("num_blocks_per_input", 0)
    var fill_fn_name = arg_parse("fill_fn_name", "fill_iota")
    var dispatch = arg_parse("dispatch", 0)
    var top_p = Float32(arg_parse("top_p", 0.95))
    var logit_sigma = arg_parse("logit_sigma", 2.0)

    comptime dtype = get_defined_dtype["dtype", .float32]()
    comptime rank = get_defined_int["rank", 2]()
    comptime out_idx_type = get_defined_dtype["out_idx_type", .int]()
    comptime sampling = get_defined_bool["sampling", False]()
    comptime largest = get_defined_bool["largest", True]()
    comptime use_fi = get_defined_bool["USE_FI_TOPK_KERNEL", False]()
    # Runtime rather than compile-time: `emit_dist` reaches the kernel as a
    # comptime parameter either way, and a runtime switch here means comparing
    # the two variants does not mean two builds.
    var use_dist = arg_parse("topp_dist", False)
    var emit_dist = arg_parse("emit_dist", True)
    var in_dtype_name = arg_parse("in_dtype", String("float32"))
    var masked_probs = arg_parse("masked_probs", False)
    # Blocks per row the single-CTA sampler splits into; 0 lets the launch size
    # the group from the device, 1 pins one block per row.
    var num_coop_blocks = arg_parse("num_coop_blocks", 0)
    var deterministic = arg_parse("deterministic", False)

    var m = Bench()
    m.config.show_progress = False
    with DeviceContext() as ctx:
        var test_case = TestCase[_sampling=sampling, _largest=largest](
            N=N,
            K=K,
            block_size=block_size,
            batch_size=batch_size,
            num_blocks_per_input=num_blocks_per_input,
        )

        comptime if ctx.target.is_apple_gpu():
            if masked_probs or use_dist:
                raise Error(
                    "the masked_probs and topp_dist benchmarks require"
                    " a non-Apple GPU"
                )
        else:
            if masked_probs:

                def run_masked[in_dtype: DType]() raises {mut m, imm}:
                    bench_topk_topp_masked[in_dtype](
                        ctx,
                        m,
                        test_case,
                        fill_fn_name,
                        top_p=top_p,
                        logit_sigma=logit_sigma,
                    )

                if in_dtype_name == "bfloat16":
                    run_masked[.bfloat16]()
                else:
                    run_masked[.float32]()
                m.dump_report()
                return

            if use_dist:

                def run_dist[in_dtype: DType, emit: Bool]() raises {mut m, imm}:
                    bench_topk_topp_dist[in_dtype, DType.int64, emit](
                        ctx,
                        m,
                        test_case,
                        fill_fn_name,
                        top_p=top_p,
                        logit_sigma=logit_sigma,
                        num_coop_blocks=num_coop_blocks,
                        deterministic=deterministic,
                    )

                # The pipeline feeds this kernel f32 logits today; bf16
                # halves the bytes every pass of the search re-reads, so
                # both are benchmarked.
                def run_dist_emit[emit: Bool]() raises {imm}:
                    if in_dtype_name == "bfloat16":
                        run_dist[.bfloat16, emit]()
                    else:
                        run_dist[.float32, emit]()

                if emit_dist:
                    run_dist_emit[True]()
                else:
                    run_dist_emit[False]()
                m.dump_report()
                return

        if dispatch == 3:
            # Stage 2 by itself: the end-to-end entries above time it together
            # with stage 1 and both launches.
            bench_topk_stage2[dtype, out_idx_type](ctx, m, test_case)
        else:
            comptime if use_fi:
                bench_topk_fi[dtype, out_idx_type](
                    ctx, m, test_case, fill_fn_name
                )
            else:
                bench_topk_batched[dtype, out_idx_type, rank](
                    ctx, m, test_case, fill_fn_name, dispatch=dispatch
                )

    m.dump_report()


from nn.topk import fused_token_sampling_gpu, gumbel_sampling_fused_gpu


def bench_dispatch[
    dtype: DType, max_k: Int
](mut b: Bench, ctx: DeviceContext[], batch_size: Int, N: Int) raises:
    var buf0 = ctx.enqueue_create_buffer[dtype](batch_size * N)
    var buf1 = ctx.enqueue_create_buffer[dtype](batch_size * N)
    var buf2 = ctx.enqueue_create_buffer[dtype](batch_size * N)
    var buf3 = ctx.enqueue_create_buffer[dtype](batch_size * N)
    buf0.enqueue_fill(Scalar[dtype](0.01))
    buf1.enqueue_fill(Scalar[dtype](0.02))
    buf2.enqueue_fill(Scalar[dtype](0.03))
    buf3.enqueue_fill(Scalar[dtype](0.04))

    comptime out_k = 1 if max_k == -1 else max_k
    var out_buf = ctx.enqueue_create_buffer[.int32](batch_size * out_k)
    var seed_buf = ctx.enqueue_create_buffer[.uint64](batch_size)
    seed_buf.enqueue_fill(UInt64(42))
    ctx.synchronize()

    var out_tt = TileTensor(out_buf, row_major(batch_size, out_k))
    var seed_tt = TileTensor(seed_buf, row_major(batch_size))
    var seed_imm = seed_tt.as_unsafe_any_origin().as_imm()

    # Regime labels mirror the dispatch threshold in fused_token_sampling_gpu
    # (two-stage kernel below max_k = 10, FI rejection sampling at or above).
    comptime regime = "gumbel" if max_k == -1 else (
        "topk_lt10" if max_k < 10 else "topk_ge10"
    )
    var label = (
        String(regime)
        + "_b"
        + String(batch_size)
        + "_v"
        + String(N)
        + "_k"
        + String(max_k)
    )
    var iter0 = 0

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def do_bench(mut bb: Bencher) raises {mut iter0, imm}:
        @inline(.always)
        def launch(
            dctx: DeviceContext[],
        ) raises {
            imm buf0,
            imm buf1,
            imm buf2,
            imm buf3,
            imm out_tt,
            imm seed_imm,
            imm batch_size,
            imm N,
            mut iter0,
        }:
            var r = iter0 % 4
            var in_imm = (
                TileTensor(
                    buf0 if r
                    == 0 else (buf1 if r == 1 else (buf2 if r == 2 else buf3)),
                    row_major(batch_size, N),
                )
                .as_unsafe_any_origin()
                .as_imm()
            )
            fused_token_sampling_gpu(
                dctx,
                max_k,
                Float32(1.0),
                in_imm,
                out_tt,
                seed=seed_imm,
            )
            iter0 += 1

        bencher_iter_custom(bb, launch, ctx)

    b.bench_function(do_bench, BenchId(label))

    _ = buf0^
    _ = buf1^
    _ = buf2^
    _ = buf3^
    _ = out_buf^
    _ = seed_buf^


def bench_dispatch_all() raises:
    comptime dtype = DType.float32
    var batch_sizes = [1, 8, 32, 128]
    var vocab_sizes = [32000, 128000]

    with DeviceContext() as ctx:
        var b = Bench()
        b.config.max_iters = 1000
        b.config.show_progress = False
        for bs in batch_sizes:
            for v in vocab_sizes:
                bench_dispatch[dtype, -1](b, ctx, bs, v)
                bench_dispatch[dtype, 1](b, ctx, bs, v)
                bench_dispatch[dtype, 5](b, ctx, bs, v)
                bench_dispatch[dtype, 20](b, ctx, bs, v)
                bench_dispatch[dtype, 50](b, ctx, bs, v)

        # Bitonic sort top-k (MLA indexer shape: k = N = 2048).
        bench_bitonic_topk(b, ctx)
        # Streaming path (N > 2048, k = 2048): GLM 5.x long-context / prefill.
        bench_bitonic_topk(b, ctx, N=16384, K=2048, batch_size=48)
        bench_bitonic_topk(b, ctx, N=163840, K=2048, batch_size=8)
        bench_bitonic_topk(b, ctx, N=2560, K=2048, batch_size=2048)

        print()
        b.dump_report()


def bench_gumbel_from_probs() raises:
    # The fused sampler's `from_probs` path refuses to build on Apple
    # (`_block_reduce_topk` caps its shared storage at WARP_SIZE there while
    # the kernel launches full-sized blocks), so the benchmark cannot be
    # instantiated for Metal.
    comptime if default_accelerator().is_apple_gpu():
        raise Error("the gumbel_from_probs benchmark requires a non-Apple GPU")
    else:
        comptime dtype = DType.float32
        comptime vocab = 200064

        with DeviceContext() as ctx:
            var b = Bench()
            b.config.max_iters = 200
            b.config.show_progress = False
            for rows in [32, 96]:
                var probs_buf = ctx.enqueue_create_buffer[dtype](rows * vocab)
                var out_buf = ctx.enqueue_create_buffer[.int64](rows)
                var seed_buf = ctx.enqueue_create_buffer[.uint64](rows)
                probs_buf.enqueue_fill(Scalar[dtype](1.0 / vocab))
                seed_buf.enqueue_fill(UInt64(42))
                ctx.synchronize()

                var probs = (
                    TileTensor(probs_buf, row_major(rows, vocab))
                    .as_unsafe_any_origin()
                    .as_imm()
                )
                var out = TileTensor(out_buf, row_major(rows))
                var seeds = (
                    TileTensor(seed_buf, row_major(rows))
                    .as_unsafe_any_origin()
                    .as_imm()
                )

                @inline(.always)
                @__allow_legacy_any_origin_fields
                def bench_fn(mut bb: Bencher) raises {imm}:
                    @inline(.always)
                    def launch(dctx: DeviceContext[]) raises {imm}:
                        gumbel_sampling_fused_gpu[from_probs=True](
                            dctx, probs, out, seed=seeds
                        )

                    bencher_iter_custom(bb, launch, ctx)

                b.bench_function(
                    bench_fn,
                    BenchId(
                        String(
                            "gumbel_from_probs/rows=", rows, "/vocab=", vocab
                        )
                    ),
                )
                _ = probs_buf^
                _ = out_buf^
                _ = seed_buf^

            print()
            b.dump_report()


def bench_bitonic_topk(
    mut b: Bench,
    ctx: DeviceContext[],
    N: Int = PERSISTENT_TOPK_MAX_N,
    K: Int = PERSISTENT_TOPK_MAX_N,
    batch_size: Int = 1,
) raises:
    """Benchmark persistent_topk_block at MLA indexer shapes.

    Defaults to the single-block shape (N=K=2048); larger N exercises the
    streaming path.  Uses the Bench harness so results appear in the same table
    as the existing topk_gpu entries for easy side-by-side comparison.
    """
    comptime dtype = DType.float32

    var scores_buf = ctx.enqueue_create_buffer[dtype](batch_size * N)
    var idxs_buf = ctx.enqueue_create_buffer[.int32](batch_size * K)
    # Fill scores with a non-trivial pattern so the sort is exercised.
    var scores_tt = TileTensor(scores_buf, row_major(batch_size, N))
    scores_buf.enqueue_fill(Scalar[dtype](0.5))
    ctx.synchronize()

    @inline(.always)
    def bench_fn(mut bb: Bencher) {mut idxs_buf, imm}:
        @inline(.always)
        def launch(dctx: DeviceContext[]) raises {mut idxs_buf, imm}:
            persistent_topk_block(
                dctx,
                rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                    scores_tt.unsafe_ptr()
                ),
                rebind[MutPointer[Int32, MutAnyOrigin]](idxs_buf.unsafe_ptr()),
                N,
                K,
                batch_size,
            )

        bencher_iter_custom(bb, launch, ctx)

    b.bench_function(
        bench_fn,
        BenchId(
            String(
                "topk_gpu_bitonic",
                "/N=",
                N,
                "/K=",
                K,
                "/batch_size=",
                batch_size,
            )
        ),
    )

    _ = scores_buf
    _ = idxs_buf
