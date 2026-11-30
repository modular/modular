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
"""All-reduce cost per call inside device graphs, over a producer kernel.

Each GPU records one graph of `NUM_CALLS` pairs of a producer kernel, which
rewrites that GPU's input, and the all-reduce that reads it. Consecutive
all-reduces therefore wait on each other through the producers, as one decode
step's collectives do, and the graph removes host launch time, as a captured
step does. A second graph per GPU records the producers alone. The reported
time is the difference per call: what one all-reduce adds to a graph over the
producer floor. The two graphs replay in alternating order.

`ALLREDUCE_FORCE_ALGORITHM` and `ALLREDUCE_LAMPORT_SHOTS` (see
`comm/allreduce.mojo`) pin the kernel, and `ALLREDUCE_PDL` grants the
all-reduce launches the PDL attribute.
"""

from std.collections import Array
from std.os import abort
from std.sys import (
    get_defined_bool,
    get_defined_dtype,
    get_defined_int,
    simd_width_of,
    size_of,
)
from std.time import perf_counter_ns

from std.benchmark import (
    Bench,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
)
from comm import Signal
from comm.allreduce import allreduce
from comm.sync import enable_p2p, init_signal_buffer
from internal_utils import arg_parse, human_readable_size
from layout import TileTensor, row_major
from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    block_dim,
    global_idx,
    grid_dim,
)
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceGraph,
    DeviceGraphBuilder,
    get_gpu_target,
)
from max.gpu.primitives.grid_controls import PDLLevel
from std.testing import assert_equal, assert_true
from std.utils import StaticTuple

comptime PRODUCER_THREADS = 256
comptime PRODUCER_BLOCKS = 148
comptime NUM_CALLS = get_defined_int["NUM_CALLS", 64]()


@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](
        Int32(PRODUCER_THREADS)
    )
)
def fill_kernel[
    dtype: DType, width: Int
](
    dst: MutPointer[Scalar[dtype], MutAnyOrigin],
    num_vectors: Int32,
    value: Scalar[dtype],
):
    var stride = grid_dim.x * block_dim.x
    for idx in range(global_idx.x, Int(num_vectors), stride):
        dst.unsafe_store[width=width, alignment=width * size_of[dtype]()](
            idx * width, SIMD[dtype, width](value)
        )


def bench_graph[
    dtype: DType, ngpus: Int
](mut b: Bench, ctxs: Array[DeviceContext[], ngpus], num_bytes: Int) raises:
    comptime width = simd_width_of[dtype, target=get_gpu_target()]()
    comptime pdl_level = (
        PDLLevel.ON if get_defined_bool[
            "ALLREDUCE_PDL", False
        ]() else PDLLevel.OFF
    )
    comptime force_algorithm = get_defined_int["ALLREDUCE_FORCE_ALGORITHM", 0]()
    var length = num_bytes // size_of[dtype]()
    assert_true(length % width == 0, "num_bytes must be whole SIMD vectors")
    var num_vectors = length // width

    var in_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var out_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var signal_buffers = List[DeviceBuffer[.uint8]](capacity=ngpus)
    for i in range(ngpus):
        in_dev.append(ctxs[i].enqueue_create_buffer[dtype](length))
        out_dev.append(ctxs[i].enqueue_create_buffer[dtype](length))
        signal_buffers.append(
            ctxs[i].create_buffer_sync[.uint8](
                size_of[Signal]() + ngpus * num_bytes
            )
        )
    for i in range(ngpus):
        init_signal_buffer(signal_buffers[i], ctxs[i])
    for i in range(ngpus):
        ctxs[i].enqueue_memset(out_dev[i], Scalar[dtype](0))
        ctxs[i].synchronize()

    var rank_sigs = Array[_, ngpus](
        fill_with=lambda (i: Int) {ref} -> MutPointer[
            Signal, MutAnyOrigin
        ]: Signal.unsafe_ptr_from(signal_buffers[i])
    )

    comptime InTensorType = TileTensor[
        dtype, type_of(row_major(length)), ImmutAnyOrigin
    ]
    var in_tensors = Array[InTensorType, ngpus](
        fill_with=lambda (i: Int) {ref} -> InTensorType: TileTensor(
            rebind[ImmPointer[Scalar[dtype], ImmutAnyOrigin]](
                in_dev[i].unsafe_ptr()
            ),
            row_major(length),
        )
    )

    var full_graphs = List[DeviceGraph](capacity=ngpus)
    var floor_graphs = List[DeviceGraph](capacity=ngpus)
    comptime for n in range(ngpus):
        var dst = in_dev[n].unsafe_ptr().as_unsafe_any_origin()
        var value = Scalar[dtype](n + 1)

        @__allow_legacy_any_origin_fields
        def build_full(mut builder: DeviceGraphBuilder[_]) raises {mut}:
            var rec = builder.recording_context()
            for _ in range(NUM_CALLS):
                rec.enqueue_function[fill_kernel[dtype, width]](
                    dst,
                    Int32(num_vectors),
                    value,
                    grid_dim=PRODUCER_BLOCKS,
                    block_dim=PRODUCER_THREADS,
                )
                allreduce[ngpus=ngpus, pdl_level=pdl_level](
                    in_tensors,
                    TileTensor(out_dev[n], row_major(length)),
                    rank_sigs,
                    rec,
                    my_rank=n,
                )

        @__allow_legacy_any_origin_fields
        def build_floor(mut builder: DeviceGraphBuilder[_]) raises {mut}:
            var rec = builder.recording_context()
            for _ in range(NUM_CALLS):
                rec.enqueue_function[fill_kernel[dtype, width]](
                    dst,
                    Int32(num_vectors),
                    value,
                    grid_dim=PRODUCER_BLOCKS,
                    block_dim=PRODUCER_THREADS,
                )

        full_graphs.append(DeviceGraph.create(ctxs[n], build_full))
        floor_graphs.append(DeviceGraph.create(ctxs[n], build_floor))

    def replay_all(mut graphs: List[DeviceGraph]) raises {imm}:
        for i in range(ngpus):
            graphs[i].replay()
        for i in range(ngpus):
            ctxs[i].synchronize()

    # Warm up both graphs once, then check the reduced output.
    replay_all(full_graphs)
    replay_all(floor_graphs)
    var expected = Scalar[dtype](ngpus * (ngpus + 1) // 2)
    var host = List[Scalar[dtype]](length=length, fill=Scalar[dtype](0))
    for i in range(ngpus):
        ctxs[i].enqueue_copy(host.unsafe_ptr(), out_dev[i])
        ctxs[i].synchronize()
        for j in range(length):
            assert_equal(host[j], expected)

    var name = String(
        "allreduce-graph-",
        dtype,
        "-",
        ngpus,
        "-alg",
        force_algorithm,
        "-pdl" if pdl_level == PDLLevel.ON else "",
        "-",
        human_readable_size(num_bytes),
    )

    @inline(.always)
    def per_call(
        num_iters: Int,
    ) {mut full_graphs, mut floor_graphs, imm} -> Int:
        try:
            var full_ns = 0
            var floor_ns = 0
            for it in range(num_iters):
                # Alternate the order so neither graph always runs first.
                if it % 2 == 0:
                    var t0 = perf_counter_ns()
                    replay_all(full_graphs)
                    var t1 = perf_counter_ns()
                    replay_all(floor_graphs)
                    var t2 = perf_counter_ns()
                    full_ns += Int(t1 - t0)
                    floor_ns += Int(t2 - t1)
                else:
                    var t0 = perf_counter_ns()
                    replay_all(floor_graphs)
                    var t1 = perf_counter_ns()
                    replay_all(full_graphs)
                    var t2 = perf_counter_ns()
                    floor_ns += Int(t1 - t0)
                    full_ns += Int(t2 - t1)
            return (full_ns - floor_ns) // NUM_CALLS
        except e:
            abort(String(e))

    @inline(.always)
    def bench_fn(
        mut bencher: Bencher,
    ) raises {mut full_graphs, mut floor_graphs, imm}:
        bencher.iter_custom(per_call)

    b.bench_function(
        bench_fn,
        BenchId(name),
        [ThroughputMeasure(BenchMetric.bytes, num_bytes)],
    )

    _ = full_graphs^
    _ = floor_graphs^
    _ = in_tensors^
    _ = rank_sigs^
    _ = signal_buffers^
    _ = in_dev^
    _ = out_dev^


def main() raises:
    var num_bytes = arg_parse("num_bytes", 1179648)
    comptime dtype = get_defined_dtype["dtype", .bfloat16]()
    comptime num_gpus = get_defined_int["num_gpus", 4]()

    assert_true(
        DeviceContext.number_of_devices() >= num_gpus,
        String(DeviceContext.number_of_devices(), " devices found"),
    )
    if not enable_p2p():
        print("P2P not enabled, skipping benchmark.")
        return

    var ctxs = Array[DeviceContext[], num_gpus](
        fill_with=lambda (i: Int) raises -> DeviceContext[]: DeviceContext(
            device_id=i
        )
    )
    var m = Bench()
    bench_graph[dtype, num_gpus](m, ctxs, num_bytes)
    m.dump_report()
