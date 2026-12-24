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
"""The fused allreduce + residual + RMSNorm + FP8 primitive recorded over
stable address slots.

Each device's build closure publishes its own input into its stable address
slot, projects every device's slot to a `StableAddrEngine` tile (as the
bundled kernel's `build_graph` projects its `Stable` inputs), and records
`allreduce_residual_rmsnorm` into the builder's recording context. The graphs
are replayed and verified, then rank 0 is rebuilt against an alternate input
so that the other ranks' cached graphs are shown to read rank 0's data through
the slot rather than through an address baked in at record time.

The Lamport post-norm residual primitive is recorded the same way, with a
message large enough to run as several row chunks, so each chunk reads `src`
at an offset through the slot. Its inputs vary within a row and are checked
against a host reference, since a constant row norms to the same output
whichever input was read.
"""

from std.math import rsqrt
from std.random import random_float64
from std.sys import is_amd_gpu, size_of

from comm import Signal
from comm.allreduce_lamport_rmsnorm import (
    lamport_allreduce_post_norm_residual_rmsnorm,
)
from comm.allreduce_residual_rmsnorm import allreduce_residual_rmsnorm
from comm.sync import enable_p2p, init_signal_buffer
from extensibility.stable_addr_engine import (
    StableTileTensor,
    stable_tile_tensor,
)
from layout import Idx, TileTensor, row_major
from max.gpu.host import (
    DeviceBuffer,
    DeviceContext,
    DeviceContextArray,
    DeviceGraph,
    DeviceGraphBuilder,
    DeviceGraphCache,
)
from std.testing import assert_almost_equal, assert_true
from std.utils.numerics import max_finite, nan

comptime dtype = DType.bfloat16
comptime fp8_dtype = (
    DType.float8_e4m3fnuz if is_amd_gpu() else DType.float8_e4m3fn
)
comptime gamma_value = Float32(2)
comptime residual_value = Float32(0.5)
comptime post_norm_eps = Float32(1e-6)

# The kernel each case takes comes from the GPU's dispatch tables; the paths
# below are B200's. Quantized: a decode-sized payload takes the 1-stage kernel;
# the larger one takes the split path on 2 GPUs and the 2-stage kernel on 4,
# both staged through the scratch. Unquantized: a payload in the Lamport band
# takes the barrier-free Lamport kernel, which has no fp8 epilogue. Only B200's
# table selects Lamport, so other GPUs run that case on the 1-stage kernel.
comptime test_shapes = ((4, 1024), (512, 4096))
comptime lamport_shapes = ((8, 2048),)
# The most rows a 5120-wide bf16 message takes on Lamport is 102, so these run
# as two and three row chunks, each reading `src` at an offset in its slot.
comptime post_norm_shapes = ((150, 5120), (256, 5120))
comptime test_gpu_counts = (2, 4)


def _source_of(
    mut buf: DeviceBuffer[dtype],
) -> Pointer[NoneType, MutUnsafeUntrackedOrigin]:
    return (
        buf.unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


def _check_outputs[
    ngpus: Int, out_dtype: DType, //
](
    ctxs: Array[DeviceContext[], ngpus],
    out_dev: List[DeviceBuffer[out_dtype]],
    scales_dev: List[DeviceBuffer[.float32]],
    res_out_dev: List[DeviceBuffer[dtype]],
    rows: Int,
    cols: Int,
    expected_sum: Float32,
) raises:
    # Every element of a row is the same, so the row normalizes to gamma
    # exactly and a quantized value dequantizes back to it.
    var expected_residual = (expected_sum + residual_value).cast[dtype]()
    for i in range(ngpus):
        var out_host = ctxs[i].enqueue_create_host_buffer[out_dtype](
            rows * cols
        )
        var scales_host = ctxs[i].enqueue_create_host_buffer[.float32](rows)
        var res_host = ctxs[i].enqueue_create_host_buffer[dtype](rows * cols)
        ctxs[i].enqueue_copy(out_host, out_dev[i])
        ctxs[i].enqueue_copy(scales_host, scales_dev[i])
        ctxs[i].enqueue_copy(res_host, res_out_dev[i])
        ctxs[i].synchronize()
        for j in range(rows * cols):
            try:
                assert_almost_equal(res_host[j], expected_residual)
                var normed = out_host[j].cast[.float32]()
                comptime if out_dtype != dtype:
                    normed *= scales_host[j // cols]
                assert_almost_equal(normed, gamma_value, rtol=2e-2)
            except e:
                print("Verification failed at GPU", i, "index", j)
                print("Residual:", res_host[j], "Expected:", expected_residual)
                raise e^


def fused_build_graph_test[
    ngpus: Int, //, out_dtype: DType, rows: Int, cols: Int, signal_bytes: Int
](ctxs: Array[DeviceContext[], ngpus]) raises:
    comptime length = rows * cols
    var in_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var in_dev_alt = List[DeviceBuffer[dtype]](capacity=ngpus)
    var residual_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var gamma_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var out_dev = List[DeviceBuffer[out_dtype]](capacity=ngpus)
    var scales_dev = List[DeviceBuffer[.float32]](capacity=ngpus)
    var res_out_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var signal_buffers = List[DeviceBuffer[.uint8]](capacity=ngpus)

    for i in range(ngpus):
        in_dev.append(ctxs[i].enqueue_create_buffer[dtype](length))
        in_dev[i].enqueue_fill(Scalar[dtype](i + 1))
        in_dev_alt.append(ctxs[i].enqueue_create_buffer[dtype](length))
        in_dev_alt[i].enqueue_fill(Scalar[dtype](10 * (i + 1)))
        residual_dev.append(ctxs[i].enqueue_create_buffer[dtype](length))
        residual_dev[i].enqueue_fill(residual_value.cast[dtype]())
        gamma_dev.append(ctxs[i].enqueue_create_buffer[dtype](cols))
        gamma_dev[i].enqueue_fill(gamma_value.cast[dtype]())
        out_dev.append(ctxs[i].enqueue_create_buffer[out_dtype](length))
        scales_dev.append(ctxs[i].enqueue_create_buffer[.float32](rows))
        res_out_dev.append(ctxs[i].enqueue_create_buffer[dtype](length))
        signal_buffers.append(ctxs[i].create_buffer_sync[.uint8](signal_bytes))

    for i in range(ngpus):
        init_signal_buffer(signal_buffers[i], ctxs[i])
    for i in range(ngpus):
        ctxs[i].synchronize()

    # Which input a graph publishes when it is (re)built. The build closure
    # reads it by reference, so the flip below is visible to later rebuilds.
    var publish_alt = False

    var rank_sigs = Array[_, ngpus](
        fill_with=lambda (i: Int) {ref} -> MutPointer[
            Signal, MutAnyOrigin
        ]: Signal.unsafe_ptr_from(signal_buffers[i])
    )
    var scale_ub = max_finite[out_dtype]().cast[.float32]()

    @__allow_legacy_any_origin_fields
    def build_for[n: Int](mut builder: DeviceGraphBuilder[_]) raises {mut}:
        _ = builder.place_stable(
            n,
            _source_of(in_dev_alt[n]) if publish_alt else _source_of(in_dev[n]),
        )

        # Every peer, this device's included, is read through its slot, as
        # the bundled kernel's `build_graph` reads its `Stable` inputs.
        comptime InType = StableTileTensor[
            dtype, type_of(row_major(Idx[rows], Idx[cols]))
        ]
        var in_tensors = Array[InType, ngpus](uninitialized=True)
        for j in range(ngpus):
            in_tensors[j] = stable_tile_tensor[dtype](
                builder.get_stable(j), row_major(Idx[rows], Idx[cols])
            )

        allreduce_residual_rmsnorm(
            in_tensors,
            TileTensor(
                residual_dev[n], row_major(Idx[rows], Idx[cols])
            ).as_imm(),
            TileTensor(out_dev[n], row_major(Idx[rows], Idx[cols])),
            TileTensor(res_out_dev[n], row_major(Idx[rows], Idx[cols])),
            TileTensor(gamma_dev[n], row_major(Idx[cols])),
            Float32(1e-5),
            Scalar[dtype](0),
            scale_ub,
            TileTensor(scales_dev[n], row_major(Idx[rows], Idx[1])),
            rank_sigs,
            builder.recording_context(),
            my_rank=n,
        )

    def key_for[n: Int]() {imm} -> String:
        return String(t"fused_build_graph_{rows}x{cols}_{n}")

    def key_for_rebuilt_rank0[n: Int]() {imm} -> String:
        comptime if n == 0:
            return String(t"fused_build_graph_{rows}x{cols}_{n}_alt")
        else:
            return String(t"fused_build_graph_{rows}x{cols}_{n}")

    var cache = DeviceGraphCache()
    var stable_devices = List[Int](
        length=ngpus, fill_with=lambda (i: Int) -> Int: i
    )

    # Fills every output with a value the kernel cannot produce, so a check
    # after a replay fails unless that replay wrote the output.
    def reset_outputs() raises {imm}:
        for i in range(ngpus):
            out_dev[i].enqueue_fill(nan[out_dtype]())
            scales_dev[i].enqueue_fill(nan[.float32]())
            res_out_dev[i].enqueue_fill(Scalar[dtype](-1))
            ctxs[i].synchronize()

    var expected_sum = Float32(0)
    for i in range(ngpus):
        expected_sum += Float32(i + 1)

    var graphs = DeviceGraph.create_collective(
        ctxs,
        build_for,
        key_for,
        cache=Pointer(to=cache),
        stable_devices=stable_devices,
    )

    reset_outputs()
    DeviceGraph.replay_collective(graphs, ctxs)
    _check_outputs(
        ctxs, out_dev, scales_dev, res_out_dev, rows, cols, expected_sum
    )

    reset_outputs()
    DeviceGraph.replay_collective(graphs, ctxs)
    _check_outputs(
        ctxs, out_dev, scales_dev, res_out_dev, rows, cols, expected_sum
    )

    # Rebuild rank 0 alone, publishing its alternate input. The other ranks'
    # graphs are cache hits recorded against rank 0's original buffer; they
    # must pick up the new one through the slot.
    publish_alt = True
    reset_outputs()
    var mixed = DeviceGraph.create_collective(
        ctxs,
        build_for,
        key_for_rebuilt_rank0,
        cache=Pointer(to=cache),
        stable_devices=stable_devices,
    )

    DeviceGraph.replay_collective(mixed, ctxs)
    _check_outputs(
        ctxs,
        out_dev,
        scales_dev,
        res_out_dev,
        rows,
        cols,
        expected_sum - 1 + 10,
    )

    # The graphs hold these by address and the build closure captures them by
    # reference, with no other use past this point. Without an explicit last
    # use here they are destroyed as soon as the closure is defined and their
    # memory is recycled underneath the recorded graphs.
    _ = mixed^
    _ = graphs^
    _ = cache^
    _ = in_dev^
    _ = in_dev_alt^
    _ = residual_dev^
    _ = gamma_dev^
    _ = out_dev^
    _ = scales_dev^
    _ = res_out_dev^
    _ = rank_sigs^
    _ = signal_buffers^
    _ = publish_alt
    _ = stable_devices^


def _post_norm_reference(
    act: List[List[Scalar[dtype]]],
    residual: List[Scalar[dtype]],
    gamma: List[Scalar[dtype]],
    gamma2: List[Scalar[dtype]],
    mix: List[Float32],
    rows: Int,
    cols: Int,
) -> Tuple[List[Float32], List[Float32]]:
    """Sums the ranks' inputs in rank order and applies both norms and the
    residual join with the rounding the unfused ops use."""

    def bf16(x: Float32) -> Float32:
        return x.cast[dtype]().cast[.float32]()

    var joined = List(length=rows * cols, fill=Float32(0))
    var normed = List(length=rows * cols, fill=Float32(0))
    var sum_row = List(length=cols, fill=Float32(0))
    for r in range(rows):
        var sumsq = Float32(0)
        for k in range(cols):
            var s = Float32(0)
            for g in range(len(act)):
                s += act[g][r * cols + k].cast[.float32]()
            sum_row[k] = s
            sumsq += s * s
        var n1 = rsqrt(sumsq / Float32(cols) + post_norm_eps)
        var sumsq2 = Float32(0)
        for k in range(cols):
            var normed1 = bf16(sum_row[k] * n1 * gamma[k].cast[.float32]())
            var h = bf16(
                bf16(normed1 * mix[0])
                + bf16(residual[r * cols + k].cast[.float32]() * mix[1])
            )
            joined[r * cols + k] = h
            sumsq2 += h * h
        var n2 = rsqrt(sumsq2 / Float32(cols) + post_norm_eps)
        for k in range(cols):
            normed[r * cols + k] = bf16(
                joined[r * cols + k] * n2 * gamma2[k].cast[.float32]()
            )
    return (joined^, normed^)


def _check_post_norm[
    ngpus: Int
](
    ctxs: Array[DeviceContext[], ngpus],
    joined_dev: List[DeviceBuffer[dtype]],
    normed_dev: List[DeviceBuffer[dtype]],
    want: Tuple[List[Float32], List[Float32]],
    size: Int,
) raises:
    var host = List(length=size, fill=Scalar[dtype](0))
    for i in range(ngpus):
        for which in range(2):
            ctxs[i].enqueue_copy(
                host, joined_dev[i] if which == 0 else normed_dev[i]
            )
            ctxs[i].synchronize()
            for j in range(size):
                var expected = want[0][j] if which == 0 else want[1][j]
                try:
                    assert_almost_equal(
                        host[j].cast[.float32](),
                        expected,
                        atol=2e-2,
                        rtol=1e-2,
                    )
                except e:
                    print(
                        "Verification failed at GPU",
                        i,
                        "joined" if which == 0 else "normed",
                        "index",
                        j,
                    )
                    raise e^


def lamport_post_norm_build_graph_test[
    ngpus: Int, //, rows: Int, cols: Int
](ctxs: Array[DeviceContext[], ngpus]) raises:
    """Records `lamport_allreduce_post_norm_residual_rmsnorm` with each rank's
    `src` read through its stable slot, in a message large enough to run as
    several row chunks, and checks every rank's outputs after each replay.
    Rank 0 is then rebuilt against an alternate input while the other ranks
    replay their cached graphs."""
    comptime size = rows * cols

    var act_host = List[List[Scalar[dtype]]](
        length=ngpus,
        fill_with=lambda _i: List(length=size, fill=Scalar[dtype](0)),
    )
    var alt_host = List(length=size, fill=Scalar[dtype](0))
    var residual_host = List(length=size, fill=Scalar[dtype](0))
    var gamma_host = List(length=cols, fill=Scalar[dtype](0))
    var gamma2_host = List(length=cols, fill=Scalar[dtype](0))
    var mix_host: List[Float32] = [Float32(0.37), Float32(1.61)]
    for g in range(ngpus):
        for i in range(size):
            act_host[g][i] = random_float64(min=-0.5, max=0.5).cast[dtype]()
    for i in range(size):
        alt_host[i] = random_float64(min=-0.5, max=0.5).cast[dtype]()
        residual_host[i] = random_float64(min=-2.0, max=2.0).cast[dtype]()
    for k in range(cols):
        gamma_host[k] = random_float64(min=0.5, max=1.5).cast[dtype]()
        gamma2_host[k] = random_float64(min=0.5, max=1.5).cast[dtype]()

    var act_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var alt_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var residual_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var gamma_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var gamma2_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var mix_dev = List[DeviceBuffer[.float32]](capacity=ngpus)
    var joined_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var normed_dev = List[DeviceBuffer[dtype]](capacity=ngpus)
    var signal_buffers = List[DeviceBuffer[.uint8]](capacity=ngpus)
    for i in range(ngpus):
        act_dev.append(ctxs[i].enqueue_create_buffer[dtype](size))
        alt_dev.append(ctxs[i].enqueue_create_buffer[dtype](size))
        residual_dev.append(ctxs[i].enqueue_create_buffer[dtype](size))
        gamma_dev.append(ctxs[i].enqueue_create_buffer[dtype](cols))
        gamma2_dev.append(ctxs[i].enqueue_create_buffer[dtype](cols))
        mix_dev.append(ctxs[i].enqueue_create_buffer[.float32](2))
        joined_dev.append(ctxs[i].enqueue_create_buffer[dtype](size))
        normed_dev.append(ctxs[i].enqueue_create_buffer[dtype](size))
        ctxs[i].enqueue_copy(act_dev[i], act_host[i])
        ctxs[i].enqueue_copy(alt_dev[i], alt_host)
        ctxs[i].enqueue_copy(residual_dev[i], residual_host)
        ctxs[i].enqueue_copy(gamma_dev[i], gamma_host)
        ctxs[i].enqueue_copy(gamma2_dev[i], gamma2_host)
        ctxs[i].enqueue_copy(mix_dev[i], mix_host)
        signal_buffers.append(
            ctxs[i].create_buffer_sync[.uint8](size_of[Signal]())
        )
    for i in range(ngpus):
        init_signal_buffer(signal_buffers[i], ctxs[i])
    for i in range(ngpus):
        ctxs[i].synchronize()

    var publish_alt = False
    var rank_sigs = Array[_, ngpus](
        fill_with=lambda (i: Int) {ref} -> MutPointer[
            Signal, MutAnyOrigin
        ]: Signal.unsafe_ptr_from(signal_buffers[i])
    )

    @__allow_legacy_any_origin_fields
    def build_for[n: Int](mut builder: DeviceGraphBuilder[_]) raises {mut}:
        _ = builder.place_stable(
            n,
            _source_of(alt_dev[n]) if publish_alt else _source_of(act_dev[n]),
        )
        lamport_allreduce_post_norm_residual_rmsnorm(
            n,
            stable_tile_tensor[dtype](
                builder.get_stable(n), row_major(Idx[rows], Idx[cols])
            ),
            TileTensor(
                residual_dev[n], row_major(Idx[rows], Idx[cols])
            ).as_imm(),
            TileTensor(joined_dev[n], row_major(Idx[rows], Idx[cols])),
            rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                normed_dev[n].unsafe_ptr()
            ),
            rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                gamma_dev[n].unsafe_ptr()
            ),
            TileTensor(gamma2_dev[n], row_major(Idx[cols])).as_imm(),
            TileTensor(mix_dev[n], row_major[2]()).as_imm(),
            rank_sigs,
            rows,
            cols,
            post_norm_eps.cast[dtype](),
            builder.recording_context(),
        )

    def key_for[n: Int]() {imm} -> String:
        return String(t"post_norm_build_graph_{rows}x{cols}_{n}")

    def key_for_rebuilt_rank0[n: Int]() {imm} -> String:
        comptime if n == 0:
            return String(t"post_norm_build_graph_{rows}x{cols}_{n}_alt")
        else:
            return String(t"post_norm_build_graph_{rows}x{cols}_{n}")

    def reset_outputs() raises {imm}:
        for i in range(ngpus):
            joined_dev[i].enqueue_fill(nan[dtype]())
            normed_dev[i].enqueue_fill(nan[dtype]())
            ctxs[i].synchronize()

    var cache = DeviceGraphCache()
    var stable_devices = List[Int](
        length=ngpus, fill_with=lambda (i: Int) -> Int: i
    )
    var want = _post_norm_reference(
        act_host, residual_host, gamma_host, gamma2_host, mix_host, rows, cols
    )

    var graphs = DeviceGraph.create_collective(
        ctxs,
        build_for,
        key_for,
        cache=Pointer(to=cache),
        stable_devices=stable_devices,
    )
    # Replays outnumber the three Lamport generations, so the rotation wraps.
    for _ in range(4):
        reset_outputs()
        DeviceGraph.replay_collective(graphs, ctxs)
        _check_post_norm(ctxs, joined_dev, normed_dev, want, size)

    publish_alt = True
    var mixed = DeviceGraph.create_collective(
        ctxs,
        build_for,
        key_for_rebuilt_rank0,
        cache=Pointer(to=cache),
        stable_devices=stable_devices,
    )
    act_host[0] = alt_host.copy()
    var want_alt = _post_norm_reference(
        act_host, residual_host, gamma_host, gamma2_host, mix_host, rows, cols
    )
    reset_outputs()
    DeviceGraph.replay_collective(mixed, ctxs)
    _check_post_norm(ctxs, joined_dev, normed_dev, want_alt, size)

    # The graphs hold these by address and the build closure captures them by
    # reference; keep them alive past the last replay.
    _ = mixed^
    _ = graphs^
    _ = cache^
    _ = act_dev^
    _ = alt_dev^
    _ = residual_dev^
    _ = gamma_dev^
    _ = gamma2_dev^
    _ = mix_dev^
    _ = joined_dev^
    _ = normed_dev^
    _ = rank_sigs^
    _ = signal_buffers^
    _ = publish_alt
    _ = stable_devices^
    _ = mix_host^


def _run[
    ngpus: Int, out_dtype: DType, rows: Int, cols: Int
](ctxs: Array[DeviceContext[], ngpus]) raises:
    # Room for the 2-stage kernel's per-rank fp8, scale and residual scratch.
    comptime signal_bytes = size_of[Signal]() + 4 * rows * cols * size_of[
        dtype
    ]()
    fused_build_graph_test[
        out_dtype=out_dtype, rows=rows, cols=cols, signal_bytes=signal_bytes
    ](ctxs)


def main() raises:
    assert_true(
        DeviceContext.number_of_devices() > 1, "must have multiple GPUs"
    )
    assert_true(enable_p2p(), "failed to enable P2P access between GPUs")

    comptime for gpu_idx in range(len(test_gpu_counts)):
        comptime ngpus = rebind[Int](test_gpu_counts[gpu_idx])
        if DeviceContext.number_of_devices() < ngpus:
            continue

        var ctxs = DeviceContextArray[ngpus]()

        comptime for shape_idx in range(len(test_shapes)):
            comptime rows = rebind[Int](test_shapes[shape_idx][0])
            comptime cols = rebind[Int](test_shapes[shape_idx][1])
            print(
                t"====fused-allreduce-residual-rmsnorm-build-graph-{dtype}-"
                t"{fp8_dtype}-{ngpus}-{rows}x{cols}"
            )
            _run[ngpus, fp8_dtype, rows, cols](ctxs.device_contexts)

        comptime for shape_idx in range(len(lamport_shapes)):
            comptime rows = rebind[Int](lamport_shapes[shape_idx][0])
            comptime cols = rebind[Int](lamport_shapes[shape_idx][1])
            print(
                t"====fused-allreduce-residual-rmsnorm-build-graph-{dtype}-"
                t"{dtype}-{ngpus}-{rows}x{cols}"
            )
            _run[ngpus, dtype, rows, cols](ctxs.device_contexts)

        comptime for shape_idx in range(len(post_norm_shapes)):
            comptime rows = rebind[Int](post_norm_shapes[shape_idx][0])
            comptime cols = rebind[Int](post_norm_shapes[shape_idx][1])
            print(
                t"====lamport-post-norm-residual-build-graph-{dtype}-"
                t"{ngpus}-{rows}x{cols}"
            )
            lamport_post_norm_build_graph_test[rows, cols](ctxs.device_contexts)
