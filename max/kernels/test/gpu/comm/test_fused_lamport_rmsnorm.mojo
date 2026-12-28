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
"""Correctness test for the fused high-perf Lamport allreduce + RMSNorm.

2, 4 and 8 GPUs (as many as the host has), bf16. Sweeps several (M, K)
shapes and checks the fused kernel (`lamport_allreduce_rmsnorm`) against
the **unfused** composition the fused kernel is replacing: a generic
`allreduce` (which routes to the standalone Lamport AR for small bf16
messages with P2P) writes a bf16 AR sum, then RMSNorm is applied to that
bf16 intermediate. The reference captures the bf16-storage precision of
the unfused chain rather than a host-fp32 idealization, so a passing test
means "fusing does not change the answer beyond the bf16 round-trip noise
of the unfused path".

The K range covers the fused kernel's shape constraints
(`cols % atomic_width == 0` and `cols/atomic_width <= BLOCK_SIZE`; for
bf16 that's `cols % 8 == 0` and `cols <= 8192`). At 8 GPUs on H100 or
newer, a message of at most 512 KiB spreads a row over a cluster, so cols
may reach 16384 there.
"""

from std.math import isclose
from std.sys import size_of
from std.random import random_float64
from std.memory import bitcast

from max.gpu.host import DeviceBuffer, DeviceContext

from layout import Coord, TileTensor, row_major

from comm import Signal, group_start, group_end
from comm.sync import init_signal_buffer
from comm.sync import enable_p2p
from comm.allreduce import allreduce
from comm.allreduce_lamport_rmsnorm import (
    _lamport_allreduce_rmsnorm_launch,
    lamport_allreduce_rmsnorm,
    lamport_allreduce_rmsnorm_fits,
)
from nn.normalization import rms_norm_gpu

from internal_utils import assert_almost_equal
from std.testing import assert_equal, assert_true
from std.utils.index import Index
from std.utils.numerics import nan

comptime dtype = DType.bfloat16
comptime EPS = Float32(1e-6)

# Iterations per case: > 3 so the three-generation Lamport rotation wraps at
# least once (the bare-Lamport AR test uses 12; we match it).
comptime NUM_ITERS = 12

# Back-to-back calls for the unsynced-skew test. Large so inter-rank drift
# has many opportunities to accumulate across the three-generation rotation.
comptime NUM_UNSYNCED_ITERS = 32

comptime test_gpu_counts = [2, 4, 8]


def _assert_close(got: Span[Float32, _], want: Span[Float32, _]) raises:
    comptime atol = 1e-2
    comptime rtol = 1e-2
    for i in range(len(want)):
        # `assert_almost_equal` formats a message for every element, which is
        # slow at 8 ranks. Run it only on a failure, for its report.
        if not isclose(got[i], want[i], atol=atol, rtol=rtol):
            assert_almost_equal(got, want, atol=atol, rtol=rtol)


def _case_str(M: Int, K: Int, *, tag: String = "") -> String:
    var suffix = ("-" + tag) if tag != "" else ""
    return String("====fused-lamport-ar-rmsnorm-bf16-", M, "x", K, suffix)


def _neg_zero_bits() -> Scalar[dtype]:
    """Returns the bf16 bit pattern for -0.0 (sign bit set, mantissa+exp=0).

    Lamport uses fp32 `-0.0` (0x80000000) as the readiness sentinel; bf16
    `-0.0` is the top 16 bits of that (0x8000). The fused kernel calls
    `remove_neg_zero` on the local input pack to sanitize real-data `-0.0`
    lanes before pushing -- if that path is broken, real data is mistaken
    for the sentinel and the kernel deadlocks or returns wrong sums.
    """
    return bitcast[dtype, 1](UInt16(0x8000))[0]


def _run_rms_norm_unfused[
    epsilon: Float32
](
    in_ptr: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    out_ptr: MutPointer[Scalar[dtype], MutAnyOrigin],
    gamma_ptr: ImmPointer[Scalar[dtype], ImmAnyOrigin],
    M: Int,
    K: Int,
    ctx: DeviceContext,
) raises:
    """Per-device RMSNorm reading [M, K] from `in_ptr` and writing [M, K] to
    `out_ptr`. Wraps `rms_norm_gpu` with the minimal input/output lambdas it
    requires. Takes raw pointers (not DeviceBuffer) so callers can pass slice
    offsets into a larger buffer."""
    var shape = (M, K)
    var in_view = TileTensor(in_ptr, row_major(Coord(shape)))
    var out_view = TileTensor(out_ptr, row_major(Coord(shape)))
    var gamma_view = TileTensor(gamma_ptr, row_major(Coord(Index(K))))

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def input_fn[width: Int](coords: Coord) {var in_view} -> SIMD[dtype, width]:
        return in_view.load[width=width](coords)

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def output_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {var out_view} -> None:
        out_view.store[alignment=alignment](coords, val)

    rms_norm_gpu[
        2,  # rank
        epsilon=epsilon,
        weight_offset=Float32(0),
        multiply_before_cast=True,
    ](input_fn, output_fn, Coord(shape), gamma_view, ctx)


def rmsnorm_test[
    ngpus: Int,
    *,
    seed_neg_zero: Bool = False,
    interleave_zero_rows: Bool = False,
](
    list_of_ctx: List[DeviceContext[]],
    M: Int,
    K: Int,
    iters: Int = NUM_ITERS,
) raises:
    """Compare `lamport_allreduce_rmsnorm` (fused) against an on-device
    unfused chain (`allreduce` -> bf16 sum -> `rms_norm_gpu`) across many
    calls. The unfused reference is computed once from a single AR pass via
    on-device `allreduce` + `rms_norm_gpu`; the fused kernel is iterated
    `iters` times so the three-generation rotation wraps multiple times.

    `seed_neg_zero=True` seeds every other input lane with `-0.0` (the bf16
    bit pattern matching Lamport's fp32 sentinel under truncation). Since
    `x + (-0.0) == x`, the sum is unchanged, but the kernel must
    `remove_neg_zero` the input pack before pushing -- if not, real data
    is mistaken for the sentinel and the kernel deadlocks or misreduces.

    `interleave_zero_rows=True` issues a zero-row call on every rank before
    each fused call, as a step that skips speculative drafting does. It must
    not launch, so the generation rotation stays in step and every real call
    still matches the reference."""
    print(
        t"==== fused Lamport AR+RMSNorm  ngpus= {ngpus}  M= {M}  K= {K}  iters="
        t" {iters}"
    )

    var act_size = M * K

    # ---- Per-device buffers. ----
    var act_in = List[DeviceBuffer[dtype]](capacity=ngpus)
    var gamma = List[DeviceBuffer[dtype]](capacity=ngpus)
    var ar_out = List[DeviceBuffer[dtype]](capacity=ngpus)
    var unfused_out = List[DeviceBuffer[dtype]](capacity=ngpus)
    var fused_out = List[DeviceBuffer[dtype]](capacity=ngpus)

    # Separate signal buffers for the unfused AR vs the fused AR+RMSNorm
    # kernel; both use the same `Signal` layout (lamport_region +
    # lamport_state) but each rotates its own generation flag independently.
    var sigs_ar_devbufs = List[DeviceBuffer[.uint8]](capacity=ngpus)
    var sigs_fused_devbufs = List[DeviceBuffer[.uint8]](capacity=ngpus)

    var gamma_host = List(length=K, fill=Scalar[dtype](0))
    for i in range(K):
        gamma_host[i] = random_float64(min=0.5, max=1.5).cast[dtype]()
    var act_host = List[List[Scalar[dtype]]](
        length=ngpus,
        fill_with=lambda _i: List(length=act_size, fill=Scalar[dtype](0)),
    )

    var neg_zero = _neg_zero_bits()
    for g in range(ngpus):
        ref a = act_host[g]
        for i in range(act_size):
            if seed_neg_zero and (i % 2 == 0):
                a[i] = neg_zero
            else:
                a[i] = random_float64(min=-0.5, max=0.5).cast[dtype]()

        act_in.append(list_of_ctx[g].enqueue_create_buffer[dtype](act_size))
        gamma.append(list_of_ctx[g].enqueue_create_buffer[dtype](K))
        ar_out.append(list_of_ctx[g].enqueue_create_buffer[dtype](act_size))
        unfused_out.append(
            list_of_ctx[g].enqueue_create_buffer[dtype](act_size)
        )
        fused_out.append(list_of_ctx[g].enqueue_create_buffer[dtype](act_size))
        list_of_ctx[g].enqueue_copy(act_in[g], act_host[g])
        list_of_ctx[g].enqueue_copy(gamma[g], gamma_host)

        # Both kernels need sentinel-initialized Signal buffers. The fused
        # kernel embeds the Lamport region in `Signal.lamport_region`; the
        # generic allreduce also routes to Lamport for these small bf16
        # messages and uses the same region.
        sigs_ar_devbufs.append(
            list_of_ctx[g].create_buffer_sync[.uint8](size_of[Signal]())
        )
        sigs_fused_devbufs.append(
            list_of_ctx[g].create_buffer_sync[.uint8](size_of[Signal]())
        )
        init_signal_buffer(sigs_ar_devbufs[g], list_of_ctx[g])
        init_signal_buffer(sigs_fused_devbufs[g], list_of_ctx[g])

    var rank_sigs_ar = Array[MutPointer[Signal, MutAnyOrigin], ngpus](
        fill_with=lambda i {ref}: Signal.unsafe_ptr_from(sigs_ar_devbufs[i])
    )
    var rank_sigs_fused = Array[MutPointer[Signal, MutAnyOrigin], ngpus](
        fill_with=lambda i {ref}: Signal.unsafe_ptr_from(sigs_fused_devbufs[i])
    )

    for g in range(ngpus):
        list_of_ctx[g].synchronize()

    # ---- TileTensor views over the input/output buffers for `allreduce`. ----
    var act_layout = row_major(act_size)
    comptime InTensorType = TileTensor[
        dtype, type_of(row_major(0)), ImmAnyOrigin
    ]
    var in_tensors = Array[InTensorType, ngpus](
        fill_with=lambda g: InTensorType(
            rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                act_in[g].unsafe_ptr()
            ),
            act_layout,
        )
    )
    comptime OutTensorType = TileTensor[
        dtype, type_of(row_major(0)), MutAnyOrigin
    ]
    var ar_out_tensors = Array[OutTensorType, ngpus](
        fill_with=lambda g: OutTensorType(
            rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                ar_out[g].unsafe_ptr()
            ),
            act_layout,
        )
    )

    # ---- Unfused reference: on-device AR -> on-device rms_norm_gpu. ----
    # `allreduce` routes to the standalone Lamport AR for this shape (small,
    # bf16, P2P), so the bf16 intermediate is exactly what the unfused
    # production path would produce. Then `rms_norm_gpu` reads that bf16 AR
    # sum and writes the normed result to `unfused_out[g]`.
    group_start()
    comptime for g in range(ngpus):
        allreduce[ngpus=ngpus](
            in_tensors, ar_out_tensors[g], rank_sigs_ar, list_of_ctx[g]
        )
    group_end()
    for g in range(ngpus):
        list_of_ctx[g].synchronize()

    for g in range(ngpus):
        _run_rms_norm_unfused[EPS](
            rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                ar_out[g].unsafe_ptr()
            ),
            rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                unfused_out[g].unsafe_ptr()
            ),
            rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                gamma[g].unsafe_ptr()
            ),
            M,
            K,
            list_of_ctx[g],
        )
    for g in range(ngpus):
        list_of_ctx[g].synchronize()

    # Copy rank 0's unfused output back to host as the comparison reference
    # (all ranks compute identical AR+RMSNorm outputs).
    var expected_host = List(length=act_size, fill=Scalar[dtype](0))
    list_of_ctx[0].enqueue_copy(expected_host, unfused_out[0])
    list_of_ctx[0].synchronize()
    var expected = List(length=act_size, fill=Float32(0))
    for i in range(act_size):
        expected[i] = expected_host[i].cast[.float32]()

    # ---- Fused kernel: `lamport_allreduce_rmsnorm` on each device. ----
    var host = List(length=act_size, fill=Scalar[dtype](0))
    var got = List(length=act_size, fill=Float32(0))

    for it in range(iters):
        comptime if interleave_zero_rows:
            comptime for g in range(ngpus):
                lamport_allreduce_rmsnorm[dtype, ngpus](
                    g,
                    rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                        act_in[g].unsafe_ptr()
                    ),
                    rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                        fused_out[g].unsafe_ptr()
                    ),
                    rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                        gamma[g].unsafe_ptr()
                    ),
                    rank_sigs_fused,
                    0,
                    K,
                    EPS.cast[dtype](),
                    list_of_ctx[g],
                )
        group_start()
        comptime for g in range(ngpus):
            lamport_allreduce_rmsnorm[dtype, ngpus](
                g,
                rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                    act_in[g].unsafe_ptr()
                ),
                rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                    fused_out[g].unsafe_ptr()
                ),
                rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                    gamma[g].unsafe_ptr()
                ),
                rank_sigs_fused,
                M,
                K,
                EPS.cast[dtype](),
                list_of_ctx[g],
            )
        group_end()
        for g in range(ngpus):
            list_of_ctx[g].synchronize()

        for g in range(ngpus):
            list_of_ctx[g].enqueue_copy(host, fused_out[g])
            list_of_ctx[g].synchronize()
            for i in range(act_size):
                got[i] = host[i].cast[.float32]()
            _assert_close(got, expected)
        print("  [ok] iter", it, "matches unfused reference")

    # Keep these host lists alive until their async copies complete.
    _ = act_host^
    _ = gamma_host^
    print("PASSED\n")


def unsynced_skew_test[
    ngpus: Int, has_residual: Bool = False
](list_of_ctx: List[DeviceContext[]], M: Int, K: Int) raises:
    """Enqueue NUM_UNSYNCED_ITERS fused calls back-to-back with NO cross-rank
    sync between calls, then verify every call's slice in a single final pass.

    `rmsnorm_test` `synchronize()`s every rank after each call, which pins
    the inter-rank generation skew to zero -- the three-generation slack is
    never exercised. A real model launches collectives back-to-back per rank
    with no cross-rank barrier, letting ranks drift in `flag`. A fast rank's
    per-call clear (generation `(flag+2)%3`) can race a slow rank's read of
    the generation being reused; if one generation of slack is ever
    insufficient, a call returns a wrong sum here.

    Each call uses a DISTINCT input/output slice of one big per-rank buffer,
    so every result survives to a single final verification pass -- no
    per-call sync between fused launches. The inputs vary along the row at a
    rate that differs between ranks and, with a period of 11 calls (coprime
    with the 3 generations), between calls. So a stale cross-generation read
    or a missing rank changes the normed row, not only its scale. The outputs
    start as NaN, so a dropped write fails too, and every rank is checked. The
    unfused reference is computed slice-by-slice WITH per-call sync BEFORE the
    fused skew loop, so the reference is deterministic.

    `has_residual` adds a replicated residual before the norm, the form the
    graph compiler fuses a pre-norm layer into, and checks the joined stream
    bit for bit. The reference gets it through rank 0's input, which keeps
    every sum exact.

    Detection is timing-dependent -- run under `--runs_per_test`.
    """
    print(
        _case_str(M, K, tag="unsynced-skew"),
        "ngpus=",
        ngpus,
        "residual=",
        has_residual,
        "iters=",
        NUM_UNSYNCED_ITERS,
    )
    var slice_size = M * K
    var total_size = NUM_UNSYNCED_ITERS * slice_size

    # Per-rank big buffers spanning all iter slices.
    var act_big = List[DeviceBuffer[dtype]](capacity=ngpus)
    var ar_big = List[DeviceBuffer[dtype]](capacity=ngpus)
    var unfused_big = List[DeviceBuffer[dtype]](capacity=ngpus)
    var fused_big = List[DeviceBuffer[dtype]](capacity=ngpus)
    var gamma = List[DeviceBuffer[dtype]](capacity=ngpus)
    var residual = List[DeviceBuffer[dtype]](capacity=ngpus)
    var joined_big = List[DeviceBuffer[dtype]](capacity=ngpus)
    var act_host = List[List[Scalar[dtype]]](
        length=ngpus,
        fill_with=lambda _i: List(length=total_size, fill=Scalar[dtype](0)),
    )
    var residual_host = List[Scalar[dtype]](
        length=slice_size, fill_with=lambda j: Scalar[dtype](j % 7)
    )

    # Separate signal buffers per kernel path -- as in `rmsnorm_test`.
    var sigs_ar_devbufs = List[DeviceBuffer[.uint8]](capacity=ngpus)
    var sigs_fused_devbufs = List[DeviceBuffer[.uint8]](capacity=ngpus)

    var gamma_host = List(length=K, fill=Scalar[dtype](0))
    for i in range(K):
        gamma_host[i] = random_float64(min=0.5, max=1.5).cast[dtype]()

    for g in range(ngpus):
        # Element j of call it on rank g: (g + 1) + ((it + (g + 1) * j) % 11).
        # The sum over 8 ranks is at most 116, so it is exact in bf16.
        ref h = act_host[g]
        for it in range(NUM_UNSYNCED_ITERS):
            for j in range(slice_size):
                h[it * slice_size + j] = Scalar[dtype](
                    g + 1 + (it + (g + 1) * j) % 11
                )

        act_big.append(list_of_ctx[g].enqueue_create_buffer[dtype](total_size))
        ar_big.append(list_of_ctx[g].enqueue_create_buffer[dtype](total_size))
        unfused_big.append(
            list_of_ctx[g].enqueue_create_buffer[dtype](total_size)
        )
        fused_big.append(
            list_of_ctx[g].enqueue_create_buffer[dtype](total_size)
        )
        gamma.append(list_of_ctx[g].enqueue_create_buffer[dtype](K))
        list_of_ctx[g].enqueue_copy(act_big[g], h)
        list_of_ctx[g].enqueue_copy(gamma[g], gamma_host)
        list_of_ctx[g].enqueue_memset(fused_big[g], nan[dtype]())
        comptime if has_residual:
            residual.append(
                list_of_ctx[g].enqueue_create_buffer[dtype](slice_size)
            )
            joined_big.append(
                list_of_ctx[g].enqueue_create_buffer[dtype](total_size)
            )
            list_of_ctx[g].enqueue_copy(residual[g], residual_host)
            list_of_ctx[g].enqueue_memset(joined_big[g], nan[dtype]())

        # Where the reference takes the 2-stage kernel (8xH100 or 8xMI355 at
        # 896 KiB), it stages its partition after the `Signal`.
        sigs_ar_devbufs.append(
            list_of_ctx[g].create_buffer_sync[.uint8](
                size_of[Signal]() + slice_size * size_of[dtype]()
            )
        )
        sigs_fused_devbufs.append(
            list_of_ctx[g].create_buffer_sync[.uint8](size_of[Signal]())
        )
        init_signal_buffer(sigs_ar_devbufs[g], list_of_ctx[g])
        init_signal_buffer(sigs_fused_devbufs[g], list_of_ctx[g])

    var rank_sigs_ar = Array[MutPointer[Signal, MutAnyOrigin], ngpus](
        fill_with=lambda i {ref}: Signal.unsafe_ptr_from(sigs_ar_devbufs[i])
    )
    var rank_sigs_fused = Array[MutPointer[Signal, MutAnyOrigin], ngpus](
        fill_with=lambda i {ref}: Signal.unsafe_ptr_from(sigs_fused_devbufs[i])
    )

    for g in range(ngpus):
        list_of_ctx[g].synchronize()

    comptime if has_residual:
        for i in range(total_size):
            act_host[0][i] += residual_host[i % slice_size]
        list_of_ctx[0].enqueue_copy(act_big[0], act_host[0])
        list_of_ctx[0].synchronize()

    # ---- Unfused reference, slice-by-slice WITH per-call sync. ----
    comptime InType = TileTensor[dtype, type_of(row_major(0)), ImmAnyOrigin]
    comptime OutType = TileTensor[dtype, type_of(row_major(0)), MutAnyOrigin]
    var act_layout = row_major(slice_size)

    for it in range(NUM_UNSYNCED_ITERS):
        var base = it * slice_size
        var in_tensors = Array[InType, ngpus](
            fill_with=lambda g: InType(
                rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                    act_big[g].unsafe_ptr().unsafe_offset(base)
                ),
                act_layout,
            )
        )
        var ar_out_tensors = Array[OutType, ngpus](
            fill_with=lambda g: OutType(
                rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                    ar_big[g].unsafe_ptr().unsafe_offset(base)
                ),
                act_layout,
            )
        )

        group_start()
        comptime for g in range(ngpus):
            allreduce[ngpus=ngpus](
                in_tensors, ar_out_tensors[g], rank_sigs_ar, list_of_ctx[g]
            )
        group_end()
        for g in range(ngpus):
            list_of_ctx[g].synchronize()

        # rms_norm_gpu on this slice's AR output per device. Pointer-offset
        # into the big buffer (no DeviceBuffer slice API needed).
        for g in range(ngpus):
            _run_rms_norm_unfused[EPS](
                rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                    ar_big[g].unsafe_ptr().unsafe_offset(base)
                ),
                rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                    unfused_big[g].unsafe_ptr().unsafe_offset(base)
                ),
                rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                    gamma[g].unsafe_ptr()
                ),
                M,
                K,
                list_of_ctx[g],
            )
        for g in range(ngpus):
            list_of_ctx[g].synchronize()

    comptime if has_residual:
        for i in range(total_size):
            act_host[0][i] -= residual_host[i % slice_size]
        list_of_ctx[0].enqueue_copy(act_big[0], act_host[0])
        list_of_ctx[0].synchronize()

    # ---- Fused: enqueue all calls back-to-back, NO cross-rank sync. ----
    for it in range(NUM_UNSYNCED_ITERS):
        var base = it * slice_size
        comptime for g in range(ngpus):
            var act_ptr = rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                act_big[g].unsafe_ptr().unsafe_offset(base)
            )
            var fused_ptr = rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                fused_big[g].unsafe_ptr().unsafe_offset(base)
            )
            var gamma_ptr = rebind[ImmPointer[Scalar[dtype], ImmAnyOrigin]](
                gamma[g].unsafe_ptr()
            )
            comptime if has_residual:
                _lamport_allreduce_rmsnorm_launch[
                    dtype, ngpus, has_residual=True
                ](
                    g,
                    TileTensor(act_ptr, row_major(M, K)),
                    fused_ptr,
                    gamma_ptr,
                    rank_sigs_fused,
                    M,
                    K,
                    EPS.cast[dtype](),
                    Scalar[dtype](0),
                    list_of_ctx[g],
                    TileTensor(residual[g], row_major(M, K)).as_imm(),
                    TileTensor(
                        rebind[MutPointer[Scalar[dtype], MutAnyOrigin]](
                            joined_big[g].unsafe_ptr().unsafe_offset(base)
                        ),
                        row_major(M, K),
                    ),
                )
            else:
                lamport_allreduce_rmsnorm[dtype, ngpus](
                    g,
                    act_ptr,
                    fused_ptr,
                    gamma_ptr,
                    rank_sigs_fused,
                    M,
                    K,
                    EPS.cast[dtype](),
                    list_of_ctx[g],
                )
        # NO cross-rank synchronize() here -- the whole point of the test.

    # Single barrier after all calls are enqueued, then verify every slice.
    for g in range(ngpus):
        list_of_ctx[g].synchronize()

    var unfused_host = List(length=total_size, fill=Scalar[dtype](0))
    var fused_host = List(length=total_size, fill=Scalar[dtype](0))
    var expected_f32 = List(length=slice_size, fill=Float32(0))
    var got_f32 = List(length=slice_size, fill=Float32(0))

    # Verify every rank's slices against that rank's unfused reference.
    for g in range(ngpus):
        list_of_ctx[g].enqueue_copy(unfused_host, unfused_big[g])
        list_of_ctx[g].enqueue_copy(fused_host, fused_big[g])
        list_of_ctx[g].synchronize()

        for it in range(NUM_UNSYNCED_ITERS):
            var base = it * slice_size
            for i in range(slice_size):
                expected_f32[i] = unfused_host[base + i].cast[.float32]()
                got_f32[i] = fused_host[base + i].cast[.float32]()
            _assert_close(got_f32, expected_f32)

        comptime if has_residual:
            list_of_ctx[g].enqueue_copy(unfused_host, ar_big[g])
            list_of_ctx[g].enqueue_copy(fused_host, joined_big[g])
            list_of_ctx[g].synchronize()
            for i in range(total_size):
                assert_equal(fused_host[i], unfused_host[i])

    _ = act_host^
    _ = gamma_host^
    _ = residual_host^
    print(
        "  [ok] all", NUM_UNSYNCED_ITERS, "unsynced slices match on every rank"
    )
    print("PASSED\n")


def run_all[ngpus: Int]() raises:
    var ctx = List[DeviceContext[]]()
    for i in range(ngpus):
        ctx.append(DeviceContext(device_id=i))

    # Shape sweep. K must be a multiple of `atomic_width` (= 16B / sizeof(dtype)
    # = 8 for bf16) and at most BLOCK_SIZE * atomic_width (= 1024 * 8 = 8192 on
    # Hopper/Blackwell). M is unconstrained at the kernel level.
    #
    # The shapes below cover: small-M decode (Kimi/Llama hidden sizes), wider
    # K, multi-row decode, and the cols == BLOCK_SIZE * atomic_width edge.
    var shapes = List[Tuple[Int, Int]]()
    shapes.append((1, 2048))
    shapes.append((1, 7168))
    shapes.append((8, 4096))
    shapes.append((8, 7168))
    shapes.append((16, 7168))
    shapes.append((32, 1024))
    shapes.append((4, 8192))  # cols == BLOCK_SIZE * atomic_width edge

    # Shape sweep with random inputs (12 iters wraps the Lamport rotation 4x).
    for shape in shapes:
        print(_case_str(shape[0], shape[1]))
        rmsnorm_test[ngpus](ctx, shape[0], shape[1])

    # Producer-sanitize edge case: every other input lane is `-0.0`. Sums are
    # unchanged (x + (-0.0) == x), but the kernel must `remove_neg_zero` the
    # input or real data is mistaken for the readiness sentinel. Two shapes
    # are enough -- the property is shape-independent.
    print(_case_str(8, 7168, tag="negzero"))
    rmsnorm_test[ngpus, seed_neg_zero=True](ctx, 8, 7168)
    print(_case_str(1, 7168, tag="negzero"))
    rmsnorm_test[ngpus, seed_neg_zero=True](ctx, 1, 7168)

    # Zero-row calls between real ones: skipped launches must leave the
    # generation rotation in step across ranks.
    print(_case_str(8, 7168, tag="zero-rows"))
    rmsnorm_test[ngpus, interleave_zero_rows=True](ctx, 8, 7168)

    # Unsynced back-to-back stress: many calls without cross-rank sync,
    # exercising the generation-rotation slack under real inter-rank drift.
    # Race-dependent -- run under `--runs_per_test` for race detection.
    unsynced_skew_test[ngpus](ctx, 8, 7168)
    unsynced_skew_test[ngpus, has_residual=True](ctx, 8, 7168)
    comptime if ngpus == 8:
        # At 8 GPUs on B200 these take cluster sizes 1, 2, 4 and 8, and the
        # 896 KiB call takes the single-block launch. 6144 columns leave one
        # block of a cluster of 4 idle. Only a target with clusters can hold
        # the 16384-column row.
        unsynced_skew_test[ngpus](ctx, 8, 2048)
        unsynced_skew_test[ngpus](ctx, 8, 4096)
        unsynced_skew_test[ngpus](ctx, 8, 6144)
        unsynced_skew_test[ngpus, has_residual=True](ctx, 8, 6144)
        comptime if lamport_allreduce_rmsnorm_fits[dtype, ngpus](8, 16384):
            unsynced_skew_test[ngpus](ctx, 8, 16384)
        unsynced_skew_test[ngpus](ctx, 64, 7168)


def main() raises:
    assert_true(
        DeviceContext.number_of_devices() > 1, "must have multiple GPUs"
    )
    assert_true(enable_p2p(), "failed to enable P2P access between GPUs")
    print(
        t"====fused-lamport-ar-rmsnorm device_count= "
        t"{DeviceContext.number_of_devices()}"
    )

    comptime for ngpus in test_gpu_counts:
        if DeviceContext.number_of_devices() < ngpus:
            continue
        run_all[ngpus]()

    print("All fused Lamport AR+RMSNorm checks passed.")
