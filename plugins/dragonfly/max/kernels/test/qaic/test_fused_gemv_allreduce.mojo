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
"""The fused projection + allreduce, checked against the unfused gemv.

One launch per rank does what the graph does in two. Every rank gets identical
inputs, so the expected result is the unfused gemv on one rank times
`NUM_DEVICES`, with values kept small enough that the product is exact in fp16
and the comparison is bit-exact. Two cases: the FFN shape with the gate/up
activation folded in, and the attention shape without it.

A third case covers the op's prefill path, which is not fused: the chunked
1-stage collective, run in place over a payload that spans several slots and
ends on a ragged, odd-length chunk. A fourth runs the FFN shape over an MXFP6
fixed-grid weight against the MXFP6 gemv.
"""

from std.memory import alloc
from std.testing import assert_equal
from std.math import ceildiv

from max.gpu.host import DeviceBuffer, DeviceContext, DeviceContextArray

from qaic_max import NPUExecutionConfiguration
from qaic_max._qaic_target_info import default_qaic_accelerator

from builtin_kernels.qaic.fused_gemv_allreduce import (
    _allreduce_1stage_rank,
    gemv_allreduce_rank,
)
from builtin_kernels.qaic.gemv import gemv_kernel
from builtin_kernels.qaic.gemv_mxfp6 import gemv_mxfp6_kernel
from builtin_kernels.qaic.gemv_mxfp6 import MXFP6_GEMV_WIN_CHUNKS
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qccl_comms import _launch_per_device
from builtin_kernels.qaic.qshmem_allreduce import QSHMEM_ALLREDUCE_MAX_ELEMS

from qshmem_test_utils import qshmem_test_has_devices

comptime NUM_DEVICES: Int = 4
comptime DTYPE: DType = DType.float16
comptime NUM_CORES: Int = 16
comptime K: Int = 256
"""Contraction width per rank. A multiple of 64: the gemv stages A in HVX
vector widths."""
comptime N: Int = 512
"""Output width, and the collective's payload in elements."""
comptime GELU_SCALE: Float64 = 1.0
comptime PREFILL_ELEMS: Int = 2 * QSHMEM_ALLREDUCE_MAX_ELEMS + 1001
"""Two full slots plus a ragged, odd tail, so the last chunk exercises both
the partial-slot length and the odd-count word rounding."""


def _unfused_gemv[
    fold_gelu: Bool
](
    C: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    A: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    W: Pointer[Scalar[DTYPE], MutUnsafeAnyOrigin],
    ctx: DeviceContext,
) raises:
    comptime npu_fn = gemv_kernel[
        dtype=DTYPE,
        num_cores=NUM_CORES,
        fold_gelu_gate_up=fold_gelu,
        gelu_scale=GELU_SCALE,
    ]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=NUM_CORES),
        compiled,
        C,
        A,
        W,
        K,
        N,
    )


def _check_case[fold_gelu: Bool](dev_ctxs: DeviceContextArray) raises:
    comptime a_elems = 2 * K if fold_gelu else K

    # Small, varied, and identical on every rank: `gate` cycles so gelu stays
    # away from its flat region, `up` varies down the row, and `w` keeps the
    # dot product where fp16 still resolves a 4x sum exactly.
    var a_host = List(length=a_elems, fill=Scalar[DTYPE](0))
    var w_host = List(length=N * K, fill=Scalar[DTYPE](0))
    for i in range(K):
        a_host[i] = Scalar[DTYPE](1.0 + Float64(i % 3) * 0.5)
    comptime if fold_gelu:
        for i in range(K):
            a_host[K + i] = Scalar[DTYPE](0.5 + Float64(i % 5) * 0.25)
    for j in range(N):
        for i in range(K):
            w_host[j * K + i] = Scalar[DTYPE](
                0.03125 if (i + j) % 2 == 0 else 0.0625
            )

    def make_a_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        var a = dev_ctxs[i].enqueue_create_buffer[DTYPE](a_elems)
        dev_ctxs[i].enqueue_copy(a, a_host)
        return a^

    def make_w_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        var w = dev_ctxs[i].enqueue_create_buffer[DTYPE](N * K)
        dev_ctxs[i].enqueue_copy(w, w_host)
        return w^

    def make_out(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](N)

    var a_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_a_dev)
    var w_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_w_dev)
    var outs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_out)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    # Reference: the unfused gemv on rank 0, no collective.
    var ref_dev = dev_ctxs[0].enqueue_create_buffer[DTYPE](N)
    _unfused_gemv[fold_gelu](
        ref_dev.unsafe_ptr().as_unsafe_any_origin(),
        a_devs[0].unsafe_ptr().as_unsafe_any_origin(),
        w_devs[0].unsafe_ptr().as_unsafe_any_origin(),
        dev_ctxs[0],
    )
    dev_ctxs[0].synchronize()
    var ref_host = List(length=N, fill=Scalar[DTYPE](0))
    dev_ctxs[0].enqueue_copy(ref_host, ref_dev)
    dev_ctxs[0].synchronize()

    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var out_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: outs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var a_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: a_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var w_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: w_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )

    # One fused launch per rank on its own worker, the way each rank's graph
    # op issues it; the four rendezvous on device.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch[
        index: Int
    ]() raises {imm out_ptrs, imm a_ptrs, imm w_ptrs, imm dev_ctxs}:
        gemv_allreduce_rank[
            dtype=DTYPE,
            gelu_scale=GELU_SCALE,
            fold_gelu=fold_gelu,
            num_cores=NUM_CORES,
        ](
            out_ptrs[index],
            a_ptrs[index],
            w_ptrs[index],
            K,
            N,
            N * K * 2,
            UInt32(index),
            UInt32(NUM_DEVICES),
            dev_ctxs[index],
        )

    _launch_per_device[NUM_DEVICES](launch, dev_ctxs, "fused_gemv_allreduce")
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    var got = List(length=N, fill=Scalar[DTYPE](0))
    for i in range(NUM_DEVICES):
        dev_ctxs[i].enqueue_copy(got, outs[i])
        dev_ctxs[i].synchronize()
        for j in range(N):
            var expected = Scalar[DTYPE](Int(NUM_DEVICES)) * ref_host[j]
            assert_equal(
                got[j],
                expected,
                String(
                    "fold_gelu=",
                    fold_gelu,
                    " rank ",
                    i,
                    " element ",
                    j,
                    ": fused gave ",
                    got[j],
                    " but ",
                    NUM_DEVICES,
                    "x the unfused reference is ",
                    expected,
                ),
            )

    # These lists' last use is an async copy; keep them alive past the sync.
    _ = a_host^
    _ = w_host^
    # The launch reads these through raw pointers, so nothing above holds them
    # and Mojo would otherwise free them at their last named use, before the
    # dispatch runs.
    _ = a_devs^
    _ = w_devs^
    _ = outs^


def _prefill_input(i: Int, rank: Int) -> Scalar[DTYPE]:
    # The position term cycles with a period that does not divide the slot
    # size, so element `i` of one chunk differs from element `i` of the next;
    # the rank term differs per peer. All of it, and the four-way sum, is
    # exact in fp16.
    return Scalar[DTYPE](Float64(i % 251) * 0.125 + Float64(rank) * 0.0625)


def _check_prefill_chunks(dev_ctxs: DeviceContextArray) raises:
    var host = List(length=PREFILL_ELEMS, fill=Scalar[DTYPE](0))

    def make_buf(r: Int) raises {ref} -> DeviceBuffer[DTYPE]:
        for i in range(PREFILL_ELEMS):
            host[i] = _prefill_input(i, r)
        var b = dev_ctxs[r].enqueue_create_buffer[DTYPE](PREFILL_ELEMS)
        dev_ctxs[r].enqueue_copy(b, host)
        dev_ctxs[r].synchronize()
        return b^

    var bufs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_buf)

    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: bufs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )

    # In place, as both production callers run it.
    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch[index: Int]() raises {imm ptrs, imm dev_ctxs}:
        _allreduce_1stage_rank[DTYPE](
            ptrs[index],
            ptrs[index],
            PREFILL_ELEMS,
            UInt32(index),
            UInt32(NUM_DEVICES),
            dev_ctxs[index],
        )

    _launch_per_device[NUM_DEVICES](launch, dev_ctxs, "fused_gemv_allreduce")
    for r in range(NUM_DEVICES):
        dev_ctxs[r].synchronize()

    var got = List(length=PREFILL_ELEMS, fill=Scalar[DTYPE](0))
    for r in range(NUM_DEVICES):
        dev_ctxs[r].enqueue_copy(got, bufs[r])
        dev_ctxs[r].synchronize()
        for i in range(PREFILL_ELEMS):
            var expected = Scalar[DTYPE](Float64(i % 251) * 0.5 + 0.375)
            if got[i] != expected:
                raise Error(
                    "prefill rank ",
                    r,
                    " element ",
                    i,
                    " (chunk ",
                    i // QSHMEM_ALLREDUCE_MAX_ELEMS,
                    "): got ",
                    got[i],
                    ", expected ",
                    expected,
                )

    # These buffers' last use is async work; keep them alive past the sync.
    _ = host^
    _ = bufs^


# The raw MXFP6 fixed grid `gemv_mxfp6_kernel` reads: `ceildiv(N, 32)` row
# tiles x `ceildiv(K, 128)` chunks per tile x 3200 bytes per chunk, each chunk
# 128 scale bytes then 4096 packed E2M3 codes (see `test_gemv_mxfp6.mojo`).
comptime MX_TILE_ROWS: Int = 32
comptime MX_CHUNK_K: Int = 128
comptime MX_CHUNK_ELEMS: Int = 4096
comptime MX_CHUNK_SCALES: Int = 128
comptime MX_CHUNK_BYTES: Int = 3200
comptime MX_SCALE_LO: Int = 112
comptime MX_SCALE_HI: Int = 125
comptime MX_GRID_BYTES: Int = ceildiv(N, MX_TILE_ROWS) * ceildiv(
    K, MX_CHUNK_K
) * MX_CHUNK_BYTES


def _next_rand(mut rng: UInt32) -> UInt32:
    rng = rng * 1664525 + 1013904223
    return rng >> 8


def _check_mxfp6_case(dev_ctxs: DeviceContextArray) raises:
    var grid = List(length=MX_GRID_BYTES, fill=UInt8(0))
    var e2m3 = List(length=MX_CHUNK_ELEMS, fill=UInt8(0))
    var gate_up_host = List(length=2 * K, fill=Scalar[DTYPE](0))

    var rng: UInt32 = 0x5A5A5A5
    # Gate spans the sign change so the activation is exercised; scales and
    # codes are random over the format's finite range.
    for i in range(K):
        gate_up_host[i] = Scalar[DTYPE](
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 6.0 - 3.0
        )
        gate_up_host[K + i] = Scalar[DTYPE](
            Float64(Int(_next_rand(rng) & 0x3FF)) / 1024.0 * 4.0 - 2.0
        )
    for t in range(ceildiv(N, MX_TILE_ROWS)):
        for ci in range(ceildiv(K, MX_CHUNK_K)):
            var base = (t * ceildiv(K, MX_CHUNK_K) + ci) * MX_CHUNK_BYTES
            for sc in range(MX_CHUNK_SCALES):
                grid[base + sc] = UInt8(
                    MX_SCALE_LO
                    + Int(
                        _next_rand(rng) % UInt32(MX_SCALE_HI - MX_SCALE_LO + 1)
                    )
                )
            for e in range(MX_CHUNK_ELEMS):
                e2m3[e] = UInt8(_next_rand(rng) & 63) << 2
            pack_mxfp6_elements[MX_CHUNK_ELEMS](
                e2m3.unsafe_ptr(),
                grid.unsafe_ptr().unsafe_offset(base + MX_CHUNK_SCALES),
            )

    def make_a_dev(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        var a = dev_ctxs[i].enqueue_create_buffer[DTYPE](2 * K)
        dev_ctxs[i].enqueue_copy(a, gate_up_host)
        return a^

    def make_w_dev(i: Int) raises {imm} -> DeviceBuffer[DType.uint8]:
        var w = dev_ctxs[i].enqueue_create_buffer[DType.uint8](MX_GRID_BYTES)
        dev_ctxs[i].enqueue_copy(w, grid)
        return w^

    def make_out(i: Int) raises {imm} -> DeviceBuffer[DTYPE]:
        return dev_ctxs[i].enqueue_create_buffer[DTYPE](N)

    var a_devs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_a_dev)
    var w_devs = Array[DeviceBuffer[DType.uint8], NUM_DEVICES](
        fill_with=make_w_dev
    )
    var outs = Array[DeviceBuffer[DTYPE], NUM_DEVICES](fill_with=make_out)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    # Reference: the MXFP6 gemv with the same fold, on rank 0, no collective.
    var ref_dev = dev_ctxs[0].enqueue_create_buffer[DTYPE](N)
    comptime ref_fn = gemv_mxfp6_kernel[
        num_cores=NUM_CORES,
        win_chunks=MXFP6_GEMV_WIN_CHUNKS,
        fold_gelu_gate_up=True,
        gelu_scale=GELU_SCALE,
    ]
    var compiled = dev_ctxs[0].compile_function[ref_fn]()
    dev_ctxs[0].enqueue_function(
        NPUExecutionConfiguration(num_cores=NUM_CORES),
        compiled,
        ref_dev.unsafe_ptr().as_unsafe_any_origin(),
        a_devs[0].unsafe_ptr().as_unsafe_any_origin(),
        w_devs[0].unsafe_ptr().as_unsafe_any_origin(),
        K,
        N,
    )
    dev_ctxs[0].synchronize()
    var ref_host = List(length=N, fill=Scalar[DTYPE](0))
    dev_ctxs[0].enqueue_copy(ref_host, ref_dev)
    dev_ctxs[0].synchronize()

    comptime RawPtr = MutPointer[NoneType, MutAnyOrigin]
    var out_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: outs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var a_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: a_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )
    var w_ptrs = Array[RawPtr, NUM_DEVICES](
        fill_with=lambda i {ref}: w_devs[i]
        .unsafe_ptr()
        .unsafe_bitcast[NoneType]()
        .unsafe_origin_cast[MutAnyOrigin]()
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch[
        index: Int
    ]() raises {imm out_ptrs, imm a_ptrs, imm w_ptrs, imm dev_ctxs}:
        gemv_allreduce_rank[
            dtype=DTYPE,
            gelu_scale=GELU_SCALE,
            fold_gelu=True,
            w_mxfp6=True,
            num_cores=NUM_CORES,
        ](
            out_ptrs[index],
            a_ptrs[index],
            w_ptrs[index],
            K,
            N,
            MX_GRID_BYTES,
            UInt32(index),
            UInt32(NUM_DEVICES),
            dev_ctxs[index],
        )

    _launch_per_device[NUM_DEVICES](launch, dev_ctxs, "fused_gemv_allreduce")
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    var got = List(length=N, fill=Scalar[DTYPE](0))
    for i in range(NUM_DEVICES):
        dev_ctxs[i].enqueue_copy(got, outs[i])
        dev_ctxs[i].synchronize()
        for j in range(N):
            # Four identical fp16 contributions: the sum is a power-of-two
            # scaling of the reference, so it is exact.
            var expected = Scalar[DTYPE](Int(NUM_DEVICES)) * ref_host[j]
            if got[j] != expected:
                raise Error(
                    "mxfp6 rank ",
                    i,
                    " element ",
                    j,
                    ": fused gave ",
                    got[j],
                    " but ",
                    NUM_DEVICES,
                    "x the MXFP6 gemv reference is ",
                    expected,
                )

    # The host lists' last use is an async copy, and the launch reads the
    # device buffers through raw pointers that don't keep them alive; keep
    # them all alive past the sync.
    _ = gate_up_host^
    _ = grid^
    _ = a_devs^
    _ = w_devs^
    _ = outs^


def main() raises:
    if not qshmem_test_has_devices("fused_gemv_allreduce", NUM_DEVICES):
        print("\nALL CASES PASS")
        return

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )

    _check_case[fold_gelu=True](dev_ctxs)
    _check_case[fold_gelu=False](dev_ctxs)
    _check_prefill_chunks(dev_ctxs)
    _check_mxfp6_case(dev_ctxs)
    print("\nALL CASES PASS")
