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
"""Checks the Gemma4 dense TP4 MXFP6 HMX FFN batch kernel and allreduce."""

from std.math import ceildiv
from std.os import getenv
from std.testing import assert_true

from max.gpu.host import DeviceBuffer, DeviceContextArray
from qaic_max import DeviceContext, NPUExecutionConfiguration
from qaic_max._qaic_target_info import default_qaic_accelerator
from builtin_kernels.qaic.fused_gemv_allreduce import (
    ffn_mxfp6_batch_allreduce_kernel,
    ffn_mxfp6_kernel,
    ffn_mxfp6_batch_allreduce_rank,
)
from builtin_kernels.qaic.tile.batch_crouton import BATCH_CROUTON_ROWS
from builtin_kernels.qaic.mxfp6 import pack_mxfp6_elements
from builtin_kernels.qaic.qccl_comms import _launch_per_rank
from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES
from qshmem_test_utils import qshmem_test_has_devices

comptime NUM_CORES: Int = DRAGONFLY_NUM_CORES
comptime ROWS: Int = 13
comptime HIDDEN: Int = 5376
comptime FFL: Int = 5376
comptime TILE_ROWS: Int = BATCH_CROUTON_ROWS
comptime CHUNK_K: Int = 128
comptime CHUNK_ELEMS: Int = 4096
comptime CHUNK_SCALES: Int = 128
comptime CHUNK_BYTES: Int = 3200
comptime NUM_DEVICES: Int = 4
comptime _F16Ptrs = Array[Pointer[Float16, MutUnsafeAnyOrigin], NUM_DEVICES]
comptime _U8Ptrs = Array[Pointer[UInt8, MutUnsafeAnyOrigin], NUM_DEVICES]


def _next_rand(mut rng: UInt32) -> UInt32:
    rng ^= rng << 13
    rng ^= rng >> 17
    rng ^= rng << 5
    return rng


def _grid_bytes(n: Int, k: Int) -> Int:
    return ceildiv(n, TILE_ROWS) * ceildiv(k, CHUNK_K) * CHUNK_BYTES


def _build_grid(mut rng: UInt32, grid: MutPointer[UInt8, _], n: Int, k: Int):
    var chunks_per_tile = ceildiv(k, CHUNK_K)
    var tile_bytes = chunks_per_tile * CHUNK_BYTES
    var e2m3 = List(length=CHUNK_ELEMS, fill=UInt8(0))
    for tile in range(ceildiv(n, TILE_ROWS)):
        for chunk in range(chunks_per_tile):
            var base = tile * tile_bytes + chunk * CHUNK_BYTES
            for i in range(CHUNK_SCALES):
                grid.unsafe_offset(base + i)[] = UInt8(
                    118 + Int(_next_rand(rng) % UInt32(5))
                )
            for i in range(CHUNK_ELEMS):
                e2m3[i] = UInt8(_next_rand(rng) & 63) << 2
            pack_mxfp6_elements[CHUNK_ELEMS](
                e2m3.unsafe_ptr(), grid.unsafe_offset(base + CHUNK_SCALES)
            )


def _out_of_tolerance(
    actual: ImmPointer[Float16, _],
    expected: ImmPointer[Float16, _],
    count: Int,
) -> Int:
    var bad = 0
    for i in range(count):
        var delta = Float32(actual.unsafe_offset(i)[]) - Float32(
            expected.unsafe_offset(i)[]
        )
        var magnitude = Float32(expected.unsafe_offset(i)[])
        if delta < 0:
            delta = -delta
        if magnitude < 0:
            magnitude = -magnitude
        if not (delta <= Float32(0.01) + Float32(0.01) * magnitude):
            bad += 1
    return bad


def _rank_scaled_f16_bufs(
    dev_ctxs: DeviceContextArray, rows: Int, cols: Int
) raises -> Array[DeviceBuffer[DType.float16], NUM_DEVICES]:
    var bufs = Array[DeviceBuffer[DType.float16], NUM_DEVICES](
        uninitialized=True
    )
    for i in range(NUM_DEVICES):
        var host = List(length=rows * cols, fill=Float16(0))
        for elem in range(rows * cols):
            host[elem] = Float16(
                Float64(Int(elem % 127) - 63) * Float64(i + 1) / 256.0
            )
        var b = dev_ctxs[i].enqueue_create_buffer[.float16](rows * cols)
        dev_ctxs[i].enqueue_copy(b, host)
        dev_ctxs[i].synchronize()
        bufs.unsafe_ptr().unsafe_offset(i).unsafe_write(b^)
        _ = host^
    return bufs^


def _u8_bufs(
    dev_ctxs: DeviceContextArray,
    elems: Int,
    host: ImmPointer[UInt8, _],
) raises -> Array[DeviceBuffer[DType.uint8], NUM_DEVICES]:
    var bufs = Array[DeviceBuffer[DType.uint8], NUM_DEVICES](uninitialized=True)
    for i in range(NUM_DEVICES):
        var b = dev_ctxs[i].enqueue_create_buffer[.uint8](elems)
        dev_ctxs[i].enqueue_copy(b, host)
        bufs.unsafe_ptr().unsafe_offset(i).unsafe_write(b^)
    return bufs^


def _f16_out_bufs(
    dev_ctxs: DeviceContextArray, elems: Int
) raises -> Array[DeviceBuffer[DType.float16], NUM_DEVICES]:
    var bufs = Array[DeviceBuffer[DType.float16], NUM_DEVICES](
        uninitialized=True
    )
    for i in range(NUM_DEVICES):
        var b = dev_ctxs[i].enqueue_create_buffer[.float16](elems)
        bufs.unsafe_ptr().unsafe_offset(i).unsafe_write(b^)
    return bufs^


def _f16_ptrs(
    mut bufs: Array[DeviceBuffer[DType.float16], NUM_DEVICES]
) -> _F16Ptrs:
    var ptrs = _F16Ptrs(uninitialized=True)
    for i in range(NUM_DEVICES):
        ptrs[i] = bufs[i].unsafe_ptr().as_unsafe_any_origin()
    return ptrs^


def _u8_ptrs(
    mut bufs: Array[DeviceBuffer[DType.uint8], NUM_DEVICES]
) -> _U8Ptrs:
    var ptrs = _U8Ptrs(uninitialized=True)
    for i in range(NUM_DEVICES):
        ptrs[i] = bufs[i].unsafe_ptr().as_unsafe_any_origin()
    return ptrs^


def main() raises:
    comptime GU_BYTES = _grid_bytes(2 * FFL, HIDDEN)
    comptime DN_BYTES = _grid_bytes(HIDDEN, FFL)
    comptime WORKSPACE_ELEMS = BATCH_CROUTON_ROWS * (
        max(HIDDEN, FFL) + max(2 * FFL, HIDDEN) + HIDDEN
    )

    if not qshmem_test_has_devices(
        "fused_ffn_mxfp6_batch_allreduce", NUM_DEVICES
    ):
        print("\nSKIPPED: requires four QAIC devices")
        return

    var rng = UInt32(0xB47C6)
    var gu_weights_host = List(length=GU_BYTES, fill=UInt8(0))
    var dn_weights_host = List(length=DN_BYTES, fill=UInt8(0))
    _build_grid(rng, gu_weights_host.unsafe_ptr(), 2 * FFL, HIDDEN)
    _build_grid(rng, dn_weights_host.unsafe_ptr(), HIDDEN, FFL)

    var ctx0 = DeviceContext.qaic(0)
    var ctx1 = DeviceContext.qaic(1)
    var ctx2 = DeviceContext.qaic(2)
    var ctx3 = DeviceContext.qaic(3)
    var dev_ctxs = DeviceContextArray[NUM_DEVICES, default_qaic_accelerator()](
        ctx0, ctx1, ctx2, ctx3
    )

    var x_bufs = _rank_scaled_f16_bufs(dev_ctxs, ROWS, HIDDEN)
    var gu_weights_bufs = _u8_bufs(
        dev_ctxs, GU_BYTES, gu_weights_host.unsafe_ptr()
    )
    var dn_weights_bufs = _u8_bufs(
        dev_ctxs, DN_BYTES, dn_weights_host.unsafe_ptr()
    )
    var batch_c_bufs = _f16_out_bufs(dev_ctxs, ROWS * HIDDEN)
    var batch_gu_bufs = _f16_out_bufs(dev_ctxs, ROWS * 2 * FFL)
    var rowwise_c_bufs = _f16_out_bufs(dev_ctxs, ROWS * HIDDEN)
    var rowwise_gu_bufs = _f16_out_bufs(dev_ctxs, ROWS * 2 * FFL)
    var workspace_bufs = _f16_out_bufs(dev_ctxs, WORKSPACE_ELEMS)
    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    var x_p = _f16_ptrs(x_bufs)
    var gu_weights_p = _u8_ptrs(gu_weights_bufs)
    var dn_weights_p = _u8_ptrs(dn_weights_bufs)
    var batch_c_p = _f16_ptrs(batch_c_bufs)
    var batch_gu_p = _f16_ptrs(batch_gu_bufs)
    var rowwise_c_p = _f16_ptrs(rowwise_c_bufs)
    var rowwise_gu_p = _f16_ptrs(rowwise_gu_bufs)
    var workspace_p = _f16_ptrs(workspace_bufs)
    var got_c_host = List(length=ROWS * HIDDEN, fill=Float16(0))
    var got_gu_host = List(length=ROWS * 2 * FFL, fill=Float16(0))

    comptime reference_kernel = ffn_mxfp6_kernel[
        num_cores=NUM_CORES, gelu_scale=1.0
    ]
    var config = NPUExecutionConfiguration(num_cores=NUM_CORES)
    for rank in range(NUM_DEVICES):
        var compiled = dev_ctxs[rank].compile_function[reference_kernel]()
        for row in range(ROWS):
            dev_ctxs[rank].enqueue_function(
                config,
                compiled,
                rowwise_c_p[rank].unsafe_offset(row * HIDDEN),
                rowwise_gu_p[rank].unsafe_offset(row * 2 * FFL),
                x_p[rank].unsafe_offset(row * HIDDEN),
                gu_weights_p[rank],
                dn_weights_p[rank],
                HIDDEN,
                FFL,
            )

    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    comptime barrier_kernel = ffn_mxfp6_batch_allreduce_kernel[
        num_cores=NUM_CORES,
        gelu_scale=1.0,
        with_norm=False,
        with_allreduce=False,
    ]
    var barrier_compiled = dev_ctxs[0].compile_function[barrier_kernel]()
    dev_ctxs[0].enqueue_function(
        config,
        barrier_compiled,
        batch_c_p[0],
        batch_gu_p[0],
        x_p[0],
        gu_weights_p[0],
        dn_weights_p[0],
        batch_c_p[0],
        batch_c_p[0],
        batch_c_p[0],
        batch_c_p[0],
        batch_c_p[0],
        batch_c_p[0],
        HIDDEN,
        FFL,
        Float32(0),
        Float32(0),
        batch_c_p[0].unsafe_mut_cast[True]().unsafe_bitcast[UInt8](),
        batch_c_p[0].unsafe_mut_cast[True]().unsafe_bitcast[UInt8](),
        batch_c_p[0].unsafe_mut_cast[True]().unsafe_bitcast[UInt32](),
        ROWS,
        workspace_p[0].unsafe_mut_cast[True](),
    )
    dev_ctxs[0].synchronize()

    var expected_c_sum = List(length=ROWS * HIDDEN, fill=Float32(0))
    var rowwise_c_host = List(length=ROWS * HIDDEN, fill=Float16(0))
    var rowwise_gu_host = List(length=ROWS * 2 * FFL, fill=Float16(0))
    for rank in range(NUM_DEVICES):
        dev_ctxs[rank].enqueue_copy(rowwise_c_host, rowwise_c_bufs[rank])
        dev_ctxs[rank].synchronize()
        for elem in range(ROWS * HIDDEN):
            expected_c_sum[elem] += Float32(rowwise_c_host[elem])
        if rank == 0:
            dev_ctxs[0].enqueue_copy(rowwise_gu_host, rowwise_gu_bufs[0])
            dev_ctxs[0].enqueue_copy(got_c_host, batch_c_bufs[0])
            dev_ctxs[0].enqueue_copy(got_gu_host, batch_gu_bufs[0])
            dev_ctxs[0].synchronize()
            var barrier_bad_c = _out_of_tolerance(
                got_c_host.unsafe_ptr(),
                rowwise_c_host.unsafe_ptr(),
                ROWS * HIDDEN,
            )
            var barrier_bad_gu = _out_of_tolerance(
                got_gu_host.unsafe_ptr(),
                rowwise_gu_host.unsafe_ptr(),
                ROWS * 2 * FFL,
            )
            assert_true(
                barrier_bad_c + barrier_bad_gu == 0,
                String(
                    "no-allreduce batch FFN differs from the rowwise route: ",
                    barrier_bad_c,
                    " output, ",
                    barrier_bad_gu,
                    " gate|up elements",
                ),
            )

    var expected_c_host = List(length=ROWS * HIDDEN, fill=Float16(0))
    for elem in range(ROWS * HIDDEN):
        expected_c_host[elem] = Float16(expected_c_sum[elem])

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def launch_fused[
        index: Int
    ]() raises {
        imm batch_c_p,
        imm batch_gu_p,
        imm x_p,
        imm gu_weights_p,
        imm dn_weights_p,
        imm workspace_p,
        imm dev_ctxs,
    }:
        ffn_mxfp6_batch_allreduce_rank[
            gelu_scale=1.0,
            with_norm=False,
            num_cores=NUM_CORES,
        ](
            batch_c_p[index].unsafe_bitcast[NoneType](),
            batch_gu_p[index].unsafe_bitcast[NoneType](),
            x_p[index].unsafe_bitcast[NoneType](),
            gu_weights_p[index].unsafe_bitcast[NoneType](),
            dn_weights_p[index].unsafe_bitcast[NoneType](),
            batch_c_p[index].unsafe_bitcast[NoneType](),
            batch_c_p[index].unsafe_bitcast[NoneType](),
            batch_c_p[index].unsafe_bitcast[NoneType](),
            batch_c_p[index].unsafe_bitcast[NoneType](),
            batch_c_p[index].unsafe_bitcast[NoneType](),
            batch_c_p[index].unsafe_bitcast[NoneType](),
            HIDDEN,
            FFL,
            GU_BYTES,
            DN_BYTES,
            Float32(1.0e-6),
            Float32(1.0e-6),
            UInt32(index),
            UInt32(NUM_DEVICES),
            dev_ctxs[index],
            ROWS,
            workspace_p[index].unsafe_bitcast[NoneType](),
        )

    _launch_per_rank[NUM_DEVICES](
        launch_fused, dev_ctxs, "fused_ffn_mxfp6_batch_allreduce"
    )

    for i in range(NUM_DEVICES):
        dev_ctxs[i].synchronize()

    for rank in range(NUM_DEVICES):
        dev_ctxs[rank].enqueue_copy(rowwise_gu_host, rowwise_gu_bufs[rank])
        dev_ctxs[rank].enqueue_copy(got_c_host, batch_c_bufs[rank])
        dev_ctxs[rank].enqueue_copy(got_gu_host, batch_gu_bufs[rank])
        dev_ctxs[rank].synchronize()
        var bad_c = _out_of_tolerance(
            got_c_host.unsafe_ptr(),
            expected_c_host.unsafe_ptr(),
            ROWS * HIDDEN,
        )
        assert_true(
            bad_c == 0,
            String(
                "TP4 fused allreduce output differs on rank ",
                rank,
                " at ",
                bad_c,
            ),
        )
        var bad_gu = _out_of_tolerance(
            got_gu_host.unsafe_ptr(),
            rowwise_gu_host.unsafe_ptr(),
            ROWS * 2 * FFL,
        )
        assert_true(
            bad_gu == 0,
            String("batch GU differs on rank ", rank, " at ", bad_gu),
        )
    print(
        "PASS Gemma4 dense TP4 MXFP6 batch FFN rows=",
        ROWS,
        " with fused allreduce and no-allreduce global barrier",
    )

    _ = x_bufs^
    _ = gu_weights_bufs^
    _ = dn_weights_bufs^
    _ = batch_c_bufs^
    _ = batch_gu_bufs^
    _ = rowwise_c_bufs^
    _ = rowwise_gu_bufs^
    _ = workspace_bufs^
    _ = rowwise_c_host^
    _ = rowwise_gu_host^
    _ = expected_c_host^
    _ = got_c_host^
    _ = got_gu_host^

    _ = gu_weights_host^
    _ = dn_weights_host^
