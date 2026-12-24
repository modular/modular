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
"""Dragonfly-native MXFP4 (E2M1) gather-dequant for the Qwen3.8-Flash-Next PLE
n-gram table (`mo.ple.gather.mxfp4`).

**Pack format** (produced host-side by the checkpoint converter,
verbatim-matched here): row-major, not MXFP6's HVX
crouton/chunk grid -- this table is only ever a per-index gather (one row at
a time, no locality), never a matmul operand, so there is no benefit to
MXFP6's tiled-load layout. One row of width `K` (a positive multiple of 32)
is `K // 32` raw E8M0 scale bytes followed by `K // 2` nibble-packed E2M1
code bytes (low nibble = even column, high nibble = odd column, matching
`convert_fp16_to_mxfp4.pack_rows`). `ple_mxfp4_bytes_per_row` MUST stay in
lockstep with that script's `bytes_per_row`, the same cross-file-lockstep
discipline as this codebase's `get_compressed_k_d32_size`.

**Decode math**: each packed row is decoded with HVX vectors: the E2M1 codes
are embedded as fp16 bit patterns (folded by `2**-MXFP4_GRID_EXPONENT`, as in
`mxfp4.mojo`), an exact power-of-two multiply recovers the LUT values, and the
E8M0 block scale is applied last.

**Kernel shape**: each core's DMA thread stages the table into VTCM in chunks;
the four HVX workers of every core are dealt output rows in whole-vector
quanta, decode the rows whose table row is in the staged chunk, and DMA them to
the output tensor's own DDR buffer in double-buffered batches (legal per
`plugins/dragonfly/CLAUDE.md`'s JIT per-arg buffer-map rule: both `table`
and `output` arrive as the kernel's own top-level tensor arguments).
"""

from std.math import ceildiv, gcd
from std.utils import StaticTuple
from std.memory import bitcast

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.qshim import INVALID_UDMA_HANDLE
from qaic_max.sync import sync_threads
from qaic_max.target import (
    HVX_VECTOR_SIZE,
    dma_thread_id,
    npu_core_idx,
    npu_thread_idx,
    num_hvx_threads,
)
from qaic_max.vtcm import VTCMAllocator

from ..mxfp4 import MXFP4_GRID_EXPONENT
from ..utils import DRAGONFLY_NUM_CORES, DRAGONFLY_VTCM_BYTES
from qaic_max.dma import DMAOps

comptime PLE_MXFP4_BLOCK: Int = 32

# The four HVX workers per core; the fifth thread is the DMA thread.
comptime _NUM_COMPUTE_THREADS: Int = num_hvx_threads()
comptime _DMA_THREAD: UInt32 = UInt32(dma_thread_id())
comptime _NUM_WORKERS: Int = DRAGONFLY_NUM_CORES * _NUM_COMPUTE_THREADS

# VTCM budget for one staged table chunk. The real compact table is 696 KB
# at a 4096-token prefill and a few hundred bytes at decode, so one chunk
# is the norm; the loop exists for the oversized-step case.
comptime _TABLE_CHUNK_BYTES: Int = 4 * 1024 * 1024

# Output-batch staging budget per buffer (two buffers, double-buffered).
comptime _OUT_BATCH_BYTES: Int = 32 * 1024


def ple_mxfp4_bytes_per_row(k: Int) -> Int:
    """`K // 32` scale bytes plus `K // 2` nibble-packed code bytes. MUST
    match the checkpoint converter's `bytes_per_row` and the PLE layer's
    `mxfp4_bytes_per_row` exactly."""
    return k // PLE_MXFP4_BLOCK + k // 2


def _ple_rows_per_quantum(k: Int) -> Int:
    """Output rows per worker-dealing quantum: the least number of rows whose
    fp16 bytes are a whole number of HVX vectors."""
    return max(1, HVX_VECTOR_SIZE // gcd(k * 2, HVX_VECTOR_SIZE))


@inline(.never)
def _ple_stage_table_chunk(
    table: Pointer[UInt8, MutUnsafeAnyOrigin],
    table_vtcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    chunk_bytes: Int,
):
    """Stages one table chunk DDR -> VTCM on this core's DMA thread."""
    var thread_id = UInt32(npu_thread_idx())
    if thread_id != _DMA_THREAD:
        return
    var handle = DMAOps.submit_linear_copy(
        thread_id,
        table,
        chunk_bytes,
        table_vtcm,
        UInt32(0),
    )
    _ = DMAOps.wait(handle)


@__llvm_metadata(`llvm.hexagon_hvx`)
@inline(.never)
def _ple_decode_row[
    K: Int
](
    staging_row: Pointer[Float16, MutUnsafeAnyOrigin],
    row_buf: Pointer[UInt8, MutUnsafeAnyOrigin],
):
    """Decodes one packed table row into a VTCM staging row with the HVX vector
    path, `unpack_mxfp4_vecs`'s embed rescaled to the LUT value."""
    comptime n_scale_bytes = K // PLE_MXFP4_BLOCK
    comptime n_blocks = K // PLE_MXFP4_BLOCK
    comptime n_code_vecs = ceildiv(K // 2, HVX_VECTOR_SIZE)

    comptime for v in range(n_code_vecs):
        var pk = row_buf.unsafe_offset(
            n_scale_bytes + v * HVX_VECTOR_SIZE
        ).unsafe_load[width=HVX_VECTOR_SIZE]()
        # Even-index codes are a bare mask of the raw bytes;
        var lo = pk & SIMD[.uint8, HVX_VECTOR_SIZE](0x0F)
        var p16 = bitcast[.uint16, HVX_VECTOR_SIZE // 2](pk)
        var hi = bitcast[.uint8, HVX_VECTOR_SIZE](
            (p16 >> 4) & SIMD[.uint16, HVX_VECTOR_SIZE // 2](0x0F0F)
        )
        var codes = lo.interleave(hi)
        var emb = codes.cast[DType.uint16]()
        var fp16 = bitcast[DType.float16, 2 * HVX_VECTOR_SIZE](
            ((emb & SIMD[DType.uint16, 2 * HVX_VECTOR_SIZE](8)) << 12)
            | ((emb & SIMD[DType.uint16, 2 * HVX_VECTOR_SIZE](7)) << 9)
        )
        # Undo the embed's 2**-grid fold: an exact power-of-two multiply,
        # so the lanes hold the E2M1 LUT values themselves.
        var lut = fp16 * SIMD[DType.float16, 2 * HVX_VECTOR_SIZE](
            Float16(1 << MXFP4_GRID_EXPONENT)
        )

        comptime for bb in range(2 * HVX_VECTOR_SIZE // PLE_MXFP4_BLOCK):
            comptime b = (v * (2 * HVX_VECTOR_SIZE // PLE_MXFP4_BLOCK) + bb)
            comptime if b < n_blocks:
                var scale: Float8_e8m0fnu = bitcast[.float8_e8m0fnu](
                    Int8(row_buf.unsafe_offset(b)[])
                )
                var res = lut.slice[32, offset=32 * bb]() * SIMD[.float16, 32](
                    Float16(scale)
                )
                staging_row.unsafe_store[width=32](32 * b, res)


@__llvm_metadata(`llvm.hexagon_hvx`)
@inline(.never)
def _ple_decode_rows[
    K: Int
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    table_vtcm: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_indices: Int,
    chunk_row_lo: Int,
    rows_in_chunk: Int,
    staging: StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 2],
):
    """Decodes this worker's output rows whose table row is in the staged chunk,
    and DMAs them to `output` in double-buffered batches."""
    comptime row_bytes = ple_mxfp4_bytes_per_row(K)
    comptime rows_per_batch = max(1, _OUT_BATCH_BYTES // (K * 2))

    var thread = Int(npu_thread_idx())
    if thread >= _NUM_COMPUTE_THREADS:
        return
    var thread_id = UInt32(thread)
    var worker = Int(npu_core_idx()) * _NUM_COMPUTE_THREADS + thread

    comptime quantum = _ple_rows_per_quantum(K)
    var quanta_per_worker = num_indices // (_NUM_WORKERS * quantum)
    var remainder = num_indices % (_NUM_WORKERS * quantum)
    # Deal the remainder's whole quanta to the first workers, one quantum each;
    var extra = min(remainder // quantum, _NUM_WORKERS)
    var leftover = remainder - extra * quantum
    var lo = worker * quanta_per_worker * quantum + min(worker, extra) * quantum
    var hi = (
        lo + quanta_per_worker * quantum + (quantum if worker < extra else 0)
    )
    if worker == _NUM_WORKERS - 1 and leftover > 0:
        hi = num_indices

    var chunk_row_hi = chunk_row_lo + rows_in_chunk
    var handles = Array[UInt32, 2](fill=INVALID_UDMA_HANDLE)
    var parity = 0

    var i = lo
    while i < hi:
        var row_id = Int(row_ids.unsafe_offset(i)[])
        if row_id < chunk_row_lo or row_id >= chunk_row_hi:
            i += 1
            continue
        # Extend the contiguous in-chunk run [i, j).
        var j = i + 1
        while j < hi:
            var rj = Int(row_ids.unsafe_offset(j)[])
            if rj < chunk_row_lo or rj >= chunk_row_hi:
                break
            j += 1

        var b0 = i
        while b0 < j:
            var b1 = min(b0 + rows_per_batch, j)
            var curr = parity
            parity = 1 - parity
            # The buffer's previous copy (batch b0 - 2*rows_per_batch)
            # must land before it is overwritten; the other buffer's copy
            # runs on underneath the decode.
            if handles[curr] != INVALID_UDMA_HANDLE:
                _ = DMAOps.wait(handles[curr])
            var stg = staging[curr].unsafe_offset(thread * rows_per_batch * K)
            for r in range(b0, b1):
                var rid = Int(row_ids.unsafe_offset(r)[])
                _ple_decode_row[K](
                    stg.unsafe_offset((r - b0) * K),
                    table_vtcm.unsafe_offset((rid - chunk_row_lo) * row_bytes),
                )
            handles[curr] = DMAOps.submit_linear_copy(
                thread_id,
                stg.unsafe_bitcast[UInt8](),
                (b1 - b0) * K * 2,
                output.unsafe_offset(b0 * K).unsafe_bitcast[UInt8](),
                UInt32(0),
            )
            b0 = b1
        i = j

    for c in range(2):
        if handles[c] != INVALID_UDMA_HANDLE:
            _ = DMAOps.wait(handles[c])


@inline(.never)
def ple_gather_mxfp4_kernel[
    K: Int
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    table: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_indices: Int,
    num_table_rows: Int,
):
    """Gathers and dequantizes `num_indices` rows of width `K` from the
    MXFP4-packed `table`, writing `output[num_indices, K]`.

    Single-threaded (NSP 0, thread 0 only -- every other launched thread
    returns immediately): see the module docstring for why this bring-up
    kernel trades parallelism for the simplest-to-verify implementation.

    Args:
        output: `[num_indices, K]` FP16 destination rows.
        table: `[vocab, ple_mxfp4_bytes_per_row(K)]` packed source rows.
        row_ids: `[num_indices]` table row indices.
        num_indices: Number of rows to gather.
        num_table_rows: Rows in `table`.
    """
    comptime assert (
        K > 0 and K % PLE_MXFP4_BLOCK == 0
    ), "K must be a positive multiple of 32"
    comptime row_bytes = ple_mxfp4_bytes_per_row(K)
    comptime rows_per_batch = max(1, _OUT_BATCH_BYTES // (K * 2))

    var thread_id = UInt32(npu_thread_idx())

    var rows_per_chunk = _TABLE_CHUNK_BYTES // row_bytes
    if rows_per_chunk < 1:
        rows_per_chunk = 1
    var num_chunks = ceildiv(num_table_rows, rows_per_chunk)

    var vtcm = VTCMAllocator()
    # + HVX_VECTOR_SIZE: the vector code load of the chunk's last row may
    # overread past its own code bytes; the pad keeps that inside the
    # allocation (the overread lanes are never used).
    var chunk_cap = (
        min(rows_per_chunk, num_table_rows) * row_bytes + HVX_VECTOR_SIZE
    )
    comptime staging_bytes = (2 * _NUM_COMPUTE_THREADS * rows_per_batch * K * 2)
    assert chunk_cap + staging_bytes <= DRAGONFLY_VTCM_BYTES, (
        "PLE table chunk plus output staging does not fit VTCM; lower the chunk"
        " or batch budget"
    )
    var table_vtcm = vtcm.alloc[UInt8](chunk_cap)
    # Per-thread double-buffered staging: the four HVX workers of a core run
    # concurrently and each submits its own async output copies, so each needs
    # its own buffer pair (a shared pair races: one worker's decode overwrites...
    var staging = StaticTuple[Pointer[Float16, MutUnsafeAnyOrigin], 2](
        vtcm.alloc[Float16](2 * _NUM_COMPUTE_THREADS * rows_per_batch * K),
        vtcm.alloc[Float16](2 * _NUM_COMPUTE_THREADS * rows_per_batch * K),
    )

    for c in range(num_chunks):
        var chunk_row_lo = c * rows_per_chunk
        var rows_in_chunk = min(rows_per_chunk, num_table_rows - chunk_row_lo)
        _ple_stage_table_chunk(
            table.unsafe_offset(chunk_row_lo * row_bytes),
            table_vtcm,
            rows_in_chunk * row_bytes,
        )
        _ = sync_threads(thread_id)
        _ple_decode_rows[K](
            output,
            table_vtcm,
            row_ids,
            num_indices,
            chunk_row_lo,
            rows_in_chunk,
            staging,
        )
        _ = sync_threads(thread_id)


def ple_gather_mxfp4[
    K: Int
](
    output: Pointer[Float16, MutUnsafeAnyOrigin],
    table: Pointer[UInt8, MutUnsafeAnyOrigin],
    row_ids: Pointer[Int32, MutUnsafeAnyOrigin],
    num_indices: Int,
    num_table_rows: Int,
    ctx: DeviceContext,
) raises:
    """Host-side launch of `ple_gather_mxfp4_kernel`. Launches the full
    chip-width grid (matching this codebase's other Dragonfly ops' launch shape,
    e.g. `gemv_mxfp6_gelu_gate_up`); its workers split the rows between them --
    see the module docstring."""
    comptime npu_fn = ple_gather_mxfp4_kernel[K=K]
    var compiled = ctx.compile_function[npu_fn]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=DRAGONFLY_NUM_CORES),
        compiled,
        output,
        table,
        row_ids,
        num_indices,
        num_table_rows,
    )
