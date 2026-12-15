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
#
# Correctness gate for `qaic.sparse_gather.gather_rows`, bitwise against a host
# gather. Source row `i` is filled with a per-row pattern, so a row landing at
# the wrong destination, a short row, or a run that spills one row past its end
# all show as mismatches.
#
# Every case runs with and without coalescing. The index patterns separate the
# descriptor paths: scattered ids (one descriptor per row), sorted runs and one
# fully contiguous tile (2-D runs when coalescing),
# sentinels and a short `num_rows` (fill-row substitution), and a paged source
# whose runs must break at page boundaries even when the logical ids continue.
# The destination is padded past `tile_rows` with a canary that must survive.
from std.sys import exit
from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_std.target import npu_thread_idx
from qaic_std.target import dma_thread_id

from builtin_kernels.qaic.sparse_gather import GatherSource, gather_rows
from builtin_kernels.qaic.utils import DMAOps

comptime NUM_SRC_ROWS = 512
comptime PAGE_SIZE = 16
comptime CANARY: UInt8 = 0xA5


def _gather_kernel[
    tile_rows: Int,
    row_elems: Int,
    src_row_elems: Int,
    paged: Bool,
    coalesce: Bool,
](
    src: ImmPointer[UInt8, ImmUntrackedOrigin],
    row_ids: ImmPointer[Int32, ImmUntrackedOrigin],
    page_table: ImmPointer[UInt32, ImmUntrackedOrigin],
    dst: MutPointer[UInt8, MutUntrackedOrigin],
    num_rows: Int,
    fill_row: Int,
):
    var thread_id = UInt32(npu_thread_idx())
    if thread_id != UInt32(dma_thread_id()):
        return
    var source = GatherSource[PAGE_SIZE if paged else 0](
        base=src,
        row_stride_bytes=src_row_elems,
        page_table=page_table,
        page_stride_bytes=PAGE_SIZE * src_row_elems,
    )
    var handle = gather_rows[tile_rows, row_elems, coalesce=coalesce](
        thread_id, source, row_ids, num_rows, dst, fill_row
    )
    _ = DMAOps.wait(handle)


def _src_byte(row: Int, col: Int) -> UInt8:
    return UInt8((row * 131 + col * 7 + (row >> 3)) & 0xFF)


def run_case[
    tile_rows: Int, row_elems: Int, src_row_elems: Int, paged: Bool
](
    ctx: DeviceContext, name: StaticString, ids: List[Int32], num_rows: Int
) raises -> Bool:
    return run_arm[tile_rows, row_elems, src_row_elems, paged, False](
        ctx, name, ids, num_rows
    ) and run_arm[tile_rows, row_elems, src_row_elems, paged, True](
        ctx, name, ids, num_rows
    )


def run_arm[
    tile_rows: Int,
    row_elems: Int,
    src_row_elems: Int,
    paged: Bool,
    coalesce: Bool,
](
    ctx: DeviceContext, name: StaticString, ids: List[Int32], num_rows: Int
) raises -> Bool:
    comptime dst_len = (tile_rows + 1) * row_elems
    comptime src_len = NUM_SRC_ROWS * src_row_elems
    comptime num_pages = NUM_SRC_ROWS // PAGE_SIZE
    var fill_row = 3

    # Page p of the logical sequence lives in physical page num_pages-1-p, so
    # logically adjacent pages are never physically adjacent.
    var host_src = List(
        length=src_len,
        fill_with=lambda (i: Int) -> UInt8: _src_byte(
            i // src_row_elems, i % src_row_elems
        ),
    )
    var host_table = List(
        length=num_pages,
        fill_with=lambda (p: Int) -> UInt32: UInt32(num_pages - 1 - p),
    )
    var host_ids = List(
        length=tile_rows, fill_with=lambda (r: Int) {imm ids} -> Int32: ids[r]
    )
    var host_dst = List(length=dst_len, fill=CANARY)

    var src_dev = ctx.enqueue_create_buffer[DType.uint8](src_len)
    var table_dev = ctx.enqueue_create_buffer[DType.uint32](num_pages)
    var ids_dev = ctx.enqueue_create_buffer[DType.int32](tile_rows)
    var dst_dev = ctx.enqueue_create_buffer[DType.uint8](dst_len)
    ctx.enqueue_copy(src_dev, host_src)
    ctx.enqueue_copy(table_dev, host_table)
    ctx.enqueue_copy(ids_dev, host_ids)
    ctx.enqueue_copy(dst_dev, host_dst)
    ctx.synchronize()

    comptime kernel = _gather_kernel[
        tile_rows, row_elems, src_row_elems, paged, coalesce
    ]
    var compiled = ctx.compile_function[kernel]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=1),
        compiled,
        src_dev.unsafe_ptr(),
        ids_dev.unsafe_ptr(),
        table_dev.unsafe_ptr(),
        dst_dev.unsafe_ptr(),
        num_rows,
        fill_row,
    )
    ctx.enqueue_copy(host_dst, dst_dev)
    ctx.synchronize()

    var bad = 0
    for r in range(tile_rows):
        var id = Int(ids[r]) if r < num_rows else fill_row
        if id < 0:
            id = fill_row
        var prow = id
        comptime if paged:
            prow = (
                num_pages - 1 - id // PAGE_SIZE
            ) * PAGE_SIZE + id % PAGE_SIZE
        for c in range(row_elems):
            if host_dst[r * row_elems + c] != _src_byte(prow, c):
                bad += 1
    var canary_bad = 0
    for i in range(tile_rows * row_elems, dst_len):
        if host_dst[i] != CANARY:
            canary_bad += 1

    print(
        "  ",
        name,
        " tile_rows=",
        tile_rows,
        " row_bytes=",
        row_elems,
        " paged=",
        paged,
        " coalesce=",
        coalesce,
        " mismatched=",
        bad,
        " canary_clobbered=",
        canary_bad,
    )
    # These lists' last use is an async copy; keep them alive past the sync.
    _ = host_src^
    _ = host_table^
    _ = host_ids^
    return bad == 0 and canary_bad == 0


def _scattered(n: Int) -> List[Int32]:
    var ids = List[Int32]()
    for r in range(n):
        ids.append(Int32((r * 197 + 41) % NUM_SRC_ROWS))
    return ids^


def _sorted_runs(n: Int) -> List[Int32]:
    # Runs of length 1..5 separated by gaps, crossing PAGE_SIZE boundaries.
    var ids = List[Int32]()
    var next = 5
    var r = 0
    while r < n:
        var run = r % 5 + 1
        for _ in range(run):
            if r < n:
                ids.append(Int32(next))
                next += 1
                r += 1
        next += 9
    return ids^


def _contiguous(n: Int, start: Int) -> List[Int32]:
    var ids = List[Int32]()
    for r in range(n):
        ids.append(Int32(start + r))
    return ids^


def _with_sentinels(n: Int) -> List[Int32]:
    var ids = _scattered(n)
    for r in range(0, n, 3):
        ids[r] = -1
    return ids^


def main() raises:
    print("==== sparse row gather, bitwise vs host gather ====")
    with DeviceContext.qaic() as ctx:
        var ok = True
        # MLA-shaped: 64 rows of 576 bytes (fp8 latent+rope) from 656-byte rows.
        ok = (
            run_case[64, 576, 656, False](ctx, "scattered", _scattered(64), 64)
            and ok
        )
        ok = (
            run_case[64, 576, 656, False](ctx, "runs", _sorted_runs(64), 64)
            and ok
        )
        ok = (
            run_case[64, 576, 656, False](
                ctx, "contiguous", _contiguous(64, 17), 64
            )
            and ok
        )
        ok = (
            run_case[64, 576, 656, False](
                ctx, "sentinels", _with_sentinels(64), 64
            )
            and ok
        )
        ok = (
            run_case[64, 576, 656, False](ctx, "short_topk", _scattered(64), 37)
            and ok
        )
        # Odd tile shape, fp16 D=128 row width (256 bytes), dense source rows.
        ok = (
            run_case[17, 256, 256, False](ctx, "runs", _sorted_runs(17), 17)
            and ok
        )
        ok = (
            run_case[17, 256, 256, False](
                ctx, "contiguous", _contiguous(17, 0), 17
            )
            and ok
        )
        # Paged: logically contiguous ids must still split at page boundaries.
        ok = (
            run_case[32, 256, 256, True](
                ctx, "paged_contiguous", _contiguous(32, 9), 32
            )
            and ok
        )
        ok = (
            run_case[32, 256, 256, True](
                ctx, "paged_runs", _sorted_runs(32), 32
            )
            and ok
        )
        ok = (
            run_case[32, 256, 256, True](
                ctx, "paged_sentinels", _with_sentinels(32), 30
            )
            and ok
        )
        print("==== summary:", "PASS" if ok else "FAIL", "====")
        if not ok:
            exit(1)
