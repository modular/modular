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
"""Times `to_crouton` and `from_crouton` on the HVX threads of one NSP.

The matrix is already in VTCM when the timed window opens, so the window holds
no DMA and no launch cost. The HVX threads split each conversion the way
`to_crouton` and `from_crouton` split it, and a launch reports the UTIMER
window of its slowest thread. `Bencher.iter_custom` receives that window, so
kbench reports the time of one conversion of the whole matrix.

Before timing, one launch packs and unpacks the matrix, and the host checks
every element of both results through the Crouton layout.

Compile-time parameters (`-DName=value`):
  dtype           element type                          (default float16)
  rows, columns   logical matrix shape                  (default 128 x 128)
  spatial_major   Crouton order; False is channel-major (default True)
  column_grid     grid order; False is row-major        (default False)
"""

from std.benchmark import (
    Bench,
    BenchConfig,
    Bencher,
    BenchId,
    BenchMetric,
    ThroughputMeasure,
)
from std.math import ceildiv
from std.os import abort
from std.sys import (
    get_defined_bool,
    get_defined_dtype,
    get_defined_int,
    inlined_assembly,
)
from std.sys.info import size_of

from internal_utils import update_bench_config_args
from layout import MutTileTensor, TensorLayout, TileTensor, row_major
from max.gpu.host import DeviceBuffer, Dim, HostBuffer

from qaic_max import DeviceContext  # extend DeviceContext

from builtin_kernels.qaic.tile import (
    CROUTON_DEPTH,
    CROUTON_TILE_BYTES,
    CroutonGridOrder,
    CroutonOrder,
    VTCMAllocator,
    alloc as tile_alloc,
    crouton_layout,
    crouton_tile_rows,
    from_crouton,
    to_crouton,
)
from builtin_kernels.qaic.tile import copy_async as tile_copy_async
from builtin_kernels.qaic.tile import wait as tile_wait
from qaic_max.sync import sync_threads
from qaic_max.target import (
    dma_thread_id,
    hvx_and_hmx_mask,
    is_hvx,
    npu_thread_idx,
    num_hvx_threads,
    NPU_NUM_THREADS,
)

comptime DTYPE = get_defined_dtype["dtype", .float16]()
comptime ROWS = get_defined_int["rows", 128]()
comptime COLUMNS = get_defined_int["columns", 128]()
comptime SPATIAL_MAJOR = get_defined_bool["spatial_major", True]()
comptime COLUMN_GRID = get_defined_bool["column_grid", False]()

comptime ORDER = (
    CroutonOrder.SPATIAL_MAJOR if SPATIAL_MAJOR else CroutonOrder.CHANNEL_MAJOR
)
comptime GRID_ORDER = (
    CroutonGridOrder.COLUMN_MAJOR if COLUMN_GRID else CroutonGridOrder.ROW_MAJOR
)
comptime ELEMENTS = ROWS * COLUMNS
comptime BYTES = ELEMENTS * size_of[DTYPE]()
comptime ROW_LAYOUT = row_major[ROWS, COLUMNS]()
comptime CROUTON_LAYOUT = crouton_layout[
    DTYPE, ROWS, COLUMNS, ORDER, GRID_ORDER
]()
# The Crouton storage covers the matrix rounded up to whole tiles.
comptime PACKED_ROWS = ceildiv(ROWS, crouton_tile_rows[DTYPE]()) * (
    crouton_tile_rows[DTYPE]()
)
comptime PACKED_COLUMNS = ceildiv(COLUMNS, CROUTON_DEPTH) * CROUTON_DEPTH
comptime PACKED_ELEMENTS = PACKED_ROWS * PACKED_COLUMNS
comptime PACKED_LAYOUT = row_major[PACKED_ROWS, PACKED_COLUMNS]()
comptime TICKS_LAYOUT = row_major[NPU_NUM_THREADS]()

comptime PACK = 0
comptime UNPACK = 1
comptime PARTICIPANTS = hvx_and_hmx_mask() | (1 << dma_thread_id())
comptime UTIMER_HZ = 19_200_000
comptime MAX_REPS_PER_LAUNCH = 4096
"""Keeps one launch well inside the device's kernel timeout."""


@always_inline
def _read_utimer() -> UInt64:
    """Reads the 19.2 MHz UTIMER, which runs at a fixed rate under DVFS."""
    return inlined_assembly[
        "$0=c31:30", UInt64, constraints="=r", has_side_effect=True
    ]()


def crouton_convert_kernel[
    direction: Int
](
    source_ddr: MutTileTensor[
        DTYPE, type_of(ROW_LAYOUT), MutUnsafeUntrackedOrigin
    ],
    packed_ddr: MutTileTensor[
        DTYPE, type_of(PACKED_LAYOUT), MutUnsafeUntrackedOrigin
    ],
    restored_ddr: MutTileTensor[
        DTYPE, type_of(ROW_LAYOUT), MutUnsafeUntrackedOrigin
    ],
    ticks: MutTileTensor[
        DType.uint64, type_of(TICKS_LAYOUT), MutUnsafeUntrackedOrigin
    ],
    reps: Int,
):
    """Converts the VTCM matrix `reps` times in one direction and stores each
    HVX thread's UTIMER window in `ticks`."""
    var thread_id = npu_thread_idx()
    var is_dma = thread_id == dma_thread_id()
    var run_hvx = is_hvx(thread_id)

    var vtcm = VTCMAllocator[UInt8, CROUTON_TILE_BYTES]()
    var source = tile_alloc[DTYPE](vtcm, ROW_LAYOUT)
    var packed = tile_alloc[DTYPE](vtcm, CROUTON_LAYOUT)
    var restored = tile_alloc[DTYPE](vtcm, ROW_LAYOUT)
    # DMA moves the Crouton buffer as stored, through a flat view of it.
    var packed_storage = TileTensor(packed.unsafe_ptr(), PACKED_LAYOUT)

    if is_dma:
        _ = tile_wait(tile_copy_async(source, source_ddr, UInt32(thread_id)))
    sync_threads[mask=PARTICIPANTS](UInt32(thread_id))

    # One untimed pass each way leaves valid data in `packed` for the unpack
    # window and in both buffers for the host check.
    if run_hvx:
        to_crouton(packed, source.as_imm(), thread_id, num_hvx_threads())
    sync_threads[mask=PARTICIPANTS](UInt32(thread_id))
    if run_hvx:
        from_crouton(restored, packed.as_imm(), thread_id, num_hvx_threads())
    sync_threads[mask=PARTICIPANTS](UInt32(thread_id))

    var begin = _read_utimer()
    if run_hvx:
        for _ in range(reps):
            comptime if direction == PACK:
                to_crouton(
                    packed, source.as_imm(), thread_id, num_hvx_threads()
                )
            else:
                from_crouton(
                    restored, packed.as_imm(), thread_id, num_hvx_threads()
                )
    var end = _read_utimer()
    if run_hvx:
        ticks[thread_id] = end - begin
    sync_threads[mask=PARTICIPANTS](UInt32(thread_id))

    if is_dma:
        var packed_handle = tile_copy_async(
            packed_ddr, packed_storage, UInt32(thread_id)
        )
        var restored_handle = tile_copy_async(
            restored_ddr, restored, UInt32(thread_id)
        )
        _ = tile_wait(packed_handle)
        _ = tile_wait(restored_handle)
    sync_threads[mask=PARTICIPANTS](UInt32(thread_id))


@fieldwise_init
struct Buffers(Movable):
    var source: DeviceBuffer[DTYPE]
    var packed: DeviceBuffer[DTYPE]
    var restored: DeviceBuffer[DTYPE]
    var ticks: DeviceBuffer[DType.uint64]
    var ticks_host: HostBuffer[DType.uint64]


@always_inline
def _kernel_arg[
    dtype: DType, LayoutType: TensorLayout
](buffer: DeviceBuffer[dtype], layout: LayoutType) -> MutTileTensor[
    dtype, LayoutType, MutUnsafeUntrackedOrigin
]:
    return MutTileTensor(
        buffer.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        layout,
    )


def _launch[
    direction: Int
](ctx: DeviceContext, buffers: Buffers, reps: Int) raises -> Int:
    """Runs one launch and returns the slowest HVX thread's UTIMER ticks."""
    buffers.ticks.enqueue_fill(0)
    ctx.enqueue_function[crouton_convert_kernel[direction]](
        _kernel_arg(buffers.source, ROW_LAYOUT),
        _kernel_arg(buffers.packed, PACKED_LAYOUT),
        _kernel_arg(buffers.restored, ROW_LAYOUT),
        _kernel_arg(buffers.ticks, TICKS_LAYOUT),
        reps,
        grid_dim=Dim(1),
        block_dim=Dim(PARTICIPANTS),
    )
    ctx.enqueue_copy(buffers.ticks_host, buffers.ticks)
    ctx.synchronize()
    var slowest: UInt64 = 0
    for t in range(NPU_NUM_THREADS):
        slowest = max(
            slowest, buffers.ticks_host.unsafe_ptr().unsafe_offset(t)[]
        )
    return Int(slowest)


def _device_ns[
    direction: Int
](ctx: DeviceContext, buffers: Buffers, conversions: Int) raises -> Int:
    """Returns the device time of `conversions` conversions, in nanoseconds."""
    var ticks = 0
    var remaining = conversions
    while remaining > 0:
        var reps = min(remaining, MAX_REPS_PER_LAUNCH)
        ticks += _launch[direction](ctx, buffers, reps)
        remaining -= reps
    return ticks * 1_000_000_000 // UTIMER_HZ


def _pattern(index: Int) -> Scalar[DTYPE]:
    return Scalar[DTYPE]((index * 13 + 7) % 97)


def _check(ctx: DeviceContext, buffers: Buffers) raises:
    """Packs and unpacks once and compares both results with the source."""
    var source_host = ctx.enqueue_create_host_buffer[DTYPE](ELEMENTS)
    var packed_host = ctx.enqueue_create_host_buffer[DTYPE](PACKED_ELEMENTS)
    var restored_host = ctx.enqueue_create_host_buffer[DTYPE](ELEMENTS)
    ctx.enqueue_copy(source_host, buffers.source)
    _ = _launch[PACK](ctx, buffers, 0)
    ctx.enqueue_copy(packed_host, buffers.packed)
    ctx.enqueue_copy(restored_host, buffers.restored)
    ctx.synchronize()

    var source = TileTensor(source_host, ROW_LAYOUT)
    var packed = TileTensor(packed_host, CROUTON_LAYOUT)
    var restored = TileTensor(restored_host, ROW_LAYOUT)
    var packed_mismatches = 0
    var restored_mismatches = 0
    for row in range(ROWS):
        for column in range(COLUMNS):
            var expected = source[row, column]
            if packed[row, column] != expected:
                packed_mismatches += 1
            if restored[row, column] != expected:
                restored_mismatches += 1
    if packed_mismatches != 0 or restored_mismatches != 0:
        raise Error(
            "Crouton round trip failed: ",
            packed_mismatches,
            " packed and ",
            restored_mismatches,
            " restored mismatches of ",
            ELEMENTS,
        )


def _bench[
    direction: Int
](ctx: DeviceContext, mut bench: Bench, buffers: Buffers) raises:
    @always_inline
    def measure(conversions: Int) {imm} -> Int:
        try:
            return _device_ns[direction](ctx, buffers, conversions)
        except e:
            abort(String(e))

    @always_inline
    def bench_func(mut b: Bencher) {imm}:
        b.iter_custom(measure)

    var name = String(
        "to_crouton" if direction == PACK else "from_crouton",
        "/dtype=",
        DTYPE,
        "/rows=",
        ROWS,
        "/columns=",
        COLUMNS,
        "/order=",
        "spatial_major" if SPATIAL_MAJOR else "channel_major",
        "/grid=",
        "column_major" if COLUMN_GRID else "row_major",
    )
    bench.bench_function(
        bench_func,
        BenchId(name),
        [ThroughputMeasure(BenchMetric.bytes, BYTES)],
    )


def main() raises:
    var bench = Bench(BenchConfig(num_warmup_iters=3, num_repetitions=5))
    update_bench_config_args(bench)

    with DeviceContext.qaic(device_id=0) as ctx:
        var source_host = ctx.enqueue_create_host_buffer[DTYPE](ELEMENTS)
        for i in range(ELEMENTS):
            source_host.unsafe_ptr().unsafe_offset(i)[] = _pattern(i)
        var buffers = Buffers(
            source=ctx.enqueue_create_buffer[DTYPE](ELEMENTS),
            packed=ctx.enqueue_create_buffer[DTYPE](PACKED_ELEMENTS),
            restored=ctx.enqueue_create_buffer[DTYPE](ELEMENTS),
            ticks=ctx.enqueue_create_buffer[DType.uint64](NPU_NUM_THREADS),
            ticks_host=ctx.enqueue_create_host_buffer[DType.uint64](
                NPU_NUM_THREADS
            ),
        )
        ctx.enqueue_copy(buffers.source, source_host)
        ctx.synchronize()

        _check(ctx, buffers)
        _bench[PACK](ctx, bench, buffers)
        _bench[UNPACK](ctx, bench, buffers)

    bench.dump_report()
