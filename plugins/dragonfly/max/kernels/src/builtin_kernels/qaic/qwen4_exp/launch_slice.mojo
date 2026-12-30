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
"""Layer launch with per-slot descriptor extents."""

from std.sys import size_of
from std.sys.defines import get_defined_bool
from std.utils import StaticTuple

from max.gpu.host import DeviceContext

from qaic_max.host.qaic import (
    QAIC_DEV_BUF_AUTO_MAP,
    QAIC_DEV_BUF_DEFERRED_MAP,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    QAicBufferDescriptor,
    QAicJitScalarArg,
    qaic_get_jit_buffer,
    qaic_launch,
)

from qaic_max.target import NPU_ALL_THREADS

from ..glm53.layer_common import LAYER_PTR_DIRECT, MAX_LAUNCH_ARGS
from ..kv_cache.deferred import KV_MAP_GRANULE_BYTES
from ..qshmem_allreduce import (
    _AR_DATA_BUF_BYTES,
    _AR_TCM_BUF_BYTES,
    _ar_desc,
    _qshmem_allreduce_state_for_rank,
)
from ..utils import DRAGONFLY_NUM_CORES

comptime QWEN4_EXP_PACK_LAYERS: Bool = get_defined_bool[
    "QWEN4_EXP_PACK_LAYERS", DRAGONFLY_NUM_CORES < 16
]()
"""Layer launches map shared buffers by one descriptor (`enqueue_layer
[packed=True]`). Default on AI200, where the per-tensor maps wedge the card;
off on AI100, where packed launches cost host time. `-D` overrides."""

comptime _CORES: Int = DRAGONFLY_NUM_CORES
comptime WINDOW_ALIGN: Int = 1 << 16
"""Smallest granule a window's ends are rounded to (the `qshim_mmap` granule)."""
comptime WINDOW_RUN: Int = 64 << 20
"""Coarsest granule: windows move only when a launch crosses one of these runs,
so descriptors and scalars repeat from step to step and the command buffer
recorded for them is reused (the runtime keys it on both)."""
comptime WHOLE_VIEW_BYTES: Int = 1 << 30
"""Largest mapping of whole views a launch keeps instead of windows: the
per-SoC allocation cap every whole-view launch already ran under."""
comptime _MAX_CB_DESCRIPTORS: Int = 1000
"""Buffer descriptors one command buffer takes; each core's CB holds one row."""
comptime _MAX_MAP_BYTES: Int = 3584 << 20
"""The window one command buffer maps in (`kMaxMappableAllocBytes`)."""
comptime _BIG_SLOT_BYTES: Int = 16 << 20
"""A slot over this size is named in the overflow error."""


def _map_window_flush():
    """Runs nothing: its launch maps the deferred pools, so the firmware
    evicts the cached executables that do not fit beside them."""
    pass


def _flush_map_window(
    ctx: DeviceContext, pools: List[QAicBufferDescriptor]
) raises:
    """Launches `_map_window_flush` on every core with up to `_MAX_MAP_BYTES`
    of the deferred `pools` mapped, whole granules from each pool's start."""
    comptime G = KV_MAP_GRANULE_BYTES
    var args = List[QAicBufferDescriptor]()
    var left = _MAX_MAP_BYTES // G
    for p in pools:
        var take = min(left, Int(p.length) // G)
        if take > 0:
            var d = p
            d.length = UInt64(take * G)
            d.map_rule = QAIC_DEV_BUF_AUTO_MAP
            args.append(d)
            left -= take
    if not args:
        return
    var nargs = len(args)
    var descs = List[QAicBufferDescriptor](capacity=nargs * _CORES)
    for _ in range(_CORES):
        for i in range(nargs):
            descs.append(args[i])
    var inline = List(length=nargs, fill=QAicJitScalarArg(0, 0))
    qaic_launch[_map_window_flush](
        ctx, descs.unsafe_ptr(), nargs, _CORES, 1, scalar_args=inline
    )


def flush_map_window[
    num_ptrs: Int
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], num_ptrs],
    deferred: StaticTuple[Bool, num_ptrs],
) raises:
    """Evicts the cached executables from each core's mapping window with one
    launch that maps the `deferred` slots' buffers, so the kernels after it
    find room for their own maps of those buffers."""
    var pools = List[QAicBufferDescriptor]()
    for i in range(num_ptrs):
        if not deferred[i]:
            continue
        var d = _slot_desc(ctx, ptrs[i], 0, 0)
        var seen = False
        for p in pools:
            seen = seen or Int(p.buffer) == Int(d.buffer)
        if not seen:
            pools.append(d)
    _flush_map_window(ctx, pools)


def _slot_desc(
    ctx: DeviceContext,
    p: Pointer[NoneType, MutUnsafeAnyOrigin],
    delta: UInt64,
    length: UInt64,
) raises -> QAicBufferDescriptor:
    """The descriptor of one pointer slot: to the end of the backing buffer when
    `length` is 0 (what `_tensor_desc` builds), else `length` bytes from
    `delta` past the tensor's offset."""
    var b = qaic_get_jit_buffer(ctx, p)
    if length == 0:
        return _ar_desc(b[0], b[1], b[2] - b[1], QAIC_DEV_BUF_RESIDENT_CMD_BUF)
    if b[1] + delta + length > b[2]:
        raise Error(
            "enqueue_layer_extents: window [",
            b[1] + delta,
            ", +",
            length,
            ") past the buffer's ",
            b[2],
            " bytes",
        )
    return _ar_desc(b[0], b[1] + delta, length, QAIC_DEV_BUF_RESIDENT_CMD_BUF)


def page_window(
    name: StaticString,
    lut: Pointer[UInt32, MutUnsafeAnyOrigin],
    cache_lengths: Pointer[UInt32, MutUnsafeAnyOrigin],
    row_offsets: Pointer[UInt32, MutUnsafeAnyOrigin],
    batch: Int,
    lut_stride: Int,
    page_size: Int,
    view_pages: Int,
) raises -> Tuple[Int, Int]:
    """`(first page, count)` over each row's `ceil((cache + new) / page_size)`
    lookup entries; `(0, 0)` for none.
    Raises on a row past `lut_stride` or a page past the view."""
    var found = False
    var lo = 0
    var hi = 0
    for r in range(batch):
        var fresh = Int(row_offsets.unsafe_offset(r + 1)[]) - Int(
            row_offsets.unsafe_offset(r)[]
        )
        var total = Int(cache_lengths.unsafe_offset(r)[]) + fresh
        var need = (total + page_size - 1) // page_size
        if need > lut_stride:
            raise Error(
                name,
                ": row ",
                r,
                " needs ",
                need,
                " pages, lookup row has ",
                lut_stride,
            )
        for j in range(need):
            var pg = Int(lut.unsafe_offset(r * lut_stride + j)[])
            if pg >= view_pages:
                raise Error(
                    name, ": page ", pg, " outside the view's ", view_pages
                )
            if not found:
                lo = pg
                hi = pg
                found = True
            else:
                lo = min(lo, pg)
                hi = max(hi, pg)
    if not found:
        return (0, 0)
    return (lo, hi - lo + 1)


def row_window(
    name: StaticString,
    ids: Pointer[UInt32, MutUnsafeAnyOrigin],
    count: Int,
    pool_rows: Int,
) raises -> Tuple[Int, Int]:
    """`(lo, hi - lo + 1)` over the `count` host row ids; raises on a row
    outside the pool."""
    var lo = Int(ids.unsafe_offset(0)[])
    var hi = lo
    for i in range(1, count):
        var r = Int(ids.unsafe_offset(i)[])
        lo = min(lo, r)
        hi = max(hi, r)
    if hi >= pool_rows:
        raise Error(name, ": row ", hi, " outside the pool's ", pool_rows)
    return (lo, hi - lo + 1)


comptime PREFIX_WINDOW_MIN_ROWS: Int = 8192
"""Rows a position-indexed table may have and still map whole."""


def row_prefix_rows(
    name: StaticString, need: Int, table_rows: Int
) raises -> Int:
    """The rows `[0, need)` of a position-indexed table a launch reads, where
    `need` is the largest `cache + new` of the batch. Raises past `table_rows`.
    """
    if need > table_rows:
        raise Error(name, ": position ", need, " past the table's ", table_rows)
    return need


def prefix_windowed(need_rows: Int, table_rows: Int) -> Bool:
    """Whether a launch maps a prefix window of a table rather than all of it:
    only past `PREFIX_WINDOW_MIN_ROWS` rows, and only when it reads a row."""
    return table_rows > PREFIX_WINDOW_MIN_ROWS and need_rows > 0


def prefix_window_len(
    ctx: DeviceContext,
    p: Pointer[NoneType, MutUnsafeAnyOrigin],
    need_rows: Int,
    table_rows: Int,
    row_bytes: Int,
) raises -> Int:
    """Length of the window over a table's first `need_rows` rows (pointer
    unchanged, no bias); 0 (whole table) unless `prefix_windowed`."""
    if not prefix_windowed(need_rows, table_rows):
        return 0
    return window_slot(
        ctx, p, 0, need_rows * row_bytes, table_rows * row_bytes
    )[1]


def window_granule(view_bytes: Int) -> Int:
    """The rounding granule of a window in a view of `view_bytes`: `WINDOW_RUN`,
    halved while it exceeds an eighth of the view, down to `WINDOW_ALIGN`."""
    var g = WINDOW_RUN
    while g > WINDOW_ALIGN and g * 8 > view_bytes:
        g >>= 1
    return g


def pools_fit_whole(
    ctx: DeviceContext,
    a: Pointer[NoneType, MutUnsafeAnyOrigin],
    b: Pointer[NoneType, MutUnsafeAnyOrigin],
) raises -> Bool:
    """Whether mapping both views to the end of their buffers maps at most
    `WHOLE_VIEW_BYTES`; views of one buffer overlap and count once."""
    var ea = qaic_get_jit_buffer(ctx, a)
    var eb = qaic_get_jit_buffer(ctx, b)
    var bytes_a = Int(ea[2]) - Int(ea[1])
    var bytes_b = Int(eb[2]) - Int(eb[1])
    if Int(ea[0]) == Int(eb[0]):
        return max(bytes_a, bytes_b) <= WHOLE_VIEW_BYTES
    return bytes_a + bytes_b <= WHOLE_VIEW_BYTES


def window_slot(
    ctx: DeviceContext,
    p: Pointer[NoneType, MutUnsafeAnyOrigin],
    first_byte: Int,
    end_byte: Int,
    view_bytes: Int,
) raises -> Tuple[Int, Int]:
    """`(delta, length)` of the window over view bytes `[first_byte, end_byte)`,
    ends rounded out to `window_granule(view_bytes)` and clamped to the view;
    `(0, 0)` when empty. The kernel biases the window pointer back by `delta`.
    """
    if end_byte <= first_byte:
        return (0, 0)
    var b = qaic_get_jit_buffer(ctx, p)
    var base = Int(b[1])
    var g = window_granule(view_bytes)
    var lo = max(base, (base + first_byte) // g * g)
    var hi = -(-(base + end_byte) // g) * g
    hi = min(hi, min(base + view_bytes, Int(b[2])))
    if hi <= lo:
        return (0, 0)
    return (lo - base, hi - lo)


def _mapped_bytes(descs: ImmPointer[QAicBufferDescriptor, _], n: Int) -> Int:
    """The sum of the distinct `(buffer, offset, length)` extents, aliases
    counted once, as the driver's per-core mapping budget counts them."""
    var total = 0
    for i in range(n):
        var d = descs.unsafe_offset(i)[]
        # A deferred slot maps nothing at launch: the kernel maps its own runs.
        if d.length == 0 or d.map_rule == QAIC_DEV_BUF_DEFERRED_MAP:
            continue
        var seen = False
        for j in range(i):
            var e = descs.unsafe_offset(j)[]
            if (
                Int(e.buffer) == Int(d.buffer)
                and e.offset == d.offset
                and e.length == d.length
                and e.map_rule != QAIC_DEV_BUF_DEFERRED_MAP
            ):
                seen = True
                break
        if not seen:
            total += Int(d.length)
    return total


def windows_shrink_map[
    num_ptrs: Int
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], num_ptrs],
    deltas: StaticTuple[UInt64, num_ptrs],
    lengths: StaticTuple[UInt64, num_ptrs],
) raises -> Bool:
    """Whether the windows map fewer distinct bytes than the whole views.
    Whole views of one slab alias, so windows that each span most of it can map
    more than the slab does; the launch then keeps the whole views."""
    var whole = List(length=num_ptrs, fill=_slot_desc(ctx, ptrs[0], 0, 0))
    var windowed = List(
        length=num_ptrs,
        fill=_slot_desc(ctx, ptrs[0], deltas[0], lengths[0]),
    )
    for i in range(1, num_ptrs):
        whole[i] = _slot_desc(ctx, ptrs[i], 0, 0)
        windowed[i] = _slot_desc(ctx, ptrs[i], deltas[i], lengths[i])
    return _mapped_bytes(windowed.unsafe_ptr(), num_ptrs) < _mapped_bytes(
        whole.unsafe_ptr(), num_ptrs
    )


def enqueue_layer_extents[
    declared_arg_types: TypeList[Trait=AnyType, ...],
    //,
    kernel: def(*args: *declared_arg_types) thin -> None,
    num_ptrs: Int,
    num_ints: Int,
    packed: Bool = False,
](
    ctx: DeviceContext,
    ptrs: StaticTuple[Pointer[NoneType, MutUnsafeAnyOrigin], num_ptrs],
    ints: StaticTuple[Int, num_ints],
    rank: UInt32,
    n_ranks: UInt32,
    deltas: StaticTuple[UInt64, num_ptrs],
    lengths: StaticTuple[UInt64, num_ptrs],
    deferred: StaticTuple[Bool, num_ptrs] = StaticTuple[Bool, num_ptrs](
        fill=False
    ),
) raises:
    """`enqueue_layer` with per-slot extents (pointers, ints, then the qshmem
    regions). `packed` gives a `layer_ptr` kernel an all-direct rebase table; a
    `deferred` slot is not mapped at launch and does not count as mapped."""
    comptime nfix = 1 if packed else 0
    comptime nargs = num_ptrs + num_ints + nfix + 3
    comptime assert (
        nargs <= MAX_LAUNCH_ARGS
    ), "enqueue_layer_extents: too many launch arguments"
    comptime assert (
        nargs <= _MAX_CB_DESCRIPTORS
    ), "enqueue_layer_extents: more descriptors than one command buffer takes"
    var scalars = List(length=nargs, fill=QAicJitScalarArg(0, 0))
    var one = List(
        length=nargs, fill=_slot_desc(ctx, ptrs[0], deltas[0], lengths[0])
    )
    for i in range(1, num_ptrs):
        one[i] = _slot_desc(ctx, ptrs[i], deltas[i], lengths[i])
    for i in range(num_ptrs):
        if deferred[i]:
            one[i] = _slot_desc(ctx, ptrs[i], 0, 0)
            one[i].map_rule = QAIC_DEV_BUF_DEFERRED_MAP
    var ints_h = List(
        length=num_ints, fill_with=lambda (i: Int) {imm ints} -> Int: ints[i]
    )
    var fix = List(length=2 * num_ptrs, fill=LAYER_PTR_DIRECT)
    comptime if packed:
        scalars[num_ptrs + num_ints] = QAicJitScalarArg(
            UInt64(Int(fix.unsafe_ptr())), UInt32(8 * num_ptrs)
        )
    for i in range(num_ints):
        scalars[num_ptrs + i] = QAicJitScalarArg(
            UInt64(Int(ints_h.unsafe_ptr().unsafe_offset(i))),
            UInt32(size_of[Int]()),
        )
    # One rank has no qshmem: the int and region slots keep slot 0's own
    # window (from the fill), which the budget counts once.
    if n_ranks > 1:
        var index = Int(rank)
        var set = _qshmem_allreduce_state_for_rank(ctx, rank, n_ranks)
        var data = set[].data_bufs[index]
        for i in range(num_ptrs, nargs - 3):
            one[i] = _ar_desc(
                data, UInt64(0), UInt64(0), QAIC_DEV_BUF_RESIDENT_CMD_BUF
            )
        one[nargs - 3] = _ar_desc(
            data, UInt64(0), _AR_DATA_BUF_BYTES, QAIC_DEV_BUF_RESIDENT_CMD_BUF
        )
        one[nargs - 2] = _ar_desc(
            set[].tcm_bufs[index],
            UInt64(0),
            _AR_TCM_BUF_BYTES,
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
        one[nargs - 1] = _ar_desc(
            set[].signal_bufs[index],
            UInt64(0),
            UInt64(4096),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
        )
    var mapped = _mapped_bytes(one.unsafe_ptr(), nargs)
    if mapped > _MAX_MAP_BYTES:
        var big = String()
        for i in range(nargs):
            if one[i].length > UInt64(_BIG_SLOT_BYTES):
                if big:
                    big += ", slot "
                else:
                    big += ": slot "
                big += String(i, " maps ", one[i].length)
        raise Error(
            "enqueue_layer_extents: the launch maps ",
            mapped,
            " bytes per core, past the ",
            _MAX_MAP_BYTES,
            "-byte window",
            big,
        )
    var descs = List(
        length=nargs * _CORES,
        fill_with=lambda (i: Int) {imm one} -> QAicBufferDescriptor: one[
            i % nargs
        ],
    )
    qaic_launch[kernel](
        ctx,
        descs.unsafe_ptr(),
        nargs,
        _CORES,
        UInt32(NPU_ALL_THREADS),
        scalar_args=scalars,
    )
    # The launch reads this list only through its address; keep it alive past
    # the launch.
    _ = ints_h^
    _ = fix^
