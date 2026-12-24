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
"""What mapping a buffer region from inside a kernel costs.

A launch maps every pointer argument for every core before its kernel runs,
and between two Gemma4 layer-group launches the master core does that
serially, most of it for expert weights the step
never reads. A buffer passed with `QAIC_DEV_BUF_DEFERRED_MAP` is not mapped
at launch; the kernel maps the regions it touches with `qshim_mmap`. This
times `qshim_mmap`, the first load from the fresh mapping, and
`qshim_unmap` of regions of a 1 GiB buffer, in PCYCLE cycles, for the sizes
a decode layer would map: one routed expert's gate/up slice (1.5 MB) or
down slice (0.8 MB), 16 MB, and a whole expert tensor (189 MB). Every core
maps at once (each has its own address space), then core 0 alone, and
`map8` maps eight expert slices back to back before unmapping them.

Run with (device 4, say):
  QAIC_VISIBLE_DEVICES=4 ./bazelw run \\
    --config=local-ai100 \\
    //plugins/dragonfly/max/kernels/benchmarks/qaic/linalg:bench_device_mmap
"""

from std.utils import StaticTuple

from qaic_max import DeviceContext  # extend DeviceContext
from qaic_max.host.qaic import (
    QAicBufferDescriptor,
    QAIC_BUFFER_TYPE_DEV_DDR,
    QAIC_COPY_FROM_DEVICE,
    QAIC_COPY_TO_DEVICE,
    QAIC_DEV_BUF_ADDR_MODE_HSV32,
    QAIC_DEV_BUF_AUTO_MAP,
    QAIC_DEV_BUF_DEFERRED_MAP,
    QAIC_DEV_BUF_IO_RW,
    QAIC_DEV_BUF_RESIDENT_CMD_BUF,
    qaic_allocate_jit_buffer,
    qaic_copy_jit_buffer,
    qaic_execute_jit_function,
    qaic_get_jit_device,
    qaic_load_jit_function,
    qaic_release_jit_buffer,
    qaic_release_jit_function,
)

from builtin_kernels.qaic.utils import DRAGONFLY_NUM_CORES, read_cycle_counter
from qaic_max.qshim import qshim_mmap, qshim_unmap
from qaic_max.target import (
    AicJitEntryPointConfig,
    AicJitPointerArray,
    npu_core_idx,
    npu_get_buffer,
    compile_info_npu,
)

comptime BUF_BYTES: Int = 1 << 30
comptime PAGE: Int = 1 << 16
comptime REPS: Int = 8
comptime NSIZES: Int = 4
comptime STATS_PER_CORE: Int = 64


@always_inline
def _size(i: Int) -> Int:
    if i == 0:
        return 1572864
    if i == 1:
        return 811008
    if i == 2:
        return 16 << 20
    return 189 << 20


def _mmap_kernel[
    all_cores: Bool
](
    entry_config: Pointer[AicJitEntryPointConfig, MutUnsafeAnyOrigin],
    pointer_array: Pointer[AicJitPointerArray, MutUnsafeAnyOrigin],
) -> UInt32:
    var handle = npu_get_buffer[UInt8](pointer_array, 0)
    var stats = npu_get_buffer[UInt64](pointer_array, 1)
    var core = Int(npu_core_idx())
    comptime if not all_cores:
        if core != 0:
            return 0
    var st = stats.unsafe_offset(core * STATS_PER_CORE)
    var sink = UInt64(0)
    var status: UInt32 = 0
    for s in range(NSIZES):
        var size = _size(s)
        var map_sum = UInt64(0)
        var map_max = UInt64(0)
        var touch_sum = UInt64(0)
        var unmap_sum = UInt64(0)
        for r in range(REPS):
            var off = ((core * 37 + r * 11) * PAGE) % (BUF_BYTES - size)
            off = off // PAGE * PAGE
            var t0 = read_cycle_counter()
            var mapped = qshim_mmap(
                handle,
                UInt64(off),
                UInt32(size),
                0,
                Pointer(to=status).as_unsafe_any_origin(),
            )
            var t1 = read_cycle_counter()
            guard case .some(p) = mapped else:
                st.unsafe_offset(63)[] = UInt64(status)
                return 1
            sink += p.unsafe_bitcast[UInt64]().unsafe_offset(size // 8 - 1)[]
            var t2 = read_cycle_counter()
            qshim_unmap(p)
            var t3 = read_cycle_counter()
            map_sum += t1 - t0
            map_max = max(map_max, t1 - t0)
            touch_sum += t2 - t1
            unmap_sum += t3 - t2
        st.unsafe_offset(s * 4 + 0)[] = map_sum // UInt64(REPS)
        st.unsafe_offset(s * 4 + 1)[] = map_max
        st.unsafe_offset(s * 4 + 2)[] = touch_sum // UInt64(REPS)
        st.unsafe_offset(s * 4 + 3)[] = unmap_sum // UInt64(REPS)

    var ptrs = StaticTuple[Pointer[UInt8, MutAnyOrigin], 8]()
    var a = read_cycle_counter()
    for e in range(8):
        guard case .some(p) = qshim_mmap(
            handle,
            UInt64((core * 8 + e) * 24 * PAGE),
            UInt32(_size(0)),
            0,
            Pointer(to=status).as_unsafe_any_origin(),
        ) else:
            st.unsafe_offset(63)[] = UInt64(status)
            return 1
        ptrs[e] = p
    var b = read_cycle_counter()
    for e in range(8):
        sink += ptrs[e].unsafe_bitcast[UInt64]()[]
    var c = read_cycle_counter()
    for e in range(8):
        qshim_unmap(ptrs[e])
    var d = read_cycle_counter()
    st.unsafe_offset(20)[] = b - a
    st.unsafe_offset(21)[] = c - b
    st.unsafe_offset(22)[] = d - c
    st.unsafe_offset(62)[] = sink
    return 0


def _run[all_cores: Bool](ctx: DeviceContext, label: String) raises:
    var elf = compile_info_npu[_mmap_kernel[all_cores]]()
    var func = qaic_load_jit_function(
        ctx,
        elf.function_name,
        elf.asm.unsafe_ptr().unsafe_bitcast[UInt8]().as_unsafe_any_origin(),
        UInt64(elf.asm.byte_length()),
    )
    var dev = qaic_get_jit_device(ctx)
    var big = qaic_allocate_jit_buffer(
        ctx,
        dev,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(BUF_BYTES),
        128,
        0xFFFFFFFFFFFFFFFF,
    )
    comptime stat_bytes = DRAGONFLY_NUM_CORES * STATS_PER_CORE * 8
    var stats = qaic_allocate_jit_buffer(
        ctx,
        dev,
        QAIC_BUFFER_TYPE_DEV_DDR,
        QAIC_DEV_BUF_IO_RW,
        UInt64(stat_bytes),
        128,
        0xFFFFFFFFFFFFFFFF,
    )
    var descs = List(
        length=2 * DRAGONFLY_NUM_CORES,
        fill=QAicBufferDescriptor(big, 0, 0, 0, 0, 0),
    )
    for c in range(DRAGONFLY_NUM_CORES):
        descs[2 * c] = QAicBufferDescriptor(
            big,
            0,
            UInt64(BUF_BYTES),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            QAIC_DEV_BUF_DEFERRED_MAP,
            QAIC_DEV_BUF_ADDR_MODE_HSV32,
        )
        descs[2 * c + 1] = QAicBufferDescriptor(
            stats,
            0,
            UInt64(stat_bytes),
            QAIC_DEV_BUF_RESIDENT_CMD_BUF,
            QAIC_DEV_BUF_AUTO_MAP,
            QAIC_DEV_BUF_ADDR_MODE_HSV32,
        )
    # Zeroed so a status slot reads 0 unless a map failed.
    var host = List(length=DRAGONFLY_NUM_CORES * STATS_PER_CORE, fill=UInt64(0))
    qaic_copy_jit_buffer(
        stats,
        host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(stat_bytes),
        QAIC_COPY_TO_DEVICE,
    )
    # The first launch warms the code and the buffers; the second is timed.
    for _ in range(2):
        qaic_execute_jit_function(
            ctx,
            func,
            descs.unsafe_ptr(),
            2,
            UInt32(DRAGONFLY_NUM_CORES),
            0x01,
        )
    qaic_copy_jit_buffer(
        stats,
        host.unsafe_ptr().unsafe_bitcast[UInt8](),
        UInt64(stat_bytes),
        QAIC_COPY_FROM_DEVICE,
    )
    var ncores = DRAGONFLY_NUM_CORES if all_cores else 1
    print(label, "(PCYCLE cycles; mean over cores, max core)")
    print("  bytes map_avg map_max touch unmap")
    for s in range(NSIZES):
        var acc = StaticTuple[UInt64, 4](0, 0, 0, 0)
        var mx = StaticTuple[UInt64, 4](0, 0, 0, 0)
        for c in range(ncores):
            for k in range(4):
                var v = host[c * STATS_PER_CORE + s * 4 + k]
                acc[k] += v
                mx[k] = max(mx[k], v)
        print(
            "  ",
            _size(s),
            acc[0] // UInt64(ncores),
            mx[1],
            acc[2] // UInt64(ncores),
            acc[3] // UInt64(ncores),
        )
    var m8 = StaticTuple[UInt64, 3](0, 0, 0)
    for c in range(ncores):
        for k in range(3):
            m8[k] = max(m8[k], host[c * STATS_PER_CORE + 20 + k])
    print("  map8 (max core): map", m8[0], "touch", m8[1], "unmap", m8[2])
    for c in range(ncores):
        if host[c * STATS_PER_CORE + 63] != 0:
            print("  core", c, "mmap status", host[c * STATS_PER_CORE + 63])
    qaic_release_jit_buffer(ctx, stats)
    qaic_release_jit_buffer(ctx, big)
    qaic_release_jit_function(func)


def main() raises:
    var ctx = DeviceContext.qaic(device_id=0)
    _run[True](ctx, "every core maps at once")
    _run[False](ctx, "core 0 alone")
