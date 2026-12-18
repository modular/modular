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
"""Tests the `qshim_2d_udma_submit_typed` binding on DDR buffers.

Every geometry field gets a distinct value, so a descriptor field the binding
places at the wrong offset changes the bytes that land in `dst`. AI100 accepts
only the standard 2D type, so on AI100 the AI200-only cases check that the
submit is rejected and leaves `dst` untouched. The kernel takes `src` and
`dst` as `DMAPointer`s, so on AI200 the launch maps them as HSV39, and one AI200
case moves more than 4 GiB between buffers larger than 4 GiB.
"""

from std.collections import OptionalReg
from std.memory import unsafe_memcmp
from std.testing import TestSuite, assert_equal, assert_not_equal

from max.gpu.host import DeviceContext

from qaic_max import NPUExecutionConfiguration

from qaic_max.dma import DMAPointer
from qaic_max.target import is_aic200, npu_thread_idx
from qaic_max.qshim import (
    AIC_JIT_UDMA_DESC_TYPE_2D,
    AIC_JIT_UDMA_DESC_TYPE_2D_WIDE,
    AIC_JIT_UDMA_DESC_TYPE_CONST_FILL,
    AicJit2DUdmaDescParams,
    AicJitPtr,
    QShimUdmaDescCommonAttrs,
    qshim_2d_udma_submit_typed,
    qshim_udma_wait,
)

comptime SENTINEL: UInt8 = 0xEE

# Slots of the kernel's `result` buffer.
comptime STATUS = 0
comptime WAIT = 1
comptime IS_AIC200 = 2
comptime NUM_RESULTS = 3


def typed_2d_kernel[
    desc_type: UInt32,
    height: UInt32,
    width: UInt32,
    dest_stride: UInt32,
    src_stride: UInt32,
    fill_value: UInt32,
    ordered: Bool,
](
    src: DMAPointer[.jit_ptr],
    dst: DMAPointer[.jit_ptr],
    result: MutPointer[UInt32, MutUntrackedOrigin],
):
    if npu_thread_idx() != 0:
        return
    var common_attrs = QShimUdmaDescCommonAttrs(order_and_reserved=1)
    var common_attrs_ptr: OptionalReg[
        MutPointer[QShimUdmaDescCommonAttrs, origin_of(common_attrs)]
    ] = None
    comptime if ordered:
        common_attrs_ptr = Pointer(to=common_attrs)
    var params = AicJit2DUdmaDescParams(
        desc_type=desc_type,
        height=height,
        width=width,
        dest_stride=dest_stride,
        src_stride=src_stride,
        fill_value=fill_value,
        common_attrs=common_attrs_ptr,
    )
    var status: UInt32 = 0
    var handle = qshim_2d_udma_submit_typed(
        UInt32(npu_thread_idx()),
        # A constant fill has no source buffer.
        AicJitPtr(0) if desc_type
        == AIC_JIT_UDMA_DESC_TYPE_CONST_FILL else src.addr,
        dst.addr,
        Pointer(to=params),
        True,
        Pointer(to=status),
    )
    var wait: UInt32 = 0
    if status == 0:
        wait = qshim_udma_wait(handle)
    result.unsafe_offset(STATUS)[] = status
    result.unsafe_offset(WAIT)[] = wait
    result.unsafe_offset(IS_AIC200)[] = UInt32(1 if is_aic200() else 0)


def assert_bytes_equal(
    actual: ImmPointer[UInt8, _],
    expected: ImmPointer[UInt8, _],
    count: Int,
    offset: Int,
) raises:
    """Checks `count` bytes, and names the first wrong one by its `dst` offset.
    """
    if unsafe_memcmp(actual, expected, count) == 0:
        return
    for i in range(count):
        assert_equal(
            actual.unsafe_offset(i)[],
            expected.unsafe_offset(i)[],
            String("dst[", offset + i, "]"),
        )


def run_typed_2d[
    desc_type: UInt32,
    height: Int,
    width: Int,
    dest_stride: Int,
    src_stride: Int,
    fill_value: UInt8 = 0,
    ordered: Bool = False,
](supported: Bool, expect_rejected: Bool = False) raises:
    """Runs one submit and checks `dst` against the expected 2D result.

    Args:
        supported: Whether the descriptor type is valid on every device. If
            False, the submit must succeed on AI200 and fail on AI100.
        expect_rejected: Whether the descriptor is invalid on every device.
    """
    var ctx = DeviceContext.qaic(device_id=0)
    # A constant fill reads no source, but the launch needs a real buffer.
    comptime src_len = height * max(src_stride, 1)
    comptime dst_len = height * dest_stride
    comptime is_fill = desc_type == AIC_JIT_UDMA_DESC_TYPE_CONST_FILL

    var src_host = List[UInt8](
        length=src_len, fill_with=lambda i: UInt8((i * 7 + 3) % 251)
    )
    var dst_host = List(length=dst_len, fill=SENTINEL)
    var result_host = List(length=NUM_RESULTS, fill=UInt32(0xDEADBEEF))

    var src_buf = ctx.enqueue_create_buffer[.uint8](src_len)
    var dst_buf = ctx.enqueue_create_buffer[.uint8](dst_len)
    var result_buf = ctx.enqueue_create_buffer[.uint32](NUM_RESULTS)
    ctx.enqueue_copy(src_buf, src_host)
    ctx.enqueue_copy(dst_buf, dst_host)
    ctx.enqueue_copy(result_buf, result_host)

    var k = ctx.compile_function[
        typed_2d_kernel[
            desc_type,
            UInt32(height),
            UInt32(width),
            UInt32(dest_stride),
            UInt32(src_stride),
            UInt32(fill_value),
            ordered,
        ]
    ]()
    ctx.enqueue_function(
        NPUExecutionConfiguration(num_cores=1, core_thread_mask=0x1),
        k,
        src_buf,
        dst_buf,
        result_buf,
    )
    ctx.enqueue_copy(dst_host, dst_buf)
    ctx.enqueue_copy(result_host, result_buf)
    ctx.synchronize()

    var status = result_host[STATUS]
    var on_aic200 = result_host[IS_AIC200] == 1
    assert_not_equal(
        result_host[IS_AIC200], UInt32(0xDEADBEEF), "kernel did not run"
    )
    var accepted = not expect_rejected and (supported or on_aic200)
    var sentinel_row = List(length=dest_stride, fill=SENTINEL)
    if not accepted:
        assert_not_equal(status, UInt32(0), "expected the submit to fail")
        for row in range(height):
            var offset = row * dest_stride
            assert_bytes_equal(
                dst_host.unsafe_ptr().unsafe_offset(offset),
                sentinel_row.unsafe_ptr(),
                dest_stride,
                offset,
            )
        return

    assert_equal(status, UInt32(0), "submit failed")
    assert_equal(result_host[WAIT], UInt32(0), "qshim_udma_wait failed")
    var fill_row = List(length=width, fill=fill_value)
    for row in range(height):
        var offset = row * dest_stride
        var dst_row = dst_host.unsafe_ptr().unsafe_offset(offset)
        var expected = fill_row.unsafe_ptr() if is_fill else (
            src_host.unsafe_ptr().unsafe_offset(row * src_stride)
        )
        assert_bytes_equal(dst_row, expected, width, offset)
        assert_bytes_equal(
            dst_row.unsafe_offset(width),
            sentinel_row.unsafe_ptr(),
            dest_stride - width,
            offset + width,
        )


def test_standard_2d() raises:
    run_typed_2d[
        AIC_JIT_UDMA_DESC_TYPE_2D,
        height=5,
        width=48,
        dest_stride=64,
        src_stride=96,
    ](supported=True)


def test_standard_2d_ordered() raises:
    run_typed_2d[
        AIC_JIT_UDMA_DESC_TYPE_2D,
        height=3,
        width=40,
        dest_stride=56,
        src_stride=72,
        ordered=True,
    ](supported=True)


def test_standard_2d_rejects_wide_width() raises:
    # A width past 16 bits is valid only for the wide types.
    run_typed_2d[
        AIC_JIT_UDMA_DESC_TYPE_2D,
        height=2,
        width=70_000,
        dest_stride=70_016,
        src_stride=70_016,
    ](supported=True, expect_rejected=True)


def test_const_fill() raises:
    run_typed_2d[
        AIC_JIT_UDMA_DESC_TYPE_CONST_FILL,
        height=4,
        width=33,
        dest_stride=48,
        src_stride=0,
        fill_value=0xA5,
    ](supported=False)


def test_wide_2d() raises:
    run_typed_2d[
        AIC_JIT_UDMA_DESC_TYPE_2D_WIDE,
        height=2,
        width=70_000,
        dest_stride=70_016,
        src_stride=70_144,
    ](supported=False)


def test_wide_2d_past_4gib() raises:
    # Moves 4.27 GiB, so the buffers are larger than 4 GiB and the descriptor
    # reaches addresses that need more than 32 bits.
    comptime if is_aic200():
        run_typed_2d[
            AIC_JIT_UDMA_DESC_TYPE_2D_WIDE,
            height=65_535,
            width=70_000,
            dest_stride=70_016,
            src_stride=70_144,
        ](supported=False)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
