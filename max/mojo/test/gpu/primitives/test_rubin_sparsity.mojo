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
"""Tests for the Rubin (SM107) structured-sparsity and tcgen05 primitives."""

from max.gpu.compute.arch.mma_nvidia_sm100 import (
    MMASmemDescriptor,
    UMMABReuse,
    UMMAInsDescriptor,
    UMMAKind,
    mma,
    mma_arrive,
    mma_arrive_multicast,
    mma_sp,
)
from max.gpu.compute.arch.sparsity import (
    SparsityDataType,
    SparsityDescriptor,
    SparsityOp,
    SparseCompressed2to4,
    spcompress_x1,
    spdecompress_x1,
)
from max.gpu.compute.arch.tcgen05 import (
    tcgen05_alloc,
    tcgen05_dealloc,
    tcgen05_ld_red,
    tcgen05_ld_red_spcompress_x4,
    tcgen05_ld_spcompress_x4,
    tcgen05_load_wait,
    tcgen05_release_allocation_lock,
    tcgen05_st,
    tcgen05_store_wait,
)
from max._plugin.cuda._toolkit import _to_sass
from max.gpu import thread_idx
from max.gpu.host import DeviceContext, get_gpu_target
from max.gpu.host.compile import _compile_code
from max.gpu.sync import barrier
from std.math import isnan, nan
from std.memory import unsafe_stack_allocation
from std.testing import TestSuite, assert_equal, assert_true


def _sparsity_probe[
    unused: Int
](out_buf: Pointer[UInt32, MutAnyOrigin], data0: UInt32, data1: UInt32,):
    var max_desc = SparsityDescriptor.create(
        SparsityOp.max, SparsityDataType.u8
    )
    var compressed = spcompress_x1[8, 2](data0, data1, max_desc)
    var decompressed = spdecompress_x1[8, 2, 2, 4](compressed)
    var shifted = SparseCompressed2to4(
        mdata=compressed.mdata >> UInt32(4),
        cdata=compressed.cdata >> UInt32(16),
    )
    var decompressed_hi = spdecompress_x1[8, 2, 2, 4](shifted)
    var min_desc = SparsityDescriptor.create(
        SparsityOp.min, SparsityDataType.u8
    )
    var compressed_min = spcompress_x1[8, 2](data0, data1, min_desc)

    out_buf.unsafe_offset(0)[] = compressed.mdata
    out_buf.unsafe_offset(1)[] = compressed.cdata
    out_buf.unsafe_offset(2)[] = decompressed.data0
    out_buf.unsafe_offset(3)[] = decompressed.data1
    out_buf.unsafe_offset(4)[] = decompressed_hi.data0
    out_buf.unsafe_offset(5)[] = compressed_min.mdata
    out_buf.unsafe_offset(6)[] = compressed_min.cdata


def test_rubin_sparsity() raises:
    with DeviceContext() as ctx:
        var out_buf = ctx.enqueue_create_buffer[DType.uint32](7)
        comptime kernel = _sparsity_probe[1]
        ctx.enqueue_function[kernel](
            out_buf,
            UInt32(0x04030201),
            UInt32(0x08070605),
            grid_dim=1,
            block_dim=1,
        )
        ctx.synchronize()
        with out_buf.map_to_host() as host:
            # 0xEE = two 4-bit metadata nibbles, each selecting indices 2 and 3.
            assert_equal(host[0], UInt32(0xEE))
            # The selected bytes are [3, 4, 7, 8].
            assert_equal(host[1], UInt32(0x08070403))
            # Decompression reconstructs each 4-byte group with zeros in the
            # unselected positions.
            assert_equal(host[2], UInt32(0x04030000))
            assert_equal(host[3], UInt32(0))
            assert_equal(host[4], UInt32(0x08070000))
            # MIN selects the smallest two elements of each group: [1, 2] and
            # [5, 6], with index metadata 0b0100 per nibble.
            assert_equal(host[5], UInt32(0x44))
            assert_equal(host[6], UInt32(0x06050201))
        _ = out_buf^


def _tcgen05_sm107_probe[unused: Int]():
    var ptr_tmem_addr = MutPointer[
        UInt32, MutUnsafeUntrackedOrigin, address_space=.shared
    ].unsafe_dangling()
    var ptr_mbar = MutPointer[
        UInt64, MutUnsafeUntrackedOrigin, address_space=.shared
    ].unsafe_dangling()

    tcgen05_alloc[1, exclusive=True](ptr_tmem_addr, UInt32(576))
    var tmem_addr = ptr_tmem_addr.unsafe_offset(0)[]
    mma_arrive[1, sync_restrict=True](ptr_mbar)
    mma_arrive_multicast[1](ptr_mbar, UInt16(3))
    mma_arrive_multicast[1](ptr_mbar, UInt32(3))
    mma_arrive_multicast[1, sync_restrict=True](ptr_mbar, UInt32(3))
    var compressed = tcgen05_ld_spcompress_x4["max", True](tmem_addr)
    var reduced = tcgen05_ld_red_spcompress_x4["min", False, True](tmem_addr)
    if compressed.mdata == UInt32(0xFFFFFFFF):
        ptr_tmem_addr.unsafe_offset(0)[] = compressed.mdata + reduced.mdata

    var a_desc = MMASmemDescriptor.create[0, 0](ptr_tmem_addr)
    var b_desc = MMASmemDescriptor.create[0, 0](ptr_tmem_addr)
    var dense_desc = (
        UMMAInsDescriptor[UMMAKind.KIND_F8F6F4]
        .create[
            DType.float32,
            DType.float8_e4m3fn,
            DType.float8_e4m3fn,
            (UInt32(128), UInt32(128)),
        ]()
        .with_sparsity(0)
    )
    mma_sp[1](a_desc, b_desc, tmem_addr, UInt32(16), dense_desc)
    var scaled_desc = (
        UMMAInsDescriptor[UMMAKind.KIND_MXF4]
        .create[
            DType.float32,
            DType.uint8,
            DType.uint8,
            DType.float8_e4m3fn,
            (UInt32(128), UInt32(128)),
        ]()
        .with_sparsity(0)
    )
    mma_sp[1](
        a_desc,
        b_desc,
        tmem_addr,
        UInt32(16),
        scaled_desc,
        UInt32(32),
        UInt32(48),
        UInt32(1),
    )
    tcgen05_dealloc[1, exclusive=True](tmem_addr, UInt32(576))


def _tcgen05_b_reuse_probe[unused: Int]():
    var ptr_smem = MutPointer[
        UInt32, MutUnsafeUntrackedOrigin, address_space=.shared
    ].unsafe_dangling()
    var a_desc = MMASmemDescriptor.create[0, 0](ptr_smem)
    var b_desc = MMASmemDescriptor.create[0, 0](ptr_smem)
    var tmem_addr = ptr_smem.unsafe_offset(0)[]

    var f8_desc = UMMAInsDescriptor[UMMAKind.KIND_F8F6F4].create[
        DType.float32,
        DType.float8_e4m3fn,
        DType.float8_e4m3fn,
        (UInt32(128), UInt32(128)),
    ]()
    # Keep B for the next MMA, then read it back and release it.
    mma[1, c_scale=0, b_reuse=UMMABReuse.keep](
        a_desc, b_desc, tmem_addr, f8_desc
    )
    mma[1, b_reuse=UMMABReuse.reuse](
        a_desc, b_desc, tmem_addr + UInt32(128), f8_desc, UInt32(1)
    )
    # The default emits no collector qualifier.
    mma[1](a_desc, b_desc, tmem_addr, f8_desc, UInt32(1))

    var mx_desc = UMMAInsDescriptor[UMMAKind.KIND_MXF8F6F4].create[
        DType.float32,
        DType.float8_e4m3fn,
        DType.float8_e4m3fn,
        DType.float8_e8m0fnu,
        (UInt32(128), UInt32(128)),
    ]()
    mma[1, b_reuse=UMMABReuse.reuse](
        a_desc,
        b_desc,
        tmem_addr,
        mx_desc,
        UInt32(32),
        UInt32(48),
        UInt32(1),
    )


def _tcgen05_b_reuse_pair_probe[unused: Int]():
    # ptxas rejects a kernel that mixes cta_group::1 and cta_group::2.
    var ptr_smem = MutPointer[
        UInt32, MutUnsafeUntrackedOrigin, address_space=.shared
    ].unsafe_dangling()
    var a_desc = MMASmemDescriptor.create[0, 0](ptr_smem)
    var b_desc = MMASmemDescriptor.create[0, 0](ptr_smem)
    var tmem_addr = ptr_smem.unsafe_offset(0)[]
    var f8_pair_desc = UMMAInsDescriptor[UMMAKind.KIND_F8F6F4].create[
        DType.float32,
        DType.float8_e4m3fn,
        DType.float8_e4m3fn,
        (UInt32(256), UInt32(128)),
    ]()
    mma[2, b_reuse=UMMABReuse.keep](
        a_desc, b_desc, tmem_addr, f8_pair_desc, UInt32(0)
    )
    mma[2, b_reuse=UMMABReuse.reuse](
        a_desc, b_desc, tmem_addr + UInt32(128), f8_pair_desc, UInt32(0)
    )


def test_sparsity_enum_values() raises:
    assert_equal(SparsityOp.max.value(), UInt32(0))
    assert_equal(SparsityOp.maxabs.value(), UInt32(1))
    assert_equal(SparsityOp.min.value(), UInt32(2))
    assert_equal(SparsityOp.minabs.value(), UInt32(3))
    assert_equal(SparsityDataType.f16.value(), UInt32(0))
    assert_equal(SparsityDataType.u8.value(), UInt32(0))
    assert_equal(SparsityDataType.bf16.value(), UInt32(1))
    assert_equal(SparsityDataType.s8.value(), UInt32(1))
    assert_equal(SparsityDataType.e5m2.value(), UInt32(2))
    assert_equal(SparsityDataType.e4m3.value(), UInt32(3))
    assert_equal(SparsityDataType.e3m2.value(), UInt32(4))
    assert_equal(SparsityDataType.e2m3.value(), UInt32(5))
    assert_equal(
        SparsityDescriptor.create(
            SparsityOp.minabs, SparsityDataType.e2m3
        ).value,
        UInt32(3 | (5 << 2)),
    )
    assert_equal(String(SparsityOp.max), "SparsityOp.max")
    assert_equal(Int(SparsityDataType.e5m2), 2)


def test_sparse_descriptor_v1() raises:
    var idesc = UMMAInsDescriptor[UMMAKind.KIND_MXF4].create[
        DType.float32,
        DType.uint8,
        DType.uint8,
        DType.float8_e4m3fn,
        (UInt32(128), UInt32(128)),
    ]()
    var sparse = idesc.with_sparsity(0)
    assert_equal((sparse.desc >> UInt32(2)) & UInt32(1), UInt32(1))
    assert_equal((sparse.desc >> UInt32(12)) & UInt32(1), UInt32(1))
    var dense = idesc.with_sparsity(0, sparse=False)
    assert_equal((dense.desc >> UInt32(2)) & UInt32(1), UInt32(0))
    assert_equal((dense.desc >> UInt32(12)) & UInt32(1), UInt32(0))


def test_tcgen05_sm107_codegen() raises:
    comptime probe = _tcgen05_sm107_probe[1]
    comptime target = get_gpu_target["sm_107a"]()
    var asm = _compile_code[probe, target=target]().asm
    assert_true(
        "tcgen05.alloc.exclusive.cta_group::1.sync.aligned.shared::cta.b32"
        in asm
    )
    assert_true(
        "tcgen05.dealloc.exclusive.cta_group::1.sync.aligned.b32" in asm
    )
    assert_true("sync_restrict::shared::read::mma::a" in asm)
    assert_true("multicast::cluster::32b" in asm)
    assert_true("tcgen05.ld.spcompress.sync.aligned.32x32b.x4.max" in asm)
    assert_true("tcgen05.ld.red.spcompress.sync.aligned.32x32b.x4.min" in asm)
    assert_true("tcgen05.mma.sp.cta_group::1.kind::f8f6f4" in asm)
    assert_true("tcgen05.mma.sp.cta_group::1.kind::mxf4.block_scale" in asm)
    # ptxas accepts every emitted instruction before the test passes.
    var sass = _to_sass[target](asm)
    assert_true("EXIT" in sass, sass)


def test_tcgen05_mma_b_reuse_codegen() raises:
    comptime probe = _tcgen05_b_reuse_probe[1]
    comptime target = get_gpu_target["sm_107a"]()
    var asm = _compile_code[probe, target=target]().asm
    assert_true(
        "tcgen05.mma.cta_group::1.kind::f8f6f4.collector::b::fill" in asm, asm
    )
    assert_true(
        "tcgen05.mma.cta_group::1.kind::f8f6f4.collector::b::lastuse" in asm,
        asm,
    )
    assert_true("tcgen05.mma.cta_group::1.kind::f8f6f4 [" in asm, asm)
    assert_true(
        "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale"
        ".collector::b::lastuse"
        in asm,
        asm,
    )
    # ptxas accepts every emitted instruction before the test passes.
    var sass = _to_sass[target](asm)
    assert_true("EXIT" in sass, sass)

    comptime pair_probe = _tcgen05_b_reuse_pair_probe[1]
    var pair_asm = _compile_code[pair_probe, target=target]().asm
    assert_true(
        "tcgen05.mma.cta_group::2.kind::f8f6f4.collector::b::fill" in pair_asm,
        pair_asm,
    )
    assert_true(
        "tcgen05.mma.cta_group::2.kind::f8f6f4.collector::b::lastuse"
        in pair_asm,
        pair_asm,
    )
    var pair_sass = _to_sass[target](pair_asm)
    assert_true("EXIT" in pair_sass, pair_sass)


def _ld_red_kernel[
    width: Int, rowop: StaticString, use_abs: Bool, use_nan: Bool
](
    src: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    data_out: MutPointer[Float32, MutUnsafeUntrackedOrigin],
    red_out: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    var ptr_tmem_addr = unsafe_stack_allocation[
        1, UInt32, address_space=.shared, alignment=16
    ]()
    tcgen05_alloc[1](ptr_tmem_addr, UInt32(32))
    barrier()
    var tmem_addr = ptr_tmem_addr[]
    var lane = Int(thread_idx.x)
    var row = src.unsafe_offset(lane * width)
    var st = Array[Float32, width](fill={})
    comptime for n in range(width):
        st[n] = row.unsafe_offset(n)[]
    tcgen05_st[datapaths=32, bits=32, repeat=width, pack=False](tmem_addr, st)
    tcgen05_store_wait()
    var r = tcgen05_ld_red[width, rowop, use_abs=use_abs, use_nan=use_nan](
        tmem_addr
    )
    tcgen05_load_wait()
    comptime for n in range(width):
        data_out.unsafe_offset(lane * width + n)[] = r[0][n]
    red_out.unsafe_offset(lane)[] = r[1]
    tcgen05_release_allocation_lock[1]()
    tcgen05_dealloc[1](tmem_addr, UInt32(32))


def _check_ld_red[
    width: Int, rowop: StaticString, use_abs: Bool, use_nan: Bool
](ctx: DeviceContext) raises:
    comptime lanes = 32
    comptime n = lanes * width
    # Lane 5 holds a NaN in its second column.
    comptime nan_lane = 5
    var src = ctx.enqueue_create_buffer[DType.float32](n)
    var data = ctx.enqueue_create_buffer[DType.float32](n)
    var red = ctx.enqueue_create_buffer[DType.float32](lanes)
    var vals = List[Float32]()
    for i in range(n):
        # Negative and positive values, so the magnitude order differs from
        # the signed order.
        vals.append(Float32((i * 37) % 101 - 50) * 0.25)
    vals[nan_lane * width + 1] = nan[DType.float32]()
    with src.map_to_host() as h:
        for i in range(n):
            h[i] = vals[i]
    comptime kernel = _ld_red_kernel[width, rowop, use_abs, use_nan]
    ctx.enqueue_function[kernel](src, data, red, grid_dim=1, block_dim=lanes)
    ctx.synchronize()
    with data.map_to_host() as h:
        for i in range(n):
            if isnan(vals[i]):
                assert_true(isnan(h[i]))
            else:
                assert_equal(h[i], vals[i])
    with red.map_to_host() as h:
        for lane in range(lanes):
            var has_nan = False
            var want = Float32(0)
            var first = True
            for c in range(width):
                var v = vals[lane * width + c]
                if isnan(v):
                    has_nan = True
                    continue
                if use_abs:
                    v = abs(v)
                if first:
                    want = v
                    first = False
                elif rowop == "max":
                    want = max(want, v)
                else:
                    want = min(want, v)
            if has_nan and use_nan:
                assert_true(isnan(h[lane]), String("lane ", lane))
            else:
                assert_equal(h[lane], want, String("lane ", lane))


def test_tcgen05_ld_red() raises:
    with DeviceContext() as ctx:
        _check_ld_red[2, "min", False, False](ctx)
        _check_ld_red[4, "min", True, True](ctx)
        _check_ld_red[8, "max", True, False](ctx)
        _check_ld_red[16, "max", False, False](ctx)
        _check_ld_red[32, "max", False, True](ctx)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
