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
"""End-to-end correctness tests for `elementwise[...]`.

Routes through `max._plugin.qaic.QAICMaxPlugin.elementwise_fn`, which delegates
to `elementwise_fn`. The upstream `_elementwise_impl` passes the body
straight to the plugin hook, which launches a single no-arg closure that walks
each worker's `npu_work_range` and invokes the body.

Covers four body topologies, since each serializes its captures differently:
a flat closure with explicit `{var ...}` captures, a nested closure (an inner
`RegisterPassable` body captured by an outer one), a named `RegisterPassable`
adapter struct, and a closure capturing static-layout `TileTensor`s.
"""

from max.algorithm import elementwise
from std.testing import TestSuite, assert_almost_equal
from std.utils.index import IndexList
from std.utils.coord import Coord as StdCoord, coord_to_index_list

from layout import Coord, TileTensor, row_major
from std.builtin.dtype import DType

from qaic_max import DeviceContext  # extend DeviceContext


def test_rank_1() raises:
    """Rank-1 dispatch with pointer + scalar captures.

    Exercises the bulk path of the FAM-slot wrapper (with
    `simd_width=1`, the tail loop is unreachable).
    """
    var ctx = DeviceContext.qaic()
    comptime N: Int = 64
    var multiplier: Float32 = 2.0
    var bias: Float32 = 1.0

    var inp_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var inp_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    ctx.enqueue_copy(inp_dev, inp_host)
    ctx.synchronize()

    var inp_ptr = inp_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var out_ptr = out_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def body[
        width: Int, alignment: Int = 1
    ](indices: StdCoord) {var inp_ptr, var out_ptr, var multiplier, var bias}:
        var idx = rebind[IndexList[1]](coord_to_index_list(indices))
        var i = idx[0]
        out_ptr.unsafe_offset(i)[] = (
            inp_ptr.unsafe_offset(i)[] * multiplier + bias
        )

    elementwise[simd_width=1](body, StdCoord(N), ctx)
    ctx.synchronize()

    _ = inp_dev

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        var expected = Float32(i + 1) * multiplier + bias
        assert_almost_equal(out_host[i], expected, atol=1e-4)

    # This list's last use is an async copy; keep it alive past the sync.
    _ = inp_host^


def test_rank_2() raises:
    """Rank-2 dispatch.

    Allocates an H×W row-major buffer, captures `row_width` so the body
    can flatten the rank-2 index, and checks every output element. The
    point of the rank-2 case is the device-side de-linearization in
    `elementwise_fn` — if it produces wrong (row, col)
    for any linear worker index, the manually-flattened write lands in
    the wrong slot and the assert fires.
    """
    var ctx = DeviceContext.qaic()
    comptime H: Int = 8
    comptime W: Int = 16
    comptime N: Int = H * W
    var row_width: Int32 = Int32(W)
    var multiplier: Float32 = 2.0
    var bias: Float32 = 1.0

    var inp_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var inp_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    ctx.enqueue_copy(inp_dev, inp_host)
    ctx.synchronize()

    var inp_ptr = inp_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var out_ptr = out_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    def body[
        width: Int, alignment: Int = 1
    ](indices: StdCoord) {
        var inp_ptr, var out_ptr, var row_width, var multiplier, var bias
    }:
        # Buffer is row-major contiguous; flatten the rank-2 index.
        var idx = rebind[IndexList[2]](coord_to_index_list(indices))
        var i = idx[0] * Int(row_width) + idx[1]
        out_ptr.unsafe_offset(i)[] = (
            inp_ptr.unsafe_offset(i)[] * multiplier + bias
        )

    elementwise[simd_width=1](body, StdCoord(H, W), ctx)
    ctx.synchronize()

    _ = inp_dev

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        var expected = Float32(i + 1) * multiplier + bias
        assert_almost_equal(out_host[i], expected, atol=1e-4)

    # This list's last use is an async copy; keep it alive past the sync.
    _ = inp_host^


def test_tile_tensor_cast() raises:
    """Static `TileTensor` captures: NPU port of `_cast_bf16_to_fp8`.

    The body captures two static-layout `TileTensor`s. Each tile is
    pointer-sized on Hexagon (the layout is comptime), so the host-side
    serializer in `_call_with_index_closure_npu` emits one FAM slot per
    tile, and the device wrapper patches each tile's pointer field from
    its FAM slot before invocation.
    """
    var ctx = DeviceContext.qaic()
    comptime H: Int = 4
    comptime W: Int = 8
    comptime N: Int = H * W

    var in_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float16](N)

    var in_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1) * 0.5
    )
    ctx.enqueue_copy(in_dev, in_host)
    ctx.synchronize()
    # This list's last use is an async copy; keep it alive past the sync.
    _ = in_host^

    var in_tile = TileTensor(in_dev, row_major[H, W]())
    var out_tile = TileTensor(out_dev, row_major[H, W]())

    # Drop the origin parameter so the unified closure can capture by
    # value — same trick the upstream `_cast_bf16_to_fp8` uses.
    var out_tt = out_tile.as_unsafe_any_origin()
    var in_tt = in_tile.as_unsafe_any_origin()

    @__allow_legacy_any_origin_fields
    def cast_fn[
        width: Int, alignment: Int = 1
    ](indices: StdCoord) {var out_tt, var in_tt}:
        var idx = rebind[IndexList[2]](coord_to_index_list(indices))
        var coord = Coord(Int(idx[0]), Int(idx[1]))
        out_tt.store[width=1](
            coord,
            in_tt.load[width=1](coord).cast[out_tt.dtype](),
        )

    elementwise[simd_width=1](cast_fn, StdCoord(H, W), ctx)
    ctx.synchronize()
    _ = in_dev^

    var out_host = List(length=N, fill=Float16(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        var expected = Float32(i + 1) * 0.5
        assert_almost_equal(Float32(out_host[i]), expected, atol=0.01)


def test_nested_capture_rank_1() raises:
    """Nested `RegisterPassable` closure capture.

    The refactored `foreach` builds a `RegisterPassable` wrapper that captures
    the user body (itself a `RegisterPassable` closure) plus the output pointer
    and strides, then forwards to `elementwise[]`. This test isolates that
    pattern: an inner pure-compute closure captured by an outer store closure,
    both `RegisterPassable`. Pass criterion is that the NPU elementwise launch
    accepts the outer closure without tripping MOCO-3654.
    """
    var ctx = DeviceContext.qaic()
    comptime N: Int = 64
    var multiplier: Float32 = 2.0
    var bias: Float32 = 1.0

    var inp_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var inp_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    ctx.enqueue_copy(inp_dev, inp_host)
    ctx.synchronize()

    var inp_ptr = inp_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()
    var out_ptr = out_dev.unsafe_ptr().unsafe_origin_cast[
        MutUnsafeUntrackedOrigin
    ]()

    # Inner: pure compute, returns a SIMD value. Mirrors the user-body
    # shape that the refactored `foreach` accepts.
    def inner[
        width: Int, alignment: Int = 1
    ](indices: IndexList[1]) {var inp_ptr, var multiplier, var bias} -> SIMD[
        DType.float32, width
    ]:
        return inp_ptr.unsafe_offset(indices[0])[] * multiplier + bias

    # Outer: capture-all `{var}`. The migration doc's _stencil_impl_gpu
    # precedent uses this form for kernels that reference RegisterPassable
    # closures from the enclosing scope.
    def outer[width: Int, alignment: Int = 1](indices: StdCoord) {var}:
        var idx = rebind[IndexList[1]](coord_to_index_list(indices))
        var v = inner[width, alignment](idx)
        out_ptr.unsafe_offset(idx[0])[] = v[0]

    elementwise[simd_width=1](outer, StdCoord(N), ctx)
    ctx.synchronize()

    _ = inp_dev

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()

    for i in range(N):
        var expected = Float32(i + 1) * multiplier + bias
        assert_almost_equal(out_host[i], expected, atol=1e-4)

    # This list's last use is an async copy; keep it alive past the sync.
    _ = inp_host^


# Named elementwise adapter whose captures are its OWN fields (no field-0
# captures sub-struct), mirroring the graph compiler's `_ElementwiseFusionAdapter`
# topology. `out_ptr` is past field 0, so a field-0-only capture walk would leave
# it unpatched on device; the whole-struct view selected by
# `_npu_is_closure_with_captures_substruct` patches both pointers.
@fieldwise_init
struct _ScaleAdapter(
    ImplicitlyCopyable,
    RegisterPassable,
    def[width: Int, alignment: Int = 1](StdCoord) -> None,
):
    @__allow_legacy_any_origin_fields
    var in_ptr: Pointer[Float32, MutUnsafeAnyOrigin]
    var multiplier: Float32

    @__allow_legacy_any_origin_fields
    var out_ptr: Pointer[Float32, MutUnsafeAnyOrigin]

    @inline(.always)
    def __call__[width: Int, alignment: Int = 1](self, indices: StdCoord):
        var idx = rebind[IndexList[1]](coord_to_index_list(indices))
        self.out_ptr.unsafe_offset(idx[0])[] = (
            self.in_ptr.unsafe_offset(idx[0])[] * self.multiplier
        )


def test_named_adapter_captures() raises:
    """Named adapter: captures are the struct's own fields (whole-struct view).

    A compiler-synthesized closure (`def {var ...}`) nests its captures in a
    field-0 sub-struct; a named `@fieldwise_init` RegisterPassable adapter that
    conforms to the elementwise body trait stores its captures as its OWN
    fields (no sub-struct). The NPU host->device capture walkers
    (serialize / count / fill / patch) must select the matching "captures" view
    for each, and `_npu_is_closure_with_captures_substruct` is that
    discriminator.

    Here `out_ptr` is field 2; treating only field 0 as the captures leaves it
    unpatched and the device store hits a null pointer (QS_ERROR). The
    discriminator routes the whole adapter struct through serialize / count /
    fill / patch, so both pointer fields arrive on device. The closure side of
    the discriminator is covered by `test_rank_1` above.
    """
    var ctx = DeviceContext.qaic()
    comptime N: Int = 64
    var multiplier: Float32 = 3.0

    var inp_dev = ctx.enqueue_create_buffer[.float32](N)
    var out_dev = ctx.enqueue_create_buffer[.float32](N)

    var inp_host = List(
        length=N, fill_with=lambda (i: Int) -> Float32: Float32(i + 1)
    )
    ctx.enqueue_copy(inp_dev, inp_host)
    ctx.synchronize()

    var adapter = _ScaleAdapter(
        inp_dev.unsafe_ptr()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .as_unsafe_any_origin(),
        multiplier,
        out_dev.unsafe_ptr()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
        .as_unsafe_any_origin(),
    )
    elementwise[simd_width=1](adapter, StdCoord(N), ctx)
    ctx.synchronize()

    _ = inp_dev

    var out_host = List(length=N, fill=Float32(0))
    ctx.enqueue_copy(out_host, out_dev)
    ctx.synchronize()
    for i in range(N):
        assert_almost_equal(out_host[i], Float32(i + 1) * multiplier, atol=1e-4)

    # This list's last use is an async copy; keep it alive past the sync.
    _ = inp_host^


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
