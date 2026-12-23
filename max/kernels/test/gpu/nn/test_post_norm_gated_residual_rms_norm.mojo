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
"""Checks `nn.post_norm_gated_residual_rms_norm` bit for bit against the
unfused ops.

The reference runs the rowwise kernels the graph runs, and elementwise
kernels written as the graph fuses them: the rowwise `row_mean_of_squares`
that its norms sum with, elementwise kernels for the shared-expert join and
for a gate with no norm after it, and `rms_norm_residual_add` for a gate
followed by the next norm, with the gate's two products as its input and
residual. Row counts straddle the SM count, where the norms' block size
changes, and pass twice the SM count, where a CTA takes several rows. The
kernel's predecessor releases it at entry and writes its row operands late,
so a read before the kernel's PDL wait shows as a mismatch. The graph
compiler's own fusion of the unfused ops is not checked here; the model's
logit comparison checks it.
"""

from std.math import exp, log1p, rsqrt, sqrt
from std.memory import bitcast
from std.random import randn, seed
from std.sys import align_of, is_nvidia_gpu, size_of
from std.sys.intrinsics import llvm_intrinsic
from std.testing import assert_equal, assert_raises
from std.utils.numerics import nan

from builtin_kernels.post_norm_gated_residual_rms_norm import (
    PostNormGatedResidual,
    PostNormGatedResidualRMSNorm,
    SharedPostNormGatedResidual,
    SharedPostNormGatedResidualRMSNorm,
)
from builtin_kernels.rowwise_normalization import (
    rms_norm_residual_add,
    row_mean_of_squares,
)
from extensibility import Input, Output, TileTensorable
from layout import (
    ComptimeInt,
    Coord,
    Idx,
    RowMajorLayout,
    TensorLayout,
    TileTensor,
    row_major,
)
from max.gpu import global_idx
from max.gpu.host import DeviceBuffer, DeviceContext, HostBuffer
from max.gpu.primitives.grid_controls import launch_dependent_grids
from nn.activations import relu, sigmoid
from nn.post_norm_gated_residual_rms_norm import (
    hidden,
    In,
    Out,
    post_norm_gated_residual_rms_norm,
)

comptime epsilon = Float32(1e-12)
comptime vector_width = 4
comptime threads = 256
comptime V = SIMD[DType.float32, vector_width]
comptime stream_sentinel = bitcast[DType.float32](UInt32(0x7FC05E57))
"""A NaN whose payload no arithmetic writes, so a skipped element shows even
in a row whose output is NaN."""
comptime normed_sentinel = bitcast[DType.bfloat16](UInt16(0x7FC5))
"""`stream_sentinel`'s counterpart for the bf16 output."""
comptime zero_row = 1
"""A row whose branch, shared output and residual are all zero."""
comptime nan_row = 4
"""A row with a NaN in its branch, which must stay in that row."""


@fieldwise_init
struct Operand[dtype_: DType, LT: TensorLayout](
    ImplicitlyCopyable, Input, Output, RegisterPassable, TileTensorable
):
    """A device buffer as a registration's tensor argument, in either role."""

    comptime dtype: DType = Self.dtype_
    comptime rank: Int = Self.LT.rank
    comptime __shape_types = Self.LT.__shape_types
    comptime _shape_types = Self.LT._shape_types
    comptime LayoutType: TensorLayout = Self.LT
    comptime alignment: Int = 16
    comptime mut: Bool = True

    var tile: TileTensor[Self.dtype_, Self.LT, MutUnsafeUntrackedOrigin]

    def shape(self) -> Coord[*Self._shape_types]:
        return self.tile.layout.shape_coord()

    def layout(self) -> Self.LayoutType:
        return self.tile.layout

    def _to_tile_tensor(
        self,
    ) -> TileTensor[
        Self.dtype,
        LayoutType=Self.LayoutType,
        origin=MutUnsafeUntrackedOrigin,
        Engine=Self.Engine,
    ]:
        # The same type, spelled through the trait's aliases.
        return rebind[
            TileTensor[
                Self.dtype,
                LayoutType=Self.LayoutType,
                origin=MutUnsafeUntrackedOrigin,
                Engine=Self.Engine,
            ]
        ](self.tile)


def _in[T: DType](b: DeviceBuffer[T]) -> In[T]:
    return b.unsafe_ptr().unsafe_origin_cast[ImmUnsafeUntrackedOrigin]()


def _out[T: DType](mut b: DeviceBuffer[T]) -> Out[T]:
    return b.unsafe_ptr().unsafe_origin_cast[MutUnsafeUntrackedOrigin]()


def _random[
    dtype: DType
](
    ctx: DeviceContext, n: Int, mean: Float64, std: Float64
) raises -> DeviceBuffer[dtype]:
    var host = ctx.enqueue_create_host_buffer[dtype](n)
    ctx.synchronize()
    randn[dtype](host.as_span(), mean, std)
    var dev = ctx.enqueue_create_buffer[dtype](n)
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev


def _gate_logits(ctx: DeviceContext) raises -> DeviceBuffer[DType.float32]:
    var host = ctx.enqueue_create_host_buffer[DType.float32](hidden)
    ctx.synchronize()
    randn[DType.float32](host.as_span(), 0, 3)
    # Past about 17 the float32 sigmoid rounds to 1, the case the residual
    # weight's form exists for, and the checkpoint's logits reach 17.83. Past
    # about -17 the residual weight rounds to 1. A sweep crosses both.
    var planted: List[Float32] = [17.83, 18.0, 30.0, -18.0, -30.0, 0.0]
    for i in range(len(planted)):
        host[i] = planted[i]
    for k in range(128):
        host[64 * k + 32] = Float32(-40.0 + 80.0 * Float64(k) / 127.0)
    var dev = ctx.enqueue_create_buffer[DType.float32](hidden)
    ctx.enqueue_copy(dev, host)
    ctx.synchronize()
    return dev


def _set_row[
    dtype: DType
](
    ctx: DeviceContext, buf: DeviceBuffer[dtype], row: Int, value: Scalar[dtype]
) raises:
    ctx.enqueue_memset(
        buf.create_sub_buffer[dtype](row * hidden, hidden), value
    )


def _set_one[
    dtype: DType
](
    ctx: DeviceContext, buf: DeviceBuffer[dtype], i: Int, value: Scalar[dtype]
) raises:
    ctx.enqueue_memset(buf.create_sub_buffer[dtype](i, 1), value)


def _mean_sq[
    dtype: DType
](
    ctx: DeviceContext,
    x: DeviceBuffer[dtype],
    mut ms: DeviceBuffer[DType.float32],
    rows: Int,
) raises:
    var shape = (rows, hidden)
    var x_t = TileTensor(x, row_major(Coord(shape)))
    var ms_t = TileTensor(ms, row_major(Coord((rows, 1))))

    @inline(.always)
    def input_fn[
        width: Int, alignment: Int
    ](coords: Coord) {var x_t} -> SIMD[dtype, width]:
        return x_t.load[width=width, alignment=alignment * align_of[dtype]()](
            coords
        )

    @inline(.always)
    def output_fn[
        width: SIMDLength
    ](coords: Coord, val: SIMD[DType.float32, width]) {var ms_t} -> None:
        ms_t.store((Int(coords[0]), 0), val)

    row_mean_of_squares[dtype, DType.float32, 2](
        input_fn, output_fn, Coord(shape), ctx
    )


@always_inline
def _first() -> Int:
    """This thread's first element."""
    return global_idx.x * vector_width


@always_inline
def _normalize[
    dtype: DType
](
    x: ImmPointer[Scalar[dtype], _],
    ms: ImmPointer[Float32, _],
    weight: ImmPointer[Float32, _],
    i: Int,
    eps: Float32,
) -> V:
    return (
        x.unsafe_load[width=vector_width](i).cast[DType.float32]()
        * V(rsqrt(ms.unsafe_offset(i // hidden)[] + eps))
        * weight.unsafe_load[width=vector_width](i % hidden)
    )


def _join_kernel(
    routed: In[DType.float32],
    shared: In[DType.bfloat16],
    ms: In[DType.float32],
    weight: In[DType.float32],
    dst: Out[DType.bfloat16],
    eps: Float32,
):
    var i = _first()
    dst.unsafe_store(
        i,
        routed.unsafe_load[width=vector_width](i).cast[DType.bfloat16]()
        + _normalize(shared, ms, weight, i, eps).cast[DType.bfloat16](),
    )


def _gate_kernel(
    branch: In[DType.bfloat16],
    residual: In[DType.float32],
    ms: In[DType.float32],
    weight: In[DType.float32],
    gate: In[DType.float32],
    dst: Out[DType.float32],
    eps: Float32,
):
    var i = _first()
    var n = _normalize(branch, ms, weight, i, eps)
    var w = gate.unsafe_load[width=vector_width](i % hidden)
    var s = sigmoid(w)
    var softplus = relu(w) + log1p(exp(-abs(w)))
    var g = sqrt(1.0 + s) * exp(-0.5 * softplus)
    dst.unsafe_store(i, s * n + g * residual.unsafe_load[width=vector_width](i))


def _slow_producer(
    branch: In[DType.bfloat16],
    branch_dst: Out[DType.bfloat16],
    routed: In[DType.float32],
    routed_dst: Out[DType.float32],
    shared: In[DType.bfloat16],
    shared_dst: Out[DType.bfloat16],
    residual: In[DType.float32],
    residual_dst: Out[DType.float32],
):
    """Releases its dependent at entry, then copies the row operands into
    zeroed buffers after a delay, so a dependent that reads them before its
    PDL wait reads zeros."""
    launch_dependent_grids()
    comptime if is_nvidia_gpu():
        for _ in range(20):
            llvm_intrinsic["llvm.nvvm.nanosleep", NoneType](Int32(50_000))
    var i = _first()
    branch_dst.unsafe_store(i, branch.unsafe_load[width=vector_width](i))
    routed_dst.unsafe_store(i, routed.unsafe_load[width=vector_width](i))
    shared_dst.unsafe_store(i, shared.unsafe_load[width=vector_width](i))
    residual_dst.unsafe_store(i, residual.unsafe_load[width=vector_width](i))


def _copy_to_host[
    dtype: DType
](ctx: DeviceContext, buf: DeviceBuffer[dtype], n: Int) raises -> HostBuffer[
    dtype
]:
    var host = ctx.enqueue_create_host_buffer[dtype](n)
    ctx.enqueue_copy(host, buf.create_sub_buffer[dtype](0, n))
    ctx.synchronize()
    return host


def _assert_same_bits[
    dtype: DType
](
    ctx: DeviceContext,
    got: DeviceBuffer[dtype],
    want: DeviceBuffer[dtype],
    n: Int,
    what: StaticString,
) raises:
    var g = _copy_to_host(ctx, got, n)
    var w = _copy_to_host(ctx, want, n)
    comptime bytes = size_of[dtype]()
    var gb = g.unsafe_ptr().unsafe_bitcast[UInt8]()
    var wb = w.unsafe_ptr().unsafe_bitcast[UInt8]()
    var mismatches = 0
    for i in range(n):
        for b in range(bytes):
            if (
                gb.unsafe_offset(i * bytes + b)[]
                != wb.unsafe_offset(i * bytes + b)[]
            ):
                if mismatches == 0:
                    print(
                        "  first",
                        what,
                        "mismatch at row",
                        i // hidden,
                        "channel",
                        i % hidden,
                        "got",
                        g[i],
                        "want",
                        w[i],
                    )
                mismatches += 1
                break
    assert_equal(mismatches, 0, String(what, " differs from the unfused ops"))


def _assert_untouched[
    dtype: DType
](
    ctx: DeviceContext,
    buf: DeviceBuffer[dtype],
    start: Int,
    n: Int,
    sentinel: Scalar[dtype],
    what: StaticString,
) raises:
    var h = _copy_to_host(ctx, buf, start + n)
    var written = 0
    for i in range(start, start + n):
        if h[i].to_bits() != sentinel.to_bits():
            written += 1
    assert_equal(written, 0, String(what, " was written"))


struct Inputs:
    var branch: DeviceBuffer[DType.bfloat16]
    var routed: DeviceBuffer[DType.float32]
    var shared: DeviceBuffer[DType.bfloat16]
    var residual: DeviceBuffer[DType.float32]
    var shared_weight: DeviceBuffer[DType.float32]
    var post_weight: DeviceBuffer[DType.float32]
    var gate: DeviceBuffer[DType.float32]
    var next_weight: DeviceBuffer[DType.float32]

    def __init__(out self, ctx: DeviceContext, rows: Int) raises:
        seed(7)
        var n = rows * hidden
        self.branch = _random[DType.bfloat16](ctx, n, 0, 3)
        self.routed = _random[DType.float32](ctx, n, 0, 2)
        self.shared = _random[DType.bfloat16](ctx, n, 0, 0.5)
        self.residual = _random[DType.float32](ctx, n, 0, 10)
        self.shared_weight = _random[DType.float32](ctx, hidden, 1, 0.3)
        self.post_weight = _random[DType.float32](ctx, hidden, 1, 0.3)
        self.gate = _gate_logits(ctx)
        self.next_weight = _random[DType.float32](ctx, hidden, 1, 0.3)
        _set_row(ctx, self.branch, zero_row, 0)
        _set_row(ctx, self.routed, zero_row, 0)
        _set_row(ctx, self.shared, zero_row, 0)
        _set_row(ctx, self.residual, zero_row, 0)
        var i = nan_row * hidden + 4097
        _set_one(ctx, self.branch, i, nan[DType.bfloat16]())
        _set_one(ctx, self.routed, i, nan[DType.float32]())
        ctx.synchronize()


def _gate_and_norm(
    ctx: DeviceContext,
    x: Inputs,
    joined: DeviceBuffer[DType.bfloat16],
    ms: DeviceBuffer[DType.float32],
    mut stream: DeviceBuffer[DType.float32],
    mut normed: DeviceBuffer[DType.bfloat16],
    rows: Int,
) raises:
    """Runs the gate and the next norm in one `rms_norm_residual_add`, as the
    graph fuses them."""
    comptime bf16 = DType.bfloat16
    comptime f32 = DType.float32
    var shape = row_major(rows, Idx[hidden])
    var branch = TileTensor(joined, shape)
    var residual = TileTensor(x.residual, shape)
    var stream_t = TileTensor(stream, shape)
    var normed_t = TileTensor(normed, shape)
    var gamma = TileTensor(x.next_weight, row_major[hidden]()).as_imm()
    var mean_sq = _in(ms)
    var weight = _in(x.post_weight)
    var gate = _in(x.gate)

    @inline(.always)
    def branch_fn[
        width: Int, alignment: Int
    ](c: Coord) {var branch, var mean_sq, var weight, var gate} -> SIMD[
        f32, width
    ]:
        var col = Int(c[1])
        var inv = rsqrt(mean_sq.unsafe_offset(Int(c[0]))[] + epsilon)
        var n = (
            branch.load[width=width, alignment=alignment * align_of[bf16]()](
                c
            ).cast[f32]()
            * SIMD[f32, width](inv)
            * weight.unsafe_load[width=width](col)
        )
        return sigmoid(gate.unsafe_load[width=width](col)) * n

    @inline(.always)
    def residual_fn[
        width: Int, alignment: Int
    ](c: Coord) {var residual, var gate} -> SIMD[f32, width]:
        var w = gate.unsafe_load[width=width](Int(c[1]))
        var softplus = relu(w) + log1p(exp(-abs(w)))
        var g = sqrt(1.0 + sigmoid(w)) * exp(-0.5 * softplus)
        return g * residual.load[
            width=width, alignment=alignment * align_of[f32]()
        ](c)

    @inline(.always)
    def normed_fn[
        width: SIMDLength, alignment: Int
    ](c: Coord, v: SIMD[f32, width]) {var normed_t}:
        normed_t.store(c, v.cast[bf16]())

    @inline(.always)
    def stream_fn[
        width: SIMDLength, alignment: Int
    ](c: Coord, v: SIMD[f32, width]) {var stream_t}:
        stream_t.store(c, v)

    rms_norm_residual_add[
        f32, 2, epsilon=epsilon, weight_offset=0.0, multiply_before_cast=False
    ](
        branch_fn,
        residual_fn,
        normed_fn,
        stream_fn,
        Coord(rows, Idx[hidden]),
        ComptimeInt[hidden](),
        gamma,
        ctx,
    )


def _check[
    has_shared: Bool, has_next: Bool
](ctx: DeviceContext, x: Inputs, rows: Int) raises:
    print("== shared", has_shared, "next", has_next, "rows", rows)
    comptime bf16 = DType.bfloat16
    comptime f32 = DType.float32
    var n = rows * hidden
    var grid = n // (vector_width * threads)
    var ms = ctx.enqueue_create_buffer[f32](rows)
    var joined = ctx.enqueue_create_buffer[bf16](n)
    var want_stream = ctx.enqueue_create_buffer[f32](n)
    var want_normed = ctx.enqueue_create_buffer[bf16](n)

    comptime if has_shared:
        _mean_sq(ctx, x.shared, ms, rows)
        ctx.enqueue_function[_join_kernel](
            _in(x.routed),
            _in(x.shared),
            _in(ms),
            _in(x.shared_weight),
            _out(joined),
            epsilon,
            grid_dim=grid,
            block_dim=threads,
        )
    else:
        ctx.enqueue_copy(joined, x.branch.create_sub_buffer[bf16](0, n))
    _mean_sq(ctx, joined, ms, rows)
    comptime if has_next:
        _gate_and_norm(ctx, x, joined, ms, want_stream, want_normed, rows)
    else:
        ctx.enqueue_function[_gate_kernel](
            _in(joined),
            _in(x.residual),
            _in(ms),
            _in(x.post_weight),
            _in(x.gate),
            _out(want_stream),
            epsilon,
            grid_dim=grid,
            block_dim=threads,
        )

    # One row past the outputs is a guard band.
    var stream = ctx.enqueue_create_buffer[f32](n + hidden)
    var normed = ctx.enqueue_create_buffer[bf16](n + hidden)
    ctx.enqueue_memset(stream, stream_sentinel)
    ctx.enqueue_memset(normed, normed_sentinel)
    # The fused kernel's predecessor publishes its row operands late.
    var branch = ctx.enqueue_create_buffer[bf16](n)
    var routed = ctx.enqueue_create_buffer[f32](n)
    var shared = ctx.enqueue_create_buffer[bf16](n)
    var residual = ctx.enqueue_create_buffer[f32](n)
    ctx.enqueue_memset(branch, 0)
    ctx.enqueue_memset(routed, 0)
    ctx.enqueue_memset(shared, 0)
    ctx.enqueue_memset(residual, 0)
    ctx.enqueue_function[_slow_producer](
        _in(x.branch),
        _out(branch),
        _in(x.routed),
        _out(routed),
        _in(x.shared),
        _out(shared),
        _in(x.residual),
        _out(residual),
        grid_dim=grid,
        block_dim=threads,
    )
    comptime if has_shared:
        post_norm_gated_residual_rms_norm[f32, has_shared, has_next](
            routed.unsafe_ptr(),
            shared.unsafe_ptr(),
            residual.unsafe_ptr(),
            x.shared_weight.unsafe_ptr(),
            x.post_weight.unsafe_ptr(),
            x.gate.unsafe_ptr(),
            x.next_weight.unsafe_ptr(),
            stream.unsafe_ptr(),
            normed.unsafe_ptr(),
            rows,
            epsilon,
            ctx,
        )
    else:
        post_norm_gated_residual_rms_norm[bf16, has_shared, has_next](
            branch.unsafe_ptr(),
            shared.unsafe_ptr(),
            residual.unsafe_ptr(),
            x.shared_weight.unsafe_ptr(),
            x.post_weight.unsafe_ptr(),
            x.gate.unsafe_ptr(),
            x.next_weight.unsafe_ptr(),
            stream.unsafe_ptr(),
            normed.unsafe_ptr(),
            rows,
            epsilon,
            ctx,
        )
    _assert_same_bits(ctx, stream, want_stream, n, "stream")
    _assert_untouched(ctx, stream, n, hidden, stream_sentinel, "stream guard")
    comptime if has_next:
        _assert_same_bits(ctx, normed, want_normed, n, "normed")
        _assert_untouched(
            ctx, normed, n, hidden, normed_sentinel, "normed guard"
        )
    else:
        # The ops without a next norm pass the stream as `normed`.
        _assert_untouched(ctx, normed, 0, n + hidden, normed_sentinel, "normed")
    _check_registration[has_shared, has_next](ctx, x, stream, normed, rows)


def _untracked[T: DType](b: DeviceBuffer[T]) -> Out[T]:
    return (
        b.unsafe_ptr()
        .unsafe_mut_cast[True]()
        .unsafe_origin_cast[MutUnsafeUntrackedOrigin]()
    )


def _rows[
    dtype: DType
](b: DeviceBuffer[dtype], rows: Int) -> Operand[
    dtype, RowMajorLayout[Int, ComptimeInt[hidden]]
]:
    return {TileTensor(_untracked(b), row_major(rows, Idx[hidden]))}


def _weight(
    b: DeviceBuffer[DType.float32],
) -> Operand[DType.float32, RowMajorLayout[ComptimeInt[hidden]]]:
    return {TileTensor(_untracked(b), row_major[hidden]())}


def _execute_registered[
    has_shared: Bool, has_next: Bool
](
    ctx: DeviceContext,
    x: Inputs,
    stream: DeviceBuffer[DType.float32],
    normed: DeviceBuffer[DType.bfloat16],
    rows: Int,
) raises:
    comptime if has_shared and has_next:
        SharedPostNormGatedResidualRMSNorm.execute(
            _rows(stream, rows),
            _rows(normed, rows),
            _rows(x.routed, rows),
            _rows(x.shared, rows),
            _rows(x.residual, rows),
            _weight(x.shared_weight),
            _weight(x.post_weight),
            _weight(x.gate),
            _weight(x.next_weight),
            epsilon,
            ctx,
        )
    elif has_shared:
        SharedPostNormGatedResidual.execute(
            _rows(stream, rows),
            _rows(x.routed, rows),
            _rows(x.shared, rows),
            _rows(x.residual, rows),
            _weight(x.shared_weight),
            _weight(x.post_weight),
            _weight(x.gate),
            epsilon,
            ctx,
        )
    elif has_next:
        PostNormGatedResidualRMSNorm.execute(
            _rows(stream, rows),
            _rows(normed, rows),
            _rows(x.branch, rows),
            _rows(x.residual, rows),
            _weight(x.post_weight),
            _weight(x.gate),
            _weight(x.next_weight),
            epsilon,
            ctx,
        )
    else:
        PostNormGatedResidual.execute(
            _rows(stream, rows),
            _rows(x.branch, rows),
            _rows(x.residual, rows),
            _weight(x.post_weight),
            _weight(x.gate),
            epsilon,
            ctx,
        )


def _check_registration[
    has_shared: Bool, has_next: Bool
](
    ctx: DeviceContext,
    x: Inputs,
    want_stream: DeviceBuffer[DType.float32],
    want_normed: DeviceBuffer[DType.bfloat16],
    rows: Int,
) raises:
    """Checks the registered op the graph calls against the host function's
    outputs, since each registration wires the operands itself."""
    var n = rows * hidden
    var stream = ctx.enqueue_create_buffer[DType.float32](n)
    var normed = ctx.enqueue_create_buffer[DType.bfloat16](n)
    ctx.enqueue_memset(stream, stream_sentinel)
    ctx.enqueue_memset(normed, normed_sentinel)
    _execute_registered[has_shared, has_next](ctx, x, stream, normed, rows)
    _assert_same_bits(ctx, stream, want_stream, n, "registered stream")
    comptime if has_next:
        _assert_same_bits(ctx, normed, want_normed, n, "registered normed")


def _check_no_rows[
    has_shared: Bool, has_next: Bool
](ctx: DeviceContext, x: Inputs) raises:
    """Checks that a registered op given no rows writes nothing."""
    print("== shared", has_shared, "next", has_next, "no rows")
    var stream = ctx.enqueue_create_buffer[DType.float32](hidden)
    var normed = ctx.enqueue_create_buffer[DType.bfloat16](hidden)
    ctx.enqueue_memset(stream, stream_sentinel)
    ctx.enqueue_memset(normed, normed_sentinel)
    _execute_registered[has_shared, has_next](ctx, x, stream, normed, 0)
    _assert_untouched(ctx, stream, 0, hidden, stream_sentinel, "empty stream")
    _assert_untouched(ctx, normed, 0, hidden, normed_sentinel, "empty normed")


def _check_row_counts(ctx: DeviceContext, x: Inputs) raises:
    """Checks that each registration raises, before it launches, when its row
    operands differ in row count."""
    print("== row counts")
    comptime bf16 = DType.bfloat16
    comptime f32 = DType.float32
    var stream = ctx.enqueue_create_buffer[f32](2 * hidden)
    var normed = ctx.enqueue_create_buffer[bf16](2 * hidden)
    comptime differ = "rows in every operand"

    with assert_raises(contains=differ):
        PostNormGatedResidualRMSNorm.execute(
            _rows(stream, 2),
            _rows(normed, 2),
            _rows(x.branch, 2),
            _rows(x.residual, 1),
            _weight(x.post_weight),
            _weight(x.gate),
            _weight(x.next_weight),
            epsilon,
            ctx,
        )
    with assert_raises(contains=differ):
        PostNormGatedResidualRMSNorm.execute(
            _rows(stream, 2),
            _rows(normed, 1),
            _rows(x.branch, 2),
            _rows(x.residual, 2),
            _weight(x.post_weight),
            _weight(x.gate),
            _weight(x.next_weight),
            epsilon,
            ctx,
        )
    with assert_raises(contains=differ):
        PostNormGatedResidual.execute(
            _rows(stream, 1),
            _rows(x.branch, 2),
            _rows(x.residual, 2),
            _weight(x.post_weight),
            _weight(x.gate),
            epsilon,
            ctx,
        )
    with assert_raises(contains=differ):
        SharedPostNormGatedResidualRMSNorm.execute(
            _rows(stream, 2),
            _rows(normed, 2),
            _rows(x.routed, 2),
            _rows(x.shared, 1),
            _rows(x.residual, 2),
            _weight(x.shared_weight),
            _weight(x.post_weight),
            _weight(x.gate),
            _weight(x.next_weight),
            epsilon,
            ctx,
        )
    with assert_raises(contains=differ):
        SharedPostNormGatedResidual.execute(
            _rows(stream, 2),
            _rows(x.routed, 2),
            _rows(x.shared, 2),
            _rows(x.residual, 1),
            _weight(x.shared_weight),
            _weight(x.post_weight),
            _weight(x.gate),
            epsilon,
            ctx,
        )
    ctx.synchronize()


def main() raises:
    with DeviceContext() as ctx:
        var sm = ctx.default_device_info.sm_count
        var rows: List[Int] = [1, 2, 7, 64, sm - 1, sm, sm + 1, 2 * sm + 5]
        var x = Inputs(ctx, rows[len(rows) - 1])
        for r in rows:
            _check[False, True](ctx, x, r)
            _check[True, True](ctx, x, r)
            _check[False, False](ctx, x, r)
            _check[True, False](ctx, x, r)
        _check_no_rows[False, True](ctx, x)
        _check_no_rows[True, True](ctx, x)
        _check_no_rows[False, False](ctx, x)
        _check_no_rows[True, False](ctx, x)
        _check_row_counts(ctx, x)
