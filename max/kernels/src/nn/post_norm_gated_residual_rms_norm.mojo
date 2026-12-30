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
"""A post-normed branch joins a gated float32 residual stream in one launch.

Ergo joins each branch to its float32 residual stream as

    b      = bf16(routed) + bf16(rms_norm(shared) * shared_weight)  # MoE
    b      = branch                                                 # else
    n      = b * rsqrt(mean(b^2) + eps) * post_weight               # fp32
    s      = sigmoid(gate)
    stream = s * n + sqrt(1 + s) * exp(-softplus(gate) / 2) * residual
    normed = bf16(stream * rsqrt(mean(stream^2) + eps) * next_weight)

where `next_weight` is the next norm's weight. A CTA takes one row at a time.
Unlike `gated_residual_rms_norm`, which joins Muse Spark's bfloat16 stream,
the post-norm here carries a weight, the gate has no temperature or floor,
and the stream is float32 in and out.

The outputs match the unfused ops bit for bit. Part of that holds by
construction: the block size changes at the SM count as in `rms_norm`'s
rowwise block tier, channels map to threads in that tier's tiles (8 for a
bf16 row, 4 for the float32 stream), and each norm sums lane-wise, then
across lanes, then with `block.sum`. The bf16 sums are also exact under any
contraction, because the square of a bf16 value is exact in float32. The
rest copies what the compilers emit for the unfused graph today, so it holds
only while they emit it: the graph compiler sums the post-norm over the
branch's bf16 values and fuses the gate into the next norm's
`rms_norm_residual_add`, whose unrolled sum starts with
`fma(h0, h0, h1 * h1)`, and the mix contracts to `fma(s, n, g * residual)`.
The kernel test runs `rms_norm_residual_add` itself, so it fails if either
contraction changes. Only a comparison of the model's logits checks the
graph compiler's fusion.
"""

from std.math import exp, fma, log1p, min, rsqrt, sqrt
from std.memory import stack_allocation
from std.utils import StaticTuple

from max.gpu import (
    MAX_THREADS_PER_BLOCK_METADATA,
    block_idx,
    grid_dim,
    thread_idx,
)
from max.gpu.host import DeviceContext
from max.gpu.primitives import block
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_attributes,
    wait_on_dependent_grids,
)
from max.gpu.sync import barrier

from nn.activations import relu, sigmoid

comptime hidden = 8192
"""Ergo's hidden size, the only width the kernel takes."""
comptime _wide = 8
"""Channels per tile of a bf16 row's sum: `rms_norm` picks 8 for bf16."""
comptime _narrow = 4
"""Channels per tile of the float32 stream's sum."""
comptime _ctas_per_sm = 2
"""Resident 256-thread CTAs per SM, so `2 * sm_count` CTAs run in one wave.
The launch hint caps a thread at 128 registers to allow it, and the MoE
variants spill some registers; this was faster than one CTA per SM."""

comptime In[T: DType] = Pointer[Scalar[T], ImmUnsafeUntrackedOrigin]
comptime Out[T: DType] = Pointer[Scalar[T], MutUnsafeUntrackedOrigin]
comptime _Row = SIMD[DType.bfloat16, _wide]
comptime _Wide = SIMD[DType.float32, _wide]
comptime _Stream = SIMD[DType.float32, _narrow]


@always_inline
def _threads_for(rows: Int, sm_count: Int) -> Int:
    """Picks the block size of `rms_norm`'s rowwise block tier for 8192-wide
    rows.

    Args:
        rows: The number of rows.
        sm_count: The device's SM count.

    Returns:
        1024 under SM-count rows, else 256.
    """
    return 1024 if rows < sm_count else 256


@always_inline
def _gate_coefficients(w: _Stream) -> Tuple[_Stream, _Stream]:
    """Computes the branch and residual weights of the gate, as the graph
    computes them.

    Args:
        w: The gate logits.

    Returns:
        `sigmoid(w)` and `sqrt(1 + sigmoid(w)) * exp(-softplus(w) / 2)`.
    """
    var s = sigmoid(w)
    var softplus = relu(w) + log1p(exp(-abs(w)))
    return s, sqrt(1.0 + s) * exp(-0.5 * softplus)


@always_inline
def _mix(s: _Stream, n: _Stream, g: _Stream, residual: _Stream) -> _Stream:
    """Computes the new stream, contracted as the compiler contracts the
    graph's mix.

    Args:
        s: The branch weight.
        n: The normed branch.
        g: The residual weight.
        residual: The residual stream.

    Returns:
        `s * n + g * residual`, as `fma(s, n, g * residual)`.
    """
    return fma(s, n, g * residual)


@always_inline
def _inv_rms[threads: Int](partial: Float32, eps: Float32) -> Float32:
    """Combines each thread's partial sum of squares into the row's inverse
    RMS, as `rms_norm`'s block tier combines them.

    Parameters:
        threads: The block size.

    Args:
        partial: This thread's sum of squares.
        eps: The norm's epsilon.

    Returns:
        `rsqrt(mean + eps)` of the row, in every thread.
    """
    var total = block.sum[block_size=threads, broadcast=True](partial)
    return rsqrt(total / Float32(hidden) + eps)


@always_inline
def _wide_at(k: Int, tid: Int, threads: Int) -> Int:
    return (k * threads + tid) * _wide


@always_inline
def _narrow_at(k: Int, tid: Int, threads: Int) -> Int:
    return (k * threads + tid) * _narrow


@__name(
    t"post_norm_gated_residual_bs{threads}_shared{has_shared}_next{has_next}"
)
@__llvm_metadata(
    MAX_THREADS_PER_BLOCK_METADATA=StaticTuple[Int32, 1](Int32(threads))
)
@__llvm_metadata(
    `nvvm.minctasm`=SIMDLength(_ctas_per_sm if threads == 256 else 1)
)
def _post_norm_gated_residual_rms_norm_kernel[
    branch_dtype: DType, has_shared: Bool, has_next: Bool, threads: Int
](
    branch: In[branch_dtype],
    shared: In[DType.bfloat16],
    residual: In[DType.float32],
    shared_weight: In[DType.float32],
    post_weight: In[DType.float32],
    gate: In[DType.float32],
    next_weight: In[DType.float32],
    stream: Out[DType.float32],
    normed: Out[DType.bfloat16],
    rows: Int32,
    eps: Float32,
):
    comptime wide_tiles = hidden // (threads * _wide)
    comptime narrow_tiles = hidden // (threads * _narrow)
    comptime bf16 = DType.bfloat16
    comptime f32 = DType.float32
    var tid = thread_idx.x

    # The gate is a weight, which no predecessor writes, so its coefficients
    # overlap the predecessor's tail and serve every row the CTA takes.
    var s = Array[_Stream, narrow_tiles](fill=_Stream(0))
    var g = Array[_Stream, narrow_tiles](fill=_Stream(0))
    comptime for k in range(narrow_tiles):
        var sg = _gate_coefficients(
            gate.unsafe_load[width=_narrow, alignment=16](
                _narrow_at(k, tid, threads)
            )
        )
        s[k] = sg[0]
        g[k] = sg[1]
    # The branch in bf16, for the stream's tiles to read back across threads.
    var stash = stack_allocation[
        hidden, bf16, alignment=16, address_space=.shared
    ]()
    wait_on_dependent_grids()
    launch_dependent_grids()

    for t in range(block_idx.x, Int(rows), grid_dim.x):
        var row = t * hidden

        var inv_shared = Float32(0)
        var sh = Array[_Row, wide_tiles](fill=_Row(0))
        comptime if has_shared:
            var acc = _Wide(0)
            comptime for k in range(wide_tiles):
                sh[k] = shared.unsafe_load[width=_wide, alignment=16](
                    row + _wide_at(k, tid, threads)
                )
                var f = sh[k].cast[f32]()
                acc = fma(f, f, acc)
            inv_shared = _inv_rms[threads](acc.reduce_add(), eps)

        var acc = _Wide(0)
        comptime for k in range(wide_tiles):
            var c = _wide_at(k, tid, threads)
            var b = branch.unsafe_load[width=_wide, alignment=16](row + c).cast[
                bf16
            ]()
            comptime if has_shared:
                b += (
                    sh[k].cast[f32]()
                    * _Wide(inv_shared)
                    * shared_weight.unsafe_load[width=_wide, alignment=16](c)
                ).cast[bf16]()
            stash.unsafe_store[alignment=16](c, b)
            var f = b.cast[f32]()
            acc = fma(f, f, acc)
        # The sum's block reduce orders the stash stores before the loads.
        var inv_post = _inv_rms[threads](acc.reduce_add(), eps)

        var h = Array[_Stream, narrow_tiles](fill=_Stream(0))
        var acc_stream = _Stream(0)
        comptime for k in range(narrow_tiles):
            var c = _narrow_at(k, tid, threads)
            var n = (
                stash.unsafe_load[width=_narrow, alignment=8](c).cast[f32]()
                * _Stream(inv_post)
                * post_weight.unsafe_load[width=_narrow, alignment=16](c)
            )
            h[k] = _mix(
                s[k],
                n,
                g[k],
                residual.unsafe_load[width=_narrow, alignment=16](row + c),
            )
            stream.unsafe_store[alignment=16](row + c, h[k])
            # The compiled `rms_norm_residual_add` keeps the row in registers,
            # and its unrolled sum starts by fusing the first square into the
            # second.
            comptime if k == 1:
                acc_stream = fma(h[0], h[0], h[1] * h[1])
            elif k > 1:
                acc_stream = fma(h[k], h[k], acc_stream)

        comptime if has_next:
            var inv_next = _inv_rms[threads](acc_stream.reduce_add(), eps)
            comptime for k in range(narrow_tiles):
                var c = _narrow_at(k, tid, threads)
                normed.unsafe_store[alignment=8](
                    row + c,
                    (
                        h[k]
                        * _Stream(inv_next)
                        * next_weight.unsafe_load[width=_narrow, alignment=16](
                            c
                        )
                    ).cast[bf16](),
                )
        elif not has_shared:
            # Orders this row's stash loads before the next row's stores,
            # which a norm's block reduce does in the other variants.
            barrier()


def _launch[
    branch_dtype: DType, has_shared: Bool, has_next: Bool, threads: Int
](
    branch: ImmPointer[Scalar[branch_dtype], _],
    shared: ImmPointer[BFloat16, _],
    residual: ImmPointer[Float32, _],
    shared_weight: ImmPointer[Float32, _],
    post_weight: ImmPointer[Float32, _],
    gate: ImmPointer[Float32, _],
    next_weight: ImmPointer[Float32, _],
    stream: MutPointer[Float32, _],
    normed: MutPointer[BFloat16, _],
    rows: Int,
    eps: Float32,
    grid: Int,
    ctx: DeviceContext,
) raises:
    ctx.enqueue_function[
        _post_norm_gated_residual_rms_norm_kernel[
            branch_dtype, has_shared, has_next, threads
        ]
    ](
        branch.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        shared.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        residual.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        shared_weight.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        post_weight.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        gate.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        next_weight.unsafe_origin_cast[ImmUnsafeUntrackedOrigin](),
        stream.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        normed.unsafe_origin_cast[MutUnsafeUntrackedOrigin](),
        Int32(rows),
        eps,
        grid_dim=grid,
        block_dim=threads,
        attributes=pdl_launch_attributes(PDLLevel.OVERLAP_AT_BEGINNING),
    )


def post_norm_gated_residual_rms_norm[
    branch_dtype: DType, has_shared: Bool, has_next: Bool
](
    branch: ImmPointer[Scalar[branch_dtype], _],
    shared: ImmPointer[BFloat16, _],
    residual: ImmPointer[Float32, _],
    shared_weight: ImmPointer[Float32, _],
    post_weight: ImmPointer[Float32, _],
    gate: ImmPointer[Float32, _],
    next_weight: ImmPointer[Float32, _],
    stream: MutPointer[Float32, _],
    normed: MutPointer[BFloat16, _],
    rows: Int,
    eps: Float32,
    ctx: DeviceContext,
) raises:
    """Writes the new residual stream and, with `has_next`, its next norm.

    Rows are dense `[rows, 8192]` and weights `[8192]`, all 16-byte aligned.
    The outputs must not overlap the inputs. The launch overlaps the
    previous kernel's tail and reads `gate` before it waits for that kernel,
    so the kernel launched before this one must not write `gate`.

    Parameters:
        branch_dtype: The dtype of `branch`: bf16, or float32 to round to
            bf16 first.
        has_shared: Whether the shared expert's normed output joins the
            branch; otherwise `shared` and `shared_weight` are not read.
        has_next: Whether to write `normed`; otherwise `next_weight` and
            `normed` are not touched.

    Args:
        branch: The branch output, or the routed experts' sum.
        shared: The shared expert's bf16 output.
        residual: The float32 residual stream.
        shared_weight: The shared expert norm's float32 weight.
        post_weight: The branch norm's float32 weight.
        gate: The residual gate's float32 logits.
        next_weight: The next norm's float32 weight.
        stream: The new float32 residual stream.
        normed: The new stream after the next norm, in bf16.
        rows: The number of rows.
        eps: The epsilon of every norm.
        ctx: The device context to launch on.

    Constraints:
        `branch_dtype` is bf16 or float32.

    Raises:
        Error: If the launch fails.
    """
    comptime assert branch_dtype in (DType.bfloat16, DType.float32)
    if rows <= 0:
        return
    var sm_count = ctx.default_device_info.sm_count
    if _threads_for(rows, sm_count) == 1024:
        _launch[branch_dtype, has_shared, has_next, 1024](
            branch,
            shared,
            residual,
            shared_weight,
            post_weight,
            gate,
            next_weight,
            stream,
            normed,
            rows,
            eps,
            rows,
            ctx,
        )
    else:
        _launch[branch_dtype, has_shared, has_next, 256](
            branch,
            shared,
            residual,
            shared_weight,
            post_weight,
            gate,
            next_weight,
            stream,
            normed,
            rows,
            eps,
            min(rows, sm_count * _ctas_per_sm),
            ctx,
        )
