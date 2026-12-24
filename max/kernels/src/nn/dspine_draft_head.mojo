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
"""Kernels for the DSpine draft head's refinement tail.

The batched fp32 dot replaces the staged path's wrong-shape dispatch for
the refinement's batched product: the staged batched matmul hands it to
`naive_batched_matmul_kernel`, a 16x16-thread block that leaves 15 of 16
thread rows idle at M=1 and walks K one scalar at a time. This kernel
keeps the naive path's serial-K accumulation order (bit-identical
outputs). B is taken in its natural `[batch, n, k]` layout, so the
transposed operand the caller holds is read in place, never copied to a
contiguous `[batch, k, n]` buffer.
"""

from max.gpu import block_dim, block_idx, thread_idx
from max.gpu.host import DeviceContext
from max.gpu.primitives.grid_controls import (
    PDLLevel,
    launch_dependent_grids,
    pdl_launch_config,
    wait_on_dependent_grids,
)


@__name(t"batched_dot_fp32")
def batched_dot_fp32_gpu(
    m: Int32,
    n: Int32,
    k: Int32,
    a: ImmPointer[Scalar[DType.float32], ImmAnyOrigin],
    b: ImmPointer[Scalar[DType.float32], ImmAnyOrigin],
    c: MutPointer[Scalar[DType.float32], MutAnyOrigin],
):
    """Computes one batched product `C[b] = A[b] @ B[b]^T` per block.

    One block per batch element. Thread `t` owns output element
    `(t // n, t % n)` and walks K in ascending order, accumulating in fp32
    with the same scalar add chain the naive kernel runs, so the outputs
    are bit-identical. B is `[batch, n, k]`, the transposed operand in
    its natural layout, so each output's B row is contiguous and no
    caller-side copy is materialized. Threads stride over outputs when
    `m * n` exceeds the block, so every element is written.

    Args:
        m: Rows of A per batch element.
        n: Columns of B^T per batch element.
        k: Contraction length.
        a: `[batch, m, k]` fp32.
        b: `[batch, n, k]` fp32.
        c: `[batch, m, n]` fp32.
    """
    # Both operands can be the preceding grid's output, so nothing is
    # read ahead of the wait. The launch carries PDL attributes.
    wait_on_dependent_grids()
    var _m = Int(m)
    var _n = Int(n)
    var _k = Int(k)
    var batch = Int(block_idx.x)
    var a_base = a.unsafe_offset(batch * _m * _k)
    var b_base = b.unsafe_offset(batch * _n * _k)
    var c_base = c.unsafe_offset(batch * _m * _n)
    var outputs = _m * _n
    var t = Int(thread_idx.x)
    var stride = Int(block_dim.x)
    while t < outputs:
        var row = t // _n
        var col = t % _n
        var a_row = a_base.unsafe_offset(row * _k)
        var b_col = b_base.unsafe_offset(col * _k)
        var acc = Scalar[DType.float32](0)
        for ki in range(_k):
            acc += a_row.unsafe_offset(ki)[] * b_col.unsafe_offset(ki)[]
        c_base.unsafe_offset(row * _n + col)[] = acc
        t += stride
    launch_dependent_grids()


def batched_dot_fp32(
    ctx: DeviceContext,
    a: ImmPointer[Scalar[DType.float32], ImmAnyOrigin],
    b: ImmPointer[Scalar[DType.float32], ImmAnyOrigin],
    c: MutPointer[Scalar[DType.float32], MutAnyOrigin],
    batch: Int,
    m: Int,
    n: Int,
    k: Int,
) raises:
    """Launches `batched_dot_fp32_gpu` over a `[batch, m, k] @ [batch, n, k]^T` product.

    Args:
        ctx: Device context.
        a: `[batch, m, k]` fp32.
        b: `[batch, n, k]` fp32, the transposed operand in its natural
            layout.
        c: `[batch, m, n]` fp32 output.
        batch: Batch elements.
        m: Rows of A.
        n: Columns of B^T.
        k: Contraction length.
    """
    if batch == 0 or m == 0 or n == 0:
        return
    var threads = m * n
    var block = threads if threads <= 1024 else 1024
    ctx.enqueue_function[batched_dot_fp32_gpu](
        Int32(m),
        Int32(n),
        Int32(k),
        a,
        b,
        c,
        execution_config=pdl_launch_config(
            grid_dim=batch,
            block_dim=(block,),
            pdl_level=PDLLevel.ON,
        ),
    )
