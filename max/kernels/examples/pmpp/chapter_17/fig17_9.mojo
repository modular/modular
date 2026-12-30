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

from spmv_utils import (
    CSRMatrix,
    DeviceCSRMatrix,
    generate_sparse_matrix,
    spmv_cpu,
    verify,
)
from max.gpu import block_idx, thread_idx, block_dim
from max.gpu.host import DeviceContext
from std.math import ceildiv


def spmv_csr_kernel(
    csrMatrix: DeviceCSRMatrix,
    x: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    y: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    var row = block_idx.x * block_dim.x + thread_idx.x
    if row < Int(csrMatrix.numRows):
        var sum: Float32 = 0.0
        var start = csrMatrix.rowPtrs.unsafe_offset(row)[]
        var end = csrMatrix.rowPtrs.unsafe_offset(row + 1)[]
        for i in range(Int(start), Int(end)):
            var col = csrMatrix.colIdx.unsafe_offset(i)[]
            var val = csrMatrix.value.unsafe_offset(i)[]
            sum += x.unsafe_offset(Int(col))[] * val
        y.unsafe_offset(row)[] += sum


def main() raises:
    var rows = 1024
    var cols = 1024
    var sparsity: Float32 = 0.9

    var h_row_idx = List[UInt32]()
    var h_col_idx = List[UInt32]()
    var h_values = List[Float32]()
    generate_sparse_matrix(rows, cols, sparsity, h_row_idx, h_col_idx, h_values)

    var numNonzeros = len(h_values)
    print("CSR Matrix: ", rows, "x", cols, ", ", numNonzeros, " non-zeros.")

    # Convert to CSR
    var h_rowPtrs = List[UInt32](capacity=rows + 1)
    for _ in range(rows + 1):
        h_rowPtrs.append(0)

    for i in range(numNonzeros):
        var r = Int(h_row_idx[i])
        h_rowPtrs[r + 1] += 1

    for i in range(rows):
        h_rowPtrs[i + 1] += h_rowPtrs[i]

    # Reference
    var h_x = List[Float32](capacity=cols)
    for _ in range(cols):
        h_x.append(1.0)

    var h_y_ref = List[Float32](capacity=rows)
    for _ in range(rows):
        h_y_ref.append(0.0)

    spmv_cpu(rows, cols, h_row_idx, h_col_idx, h_values, h_x, h_y_ref)

    # Prepare host pointers
    var h_rowPtrs_ptr = List[UInt32](
        length=rows + 1, fill_with=lambda i: h_rowPtrs[i]
    )
    var h_colIdx_ptr = List[UInt32](
        length=numNonzeros, fill_with=lambda i: h_col_idx[i]
    )
    var h_value_ptr = List[Float32](
        length=numNonzeros, fill_with=lambda i: h_values[i]
    )
    var h_x_ptr = List[Float32](length=cols, fill_with=lambda i: h_x[i])
    var h_y_ptr = List(length=rows, fill=Float32(0))

    var ctx = DeviceContext()

    # Device allocation
    var d_rowPtrs_buf = ctx.enqueue_create_buffer[.uint32](rows + 1)
    var d_colIdx_buf = ctx.enqueue_create_buffer[.uint32](numNonzeros)
    var d_value_buf = ctx.enqueue_create_buffer[.float32](numNonzeros)
    var d_x_buf = ctx.enqueue_create_buffer[.float32](cols)
    var d_y_buf = ctx.enqueue_create_buffer[.float32](rows)

    # Copy to device
    ctx.enqueue_copy(d_rowPtrs_buf, h_rowPtrs_ptr)
    ctx.enqueue_copy(d_colIdx_buf, h_colIdx_ptr)
    ctx.enqueue_copy(d_value_buf, h_value_ptr)
    ctx.enqueue_copy(d_x_buf, h_x_ptr)

    # Initialize y on device to 0
    var h_y_zeros = List(length=rows, fill=Float32(0))
    ctx.enqueue_copy(d_y_buf, h_y_zeros)

    var d_csrMatrix = CSRMatrix(
        rows,
        cols,
        numNonzeros,
        d_rowPtrs_buf.unsafe_ptr(),
        d_colIdx_buf.unsafe_ptr(),
        d_value_buf.unsafe_ptr(),
    )

    var blockSize = 256
    var numBlocks = ceildiv(rows, blockSize)

    ctx.enqueue_function[spmv_csr_kernel](
        d_csrMatrix,
        d_x_buf,
        d_y_buf,
        grid_dim=numBlocks,
        block_dim=blockSize,
    )

    ctx.enqueue_copy(h_y_ptr, d_y_buf)
    ctx.synchronize()
    # Keep `h_y_zeros` alive until its async copy completes.
    _ = h_y_zeros^

    if verify(h_y_ref, h_y_ptr.unsafe_ptr(), rows):
        print("CSR Kernel Test Passed!")
    else:
        print("CSR Kernel Test Failed!")

    _ = h_rowPtrs_ptr^
    _ = h_colIdx_ptr^
    _ = h_value_ptr^
    _ = h_x_ptr^
