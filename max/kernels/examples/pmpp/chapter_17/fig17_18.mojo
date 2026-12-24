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
    CSCMatrix,
    DeviceCSCMatrix,
    generate_sparse_matrix,
    spmv_cpu,
    verify,
)
from max.gpu import block_idx, thread_idx, block_dim
from max.gpu.host import DeviceContext
from std.atomic import Atomic
from std.math import ceildiv


@fieldwise_init
struct Element(Comparable, ImplicitlyCopyable):
    var r: UInt32
    var c: UInt32
    var v: Float32

    def __lt__(self, other: Self) -> Bool:
        if self.c != other.c:
            return self.c < other.c
        return self.r < other.r

    def __eq__(self, other: Self) -> Bool:
        return self.c == other.c and self.r == other.r


def spmv_csc_kernel(
    cscMatrix: DeviceCSCMatrix,
    x: ImmPointer[Float32, ImmUnsafeUntrackedOrigin],
    y: MutPointer[Float32, MutUnsafeUntrackedOrigin],
):
    var col = block_idx.x * block_dim.x + thread_idx.x
    if col < Int(cscMatrix.numCols):
        var inValue = x.unsafe_offset(col)[]
        var start = cscMatrix.colPtrs.unsafe_offset(col)[]
        var end = cscMatrix.colPtrs.unsafe_offset(col + 1)[]
        for i in range(Int(start), Int(end)):
            var row = cscMatrix.rowIdxs.unsafe_offset(i)[]
            var val = cscMatrix.values.unsafe_offset(i)[]
            _ = Atomic.fetch_add(y.unsafe_offset(Int(row)), inValue * val)


def main() raises:
    var rows = 1024
    var cols = 1024
    var sparsity: Float32 = 0.9

    var h_row_idx = List[UInt32]()
    var h_col_idx = List[UInt32]()
    var h_values = List[Float32]()
    generate_sparse_matrix(rows, cols, sparsity, h_row_idx, h_col_idx, h_values)

    # Reference
    var h_x = List[Float32](capacity=cols)
    for _ in range(cols):
        h_x.append(1.0)

    var h_y_ref = List[Float32](capacity=rows)
    for _ in range(rows):
        h_y_ref.append(0.0)

    spmv_cpu(rows, cols, h_row_idx, h_col_idx, h_values, h_x, h_y_ref)

    # Convert to CSC
    # Sort elements by column
    var numNonzeros = len(h_values)
    var elements = List[Element](capacity=numNonzeros)
    for i in range(numNonzeros):
        elements.append(Element(h_row_idx[i], h_col_idx[i], h_values[i]))

    sort(elements)

    var h_csc_colPtrs = List[UInt32](capacity=cols + 1)
    for _ in range(cols + 1):
        h_csc_colPtrs.append(0)

    var h_csc_rowIdxs = List[UInt32](capacity=numNonzeros)
    var h_csc_values = List[Float32](capacity=numNonzeros)

    for i in range(numNonzeros):
        var e = elements[i]
        h_csc_rowIdxs.append(e.r)
        h_csc_values.append(e.v)
        h_csc_colPtrs[Int(e.c) + 1] += 1

    for i in range(cols):
        h_csc_colPtrs[i + 1] += h_csc_colPtrs[i]

    print("CSC Matrix: ", rows, "x", cols, ", ", numNonzeros, " non-zeros.")

    # Prepare host pointers
    var h_colPtrs_ptr = List[UInt32](
        length=cols + 1,
        fill_with=lambda i: h_csc_colPtrs[i],
    )
    var h_rowIdxs_ptr = List[UInt32](
        length=numNonzeros,
        fill_with=lambda i: h_csc_rowIdxs[i],
    )
    var h_values_ptr = List[Float32](
        length=numNonzeros,
        fill_with=lambda i: h_csc_values[i],
    )
    var h_x_ptr = List[Float32](length=cols, fill_with=lambda i: h_x[i])
    var h_y_ptr = List(length=rows, fill=Float32(0))

    var ctx = DeviceContext()

    # Device allocation
    var d_colPtrs_buf = ctx.enqueue_create_buffer[.uint32](cols + 1)
    var d_rowIdxs_buf = ctx.enqueue_create_buffer[.uint32](numNonzeros)
    var d_values_buf = ctx.enqueue_create_buffer[.float32](numNonzeros)
    var d_x_buf = ctx.enqueue_create_buffer[.float32](cols)
    var d_y_buf = ctx.enqueue_create_buffer[.float32](rows)

    # Copy to device
    ctx.enqueue_copy(d_colPtrs_buf, h_colPtrs_ptr)
    ctx.enqueue_copy(d_rowIdxs_buf, h_rowIdxs_ptr)
    ctx.enqueue_copy(d_values_buf, h_values_ptr)
    ctx.enqueue_copy(d_x_buf, h_x_ptr)

    # Initialize y on device to 0
    var h_y_zeros = List(length=rows, fill=Float32(0))
    ctx.enqueue_copy(d_y_buf, h_y_zeros)

    var d_cscMatrix = CSCMatrix(
        rows,
        cols,
        numNonzeros,
        d_colPtrs_buf.unsafe_ptr(),
        d_rowIdxs_buf.unsafe_ptr(),
        d_values_buf.unsafe_ptr(),
    )

    var blockSize = 256
    var numBlocks = ceildiv(cols, blockSize)

    ctx.enqueue_function[spmv_csc_kernel](
        d_cscMatrix,
        d_x_buf,
        d_y_buf,
        grid_dim=numBlocks,
        block_dim=blockSize,
    )

    # Copy result back
    ctx.enqueue_copy(h_y_ptr, d_y_buf)
    ctx.synchronize()
    # Keep `h_y_zeros` alive until its async copy completes.
    _ = h_y_zeros^

    if verify(h_y_ref, h_y_ptr.unsafe_ptr(), rows):
        print("CSC Kernel Test Passed!")
    else:
        print("CSC Kernel Test Failed!")

    _ = h_colPtrs_ptr^
    _ = h_rowIdxs_ptr^
    _ = h_values_ptr^
    _ = h_x_ptr^
