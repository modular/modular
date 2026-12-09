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

comptime _start_tensor_marker = "["
comptime _end_tensor_marker = "]"
comptime _tensor_filler = "..., "
comptime _compact_max_elems_to_print = 7
comptime _compact_elem_per_side = _compact_max_elems_to_print // 2


def _serialize_elements_compact[
    dtype: DType,
    SerializeFnType: def[T: Writable](elem: T) -> None,
    //,
](ptr: Pointer[Scalar[dtype], _], len: Int, serialize_fn: SerializeFnType):
    serialize_fn(_start_tensor_marker)
    if len < _compact_max_elems_to_print:
        _serialize_elements_complete(ptr, len, serialize_fn)
        serialize_fn(_end_tensor_marker)
        return

    _serialize_elements_complete(ptr, _compact_elem_per_side, serialize_fn)
    serialize_fn(", ")
    serialize_fn(_tensor_filler)
    var tail_ptr = ptr.unsafe_offset(len - _compact_elem_per_side)
    _serialize_elements_complete(tail_ptr, _compact_elem_per_side, serialize_fn)
    serialize_fn(_end_tensor_marker)


def _serialize_elements_complete[
    SerializeFnType: def[T: Writable](elem: T) -> None,
    //,
](ptr: Pointer[Scalar[_], _], len: Int, serialize_fn: SerializeFnType):
    if len == 0:
        return
    serialize_fn(ptr.unsafe_load())
    for i in range(1, len):
        serialize_fn(", ")
        serialize_fn(ptr.unsafe_load(i))


def _serialize_elements[
    SerializeFnType: def[T: Writable](elem: T) -> None,
    //,
    compact: Bool = False,
](ptr: Pointer[Scalar[_], _], len: Int, serialize_fn: SerializeFnType):
    comptime if compact:
        _serialize_elements_compact(ptr, len, serialize_fn)
    else:
        _serialize_elements_complete(ptr, len, serialize_fn)


def _serialize[
    dtype: DType,
    SerializeFnType: def[T: Writable](elem: T) -> None,
    //,
    serialize_dtype: Bool = True,
    serialize_shape: Bool = True,
    serialize_end_line: Bool = True,
](
    ptr: Pointer[Scalar[dtype], _],
    shape: List[Int],
    serialize_fn: SerializeFnType,
):
    var rank = len(shape)
    if rank == 0:
        if serialize_end_line:
            serialize_fn("\n")
        return

    # What we are doing is printing a series of 2D arrays if the dimension
    # is greater than 2. We limit print depth to 7 in height, width and depth
    # Assume the dimension is [1, 9, 100, 100]. We would print pick first 3
    # [1, 100, 100] matrices, and last 3 [1, 100, 100] matrices and print
    # them. In each of those we only print first, and last 3 rows and
    # first and last 3 columns. The intermediaries are filled with '...'
    # to indicate something is here but we are not displaying it.

    var column_elem_count = 1 if rank < 1 else shape[len(shape) - 1]
    # If the tensor is a rank-1 vector, then the number of rows is 1.
    var row_elem_count = 1 if rank < 2 else shape[len(shape) - 2]

    var matrix_elem_count = column_elem_count * row_elem_count

    # Open parens for every other dimension other than row_elem_count &
    # column_elem_count
    for _ in range(2, rank):
        serialize_fn(_start_tensor_marker)

    # We are basically printing a bunch of 2D tensors in succession
    # So if a tensor is of num_matrices * row_elem_count * column_elem_count
    # dimension, we print num_matrices tensors of
    # row_elem_count * column_elem_count dimension. num_matrices equals the
    # product of all dims other than last two.

    var num_matrices = 1
    for i in range(max(rank - 2, 0)):
        num_matrices *= shape[i]

    var matrix_idx = 0
    while matrix_idx < num_matrices:
        if matrix_idx > 0:
            serialize_fn(",\n")
        serialize_fn(_start_tensor_marker)

        # Print row.
        var row_idx = 0
        while row_idx < row_elem_count:
            if row_idx > 0:
                serialize_fn("\n")

            var row_ptr = ptr.unsafe_offset(
                matrix_idx * matrix_elem_count + row_idx * column_elem_count
            )
            _serialize_elements[compact=True](
                row_ptr, column_elem_count, serialize_fn
            )

            row_idx += 1

            # We are skipping printing comma after the last bracket.
            if row_idx != row_elem_count:
                serialize_fn(",")

            # Intermediate rows are filled with "..." and row_idx is advanced to third
            # from last.
            if (
                row_elem_count >= _compact_max_elems_to_print
                and row_idx == _compact_elem_per_side
            ):
                serialize_fn("\n")
                serialize_fn(_tensor_filler)
                row_idx = row_elem_count - _compact_elem_per_side

        serialize_fn(_end_tensor_marker)
        matrix_idx += 1

        # Again intermediate matrices are skipped for compactness.
        if (
            num_matrices >= _compact_max_elems_to_print
            and matrix_idx == _compact_elem_per_side
        ):
            serialize_fn("\n")
            serialize_fn(_tensor_filler)
            matrix_idx = num_matrices - _compact_elem_per_side

    # Now every element is printed. We just have to close all open parens.
    for _ in range(2, rank):
        serialize_fn(_end_tensor_marker)

    if serialize_dtype:
        serialize_fn(", dtype=")
        serialize_fn(dtype)

    if serialize_shape:
        serialize_fn(", shape=")
        var shape_str: String = ""
        for i in range(len(shape)):
            if i:
                shape_str += "x"
            shape_str += String(shape[i])
        serialize_fn(shape_str)

    if serialize_end_line:
        serialize_fn("\n")
