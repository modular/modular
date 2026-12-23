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
"""Tests for RMSNorm with fused residual connection."""

from std.math import inf, nan, sqrt
from std.sys.info import CompilationTarget, simd_width_of

from layout import (
    Coord,
    Idx,
    TileTensor,
    row_major,
)
from std.random import Random
from state_space.rms_norm_fused_residual import rms_norm_fused_residual_cpu
from std.testing import TestSuite, assert_almost_equal

from std.utils.coord import coord_to_index_list
from std.utils.index import Index, IndexList


def compute_rms_ref[
    dtype: DType
](data_ptr: ImmPointer[Scalar[dtype], _], size: Int, eps: Float32) -> Scalar[
    DType.float32
]:
    """Compute reference RMS value."""
    var sum_of_squares = Float32()
    for i in range(size):
        var d = data_ptr.unsafe_offset(i)[].cast[.float32]()
        sum_of_squares += d * d
    return sqrt((sum_of_squares / Float32(size)) + eps)


def _run_rms_norm_fused_residual_cpu_impl[
    dtype: DType
](
    shape_coord: Coord,
    rtol: Float64 = 0.001,
    dropout_p: Float64 = 0.0,
    seed: UInt64 = 0,
    special_values: Bool = False,
) raises:
    """Test rms_norm_fused_residual CPU implementation.

    Takes the shape as a `Coord` so a caller can supply statically known
    leaves, as the op registrations' `shape_coord()` does.
    """
    comptime rank = type_of(shape_coord).rank
    var shape = coord_to_index_list(shape_coord)
    var cols = shape[rank - 1]
    var rows = shape.flattened_length() // cols

    # Allocate memory
    var input_ptr = List(length=rows * cols, fill=Scalar[dtype](0))
    var residual_ptr = List(length=rows * cols, fill=Scalar[dtype](0))
    var output_ptr = List(length=rows * cols, fill=Scalar[dtype](0))
    var residual_output_ptr = List(length=rows * cols, fill=Scalar[dtype](0))
    var gamma_ptr = List(length=cols, fill=Scalar[dtype](0))

    # Initialize input data
    for i in range(rows * cols):
        input_ptr[i] = Scalar[dtype](Float64(i % 10) * 0.1)
        residual_ptr[i] = Scalar[dtype](Float64((i + 3) % 7) * 0.15)

    if special_values:
        for i in range(rows * cols):
            match i % 4:
                case 0:
                    input_ptr[i] = nan[dtype]()
                case 1:
                    input_ptr[i] = inf[dtype]()
                case 2:
                    input_ptr[i] = -inf[dtype]()
                case _:
                    input_ptr[i] = Scalar[dtype](-0.0)

    # Initialize gamma (weight)
    for i in range(cols):
        gamma_ptr[i] = Scalar[dtype](Float64(i + cols) / Float64(cols))

    # Create tensors
    var input_tensor = TileTensor(
        input_ptr,
        row_major(shape_coord),
    )
    var residual_tensor = TileTensor(
        residual_ptr,
        row_major(shape_coord),
    )
    var output_tensor = TileTensor(
        output_ptr,
        row_major(shape_coord),
    )
    var residual_output_tensor = TileTensor(
        residual_output_ptr,
        row_major(shape_coord),
    )
    var gamma_tensor = TileTensor(gamma_ptr, row_major(cols))

    var epsilon = Float32(1e-5)
    var weight_offset = Scalar[dtype](0.0)

    # Define input functions
    @inline(.always)
    def input_fn[
        width: Int
    ](coords: Coord) {input_tensor} -> SIMD[dtype, width]:
        return input_tensor.load[width=width](coords)

    @inline(.always)
    def residual_input_fn[
        width: Int
    ](coords: Coord) {residual_tensor} -> SIMD[dtype, width]:
        return residual_tensor.load[width=width](coords)

    # Define output functions
    @inline(.always)
    def output_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {output_tensor} -> None:
        output_tensor.store(coords, val)

    @inline(.always)
    def residual_output_fn[
        width: SIMDLength, alignment: Int
    ](coords: Coord, val: SIMD[dtype, width]) {residual_output_tensor} -> None:
        residual_output_tensor.store(coords, val)

    # Read back the (input + residual) buffer the kernel wrote in its first pass.
    # This reader and the writable `residual_output_fn` alias it; as runtime args
    # that trips the exclusivity checker, so erase the provenance with
    # `as_unsafe_any_origin()` (an immutable view alone keeps it).
    var residual_output_immut = (
        residual_output_tensor.as_imm().as_unsafe_any_origin()
    )

    @inline(.always)
    @__allow_legacy_any_origin_fields
    def residual_read_fn[
        width: Int
    ](coords: Coord) {residual_output_immut} -> SIMD[dtype, width]:
        return residual_output_immut.load[width=width](coords)

    var dropout_p_scalar = Scalar[dtype](dropout_p)

    # Run the kernel
    rms_norm_fused_residual_cpu[multiply_before_cast=True](
        input_fn,
        residual_input_fn,
        output_fn,
        residual_output_fn,
        residual_read_fn,
        shape_coord,
        gamma_tensor,
        epsilon,
        weight_offset,
        dropout_p=dropout_p_scalar,
        seed=seed,
    )

    # Compute dropout scale
    var dropout_scale = Scalar[dtype](1.0)
    var zero_scalar = Scalar[dtype](0.0)
    if dropout_p_scalar > zero_scalar:
        var one_scalar = Scalar[dtype](1.0)
        dropout_scale = one_scalar / (one_scalar - dropout_p_scalar)

    # Verify results
    for r in range(rows):
        # Compute expected residual output: dropout(input) + residual
        var sum_ptr = List(length=cols, fill=Scalar[dtype](0))
        for c in range(cols):
            var idx = r * cols + c
            var input_val = input_ptr[idx]

            # Apply the same deterministic dropout as the kernel
            if dropout_p_scalar > zero_scalar:
                var element_offset = r * cols + c
                var generator = Random(seed=seed, offset=UInt64(element_offset))
                var rng = generator.step_uniform()
                var rng_val = rng[0].cast[dtype]()
                if rng_val >= dropout_p_scalar:
                    input_val = input_val * dropout_scale
                else:
                    input_val = zero_scalar

            sum_ptr[c] = input_val + residual_ptr[idx]

        # Verify residual output
        for c in range(cols):
            var idx = r * cols + c
            assert_almost_equal(
                sum_ptr[c],
                residual_output_ptr[idx],
                rtol=0,
                atol=0,
                equal_nan=True,
            )

        # Compute RMS of the sum
        var rms_val = compute_rms_ref(sum_ptr.unsafe_ptr(), cols, epsilon)

        # Verify normalized output
        for c in range(cols):
            var idx = r * cols + c
            var sum_val = sum_ptr[c].cast[.float32]()
            var expected_norm = (sum_val / rms_val).cast[dtype]() * (
                gamma_ptr[c] + weight_offset
            )
            assert_almost_equal(
                expected_norm, output_ptr[idx], rtol=rtol, equal_nan=True
            )


def run_rms_norm_fused_residual_cpu[
    dtype: DType, rank: Int
](
    shape: IndexList[rank],
    rtol: Float64 = 0.001,
    dropout_p: Float64 = 0.0,
    seed: UInt64 = 0,
) raises:
    """Drive the CPU path with an all-dynamic shape `Coord`."""
    _run_rms_norm_fused_residual_cpu_impl[dtype](
        Coord(shape), rtol=rtol, dropout_p=dropout_p, seed=seed
    )


def test_rms_norm_fused_residual_float32_2d() raises:
    """Test rms_norm_fused_residual with float32 and 2D shape."""
    run_rms_norm_fused_residual_cpu[.float32](Index(4, 16), rtol=1e-3)


def test_rms_norm_fused_residual_float32_small() raises:
    """Test rms_norm_fused_residual with small dimensions."""
    run_rms_norm_fused_residual_cpu[.float32](Index(2, 8), rtol=1e-3)


def test_rms_norm_fused_residual_float32_large_cols() raises:
    """Test rms_norm_fused_residual with larger column count."""
    run_rms_norm_fused_residual_cpu[.float32](Index(2, 128), rtol=1e-3)


def test_rms_norm_fused_residual_float32_3d() raises:
    """Test rms_norm_fused_residual with 3D shape."""
    run_rms_norm_fused_residual_cpu[.float32](Index(2, 3, 16), rtol=1e-3)


def test_rms_norm_fused_residual_float32_static_dims() raises:
    """Drive the CPU path with statically known inner dims.

    Every other CPU case builds `Coord(shape)` from a runtime `IndexList`, so
    each leaf is dynamic and the `is_static_value` branch of the row -> rank-N
    translation is never taken here; the op registrations reach this path with
    `shape_coord()`, whose leaves can be static.
    """
    _run_rms_norm_fused_residual_cpu_impl[.float32](
        Coord(Idx[2], Idx[3], Int64(16)), rtol=1e-3
    )


def test_rms_norm_fused_residual_bfloat16() raises:
    """Test rms_norm_fused_residual with bfloat16."""

    comptime if not CompilationTarget.has_neon():
        run_rms_norm_fused_residual_cpu[.bfloat16](Index(4, 16), rtol=1e-2)


# =============================================================================
# Dropout tests (dropout_p > 0)
# =============================================================================


def test_rms_norm_fused_residual_dropout_float32_2d() raises:
    """Test rms_norm_fused_residual CPU with dropout enabled (float32, 2D)."""
    run_rms_norm_fused_residual_cpu[.float32](
        Index(4, 16), rtol=1e-3, dropout_p=0.3, seed=42
    )


def test_rms_norm_fused_residual_dropout_float32_3d() raises:
    """Test rms_norm_fused_residual CPU with dropout enabled (float32, 3D)."""
    run_rms_norm_fused_residual_cpu[.float32](
        Index(2, 3, 16), rtol=1e-3, dropout_p=0.5, seed=123
    )


def test_rms_norm_fused_residual_dropout_float32_large_cols() raises:
    """Test CPU dropout path with larger column count."""
    run_rms_norm_fused_residual_cpu[.float32](
        Index(2, 128), rtol=1e-3, dropout_p=0.1, seed=7
    )


def test_rms_norm_fused_residual_dropout_bfloat16() raises:
    """Test rms_norm_fused_residual CPU with dropout enabled (bfloat16)."""

    comptime if not CompilationTarget.has_neon():
        run_rms_norm_fused_residual_cpu[.bfloat16](
            Index(4, 16), rtol=1e-2, dropout_p=0.2, seed=99
        )


def test_rms_norm_fused_residual_dropout_tails() raises:
    comptime width = simd_width_of[DType.float32]()
    for cols in [1, width - 1, width + 1, 2 * width + 3]:
        for dropout_p in [0.0, 0.25, 0.75]:
            _run_rms_norm_fused_residual_cpu_impl[.float32](
                Coord(3, cols), dropout_p=dropout_p, seed=17
            )


def test_rms_norm_fused_residual_dropout_nonfinite() raises:
    comptime width = simd_width_of[DType.float32]()
    _run_rms_norm_fused_residual_cpu_impl[.float32](
        Coord(3, 4 * width + 3), dropout_p=0.5, seed=42, special_values=True
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
