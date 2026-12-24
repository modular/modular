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
"""Reference comparisons for eager and compiled `arange` on Dragonfly.

Bounds stay on the CPU and arrive at run time, so the graph compiler cannot fold
the range away and the kernel runs. `test_range.py` drives the same op through
the graph API, compiled only; every case here runs on both arms.

`mo.range` has no Dragonfly overlay, so this covers the generic kernel's Hexagon
codegen rather than a QAIC kernel.
"""

import math

import numpy as np
import pytest
from _module_test_utils import run_eager
from max import functional as F
from max.driver import CPU, Accelerator
from max.dtype import DType
from max.graph import Dim
from max.nn import Module
from max.tensor import Tensor
from max.tensor.tensor import TensorType
from numpy.typing import NDArray

# Hexagon contracts fp32 multiply-adds, producing up to 20 ULP difference from
# the two-rounding reference. Other tested dtypes match exactly.
_FP32_MAX_ULP = 32

# (label, start, stop, step) per dtype.
_CASES: dict[DType, list[tuple[str, float, float, float]]] = {
    DType.float16: [
        ("short", 0, 64, 1),
        ("odd length", 3, 40, 1),
        ("negative step", 10, -27, -1),
        ("fractional step", 1, 8, 0.25),
        ("fractional start", 0.5, 12.5, 1),
        ("inexact step", 0.5, 12.5, 1.3698),
        ("descending inexact step", 128.5, 0.5, -4.369),
        # fp16 represents integers exactly only up to 2048, so this range
        # repeats values once it crosses that.
        ("integer-exact edge", 2040, 2056, 1),
        ("one value", 7, 8, 1),
        ("empty", 5, 5, 1),
    ],
    DType.float32: [
        ("short", 0, 64, 1),
        ("negative step", 10, -27, -1),
        ("fractional step", 1, 8, 0.25),
        ("fractional start", 0.5, 12.5, 1),
        ("inexact step", 0.5, 128.5, 1.3698),
        ("descending inexact step", 128.58, 0.5, -4.369),
        ("long", 0, 4096, 1),
        ("empty", 5, 5, 1),
    ],
    DType.int32: [
        ("short", 0, 64, 1),
        ("odd length", 3, 40, 1),
        ("negative step", 10, -27, -1),
        ("step over three", 0, 36, 3),
        ("one value", 7, 8, 1),
        ("empty", 5, 5, 1),
    ],
}

_DTYPE_PARAMS = [pytest.param(dtype, id=str(dtype)) for dtype in _CASES]


class _Arange(Module[[Tensor, Tensor, Tensor], Tensor]):
    def __init__(self, dev: Accelerator, dtype: DType) -> None:
        super().__init__()
        self._dev = dev
        self._dtype = dtype

    def forward(self, start: Tensor, stop: Tensor, step: Tensor) -> Tensor:
        return F.arange(
            start,
            stop,
            step,
            out_dim=Dim("length"),
            dtype=self._dtype,
            device=self._dev,
        )


def _bound_types(dtype: DType) -> tuple[TensorType, ...]:
    """Returns the scalar bound types, which `ops.range` requires on the CPU.

    The bounds size the output, so the host reads them.
    """
    return tuple(
        TensorType(dtype=dtype, shape=[], device=CPU()) for _ in range(3)
    )


def _bounds(
    dtype: DType, start: float, stop: float, step: float
) -> tuple[Tensor, ...]:
    np_dtype = dtype.to_numpy()
    return tuple(
        Tensor.from_dlpack(np.array(value, dtype=np_dtype)).to(CPU())
        for value in (start, stop, step)
    )


def _reference(
    dtype: DType, start: float, stop: float, step: float
) -> NDArray[np.generic]:
    """Builds the kernel's indexed reference after rounding bounds to `dtype`.

    `np.arange` accumulates and differs when the step is not representable.
    """
    np_dtype = dtype.to_numpy()
    typed_start = np_dtype.type(start)
    typed_stop = np_dtype.type(stop)
    typed_step = np_dtype.type(step)
    length = max(
        0,
        math.ceil((float(typed_stop) - float(typed_start)) / float(typed_step)),
    )
    iota = np.arange(length).astype(np_dtype)
    return (typed_start + typed_step * iota).astype(np_dtype)


def _assert_matches(
    actual: NDArray[np.generic], expected: NDArray[np.generic], case: str
) -> None:
    """Compares one case, exactly for every dtype but fp32's FMA rounding."""
    assert actual.dtype == expected.dtype, case
    if expected.dtype != np.dtype(np.float32):
        np.testing.assert_array_equal(actual, expected, err_msg=case)
        return
    try:
        np.testing.assert_array_max_ulp(actual, expected, maxulp=_FP32_MAX_ULP)
    except AssertionError as error:
        raise AssertionError(f"{case}: {error}") from error


@pytest.mark.parametrize("dtype", _DTYPE_PARAMS)
def test_arange_compiled(dtype: DType) -> None:
    """Compares compiled outputs against the reference.

    The bounds arrive at run time, so one graph per dtype serves every case.
    """
    module = _Arange(Accelerator(0), dtype)
    compiled = module.compile(*_bound_types(dtype))

    for label, start, stop, step in _CASES[dtype]:
        out = compiled(*_bounds(dtype, start, stop, step))
        actual = np.from_dlpack(out.to(CPU()))
        _assert_matches(
            actual,
            _reference(dtype, start, stop, step),
            f"{label} arange({start}, {stop}, {step})",
        )


@pytest.mark.parametrize("dtype", _DTYPE_PARAMS)
def test_arange_eager(dtype: DType) -> None:
    """Compares interpreter outputs against the reference."""
    module = _Arange(Accelerator(0), dtype)
    bound_devices = [CPU()] * 3

    for label, start, stop, step in _CASES[dtype]:
        out = run_eager(
            module,
            *_bounds(dtype, start, stop, step),
            arg_devices=bound_devices,
        )
        actual = np.from_dlpack(out.to(CPU()))
        _assert_matches(
            actual,
            _reference(dtype, start, stop, step),
            f"{label} arange({start}, {stop}, {step})",
        )
