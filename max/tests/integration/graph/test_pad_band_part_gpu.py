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
"""Executes `ops.pad` and `ops.band_part` on the GPU.

The GPU halves of `test_pad.py` and `test_band_part.py`, kept apart so that
only this file holds a GPU executor.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
from fusion_utils import execute
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

_Mode = Literal["constant", "reflect", "edge"]
_MODES: list[_Mode] = ["constant", "reflect", "edge"]
_FILL = 6.0


def _np_pad(
    x: npt.NDArray[np.float32], widths: list[tuple[int, int]], mode: _Mode
) -> npt.NDArray[np.float32]:
    if mode == "constant":
        return np.pad(x, widths, mode="constant", constant_values=_FILL)
    return np.pad(x, widths, mode=mode)


def test_pad_gpu(session: InferenceSession) -> None:
    """Checks each pad mode on the GPU against `np.pad`, in 1-D and 2-D."""
    with Graph(
        "pad_gpu",
        input_types=[
            TensorType(DType.float32, [3], device=DeviceRef.GPU()),
            TensorType(DType.float32, [2, 2], device=DeviceRef.GPU()),
        ],
    ) as graph:
        x_1d, x_2d = (v.tensor for v in graph.inputs)
        graph.output(
            *(ops.pad(x_1d, [1, 2], mode=m, value=_FILL) for m in _MODES),
            *(ops.pad(x_2d, [1, 1, 1, 1], mode=m, value=_FILL) for m in _MODES),
        )
    model = session.load(graph)

    x_1d_np = np.array([1, 2, 3], dtype=np.float32)
    x_2d_np = np.array([[1, 2], [3, 4]], dtype=np.float32)
    results = execute(model, x_1d_np, x_2d_np)
    expected = [_np_pad(x_1d_np, [(1, 2)], m) for m in _MODES] + [
        _np_pad(x_2d_np, [(1, 1), (1, 1)], m) for m in _MODES
    ]
    for mode, result, want in zip(_MODES * 2, results, expected, strict=True):
        np.testing.assert_array_equal(result, want, err_msg=mode)


def test_band_part_gpu(session: InferenceSession) -> None:
    """Checks that band_part on the GPU keeps the lower triangle of a matrix
    whose dims are symbolic.
    """
    with Graph(
        "band_part_gpu",
        input_types=[
            TensorType(DType.float32, ["m", "n"], device=DeviceRef.GPU())
        ],
    ) as graph:
        (x,) = (v.tensor for v in graph.inputs)
        graph.output(ops.band_part(x, num_lower=None, num_upper=0))
    model = session.load(graph)

    for shape in [(3, 2), (5, 7)]:
        x_np = np.arange(1, shape[0] * shape[1] + 1, dtype=np.float32).reshape(
            shape
        )
        (result,) = execute(model, x_np)
        np.testing.assert_array_equal(result, np.tril(x_np), err_msg=str(shape))
