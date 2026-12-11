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
"""Executes `ops.pad` on the CPU in its three modes, on 1-D and 2-D inputs.

`constant`, `reflect` and `edge` lower to `mo.pad.constant`,
`mo.pad.reflect` and `mo.pad.repeat`. The symbolic inputs give the outputs
algebraic dims (`n + 3`), so their sizes come from the shape function at run
time. Every graph is compiled by one `load_all`.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import numpy.typing as npt
import pytest
from fusion_utils import execute
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, ops

_MODULE = Module()
_MODES: list[Literal["constant", "reflect", "edge"]] = [
    "constant",
    "reflect",
    "edge",
]
_FILL = 6.0

_1D = np.array([1, 2, 3], dtype=np.float32)
_2D = np.array([[1, 2], [3, 4]], dtype=np.float32)

# (name, input shape in the graph, paddings, input executed).
_CASES: list[
    tuple[str, list[int | str], list[int], npt.NDArray[np.float32]]
] = [
    ("1d", [3], [1, 2], _1D),
    ("2d", [2, 2], [1, 1, 1, 1], _2D),
    ("1d_symbolic", ["n"], [1, 2], _1D),
    ("2d_symbolic", ["m", "n"], [1, 1, 1, 1], _2D),
]

for _name, _shape, _paddings, _ in _CASES:
    with Graph(
        f"pad_{_name}",
        input_types=[TensorType(DType.float32, _shape, device=DeviceRef.CPU())],
        module=_MODULE,
    ) as _graph:
        (_x,) = (v.tensor for v in _graph.inputs)
        _graph.output(
            *(ops.pad(_x, _paddings, mode=m, value=_FILL) for m in _MODES)
        )


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


@pytest.mark.parametrize(
    ("name", "paddings", "x"),
    [(c[0], c[2], c[3]) for c in _CASES],
    ids=[c[0] for c in _CASES],
)
def test_pad_matches_numpy(
    models: dict[str, Model],
    name: str,
    paddings: list[int],
    x: npt.NDArray[np.float32],
) -> None:
    """Checks each pad mode against `np.pad`."""
    widths = list(zip(paddings[::2], paddings[1::2], strict=True))
    results = execute(models[f"pad_{name}"], x)
    for mode, result in zip(_MODES, results, strict=True):
        expected = (
            np.pad(x, widths, mode="constant", constant_values=_FILL)
            if mode == "constant"
            else np.pad(x, widths, mode=mode)
        )
        np.testing.assert_array_equal(result, expected, err_msg=mode)
