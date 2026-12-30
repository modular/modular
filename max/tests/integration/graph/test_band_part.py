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
"""Executes `ops.band_part` on the CPU over a batch of matrices of rank 2 to 4.

Every graph keeps the lower triangle (`num_lower=None, num_upper=0`), with
`exclude` false and true, and is compiled by one `load_all`.
"""

from __future__ import annotations

import numpy as np
import pytest
from fusion_utils import execute
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, Module, TensorType, ops

_MODULE = Module()

# (name, input shape in the graph, shape executed).
_CASES: list[tuple[str, list[int | str], tuple[int, ...]]] = [
    ("rank_2_static", [3, 2], (3, 2)),
    ("rank_2_symbolic", ["m", "n"], (3, 2)),
    ("rank_3_symbolic", ["b", "m", "n"], (1, 3, 3)),
    ("rank_4_symbolic", ["a", "b", "m", "n"], (3, 1, 2, 2)),
]

for _name, _shape, _ in _CASES:
    with Graph(
        f"band_part_{_name}",
        input_types=[TensorType(DType.float32, _shape, device=DeviceRef.CPU())],
        module=_MODULE,
    ) as _graph:
        (_x,) = (v.tensor for v in _graph.inputs)
        _graph.output(
            ops.band_part(_x, num_lower=None, num_upper=0, exclude=False),
            ops.band_part(_x, num_lower=None, num_upper=0, exclude=True),
        )


@pytest.fixture(scope="module")
def models(session: InferenceSession) -> dict[str, Model]:
    return session.load_all(_MODULE)


@pytest.mark.parametrize(("name", "shape"), [(c[0], c[2]) for c in _CASES])
def test_band_part_lower_triangle(
    models: dict[str, Model], name: str, shape: tuple[int, ...]
) -> None:
    """Checks that band_part keeps the lower triangle of every matrix in the
    batch, and with `exclude` keeps its complement.
    """
    x = np.arange(1, np.prod(shape) + 1, dtype=np.float32).reshape(shape)
    lower, excluded = execute(models[f"band_part_{name}"], x)
    np.testing.assert_array_equal(lower, np.tril(x))
    np.testing.assert_array_equal(excluded, x - np.tril(x))
