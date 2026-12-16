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
"""Tests transforms composed with each other.

The per-op checks live in ``test_vjp.py``. These cases test what only
nesting reaches: levels kept apart.
"""

from __future__ import annotations

import numpy as np
import pytest
from max import functional as F
from max.functional.dispatch import _top
from max.tensor import Tensor
from max.transforms import grad, remat
from transform_cases import assert_matches, uniform


def test_nested_transforms_keep_their_levels_apart() -> None:
    # d/dx [x * d/dy (x + y)] is 1. If the inner transform also
    # differentiated x, the result would be 2 (perturbation confusion).
    x, y = Tensor(uniform(3)), Tensor(uniform(3))

    def inner_grad(x: Tensor) -> Tensor:
        return grad(lambda y: F.sum(x + y, axis=None))(y)

    assert_matches(
        grad(lambda x: F.sum(x * inner_grad(x), axis=None))(x), np.ones(3)
    )


def test_a_leaked_tensor_is_refused_and_errors_restore_the_stack() -> None:
    x = Tensor(uniform(3))
    leaked: list[Tensor] = []

    def keeps(x: Tensor) -> Tensor:
        leaked.append(x)
        return F.sum(x * x, axis=None)

    grad(keeps)(x)
    # With no transform running the op runs its body, which reads the data.
    with pytest.raises(TypeError, match="its transform has returned"):
        F.add(leaked[0], x)

    # remat sees a traced tensor only as an operand or as a weight of a
    # module; a plain closure over one is refused the same way.
    with pytest.raises(TypeError, match="without receiving it"):
        grad(lambda w: F.sum(remat(lambda y: y * w)(x), axis=None))(x)

    def fails(x: Tensor) -> Tensor:
        raise RuntimeError("inside")

    bottom = _top.get()
    with pytest.raises(RuntimeError, match="inside"):
        grad(grad(fails))(Tensor(uniform(3)))
    assert _top.get() is bottom
