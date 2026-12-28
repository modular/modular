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

"""The ``compile_on_gpu`` marker, under the suite's interpreter-only default.

A marked test compiles the graphs the interpreter refuses; an unmarked one
still fails on the refusal, and the default is interpreter-only again after
the marked test.
"""

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.tensor import Tensor


def _refused_eager_gather() -> Tensor:
    """Runs a gather with uint64 indices, which the interpreter refuses.

    These tests need a dtype gap the interpreter still has. If gather gains
    uint64 indices, use another refused graph here.
    """
    x = Tensor.ones([4], dtype=DType.float32, device=CPU())
    indices = Tensor.zeros([2], dtype=DType.uint64, device=CPU())
    return F.gather(x, indices, axis=0)


def test_unmarked_test_keeps_the_interpreter_only_default() -> None:
    """Without the marker a refused graph fails instead of compiling."""
    with pytest.raises(RuntimeError, match="Unsupported gather"):
        _refused_eager_gather()


@pytest.mark.compile_on_gpu("the interpreter has no gather with uint64 indices")
def test_marked_test_compiles_what_the_interpreter_refuses() -> None:
    """The marker swaps in compile-on-refusal for this test only."""
    out = _refused_eager_gather()
    assert out.dtype == DType.float32
    assert out.real


def test_marker_restores_the_default_after_the_marked_test() -> None:
    """The marked test's backend does not leak into the next test."""
    with pytest.raises(RuntimeError, match="Unsupported gather"):
        _refused_eager_gather()
