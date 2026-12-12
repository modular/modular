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
from max.driver import CPU
from max.dtype import DType
from max.tensor import Tensor


def _refused_eager_cast() -> Tensor:
    """Runs a bf16 CPU cast, which the interpreter does not support on CPU."""
    x = Tensor.ones([4], dtype=DType.bfloat16, device=CPU())
    return x.cast(DType.float32)


def test_unmarked_test_keeps_the_interpreter_only_default() -> None:
    """Without the marker a refused graph fails instead of compiling."""
    with pytest.raises(RuntimeError, match="Unsupported cast"):
        _refused_eager_cast()


@pytest.mark.compile_on_gpu("the interpreter has no bf16 cast on CPU")
def test_marked_test_compiles_what_the_interpreter_refuses() -> None:
    """The marker swaps in compile-on-refusal for this test only."""
    out = _refused_eager_cast()
    assert out.dtype == DType.float32
    assert out.real


def test_marker_restores_the_default_after_the_marked_test() -> None:
    """The marked test's backend does not leak into the next test."""
    with pytest.raises(RuntimeError, match="Unsupported cast"):
        _refused_eager_cast()
