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
"""A parameter is declared, not valued.

``Module.compile`` replaces every tensor leaf with a declaration of the same
shape, dtype and placement, so a value built for a parameter is discarded.
These check that a declaration carries the shape, dtype and placement the
value would have had, since that is all the graph reads from it.
"""

from __future__ import annotations

from max import tree
from max.driver import CPU
from max.dtype import DType
from max.nn._weight_utils import declaring_parameters, new_parameter
from max.nn.common_layers.quant_ops import quantized_weight
from max.nn.common_layers.quant_tensor import NVFP4Tensor
from max.nn.quant_config import QuantConfig
from max.tensor import Tensor


def _leaves(weight: object) -> list[Tensor]:
    leaves, _ = tree.flatten(weight, leaf=Tensor)
    return list(leaves)


def test_parameters_are_valued_outside_the_context() -> None:
    """A layer built to run eagerly keeps real values to run on."""
    assert _leaves(quantized_weight(16, 32, None))[0].real


def test_the_context_does_not_leak() -> None:
    with declaring_parameters():
        assert not new_parameter((4, 8)).real
    assert new_parameter((4, 8)).real


def test_a_bfloat16_weight_is_declared_not_valued() -> None:
    with declaring_parameters():
        leaves = _leaves(quantized_weight(16, 32, None))
    assert [leaf.real for leaf in leaves] == [False]
    assert [tuple(int(d) for d in leaf.shape) for leaf in leaves] == [(16, 32)]


def test_an_nvfp4_weight_declares_every_leaf(
    nvfp4_quant_config: QuantConfig,
) -> None:
    with declaring_parameters():
        leaves = _leaves(quantized_weight(256, 512, nvfp4_quant_config))
    assert leaves, "an NVFP4 weight has leaves to declare"
    assert not any(leaf.real for leaf in leaves)


def test_a_declaration_matches_the_value_it_replaces(
    nvfp4_quant_config: QuantConfig,
) -> None:
    """The graph reads shape and dtype, so those must agree with the value."""
    with declaring_parameters():
        declared = _leaves(quantized_weight(256, 512, nvfp4_quant_config))
    block_size = nvfp4_quant_config.weight_scale.block_size
    assert block_size is not None
    valued = _leaves(NVFP4Tensor.zeros((256, 512), block_size=block_size))
    assert len(declared) == len(valued)
    for declaration, value in zip(declared, valued, strict=True):
        assert declaration.dtype == value.dtype
        assert tuple(int(d) for d in declaration.shape) == tuple(
            int(d) for d in value.shape
        )


def test_placing_a_declaration_keeps_its_shape_and_dtype() -> None:
    """A parameter is placed while the module is built, before any trace."""
    with declaring_parameters():
        declared = new_parameter((8, 16), DType.bfloat16, CPU())
    placed = declared.to(CPU())
    assert not placed.real
    assert placed.dtype == DType.bfloat16
    assert tuple(int(d) for d in placed.shape) == (8, 16)
