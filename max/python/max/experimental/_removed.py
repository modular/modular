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
"""Holds the ``max.experimental`` removal table and the error it raises."""

from __future__ import annotations

from typing import NoReturn

# Removed experimental name -> the core API path that replaces it.
REPLACEMENTS: dict[str, str] = {
    "CustomOp": "max.functional.custom_op.CustomOp",
    "Tensor": "max.tensor.Tensor",
    "_passes": "max.tensor._passes",
    "_tensor_repr": "max.tensor._tensor_repr",
    "compilation": "max.tensor.compilation",
    "compile_pool": "max.tensor.compile_pool",
    "custom": "max.functional.custom_op",
    "distributed_functional": "max.functional",
    "functional": "max.functional",
    "nn": "max.nn",
    "random": "max.functional.random",
    "realization_context": "max.tensor.realization_context",
    "sharding": "max.tensor.sharding",
    "support": "max.tensor.support",
    "tensor": "max.tensor",
    "tensor_spec_serialization": "max.tensor.tensor_spec_serialization",
    "testing": "max.tensor.testing",
    "validation": "max.tensor.validation",
}

# Removed experimental name -> guidance, for APIs the core surface does not
# replace.
NO_REPLACEMENT: dict[str, str] = {
    "distributed": "Device meshes and placements are in max.tensor.sharding.",
    "executor": (
        "Executors are internal in 26.8; use max.tensor.compilation for"
        " ahead-of-time compilation."
    ),
}


def raise_removed(name: str) -> NoReturn:
    """Raises error for experimental symbols graduated into the core API."""
    if name in REPLACEMENTS:
        raise ModuleNotFoundError(
            f"max.experimental.{name} was graduated in MAX 26.8."
            f" Use {REPLACEMENTS[name]} instead.",
            name=f"max.experimental.{name}",
        )
    if name in NO_REPLACEMENT:
        raise ModuleNotFoundError(
            f"max.experimental.{name} was removed in MAX 26.8 without a"
            f" direct replacement. {NO_REPLACEMENT[name]}",
            name=f"max.experimental.{name}",
        )
    raise AssertionError(f"{name} is not in the removed-name table")
