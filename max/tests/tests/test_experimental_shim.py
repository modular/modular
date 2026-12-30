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
"""Tests the ``max.experimental`` MAX 26.8 removal shim.

Removed experimental imports must fail with a migration message without
shadowing the ``torch`` and ``cascade`` integrations that remain.
"""

from __future__ import annotations

import importlib

import max.experimental
import max.experimental.cascade
import max.experimental.torch
import pytest
from max.experimental import _removed
from max.experimental.cascade import CascadePipeline
from max.experimental.torch import CustomOpLibrary

# The published experimental-to-core moves. This table is the test's oracle,
# written out here on purpose so it cannot agree with the shim by construction.
_REPLACEMENTS = {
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

# Removed APIs the core surface does not replace, with a pointer their error
# must carry.
_NO_REPLACEMENT = {
    "distributed": "max.tensor.sharding",
    "executor": "max.tensor.compilation",
}

# Removed names the experimental package published as importable submodules.
# ``Tensor`` and ``CustomOp`` were attributes only, and the two private helpers
# stayed table-only, so none of those has a stub module.
_SUBMODULES = [
    "compilation",
    "compile_pool",
    "custom",
    "distributed",
    "distributed_functional",
    "executor",
    "functional",
    "nn",
    "random",
    "realization_context",
    "sharding",
    "support",
    "tensor",
    "tensor_spec_serialization",
    "testing",
    "validation",
]


def _resolve(dotted: str) -> object:
    """Imports the longest importable prefix of a dotted path."""
    parts = dotted.split(".")
    error: ModuleNotFoundError | None = None
    for end in range(len(parts), 0, -1):
        try:
            found: object = importlib.import_module(".".join(parts[:end]))
        except ModuleNotFoundError as exc:
            error = error or exc
            continue
        for attr in parts[end:]:
            found = getattr(found, attr)
        return found
    assert error is not None
    raise error


def test_torch_integration_still_imports() -> None:
    assert isinstance(CustomOpLibrary, type)


def test_cascade_integration_still_imports() -> None:
    assert isinstance(CascadePipeline, type)


def test_removal_table_matches_the_published_surface() -> None:
    assert _removed.REPLACEMENTS == _REPLACEMENTS
    assert set(_removed.NO_REPLACEMENT) == set(_NO_REPLACEMENT)
    for name, pointer in _NO_REPLACEMENT.items():
        assert pointer in _removed.NO_REPLACEMENT[name]
    published = set(_REPLACEMENTS) | set(_NO_REPLACEMENT)
    stub_only = {"CustomOp", "Tensor", "_passes", "_tensor_repr"}
    assert set(_SUBMODULES) == published - stub_only


def test_removed_submodule_attribute_names_its_replacement() -> None:
    with pytest.raises(ModuleNotFoundError) as exc_info:
        from max.experimental import nn  # noqa: F401

    assert exc_info.value.name == "max.experimental.nn"
    message = str(exc_info.value)
    assert "max.experimental.nn was graduated in MAX 26.8" in message
    assert "Use max.nn instead" in message


def test_from_import_of_a_removed_submodule_raises() -> None:
    # The documented experimental spelling. exec keeps mypy from resolving a
    # name the stub module intentionally does not define.
    with pytest.raises(
        ModuleNotFoundError, match=r"Use max\.nn instead"
    ) as exc_info:
        exec("from max.experimental.nn import Module", {})

    assert exc_info.value.name == "max.experimental.nn"


@pytest.mark.parametrize("name", _SUBMODULES)
def test_direct_submodule_import_raises_the_migration_error(name: str) -> None:
    with pytest.raises(ModuleNotFoundError) as exc_info:
        importlib.import_module(f"max.experimental.{name}")

    assert exc_info.value.name == f"max.experimental.{name}"
    message = str(exc_info.value)
    if name in _REPLACEMENTS:
        assert "was graduated in MAX 26.8" in message
    else:
        assert "was removed in MAX 26.8 without a direct replacement" in message
    target = _REPLACEMENTS.get(name) or _NO_REPLACEMENT[name]
    assert target in message


def test_custom_op_api_names_its_replacement() -> None:
    name = "custom"
    with pytest.raises(ModuleNotFoundError) as exc_info:
        getattr(max.experimental, name)

    assert "max.functional.custom_op" in str(exc_info.value)


def test_no_replacement_names_say_so() -> None:
    for name, pointer in _NO_REPLACEMENT.items():
        with pytest.raises(ModuleNotFoundError) as exc_info:
            getattr(max.experimental, name)
        assert exc_info.value.name == f"max.experimental.{name}"
        message = str(exc_info.value)
        assert f"max.experimental.{name} was removed in MAX 26.8" in message
        assert "without a direct replacement" in message
        assert pointer in message


def test_executor_says_executors_are_internal() -> None:
    name = "executor"
    with pytest.raises(ModuleNotFoundError) as exc_info:
        getattr(max.experimental, name)

    message = str(exc_info.value)
    assert "Executors are internal in 26.8" in message
    assert "max.tensor.compilation" in message


def test_every_replacement_resolves() -> None:
    for name, replacement in _removed.REPLACEMENTS.items():
        assert _resolve(replacement) is not None, (
            f"{name} points at missing {replacement}"
        )


def test_unknown_name_raises_attribute_error() -> None:
    # The import system probes the package with hasattr, which must still see
    # a plain missing attribute.
    name = "not_an_api"
    with pytest.raises(AttributeError):
        getattr(max.experimental, name)
