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
"""The fused Beam + DFlash2 graph traced with its step dims pinned.

A static-shape backend traces the fused graph once per step shape, so the
driver, the samplers and the drafter read the batch size and the draft width
off their inputs. The graph stages on a CPU mesh and never compiles.
"""

from __future__ import annotations

import dataclasses
import re
from typing import Any

import pytest
from beam_dflash2_fixtures import (
    DRAFTS,
    build_module,
    build_parts,
    fake_weights,
    graph_name,
)
from max import functional as F
from max import tree
from max.driver import CPU
from max.dtype import DType
from max.graph import BufferType, DeviceRef, SymbolicDim, TensorType
from max.nn import _graph_ops as kernels
from max.tensor import default_device, default_dtype

_STEP_DIMS = ("batch_size", "num_steps")
_PINS = {
    "total_seq_len": 2,
    "input_row_offsets_len": 3,
    "batch_size": 2,
    "num_steps": DRAFTS,
}


def _is_type(value: object) -> bool:
    return isinstance(value, (TensorType, BufferType))


def _pin(value: Any) -> Any:
    shape = [
        _PINS.get(dim.name, dim) if isinstance(dim, SymbolicDim) else dim
        for dim in value.shape
    ]
    return dataclasses.replace(value, shape=shape)


def _input_dims(arguments: Any) -> set[str]:
    return {
        dim.name
        for leaf in tree.leaves(arguments, leaf=_is_type)
        for dim in leaf.shape
        if isinstance(dim, SymbolicDim)
    }


def _stage(pinned: bool) -> tuple[Any, str]:
    config, draft, kv_tree = build_parts([DeviceRef.CPU()])
    module = build_module(config, draft, kv_tree)
    weights = fake_weights(module)
    kernels._is_sm10x_gpu = lambda: True
    arguments = module.driver_call().arguments
    if pinned:
        arguments = tree.map(_pin, arguments, leaf=_is_type)
    with default_dtype(DType.bfloat16), default_device(CPU()):
        with F.lazy():
            graph, _ = module.stage(
                *arguments,
                weights=weights,
                name=graph_name(),
                allow_subgraphs=True,
            )
            return arguments, str(graph)


@pytest.mark.parametrize("pinned", [False, True])
def test_the_step_dims_follow_the_inputs(pinned: bool) -> None:
    """A pinned trace names no symbolic batch size or draft width anywhere.
    An unpinned trace keeps both."""
    arguments, text = _stage(pinned)
    named = {name for name in _STEP_DIMS if re.search(rf"\b{name}\b", text)}
    if pinned:
        assert not _input_dims(arguments) & set(_PINS)
        assert not named
    else:
        assert set(_STEP_DIMS) <= _input_dims(arguments)
        assert named == set(_STEP_DIMS)
