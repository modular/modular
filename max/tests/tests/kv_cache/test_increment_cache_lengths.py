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

"""Graph structure of increment_cache_lengths_from_counts."""

from __future__ import annotations

import re
from typing import Any

import pytest
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, Type
from max.nn.legacy import Signals
from max.pipelines.kv_cache.paged_kv_cache.increment_cache_lengths import (
    increment_cache_lengths_from_counts,
)


def _build_graph(num_devices: int, dp: int) -> Graph:
    devices = [DeviceRef.GPU(i) for i in range(num_devices)]
    signals = Signals(devices) if num_devices > 1 else None
    input_types: list[Type[Any]] = [
        TensorType(DType.uint32, ["batch"], device=devices[0]),
        TensorType(DType.int64, [dp + 1], device=DeviceRef.CPU()),
        *(
            TensorType(DType.uint32, [f"cache_batch_{i}"], device=device)
            for i, device in enumerate(devices)
        ),
        *(signals.input_types() if signals is not None else []),
    ]
    with Graph("increment_cache_lengths", input_types=input_types) as graph:
        increments, splits, *rest = graph.inputs
        cache_lengths = [value.tensor for value in rest[:num_devices]]
        signal_buffers = (
            [value.buffer for value in rest[num_devices:]]
            if signals is not None
            else None
        )
        graph.output(
            *increment_cache_lengths_from_counts(
                increments.tensor,
                splits.tensor,
                cache_lengths,
                signal_buffers,
            )
        )
    return graph


def _slices(graph: Graph) -> list[str]:
    return re.findall(r"\bmo\.slice<\(\) -> (\w+)>", str(graph))


@pytest.mark.parametrize("num_devices", [1, 2])
def test_one_replica_takes_no_slice(num_devices: int) -> None:
    assert _slices(_build_graph(num_devices, dp=1)) == []


def test_each_replica_slices_its_range() -> None:
    assert _slices(_build_graph(num_devices=2, dp=2)) == [
        "length_split_0",
        "length_split_1",
    ]
