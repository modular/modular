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
"""Graph helpers shared by the DFly2 contract and wiring test files."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
from max.driver import (
    CPU,
    Buffer,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorValue, ops


def run_graph(graph: Graph, *inputs: np.ndarray) -> list[np.ndarray]:
    """Compiles and runs ``graph`` once, returning each output as numpy."""
    compiled = InferenceSession(devices=[CPU()]).load(graph)
    outputs = compiled.execute(*(Buffer.from_numpy(value) for value in inputs))
    results = []
    for out in outputs:
        assert isinstance(out, Buffer)
        results.append(out.to_numpy())
    return results


class FixedPicks:
    """Replays fixed picks for each block slot, recording positions."""

    def __init__(self, picks: list[int]) -> None:
        self._picks = picks
        self.positions: list[int] = []

    def sample_all(self, logits: TensorValue) -> TensorValue:
        raise NotImplementedError("the serial head samples slot by slot")

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        del token_ids
        self.positions.append(position)
        return ops.constant(
            np.full(int(logits.shape[0]), self._picks[position], np.int64),
            DType.int64,
            logits.device,
        )


class RecordingSampler:
    """Samples one fixed token per slot, recording the logits it read."""

    def __init__(self, batch: int) -> None:
        self._batch = batch
        self.read: list[TensorValue] = []

    def sample_all(self, logits: TensorValue) -> TensorValue:
        raise NotImplementedError("the serial head samples slot by slot")

    def sample_next(
        self,
        logits: TensorValue,
        position: int,
        token_ids: TensorValue | None = None,
    ) -> TensorValue:
        del position, token_ids
        self.read.append(logits)
        return ops.constant(
            np.zeros(self._batch, np.int64), DType.int64, DeviceRef.CPU()
        )


@contextmanager
def virtual_sm100_devices(n_devices: int) -> Iterator[None]:
    """SM100 virtual devices: graph staging with no GPU attached."""
    set_virtual_device_api("cuda")
    set_virtual_device_target_arch("sm_100a")
    set_virtual_device_count(n_devices)
    try:
        yield
    finally:
        set_virtual_device_count(0)
