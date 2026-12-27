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
"""Checks that FLUX.2's executor compiles a float32 checkpoint in MAX Serve.

FLUX.2-dev's VAE checkpoint is float32 and the pipeline runs it in
bfloat16. MAX Serve builds the pipeline in a daemonic model worker, which
can't start the child process an eager cast compiles in.
"""

from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.graph.weights import WeightData
from max.nn import Module, module_dataclass
from max.pipelines.architectures.flux2_modulev3.flux2_executor import (
    _checkpoint_weights,
)
from max.pipelines.lib.weight_loader import dict_loader
from max.pipelines.weights import AUTO_CAST_ENV_VAR
from max.tensor import Tensor


@module_dataclass
class _Shift(Module[[Tensor], Tensor]):
    weight: Tensor

    def forward(self, x: Tensor) -> Tensor:
        return x + self.weight


def _compile_float32_checkpoint() -> None:
    """Compiles a bfloat16 module from a float32 checkpoint, as serve does."""
    with F.lazy():
        module = _Shift(
            weight=Tensor.zeros([2], dtype=DType.bfloat16, device=CPU())
        )
    loader = dict_loader(
        {"weight": WeightData.from_numpy(np.ones(2, np.float32), "weight")}
    )
    module.compile(
        TensorType(DType.bfloat16, [2], DeviceRef.CPU()),
        weights=_checkpoint_weights(module, loader),
        auto_cast=True,
    )


def test_float32_checkpoint_compiles_in_a_daemonic_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The default eager executor, which background-compiles in a child.
    monkeypatch.setenv("MAX_EAGER_EXECUTOR", "composite")
    monkeypatch.delenv(AUTO_CAST_ENV_VAR, raising=False)
    worker = mp.get_context("spawn").Process(
        target=_compile_float32_checkpoint, daemon=True
    )
    worker.start()
    worker.join(timeout=600)
    assert worker.exitcode == 0, "see the worker's traceback on stderr"
