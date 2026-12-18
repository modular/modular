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
"""Checks for the Kimi K3 head projection, run on the CPU.

The projection is the only Kimi-specific part of the output head, and the
shared tail gathers its rows. These checks pin the contract the head has:
float32 logits per row, a vocabulary-sharded weight leaves the logits
replicated, and the LAST and ALL rows through the shared tail match an
independent numpy projection of the same bf16 inputs.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.common_layers.mesh_axis import TP
from max.pipelines.architectures.kimi_k3_modulev3.layers.output_head import (
    tensor_parallel_lm_head_weight,
)
from max.pipelines.lib.output_tail import (
    LastRows,
    LogitsHead,
    TapRecorder,
    gather_vocabulary,
    unified_tail,
)
from max.tensor import Tensor, default_device
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_ROWS, _HIDDEN, _VOCAB = 5, 16, 32


def _kimi_projection(weight: Tensor) -> Callable[[Tensor], Tensor]:
    def project(hidden: Tensor) -> Tensor:
        return F.cast(gather_vocabulary(hidden @ weight.T), DType.float32)

    return project


@pytest.fixture
def _eager_cpu_graph() -> Iterator[None]:
    with (
        default_device(CPU()),
        rc.EagerRealizationContext() as ctx,
        rc.realization_context(ctx),
    ):
        yield


@pytest.fixture
def _cpu_default() -> Iterator[None]:
    with default_device(CPU()):
        yield


@pytest.mark.usefixtures("_eager_cpu_graph")
def test_projection_returns_float32_logits_per_row() -> None:
    hidden = Tensor.zeros([_ROWS, _HIDDEN], dtype=DType.bfloat16)
    weight = Tensor.zeros([_VOCAB, _HIDDEN], dtype=DType.bfloat16)

    logits = _kimi_projection(weight)(hidden)

    assert logits.dtype == DType.float32
    assert logits.shape == [_ROWS, _VOCAB]


@pytest.mark.usefixtures("_eager_cpu_graph")
def test_vocabulary_sharded_weight_leaves_replicated_logits() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), (TP,))
    weight = tensor_parallel_lm_head_weight(
        Tensor.zeros([_VOCAB, _HIDDEN], dtype=DType.bfloat16), mesh
    )
    assert weight.placements == (Sharded(0),)
    hidden = Tensor.zeros(
        [_ROWS, _HIDDEN],
        dtype=DType.bfloat16,
        device=DeviceMapping.replicated(mesh),
    )

    logits = _kimi_projection(weight)(hidden)

    assert logits.placements == (Replicated(),)
    assert logits.dtype == DType.float32
    assert logits.shape == [_ROWS, _VOCAB]


def _reference_project(h: np.ndarray, lm_head_weight: np.ndarray) -> np.ndarray:
    """Projects in float64 from the bf16-rounded values the op reads."""
    return h.astype(np.float64) @ lm_head_weight.astype(np.float64).T


def _bf16_inputs(
    seed: int, rows: int, hidden: int, vocab: int
) -> tuple[Tensor, Tensor, np.ndarray, np.ndarray]:
    """Returns bf16 hidden rows and weight, with their float32 readbacks."""
    rng = np.random.default_rng(seed)
    h = Tensor(
        rng.standard_normal((rows, hidden)).astype(np.float32),
        dtype=DType.float32,
    ).cast(DType.bfloat16)
    weight = Tensor(
        (rng.standard_normal((vocab, hidden)) / np.sqrt(hidden)).astype(
            np.float32
        ),
        dtype=DType.float32,
    ).cast(DType.bfloat16)
    return (
        h,
        weight,
        h.cast(DType.float32).to_numpy(),
        weight.cast(DType.float32).to_numpy(),
    )


def _relative_error(actual: np.ndarray, expected: np.ndarray) -> float:
    return float(
        np.max(np.abs(actual - expected)) / max(np.max(np.abs(expected)), 1e-12)
    )


@pytest.mark.usefixtures("_cpu_default")
def test_last_rows_match_an_independent_reference() -> None:
    """The shared tail's LAST rows, projected, match numpy on the last row
    of each sequence."""
    hidden, vocab = 16, 37
    offsets_np = np.array([0, 3, 8], dtype=np.uint32)
    h, weight, h_np, weight_np = _bf16_inputs(0, 8, hidden, vocab)
    offsets = Tensor(offsets_np, dtype=DType.uint32)

    outputs = unified_tail(
        h,
        LastRows(offsets),
        TapRecorder(()),
        LogitsHead(norm=None, project=_kimi_projection(weight)),
        input_row_offsets=offsets,
    )
    logits = outputs.logits

    assert logits.dtype == DType.float32
    assert logits.shape == [2, vocab]
    expected = _reference_project(h_np[offsets_np[1:] - 1], weight_np)
    error = _relative_error(logits.to_numpy(), expected)
    assert error < 1e-2, f"last-row logits diverge: rel_error={error}"


@pytest.mark.usefixtures("_cpu_default")
def test_all_rows_match_an_independent_reference() -> None:
    """Every row of the batch, projected, matches numpy."""
    hidden, vocab, total_seq_len = 12, 29, 6
    h, weight, h_np, weight_np = _bf16_inputs(1, total_seq_len, hidden, vocab)
    rows = Tensor(np.arange(total_seq_len, dtype=np.int32), dtype=DType.int32)

    outputs = unified_tail(
        h,
        rows,
        TapRecorder(()),
        LogitsHead(norm=None, project=_kimi_projection(weight)),
    )
    logits = outputs.logits

    assert logits.dtype == DType.float32
    assert logits.shape == [total_seq_len, vocab]
    expected = _reference_project(h_np, weight_np)
    error = _relative_error(logits.to_numpy(), expected)
    assert error < 1e-2, f"all-row logits diverge: rel_error={error}"
