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

"""Verifies TP=2 matches TP=1 for the output head's vocab-parallel lm_head."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from max import functional as F
from max.driver import Accelerator
from max.dtype import DType
from max.nn.common_layers.mesh_axis import TP
from max.pipelines.architectures.kimi_k3_modulev3.layers.output_head import (
    tensor_parallel_lm_head_weight,
)
from max.pipelines.lib.output_tail import gather_vocabulary
from max.tensor import Tensor, default_device
from max.tensor.sharding import DeviceMesh, Replicated


def _kimi_projection(weight: Tensor) -> Callable[[Tensor], Tensor]:
    def project(hidden: Tensor) -> Tensor:
        return F.cast(gather_vocabulary(hidden @ weight.T), DType.float32)

    return project


def _rel_error(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-12))


def test_output_head_tp2_matches_tp1() -> None:
    hidden, vocab = 16, 32
    rng = np.random.default_rng(0)

    input_row_offsets_np = np.array([0, 3, 8], dtype=np.uint32)
    total_seq_len = int(input_row_offsets_np[-1])

    h_np = rng.standard_normal((total_seq_len, hidden)).astype(np.float32)
    lm_head_np = (
        rng.standard_normal((vocab, hidden)) / np.sqrt(hidden)
    ).astype(np.float32)
    # The shared tail gathers each request's last row; the head projects it.
    last_rows_np = h_np[input_row_offsets_np[1:].astype(np.int64) - 1]

    with default_device(Accelerator(0)):
        logits1 = _kimi_projection(Tensor(lm_head_np, dtype=DType.float32))(
            Tensor(last_rows_np, dtype=DType.float32)
        )
        out1 = logits1.to_numpy()

    devices = [Accelerator(0), Accelerator(1)]
    mesh = DeviceMesh(devices=tuple(devices), mesh_shape=(2,), axis_names=(TP,))
    with default_device(mesh):
        lm_head_weight2 = tensor_parallel_lm_head_weight(
            Tensor(lm_head_np, dtype=DType.float32), mesh
        )
        logits2 = _kimi_projection(lm_head_weight2)(
            Tensor(last_rows_np, dtype=DType.float32)
        )
        # `to_numpy` gathers shards itself, so check that the head did.
        assert logits2.placements == (Replicated(),)
        out2 = logits2.to_numpy()

    err = _rel_error(out2, out1)
    assert err < 1e-4, f"output head TP=2 vs TP=1 diverges: rel_error={err}"
