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
"""Which kernel the MTP draft's grouped matmul op runs.

At a two-row estimate the op runs its stream-K kernel; past the estimate
bound it runs the production grouped matmul. The kernel's numerics are the
Moka port tests'.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from max import driver
from max.driver import CPU, Accelerator, Buffer, LaunchTraceEntry
from max.dtype import DType
from max.pipelines.architectures.glm5_next.layers.draft_moe import (
    draft_grouped_matmul,
)
from max.tensor import Tensor
from max.tensor.realization_context import lazy

_ROWS_PER_GROUP = [1, 0, 3, 17, 0, 2, 0, 5]
_EXPERT_IDS = [5, 2, 7, 0, 1, 3, 6, 4]
_TAIL = 9
_N = 256
_K = 512


def _to_device(t: np.ndarray, device: Accelerator | CPU) -> Tensor:
    return Tensor(storage=Buffer.from_numpy(t).to(device))


def _bf16(t: torch.Tensor, device: Accelerator) -> Tensor:
    data = Buffer.from_numpy(t.view(torch.int16).numpy()).to(device)
    return Tensor(storage=data.view(DType.bfloat16))


@pytest.mark.parametrize(
    ("estimated_rows", "stream_k"),
    [(2, True), (40, False)],
    ids=["stream_k", "production"],
)
def test_draft_grouped_matmul(estimated_rows: int, stream_k: bool) -> None:
    device = Accelerator()
    generator = torch.Generator().manual_seed(53)
    groups = len(_ROWS_PER_GROUP)
    live = sum(_ROWS_PER_GROUP)
    starts = np.cumsum([0, *_ROWS_PER_GROUP]).astype(np.uint32)
    x = torch.randn(live + _TAIL, _K, generator=generator).bfloat16()
    w = torch.randn(groups, _N, _K, generator=generator).bfloat16()

    args = (
        _bf16(x, device),
        _bf16(w, device),
        _to_device(starts, device),
        _to_device(np.array(_EXPERT_IDS, dtype=np.int32), device),
        _to_device(
            np.array([max(_ROWS_PER_GROUP), groups], dtype=np.uint32), device
        ),
        _to_device(np.array(estimated_rows, dtype=np.uint32), CPU()),
    )

    def run() -> torch.Tensor:
        with lazy():
            out = draft_grouped_matmul(*args)
        return torch.from_dlpack(out).cpu()

    run()
    with driver.launch_trace() as entries:
        got = run()
    kernels = [
        e.name
        for e in entries
        if e.kind == LaunchTraceEntry.OperationKind.KERNEL_LAUNCH
    ]
    # The kernel's name is its module's, mangled.
    ran = any("glm53_draft_moe" in n for n in kernels)
    assert ran == stream_k, kernels

    assert tuple(got.shape) == (live + _TAIL, _N)
