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
"""Tests FLUX.2-dev's denoising steps without a denoising cache."""

from __future__ import annotations

import numpy as np
from max.driver import Buffer
from max.pipelines.architectures.flux2_modulev3.flux2_executor import (
    _EverySteps,
)


def test_every_step_runs_the_transformer_on_its_own_inputs() -> None:
    """Without a cache, each host-loop step runs the compiled transformer."""
    calls: list[tuple[Buffer, ...]] = []

    def denoise_compute(*args: Buffer) -> Buffer:
        calls.append(args)
        return Buffer.from_numpy(np.full([1], len(calls), dtype=np.float32))

    latents = Buffer.from_numpy(np.zeros([1, 4, 8], dtype=np.float32))
    noise_pred = _EverySteps(denoise_compute).start(latents)

    timesteps = [
        Buffer.from_numpy(np.full([1], t, dtype=np.float32)) for t in range(3)
    ]
    outputs = [noise_pred(step, latents, timesteps[step]) for step in range(3)]

    assert [args[1] for args in calls] == timesteps
    assert [out.to_numpy().item() for out in outputs] == [1.0, 2.0, 3.0]
