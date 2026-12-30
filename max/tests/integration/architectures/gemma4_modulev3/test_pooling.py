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
"""Tests for Gemma4 ModuleV3 vision pooling.

The pooler gathers each output token's patches through
``compute_pool_gather_index`` and averages them.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from conftest import (
    VISION_DEFAULT_OUTPUT_LENGTH,
    VISION_HIDDEN_SIZE,
    VISION_POOLING_KERNEL_SIZE,
    TorchGemma4VisionPooler,
)
from max import functional as F
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.pipelines.architectures.gemma4_modulev3.vision_model.pooling import (
    Gemma4VisionPooler,
    compute_pool_gather_index,
)
from max.tensor import default_dtype

TORCH_DTYPE = torch.bfloat16
MAX_DTYPE = DType.bfloat16

_INPUT_SEQ_LEN = VISION_DEFAULT_OUTPUT_LENGTH * VISION_POOLING_KERNEL_SIZE**2
_GRID_W = 42
_GRID_H = 60


def _make_grid(w: int, h: int) -> np.ndarray:
    """Build a regular (x, y) patch-position grid, shape [w*h, 2]."""
    return np.array(
        [[x, y] for y in range(h) for x in range(w)],
        dtype=np.int32,
    )


# ---------------------------------------------------------------------------
# Gemma4VisionPooler (ModuleV3) vs torch reference forward
# ---------------------------------------------------------------------------


def _pool_inputs(
    positions_list: list[np.ndarray], out_lens: list[int], k: int
) -> np.ndarray:
    """Build the ``pool_gather_index`` input from grids.

    Mirrors what ``pack_vision_buffers`` ships to the vision model: a
    per-output gather table ``[num_pooled, k**2]`` of patch indices.
    """
    return compute_pool_gather_index(positions_list, out_lens, k)


class TestGemma4VisionPooler:
    """Tests for the ModuleV3 Gemma4VisionPooler module (gather pooling)."""

    @staticmethod
    def _run(
        hidden: torch.Tensor,
        pool_gather_index: np.ndarray,
        k: int,
    ) -> torch.Tensor:
        """Compile + execute the pooler on GPU, return bf16 output."""
        _, hidden_size = hidden.shape
        device = Accelerator(0)
        with F.lazy(), default_dtype(MAX_DTYPE):
            pooler = Gemma4VisionPooler(
                hidden_size=hidden_size, pooling_kernel_size=k
            )
            pooler.to(device)

        input_types = (
            TensorType(MAX_DTYPE, tuple(hidden.shape), device=DeviceRef.GPU()),
            TensorType(
                DType.int32,
                tuple(pool_gather_index.shape),
                device=DeviceRef.GPU(),
            ),
        )
        compiled = pooler.compile(*input_types, weights={})
        result = compiled.execute_raw(
            Buffer.from_dlpack(hidden).to(device),
            Buffer.from_numpy(pool_gather_index).to(device),
        )[0]
        assert isinstance(result, Buffer)
        return torch.from_dlpack(result).cpu().float().to(TORCH_DTYPE)

    def test_output_shape(self) -> None:
        """Pooler output must be [num_pooled, hidden_size]."""
        hidden_size = 16
        k = 3
        positions_np = _make_grid(6, 6)  # 36 patches -> 4 pooled (k=3)
        gather_index = _pool_inputs([positions_np], [4], k)

        h = torch.randn(36, hidden_size, dtype=TORCH_DTYPE)
        out = self._run(h, gather_index, k)
        assert out.shape == (4, hidden_size)

    def test_matches_dense_matmul(self) -> None:
        """Gather pooling must equal the block-diagonal ``(W @ h) * scale``."""
        hidden_size = 16
        k = 2
        pos1, pos2 = _make_grid(4, 4), _make_grid(6, 6)
        out1, out2 = 4, 9
        total_patches = pos1.shape[0] + pos2.shape[0]

        torch.manual_seed(5)
        h = torch.randn(total_patches, hidden_size, dtype=TORCH_DTYPE)

        gather_index = _pool_inputs([pos1, pos2], [out1, out2], k)

        # Each output row averages its gathered patches over k**2; slots equal
        # to total_patches are padding.
        weights = np.zeros((gather_index.shape[0], total_patches), np.float32)
        for row, patch_ids in enumerate(gather_index):
            weights[row, patch_ids[patch_ids < total_patches]] = 1.0 / k**2
        dense = (
            torch.from_numpy(weights).float()
            @ h.float()
            * math.sqrt(hidden_size)
        ).to(TORCH_DTYPE)

        out = self._run(h, gather_index, k)

        torch.testing.assert_close(out, dense, rtol=2e-2, atol=2e-2)

    def test_values_match_torch_reference(self) -> None:
        """Full pooler output must match torch reference forward."""
        hidden_size = 16
        output_length = 4
        k = 3
        positions_np = _make_grid(6, 6)
        input_seq_len = positions_np.shape[0]

        torch.manual_seed(42)
        x = torch.randn(1, input_seq_len, hidden_size, dtype=TORCH_DTYPE)

        torch_pooler = TorchGemma4VisionPooler(hidden_size, output_length)
        ref_output, _ = torch_pooler(
            x,
            torch.from_numpy(positions_np).unsqueeze(0),
            torch.ones(1, output_length, dtype=torch.bool),
            output_length,
        )

        gather_index = _pool_inputs([positions_np], [output_length], k)
        out = self._run(x[0], gather_index, k)

        torch.testing.assert_close(out, ref_output[0], rtol=2e-2, atol=2e-2)

    def test_scale_factor(self) -> None:
        """Output must be scaled by sqrt(hidden_size) / k**2 over each bin."""
        hidden_size = 16
        k = 2
        # 2x2 grid pools (k=2) to a single bin of all 4 patches.
        positions_np = _make_grid(2, 2)
        gather_index = _pool_inputs([positions_np], [1], k)

        torch.manual_seed(1)
        h = torch.randn(4, hidden_size, dtype=TORCH_DTYPE)
        out = self._run(h, gather_index, k)

        # output[0] = mean-pool(all 4 patches) * sqrt(hidden); gather sums the
        # 4 rows then scales by sqrt(hidden) * 1/k**2.
        ref = (
            h.float().sum(dim=0, keepdim=True)
            * math.sqrt(hidden_size)
            / (k * k)
        ).to(TORCH_DTYPE)
        torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)

    def test_ragged_two_images(self) -> None:
        """Pooler with ragged block-diagonal pooling for two images."""
        hidden_size = 16
        k = 2
        pos1, pos2 = _make_grid(4, 4), _make_grid(6, 6)
        n1, out1 = 16, 4
        out2 = 9
        total_patches = n1 + pos2.shape[0]

        torch.manual_seed(77)
        h = torch.randn(total_patches, hidden_size, dtype=TORCH_DTYPE)

        gather_index = _pool_inputs([pos1, pos2], [out1, out2], k)
        out = self._run(h, gather_index, k)

        torch_pooler1 = TorchGemma4VisionPooler(hidden_size, out1)
        torch_pooler2 = TorchGemma4VisionPooler(hidden_size, out2)
        ref1, _ = torch_pooler1(
            h[:n1].unsqueeze(0).clone(),
            torch.from_numpy(pos1).unsqueeze(0),
            torch.ones(1, out1, dtype=torch.bool),
            out1,
        )
        ref2, _ = torch_pooler2(
            h[n1:].unsqueeze(0).clone(),
            torch.from_numpy(pos2).unsqueeze(0),
            torch.ones(1, out2, dtype=torch.bool),
            out2,
        )
        ref_combined = torch.cat([ref1[0], ref2[0]], dim=0)

        torch.testing.assert_close(out, ref_combined, rtol=2e-2, atol=2e-2)

    def test_production_dimensions(self) -> None:
        """End-to-end test with gemma-4-31B-it production dimensions."""
        hidden_size = VISION_HIDDEN_SIZE
        input_seq_len = _INPUT_SEQ_LEN
        output_length = VISION_DEFAULT_OUTPUT_LENGTH
        k = VISION_POOLING_KERNEL_SIZE

        positions_np = _make_grid(_GRID_W, _GRID_H)
        assert positions_np.shape == (input_seq_len, 2)

        torch.manual_seed(7)
        x = torch.randn(1, input_seq_len, hidden_size, dtype=TORCH_DTYPE)
        torch_pooler = TorchGemma4VisionPooler(hidden_size, output_length)
        ref_output, _ = torch_pooler(
            x,
            torch.from_numpy(positions_np).unsqueeze(0),
            torch.ones(1, output_length, dtype=torch.bool),
            output_length,
        )

        gather_index = _pool_inputs([positions_np], [output_length], k)
        out = self._run(x[0], gather_index, k)

        torch.testing.assert_close(out, ref_output[0], rtol=5e-2, atol=0.07)
