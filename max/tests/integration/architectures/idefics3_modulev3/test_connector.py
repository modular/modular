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
"""Tests for the ModuleV3 Idefics3Connector against the HF reference.

Both share the same random weight; the HF ``Idefics3Connector`` is the
reference. The pixel-shuffle reshape sequence plus the modality projection
are where a wrong permute order or off-by-one would live, so the comparison
runs on a real GPU.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from max import functional as F
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.pipelines.architectures.idefics3_modulev3.model_config import (
    Idefics3VisionConfig,
)
from max.pipelines.architectures.idefics3_modulev3.vision_model.connector import (
    Idefics3Connector,
)
from max.tensor import default_dtype
from transformers.models.idefics3.modeling_idefics3 import (
    Idefics3Connector as PyTorchIdefics3Connector,
)

VISION_HIDDEN_SIZE = 1152
TEXT_HIDDEN_SIZE = 4096
SCALE_FACTOR = 2

TORCH_DTYPE = torch.bfloat16
MAX_DTYPE = DType.bfloat16

# One matmul after the pixel-shuffle reshape; matched at one bf16 eps.
ATOL = torch.finfo(TORCH_DTYPE).eps
RTOL = torch.finfo(TORCH_DTYPE).eps


def _make_max_vision_config() -> Idefics3VisionConfig:
    """Config accepted by Idefics3Connector.__init__."""
    return Idefics3VisionConfig(
        dtype=MAX_DTYPE,
        hidden_size=VISION_HIDDEN_SIZE,
        intermediate_size=4304,
        image_size=364,
        patch_size=14,
        num_channels=3,
        num_attention_heads=16,
        head_dim=VISION_HIDDEN_SIZE // 16,
        layer_norm_eps=1e-6,
        hidden_act="gelu_pytorch_tanh",
        num_hidden_layers=27,
        initializer_range=0.02,
        scale_factor=SCALE_FACTOR,
        text_config_hidden_size=TEXT_HIDDEN_SIZE,
    )


def _make_weights() -> dict[str, torch.Tensor]:
    """Random modality projection weight shared between MAX and the reference."""
    std = 0.02  # initializer_range
    input_size = VISION_HIDDEN_SIZE * (SCALE_FACTOR**2)
    return {
        "modality_projection.proj.weight": std
        * torch.randn(TEXT_HIDDEN_SIZE, input_size, dtype=TORCH_DTYPE)
    }


def _run_ref_connector(
    weights: dict[str, torch.Tensor],
    input_tensor: torch.Tensor,
) -> torch.Tensor:
    """Run the HF reference connector on GPU and return the output on CPU."""
    hf_config = SimpleNamespace(
        scale_factor=SCALE_FACTOR,
        vision_config=SimpleNamespace(hidden_size=VISION_HIDDEN_SIZE),
        text_config=SimpleNamespace(hidden_size=TEXT_HIDDEN_SIZE),
    )
    ref = PyTorchIdefics3Connector(hf_config).cuda().to(TORCH_DTYPE)
    ref.modality_projection.proj.weight.data = weights[
        "modality_projection.proj.weight"
    ].cuda()
    ref.eval()
    with torch.no_grad():
        return ref(input_tensor.cuda()).cpu()


def _build_and_run_max_connector(
    weights: dict[str, torch.Tensor],
    input_tensor: torch.Tensor,
) -> torch.Tensor:
    """Compile the ModuleV3 Idefics3Connector, execute it, return the output."""
    input_shape = tuple(input_tensor.shape)
    device = Accelerator(0)
    with F.lazy(), default_dtype(MAX_DTYPE):
        connector = Idefics3Connector(_make_max_vision_config())
        connector.to(device)

    input_types = (
        TensorType(
            MAX_DTYPE,
            input_shape,
            device=DeviceRef.GPU(),
        ),
    )
    compiled = connector.compile(*input_types, weights=weights)
    result = compiled.execute_raw(Buffer.from_dlpack(input_tensor).to(device))[
        0
    ]
    assert isinstance(result, Buffer)
    return torch.from_dlpack(result).cpu()


@pytest.mark.parametrize(
    "batch_size,seq_len",
    [
        # 26x26 patch grid -> 13x13 tokens after pixel shuffle.
        (1, 676),
        (4, 676),
    ],
)
def test_connector_matches_reference(
    batch_size: int,
    seq_len: int,
) -> None:
    """Verify Idefics3Connector output matches the HF reference.

    Both implementations share the same random weight. The MAX layer is
    compiled with ``precompile_mefs``; the reference runs on GPU.
    """
    # Seed before every draw so a failure is reproducible run to run.
    torch.manual_seed(42)
    input_tensor = torch.randn(
        batch_size, seq_len, VISION_HIDDEN_SIZE, dtype=TORCH_DTYPE
    )
    torch.manual_seed(42)
    weights = _make_weights()
    # MAX first: its compile is recorded on CPU, where the CUDA reference
    # cannot run.
    max_output = _build_and_run_max_connector(weights, input_tensor)
    ref_output = _run_ref_connector(weights, input_tensor)

    expected_seq_len = seq_len // (SCALE_FACTOR**2)
    expected_shape = (batch_size, expected_seq_len, TEXT_HIDDEN_SIZE)

    assert ref_output.shape == expected_shape, (
        f"Reference output shape mismatch: {ref_output.shape} vs {expected_shape}"
    )
    assert max_output.shape == expected_shape, (
        f"MAX output shape mismatch: {max_output.shape} vs {expected_shape}"
    )

    torch.testing.assert_close(ref_output, max_output, rtol=RTOL, atol=ATOL)
