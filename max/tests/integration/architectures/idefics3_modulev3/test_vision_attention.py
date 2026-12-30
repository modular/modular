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
"""Tests for the ModuleV3 Idefics3VisionAttention against the HF reference.

Both share the same random weights; the HF ``Idefics3VisionAttention`` (eager
attention) is the reference. The layer feeds the shared flash-attention op,
so a head-layout, scale, or mask-variant mistake in the layer -- not the
kernel -- is what the comparison catches.
"""

from __future__ import annotations

import torch
from max import functional as F
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.pipelines.architectures.idefics3_modulev3.vision_model.attention import (
    Idefics3VisionAttention,
)
from max.tensor import default_dtype
from transformers.models.idefics3.configuration_idefics3 import (
    Idefics3VisionConfig as HFVisionConfig,
)
from transformers.models.idefics3.modeling_idefics3 import (
    Idefics3VisionAttention as PyTorchIdefics3VisionAttention,
)

# Idefics3 vision config (from HuggingFace).
HIDDEN_SIZE = 1152
NUM_ATTENTION_HEADS = 16
INITIALIZER_RANGE = 0.02

TORCH_DTYPE = torch.bfloat16
MAX_DTYPE = DType.bfloat16

# Flash vs. eager attention in bf16; the bounds the reference matches.
ATOL = 8 * torch.finfo(TORCH_DTYPE).eps
RTOL = 2 * torch.finfo(TORCH_DTYPE).eps


def _make_hf_vision_config() -> HFVisionConfig:
    """Config accepted by the HF Idefics3VisionAttention."""
    return HFVisionConfig(
        hidden_size=HIDDEN_SIZE,
        num_attention_heads=NUM_ATTENTION_HEADS,
        layer_norm_eps=1e-06,
        hidden_act="gelu_pytorch_tanh",
        intermediate_size=4304,
        image_size=364,
        patch_size=14,
        num_channels=3,
        num_hidden_layers=27,
        initializer_range=INITIALIZER_RANGE,
        attention_dropout=0.0,
        attn_implementation="eager",
    )


def _make_weights() -> dict[str, torch.Tensor]:
    """Random attention weights shared between MAX and the reference."""
    return {
        "q_proj.weight": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, dtype=TORCH_DTYPE),
        "k_proj.weight": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, dtype=TORCH_DTYPE),
        "v_proj.weight": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, dtype=TORCH_DTYPE),
        "q_proj.bias": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, dtype=TORCH_DTYPE),
        "k_proj.bias": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, dtype=TORCH_DTYPE),
        "v_proj.bias": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, dtype=TORCH_DTYPE),
        "out_proj.weight": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, HIDDEN_SIZE, dtype=TORCH_DTYPE),
        "out_proj.bias": INITIALIZER_RANGE
        * torch.randn(HIDDEN_SIZE, dtype=TORCH_DTYPE),
    }


def _run_ref_attention(
    weights: dict[str, torch.Tensor],
    input_tensor: torch.Tensor,
) -> torch.Tensor:
    """Run the HF reference attention on GPU and return the output on CPU."""
    ref = (
        PyTorchIdefics3VisionAttention(_make_hf_vision_config())
        .cuda()
        .to(TORCH_DTYPE)
    )
    for name, value in weights.items():
        proj_name, _, param_name = name.partition(".")
        getattr(getattr(ref, proj_name), param_name).data = value.cuda()
    ref.eval()
    with torch.no_grad():
        return ref(input_tensor.cuda())[0].cpu()


def _build_and_run_max_attention(
    weights: dict[str, torch.Tensor],
    input_tensor: torch.Tensor,
) -> torch.Tensor:
    """Compile the ModuleV3 Idefics3VisionAttention, execute it, return out."""
    input_shape = tuple(input_tensor.shape)
    device = Accelerator(0)
    with F.lazy(), default_dtype(MAX_DTYPE):
        attention = Idefics3VisionAttention(
            hidden_size=HIDDEN_SIZE,
            num_attention_heads=NUM_ATTENTION_HEADS,
        )
        attention.to(device)

    input_types = (
        TensorType(
            MAX_DTYPE,
            input_shape,
            device=DeviceRef.GPU(),
        ),
    )
    compiled = attention.compile(*input_types, weights=weights)
    result = compiled.execute_raw(Buffer.from_dlpack(input_tensor).to(device))[
        0
    ]
    assert isinstance(result, Buffer)
    return torch.from_dlpack(result).cpu()


@torch.no_grad()
def test_vision_attention_matches_reference() -> None:
    """Verify Idefics3VisionAttention output matches the HF reference.

    Both implementations share the same random weights. The MAX layer uses
    flash attention; the reference uses eager attention. Both must agree
    within bfloat16 flash-attention tolerances.
    """
    # Seed before every draw so a failure is reproducible run to run.
    torch.manual_seed(42)
    input_tensor = torch.randn(1, 64, HIDDEN_SIZE, dtype=TORCH_DTYPE)
    torch.manual_seed(42)
    weights = _make_weights()
    # MAX first: its compile is recorded on CPU, where the CUDA reference
    # cannot run.
    max_output = _build_and_run_max_attention(weights, input_tensor)
    ref_output = _run_ref_attention(weights, input_tensor)

    assert ref_output.shape == max_output.shape, (
        f"Shape mismatch: {ref_output.shape} vs {max_output.shape}"
    )

    torch.testing.assert_close(ref_output, max_output, rtol=RTOL, atol=ATOL)
