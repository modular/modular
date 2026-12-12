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
"""CPU tests for the FLUX.2-Klein ModuleV3 executor input struct."""

from __future__ import annotations

import numpy as np
from max.driver import CPU, Buffer
from max.pipelines.architectures.flux2_modulev3.flux2_klein_inputs import (
    Flux2KleinExecutorInputs,
)


def _core_buffers() -> dict[str, Buffer]:
    return {
        "tokens": Buffer.from_dlpack(np.zeros(8, dtype=np.int64)),
        "text_ids": Buffer.from_dlpack(np.zeros((1, 8, 4), dtype=np.int64)),
        "attention_bias": Buffer.from_dlpack(
            np.zeros((1, 1, 8, 8), dtype=np.float32)
        ),
        "latents": Buffer.from_dlpack(np.zeros((1, 4, 128), dtype=np.float32)),
        "latent_image_ids": Buffer.from_dlpack(
            np.zeros((1, 4, 4), dtype=np.int64)
        ),
        "timesteps": Buffer.from_dlpack(np.zeros(4, dtype=np.float32)),
        "dts": Buffer.from_dlpack(np.zeros(4, dtype=np.float32)),
        "guidance": Buffer.from_dlpack(np.zeros(1, dtype=np.float32)),
        "image_seq_len": Buffer.from_dlpack(np.array([4], dtype=np.int64)),
        "h_carrier": Buffer.from_dlpack(np.zeros(2, dtype=np.float32)),
        "w_carrier": Buffer.from_dlpack(np.zeros(2, dtype=np.float32)),
        "height": Buffer.from_dlpack(np.array([64], dtype=np.int64)),
        "width": Buffer.from_dlpack(np.array([64], dtype=np.int64)),
        "num_inference_steps": Buffer.from_dlpack(
            np.array([4], dtype=np.int64)
        ),
        "num_images_per_prompt": Buffer.from_dlpack(
            np.array([1], dtype=np.int64)
        ),
    }


def test_cfg_fields_default_to_none() -> None:
    """CFG fields are optional and default to ``None`` (CFG off)."""
    inputs = Flux2KleinExecutorInputs(**_core_buffers())
    assert inputs.negative_tokens is None
    assert inputs.negative_text_ids is None
    assert inputs.negative_attention_bias is None
    assert inputs.guidance_scale is None


def test_cfg_fields_accept_buffers() -> None:
    """CFG fields accept buffers; ``guidance_scale`` presence = CFG on."""
    inputs = Flux2KleinExecutorInputs(
        **_core_buffers(),
        negative_tokens=Buffer.from_dlpack(np.zeros(6, dtype=np.int64)),
        negative_text_ids=Buffer.from_dlpack(
            np.zeros((1, 6, 4), dtype=np.int64)
        ),
        negative_attention_bias=Buffer.from_dlpack(
            np.zeros((1, 1, 6, 6), dtype=np.float32)
        ),
        guidance_scale=Buffer.from_dlpack(np.array(3.5, dtype=np.float32)),
    )
    assert inputs.negative_tokens is not None
    assert inputs.guidance_scale is not None


def test_text_encoder_field_routing() -> None:
    """``_TEXT_ENCODER_FIELDS`` routes tokens/bias to the text device."""
    inputs = Flux2KleinExecutorInputs(**_core_buffers())
    assert "tokens" in inputs._TEXT_ENCODER_FIELDS
    assert "attention_bias" in inputs._TEXT_ENCODER_FIELDS
    assert "negative_tokens" in inputs._TEXT_ENCODER_FIELDS
    assert "negative_attention_bias" in inputs._TEXT_ENCODER_FIELDS
    # Latents and IDs are transformer-side.
    assert "latents" not in inputs._TEXT_ENCODER_FIELDS
    assert "text_ids" not in inputs._TEXT_ENCODER_FIELDS


def test_to_routes_by_device() -> None:
    """``to()`` moves text-encoder fields to the text device."""
    cpu = CPU()
    inputs = Flux2KleinExecutorInputs(
        **_core_buffers(),
        negative_tokens=Buffer.from_dlpack(np.zeros(6, dtype=np.int64)),
        negative_attention_bias=Buffer.from_dlpack(
            np.zeros((1, 1, 6, 6), dtype=np.float32)
        ),
    )
    moved = inputs.to(
        transformer_device=cpu,
        text_encoder_device=cpu,
    )
    # CPU fields stay put; the struct round-trips.
    assert moved.num_inference_steps is not None
    assert moved.latents is not None
