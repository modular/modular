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
"""Input struct for the FLUX.2-Klein executor.

The core fields are always present. The negative-prompt fields and
``guidance_scale`` are the CFG surface: ``guidance_scale is not None``
means CFG is active.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, replace
from typing import Any, ClassVar

from max.driver import Buffer, Device
from max.pipelines.modeling.base import TensorStruct
from max.tensor import Tensor
from typing_extensions import Self


@dataclass(frozen=True)
class Flux2KleinExecutorInputs(TensorStruct):
    """Structured inputs for the FLUX.2-Klein executor."""

    # -- Core (always present) ------------------------------------------------

    tokens: Buffer
    """Positive-prompt token IDs for the text encoder, shape ``(S,)``."""

    text_ids: Buffer
    """Positive-prompt text position IDs, shape ``(B, S, 4)`` int64."""

    attention_bias: Buffer
    """Pre-built additive attention bias for the positive prompt, shape
    ``(1, 1, S, S)`` float32."""

    latents: Buffer
    """Packed latent noise tensor, shape ``(B, seq, C*4)``."""

    latent_image_ids: Buffer
    """Latent positional identifiers, shape ``(B, seq, 4)`` int64."""

    timesteps: Buffer
    """Precomputed timesteps, shape ``(num_steps,)`` float32."""

    dts: Buffer
    """Precomputed step deltas, shape ``(num_steps,)`` float32."""

    guidance: Buffer
    """Per-step transformer guidance embedding scalar (broadcast), shape
    ``(B,)`` float32. Distinct from ``guidance_scale`` which governs CFG."""

    image_seq_len: Buffer
    """Packed image sequence length as a 1-element int64 tensor."""

    h_carrier: Buffer
    """Shape carrier of length ``packed_h``; content is never read."""

    w_carrier: Buffer
    """Shape carrier of length ``packed_w``; content is never read."""

    height: Buffer
    """Output image height in pixels as a 1-element int64 tensor."""

    width: Buffer
    """Output image width in pixels as a 1-element int64 tensor."""

    num_inference_steps: Buffer
    """Number of denoising steps as a 1-element int64 tensor."""

    num_images_per_prompt: Buffer
    """Number of images to generate per prompt as a 1-element int64
    tensor."""

    # -- Optional features ------------------------------------------------------

    input_image: Buffer | None = None
    """Input image for image-to-image generation, shape ``(H, W, C)``
    uint8.  ``None`` when running in text-to-image mode."""

    negative_tokens: Buffer | None = None
    """Negative-prompt token IDs, shape ``(S',)``.  ``None`` when no
    negative prompt was supplied."""

    negative_text_ids: Buffer | None = None
    """Negative-prompt text position IDs, shape ``(B, S', 4)`` int64."""

    negative_attention_bias: Buffer | None = None
    """Pre-built additive attention bias for the negative prompt, shape
    ``(1, 1, S', S')`` float32."""

    guidance_scale: Buffer | None = None
    """Scalar float32 CFG scale on device. Presence is the sole signal
    that CFG is active for this request."""

    # -- Device transfer -------------------------------------------------------

    _CPU_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "num_inference_steps",
            "num_images_per_prompt",
            "height",
            "width",
            "image_seq_len",
            "h_carrier",
            "w_carrier",
        }
    )

    _TEXT_ENCODER_FIELDS: ClassVar[frozenset[str]] = frozenset(
        {
            "tokens",
            "attention_bias",
            "negative_tokens",
            "negative_attention_bias",
        }
    )

    def to(
        self,
        transformer_device: Device,
        text_encoder_device: Device | None = None,
    ) -> Self:
        """Transfer GPU-bound tensors to their target devices.

        Text-encoder inputs (tokens + attention bias, positive and
        negative) go to ``text_encoder_device``; all other device-bound
        tensors go to ``transformer_device``. If ``text_encoder_device``
        is ``None``, both routes collapse to ``transformer_device``.
        """
        text_device = (
            text_encoder_device
            if text_encoder_device is not None
            else transformer_device
        )
        updates: dict[str, Any] = {}
        for f in fields(self):
            if f.name in self._CPU_FIELDS:
                continue
            val = getattr(self, f.name)
            if isinstance(val, (Tensor, Buffer)):
                target = (
                    text_device
                    if f.name in self._TEXT_ENCODER_FIELDS
                    else transformer_device
                )
                updates[f.name] = val.to(target)
        return replace(self, **updates)
