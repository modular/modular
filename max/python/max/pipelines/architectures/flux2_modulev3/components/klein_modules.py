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
"""Standalone component ``Module``s for the FLUX.2 executors' host loops.

One ``Module`` per stage graph, so each compiles on its own and the host
drives the step loop. :class:`Flux2KleinExecutor` runs all of them;
:class:`Flux2Executor` runs the stages other than the Klein text encoder
and the CFG blend:

- :class:`KleinTextEncodeModule` — Qwen3 ``tokens + attention_bias`` ->
  fused prompt embeddings.
- :class:`ImageEncodeModule` — VAE encode + mode + patchify + BN + pack.
- :class:`DenoiseComputeModule` — concat + transformer forward + slice,
  no Euler step.
- :class:`DenoiseComputeFirstBlockCacheModule` — the same, with a
  First-Block Cache in front of the transformer's tail.
- :class:`DenoisePredictModule` — float32 Euler update.
- :class:`CfgCombineModule` — ``neg + guidance_scale * (pos - neg)`` in
  float32.
- :class:`VaeDecodeModule` — BN-denorm + unpatchify + VAE decode ->
  uint8.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.pipelines.diffusion.vae import Vae
from max.tensor import Tensor

from ..text_encoder.qwen3.qwen3 import Qwen3TextEncoderTransformer
from ..transformer import Flux2Transformer2DModel
from ..weight_adapters import convert_bfl_nvfp4


class KleinTextEncodeModule(Module[..., Tensor]):
    """Qwen3 text encoder: ``tokens + attention_bias`` -> embeddings."""

    def __init__(self, encoder: Qwen3TextEncoderTransformer) -> None:
        self.encoder = encoder

    def forward(self, tokens: Tensor, attention_bias: Tensor) -> Tensor:
        """Encode token IDs with a pre-built additive attention bias."""
        # The Qwen3 encoder returns a 1-tuple of the fused embeddings.
        (embeds,) = self.encoder(tokens, attention_bias)
        return embeds

    def input_types(self) -> tuple[TensorType, ...]:
        """Input tensor types; delegates to the encoder."""
        return self.encoder.input_types()


class ImageEncodeModule(Module[..., Tensor]):
    """VAE encode + mode + patchify + BN-normalize + pack."""

    def __init__(self, vae: Vae) -> None:
        self.vae = vae

    def forward(self, input_image: Tensor) -> Tensor:
        """Encode a raw uint8 image into packed latent tokens."""
        return self.vae.encode(input_image)

    def input_types(self) -> tuple[TensorType, ...]:
        """Input tensor types; delegates to the VAE."""
        return self.vae.input_types()


class DenoiseComputeModule(Module[..., Tensor]):
    """Concat + transformer forward + slice — no Euler step.

    Returns the raw ``noise_pred`` so the host loop can cache/predict
    it.  The Euler step is
    :class:`DenoisePredictModule`.
    """

    def __init__(
        self,
        transformer: Flux2Transformer2DModel,
        dtype: DType,
        device: DeviceRef,
    ) -> None:
        self.transformer = transformer
        self._dtype = dtype
        self._device = device

    def forward(
        self,
        latents: Tensor,
        image_latents: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        guidance: Tensor,
        latent_image_ids: Tensor,
        image_latent_ids: Tensor,
        txt_ids: Tensor,
    ) -> Tensor:
        """Run the transformer over one denoising step."""
        # Concat image latents for img2img (no-op when img_seq=0).
        latents_concat = F.concat([latents, image_latents], axis=1)
        latent_image_ids_concat = F.concat(
            [latent_image_ids, image_latent_ids], axis=1
        )

        noise_pred = convert_bfl_nvfp4(self.transformer)(
            latents_concat,
            encoder_hidden_states,
            timestep,
            latent_image_ids_concat,
            txt_ids,
            guidance,
        )

        # Slice noise_pred to latents.shape[1] tokens (discard image
        # predictions in the img2img case).
        num_tokens = latents.shape[1]
        return noise_pred[:, :num_tokens, :]

    def input_types(self) -> tuple[TensorType, ...]:
        """The graph's input types."""
        in_channels = self.transformer.in_channels
        joint_attention_dim = self.transformer.joint_attention_dim
        return (
            # latents: (B, image_seq_len, C)
            TensorType(
                self._dtype,
                shape=["batch", "image_seq_len", in_channels],
                device=self._device,
            ),
            # image_latents: (B, img_seq, C) — zero-seq for t2i
            TensorType(
                self._dtype,
                shape=["batch", "img_seq", in_channels],
                device=self._device,
            ),
            # encoder_hidden_states: (B, text_seq_len, joint_attention_dim)
            TensorType(
                self._dtype,
                shape=["batch", "text_seq_len", joint_attention_dim],
                device=self._device,
            ),
            # timestep: (B,) float32 — transformer casts after x1000
            TensorType(DType.float32, shape=["batch"], device=self._device),
            # guidance: (B,) float32 — transformer casts after x1000
            TensorType(DType.float32, shape=["batch"], device=self._device),
            # latent_image_ids: (B, image_seq_len, 4)
            TensorType(
                DType.int64,
                shape=["batch", "image_seq_len", 4],
                device=self._device,
            ),
            # image_latent_ids: (B, img_seq, 4) — zero-seq for t2i
            TensorType(
                DType.int64,
                shape=["batch", "img_seq", 4],
                device=self._device,
            ),
            # txt_ids: (B, text_seq_len, 4)
            TensorType(
                DType.int64,
                shape=["batch", "text_seq_len", 4],
                device=self._device,
            ),
        )


class DenoiseComputeFirstBlockCacheModule(DenoiseComputeModule):
    """Concat + transformer behind a First-Block Cache — no Euler step.

    Takes the previous step's first-block residual and output, and the
    residual threshold, on top of :class:`DenoiseComputeModule`'s inputs.
    Returns this step's ``(first_block_residual, noise_pred)``; when the
    first block's residual barely moved, ``noise_pred`` is the previous
    output and the transformer's remaining blocks do not run.
    """

    # The cache's inputs follow the step's, and the step also returns the
    # first block's residual.
    def forward(  # type: ignore[override]
        self,
        latents: Tensor,
        image_latents: Tensor,
        encoder_hidden_states: Tensor,
        timestep: Tensor,
        guidance: Tensor,
        latent_image_ids: Tensor,
        image_latent_ids: Tensor,
        txt_ids: Tensor,
        prev_residual: Tensor,
        prev_output: Tensor,
        residual_threshold: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Run one denoising step through the First-Block Cache."""
        # Convert outside the cache's conditional, so the compiler moves the
        # conversion to init.
        transformer = convert_bfl_nvfp4(self.transformer)
        return transformer.forward_first_block_cache(
            F.concat([latents, image_latents], axis=1),
            encoder_hidden_states,
            timestep,
            F.concat([latent_image_ids, image_latent_ids], axis=1),
            txt_ids,
            guidance,
            prev_residual,
            prev_output,
            residual_threshold,
        )

    def input_types(self) -> tuple[TensorType, ...]:
        """:class:`DenoiseComputeModule`'s inputs, then the cache's."""
        return (
            *super().input_types(),
            # prev_residual: (B, image_seq_len, inner_dim)
            TensorType(
                self._dtype,
                shape=["batch", "image_seq_len", self.transformer.inner_dim],
                device=self._device,
            ),
            # prev_output: (B, image_seq_len, C)
            TensorType(
                self._dtype,
                shape=["batch", "image_seq_len", self.transformer.in_channels],
                device=self._device,
            ),
            # residual_threshold: scalar float32, tunable without a recompile
            TensorType(DType.float32, shape=[], device=self._device),
        )


class DenoisePredictModule(Module[..., Tensor]):
    """Euler scheduler step: ``latents + dt * noise_pred`` in float32.

    Contains no trainable weights.
    """

    def __init__(self, dtype: DType, device: DeviceRef) -> None:
        self._dtype = dtype
        self._device = device

    def forward(
        self, latents: Tensor, noise_pred: Tensor, dt: Tensor
    ) -> Tensor:
        """Advance the latents one Euler step."""
        latents_dtype = latents.dtype
        latents_f32 = latents.cast(DType.float32)
        noise_pred_f32 = noise_pred.cast(DType.float32)
        noise_pred_f32 = F.rebind(noise_pred_f32, latents_f32.shape)
        updated = latents_f32 + dt * noise_pred_f32
        return updated.cast(latents_dtype)

    def input_types(self) -> tuple[TensorType, ...]:
        """The graph's input types."""
        return (
            # latents: (B, seq, C) model dtype
            TensorType(
                self._dtype,
                shape=["batch", "seq", "channels"],
                device=self._device,
            ),
            # noise_pred: (B, seq, C) model dtype
            TensorType(
                self._dtype,
                shape=["batch", "seq", "channels"],
                device=self._device,
            ),
            # dt: (1,) float32
            TensorType(DType.float32, shape=[1], device=self._device),
        )


class CfgCombineModule(Module[..., Tensor]):
    """Classifier-free guidance blend in float32.

    ``neg + guidance_scale * (pos - neg)`` computed in float32, cast
    back to the input dtype.  Contains no trainable weights.
    """

    def __init__(self, dtype: DType, device: DeviceRef) -> None:
        self._dtype = dtype
        self._device = device

    def forward(
        self,
        pos_noise: Tensor,
        neg_noise: Tensor,
        guidance_scale: Tensor,
    ) -> Tensor:
        """Blend the guided and unguided noise by ``guidance_scale``."""
        input_dtype = pos_noise.dtype
        pos_f32 = pos_noise.cast(DType.float32)
        neg_f32 = neg_noise.cast(DType.float32)
        combined = neg_f32 + guidance_scale * (pos_f32 - neg_f32)
        return combined.cast(input_dtype)

    def input_types(self) -> tuple[TensorType, ...]:
        """The graph's input types."""
        return (
            TensorType(
                self._dtype,
                shape=["batch", "seq", "channels"],
                device=self._device,
            ),
            TensorType(
                self._dtype,
                shape=["batch", "seq", "channels"],
                device=self._device,
            ),
            TensorType(DType.float32, shape=[], device=self._device),
        )


class VaeDecodeModule(Module[..., Tensor]):
    """BN-denorm + unpatchify + VAE decode -> uint8 image on CPU."""

    def __init__(self, vae: Vae, latents_in_dtype: DType) -> None:
        self.vae = vae
        self._latents_in_dtype = latents_in_dtype

    def forward(
        self,
        latents_bsc: Tensor,
        h_carrier: Tensor,
        w_carrier: Tensor,
    ) -> Tensor:
        """Decode packed latents into a uint8 image tensor."""
        return self.vae.decode(latents_bsc, h_carrier, w_carrier)

    def input_types(self) -> tuple[TensorType, ...]:
        """The graph's input types."""
        return (
            TensorType(
                self._latents_in_dtype,
                shape=["batch", "seq", self.vae.num_channels],
                device=self.vae._device_ref,
            ),
            # Shape carriers: lengths encode latent_h / latent_w.
            TensorType(
                DType.float32, shape=["latent_h"], device=DeviceRef.CPU()
            ),
            TensorType(
                DType.float32, shape=["latent_w"], device=DeviceRef.CPU()
            ),
        )
