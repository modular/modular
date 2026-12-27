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
"""Fused FLUX.2 Denoiser sub-``Module`` for the FLUX.2 executor."""

from __future__ import annotations

from typing import Any

from max import functional as F
from max.driver import DeviceSpec, load_devices
from max.dtype import DType
from max.graph.weights import WeightData
from max.nn import Module
from max.pipelines.lib.weight_loader import WeightLoader, precompute
from max.pipelines.modeling.config_enums import SupportedEncoding
from max.tensor import Tensor

from ..model_config import Flux2Config
from ..transformer import Flux2Transformer2DModel
from ..weight_adapters import adapt_transformer_state_dict


class Denoiser(Module[..., Tensor]):
    """Fused FLUX.2 denoiser: concat + transformer + Euler step.

    One :class:`~max.nn.Module` that concatenates
    optional image latents onto noise latents along the sequence axis,
    runs the FLUX.2 transformer, slices the predicted noise to the noise
    sequence length, and applies a single float32 Euler update.
    :class:`Flux2Executor` runs only its ``transformer``, in
    :class:`DenoiseComputeModule`, and loops on the host;
    :meth:`FLUXModule.forward` calls the whole step inside its one-graph
    loop.

    With more than one device, the transformer's blocks are tensor
    parallel over them; everything else runs on the first device. The
    NVFP4 quantization-aware Linear path is wired through
    ``Flux2BlockQuant.resolve`` in the transformer.
    """

    def __init__(
        self,
        huggingface_config: dict[str, Any],
        quantization_encoding: SupportedEncoding | None,
        device_specs: list[DeviceSpec],
        nvfp4_layers_bfl: frozenset[str] = frozenset(),
    ) -> None:
        encoding: SupportedEncoding = quantization_encoding or "bfloat16"
        devices = load_devices(device_specs)

        flux2_config = Flux2Config.initialize_from_config(
            huggingface_config, encoding, devices
        )
        if nvfp4_layers_bfl:
            flux2_config = flux2_config.model_copy(
                update={"nvfp4_layers_bfl": nvfp4_layers_bfl}
            )

        self._dtype: DType = flux2_config.dtype
        # The transformer places its own weights.
        self.transformer = Flux2Transformer2DModel(flux2_config)

    def forward(
        self,
        latents: Tensor,
        image_latents: Tensor,
        text_embeddings: Tensor,
        timestep: Tensor,
        dt: Tensor,
        guidance: Tensor,
        latent_image_ids: Tensor,
        image_latent_ids: Tensor,
        text_ids: Tensor,
    ) -> Tensor:
        """One fused FLUX.2 denoise step.

        Args:
            latents: Current noise latents ``[B, S, C]``.
            image_latents: Optional packed image latents ``[B, S_img, C]``
                (zero-seq-length for text-to-image; the concat below is a
                no-op in that case).
            text_embeddings: Encoder embeddings
                ``[B, S_txt, joint_attention_dim]``.
            timestep: Per-batch sigma ``[B]`` (float32).
            dt: Step delta ``[1]`` (float32).
            guidance: Per-batch guidance scale ``[B]`` (float32).
            latent_image_ids: Noise-latent position IDs ``[B, S, 4]``
                int64.
            image_latent_ids: Image-latent position IDs ``[B, S_img, 4]``
                int64 (zero-seq-length for text-to-image).
            text_ids: Text position IDs ``[B, S_txt, 4]`` int64.

        Returns:
            Updated noise latents ``[B, S, C]`` in the transformer dtype.
        """
        # Concat image latents onto noise latents along the sequence
        # axis, and their position IDs onto ``latent_image_ids`` the
        # same way, matching the Klein path's ``DenoiseComputeModule``.
        # For text-to-image both
        # ``image_latents`` and ``image_latent_ids`` have zero sequence
        # length, so each concat is a no-op.
        latents_concat = F.concat([latents, image_latents], axis=1)
        latent_image_ids_concat = F.concat(
            [latent_image_ids, image_latent_ids], axis=1
        )

        noise_pred = self.transformer(
            latents_concat,
            text_embeddings,
            timestep,
            latent_image_ids_concat,
            text_ids,
            guidance,
        )

        # Slice off any extra image tokens; in single-image-input mode
        # (no img2img) ``latents_concat`` is shape-equivalent to
        # ``latents``, so the slice is identity.
        num_tokens = latents.shape[1]
        noise_pred_sliced = noise_pred[:, :num_tokens, :]

        # Euler update in float32 for numerical stability, matching
        # ``DenoisePredictModule``.  The rebind pins the sliced
        # prediction back onto the latents' shape so the symbolic dims
        # the add consumes stay the ones ``latents`` declared.
        latents_dtype = latents.dtype
        latents_f32 = latents.cast(DType.float32)
        noise_pred_f32 = noise_pred_sliced.cast(DType.float32)
        noise_pred_f32 = F.rebind(noise_pred_f32, latents_f32.shape)
        return (latents_f32 + dt * noise_pred_f32).cast(latents_dtype)

    @staticmethod
    def adapt_loader(loader: WeightLoader) -> WeightLoader:
        """Resolve this Module's queries to HF FLUX.2 transformer keys.

        The source transformer checkpoint is materialised as a group and
        translated up front by :func:`adapt_transformer_state_dict`,
        because its transforms reshape the namespace (NVFP4 naming and
        the stacked-QKV split) and so don't line up key-for-key.  Output
        keys are re-prefixed under ``transformer.`` to match the Module
        hierarchy (``Denoiser.transformer`` ->
        :class:`Flux2Transformer2DModel`).
        """

        def transform(
            state_dict: dict[str, WeightData],
        ) -> dict[str, WeightData]:
            return {
                f"transformer.{k}": v
                for k, v in adapt_transformer_state_dict(state_dict).items()
            }

        return precompute(loader, list(loader.keys()), transform)
