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
"""FLUX.2-Klein component-graph executor.

Drives one standalone compiled ``Module`` per component graph:
text_encode, image_encode, denoise_compute, denoise_predict,
cfg_combine and vae_decode. The executor always compiles the
cfg_combine graph but runs it only when CFG is active for the request.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
from max import functional as F
from max._core.safetensors import safe_open
from max.driver import Buffer, Device, load_devices
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef
from max.graph.weights import load_weights
from max.pipelines.context import PixelContext
from max.pipelines.diffusion.cache import TaylorSeerCache
from max.pipelines.diffusion.vae import Vae
from max.pipelines.lib import float32_array_to_buffer
from max.pipelines.lib.config.model_config import (
    _resolve_component_encoding_and_weights,
)
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.lib.pipeline_executor import PipelineExecutor
from max.pipelines.lib.pipeline_runtime_config import PipelineRuntimeConfig
from max.pipelines.lib.weight_loader import (
    adapt_module_loader,
    dict_loader,
)
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from max.pipelines.modeling.dataprocessing.causal_attention_mask import (
    causal_attention_mask_with_token_mask,
)
from max.pipelines.weights.weight_loading import auto_cast_weights_from_env
from max.profiler import traced

from .buffers import as_buffer, repeat_per_image
from .components.klein_modules import (
    CfgCombineModule,
    DenoiseComputeModule,
    DenoisePredictModule,
    ImageEncodeModule,
    KleinTextEncodeModule,
    VaeDecodeModule,
)
from .flux2_executor import NoisePredictor, TaylorSeerSteps
from .flux2_klein_inputs import Flux2KleinExecutorInputs
from .flux2_outputs import Flux2ExecutorOutputs
from .model_config import Flux2Config
from .text_encoder.qwen3.model_config import Qwen3TextEncoderConfig
from .text_encoder.qwen3.qwen3 import Qwen3TextEncoderTransformer
from .text_encoder.qwen3.weight_adapters import (
    QWEN3_TEXT_ENCODER_SAFETENSOR_MAP,
)
from .transformer import Flux2Transformer2DModel
from .weight_adapters import adapt_transformer_state_dict

logger = logging.getLogger("max.pipelines")

KLEIN_HIDDEN_STATE_LAYERS: tuple[int, ...] = (9, 18, 27)
"""Qwen3 hidden states Klein concatenates into its prompt embeddings, in
Hugging Face ``output.hidden_states`` indexing (0 is the token embeddings)."""


class Flux2KleinExecutor(
    PipelineExecutor[
        PixelContext, Flux2KleinExecutorInputs, Flux2ExecutorOutputs
    ]
):
    """FLUX.2-Klein pipeline executor with classifier-free guidance.

    Compiles six standalone component graphs (one ``Module`` each) and
    drives them from the host:

    +---------+-------------------------------------------+------------------------+
    | Graph   | Purpose                                   | Called                 |
    +=========+===========================================+========================+
    | 1       | Text Encode: Qwen3 -> embeddings          | Once per request       |
    +---------+-------------------------------------------+------------------------+
    | 2       | Image Encode: VAE encode + BN-norm + pack| Once (img2img only)    |
    +---------+-------------------------------------------+------------------------+
    | 3a      | Denoise Compute: concat + transformer    | Every denoising step   |
    | 3b      | Denoise Predict: Euler update             | Every denoising step   |
    | 3c      | CFG Combine: neg + s*(pos-neg)            | Per step, CFG-on only  |
    +---------+-------------------------------------------+------------------------+
    | 4       | Decode: BN-denorm + unpatchify + VAE      | Once per request       |
    +---------+-------------------------------------------+------------------------+

    CFG-off takes the single-forward path (one transformer launch per
    step); distilled checkpoints disable CFG regardless of request
    inputs.

    The compiled graphs of the text-to-image stages (1, 3a, 3b and 4) are
    public, as ``*_compiled``: the Mach bundle exporter
    (``max/mach/tools/gen-mef/gen_mef_diffusion.py``) exports them and runs
    them for its reference image.

    With ``runtime_config.denoising_cache.taylorseer`` set, each CFG
    stream keeps its own TaylorSeer factors: on a step the schedule
    skips, the stream's ``noise_pred`` is the Taylor prediction instead
    of a transformer launch. Klein has no first-block cache, so
    ``denoising_cache.first_block_caching`` raises.
    """

    default_num_inference_steps: int = 28
    """Registry reads this for the tokenizer default; the tokenizer
    overrides it to 4 for distilled klein checkpoints."""

    _DEFAULT_VAE_SCALE_FACTOR: int = 8

    def __init__(
        self,
        manifest: ModelManifest,
        session: InferenceSession,
        runtime_config: PipelineRuntimeConfig,
    ) -> None:
        if runtime_config.denoising_cache.first_block_caching:
            raise ValueError(
                "FLUX.2-Klein does not support first-block caching; its only "
                "denoising cache is TaylorSeer (--taylorseer)."
            )
        self._manifest = manifest
        self._session = session
        self._runtime_config = runtime_config

        vae_config = (
            manifest["vae"].huggingface_config.to_dict()
            if "vae" in manifest
            else {}
        )
        block_out_channels = vae_config.get("block_out_channels", None)
        self._vae_scale_factor = (
            2 ** (len(block_out_channels) - 1)
            if block_out_channels
            else self._DEFAULT_VAE_SCALE_FACTOR
        )

        transformer_config = manifest["transformer"]
        resolved_transformer_encoding, resolved_transformer_weight_path = (
            _resolve_component_encoding_and_weights(transformer_config)
        )
        encoding = resolved_transformer_encoding or "bfloat16"
        # For NVFP4, weights are stored as FP4 but compute stays bfloat16.
        self._model_dtype: DType = (
            DType.bfloat16
            if encoding == "float4_e2m1fnx2"
            else supported_encoding_dtype(encoding)
        )
        if len(transformer_config.device_specs) != 1:
            raise ValueError(
                "FLUX.2-Klein is only supported on a single device"
            )
        model_devices = load_devices(transformer_config.device_specs)
        self._model_device: Device = model_devices[0]
        self._model_device_ref: DeviceRef = DeviceRef.from_device(
            self._model_device
        )
        self._in_channels: int = 128
        self._is_distilled: bool = bool(
            manifest.metadata.get("is_distilled", False)
        )

        # -- Graph 1: text encode (Qwen3) ------------------------------------

        text_encoder_entry = manifest["text_encoder"]
        text_encoder_devices = load_devices(text_encoder_entry.device_specs)
        self._text_encoder_device: Device = text_encoder_devices[0]
        resolved_te_encoding, resolved_te_weight_path = (
            _resolve_component_encoding_and_weights(text_encoder_entry)
        )
        te_config_dict = text_encoder_entry.huggingface_config.to_dict()
        te_encoding = resolved_te_encoding or "bfloat16"

        qwen3_config = Qwen3TextEncoderConfig.initialize_from_config(
            te_config_dict, te_encoding, text_encoder_devices
        )
        qwen3_config.hidden_state_layers = list(KLEIN_HIDDEN_STATE_LAYERS)
        with F.lazy():
            qwen3_encoder = Qwen3TextEncoderTransformer(qwen3_config)
            qwen3_encoder.to(text_encoder_devices[0])
            self.text_encode = KleinTextEncodeModule(qwen3_encoder)

        te_paths = text_encoder_entry.resolved_weight_paths(
            resolved_te_weight_path
        )
        te_weights = load_weights(te_paths)
        te_state_dict: dict[str, Any] = {}
        for key, value in te_weights.items():
            adapted_key = key
            for before, after in QWEN3_TEXT_ENCODER_SAFETENSOR_MAP.items():
                adapted_key = adapted_key.replace(before, after)
            adapted_key = adapted_key.removeprefix("language_model.")
            if adapted_key in ("norm.weight", "lm_head.weight"):
                continue
            te_state_dict[f"encoder.{adapted_key}"] = value.data()
        del te_weights

        te_loader = adapt_module_loader(
            self.text_encode, dict_loader(te_state_dict)
        )
        te_resolved = {
            name: te_loader(name) for name, _ in self.text_encode.parameters
        }
        self.text_encode_compiled = self.text_encode.compile(
            *self.text_encode.input_types(),
            weights=te_resolved,
            auto_cast=auto_cast_weights_from_env(),
            session=session,
        )

        # -- VAE (shared by graphs 2 and 4) -----------------------------------

        vae_manifest_config = manifest["vae"]
        resolved_vae_encoding, resolved_vae_weight_path = (
            _resolve_component_encoding_and_weights(vae_manifest_config)
        )
        vae_devices = load_devices(vae_manifest_config.device_specs)
        self._vae_device: Device = vae_devices[0]
        with F.lazy():
            self.vae = Vae(
                huggingface_config=vae_manifest_config.huggingface_config.to_dict(),
                quantization_encoding=resolved_vae_encoding,
                device_specs=vae_manifest_config.device_specs,
            )
        vae_paths = vae_manifest_config.resolved_weight_paths(
            resolved_vae_weight_path
        )
        vae_weights = load_weights(vae_paths)
        vae_loader = adapt_module_loader(
            self.vae, dict_loader(_weights_state_dict(vae_weights))
        )
        vae_state_dict = {
            name: vae_loader(name) for name, _ in self.vae.parameters
        }
        # ImageEncodeModule/VaeDecodeModule hold the Vae as ``self.vae``,
        # so their parameter names carry a ``vae.`` prefix over the
        # Vae-scoped names resolved above.
        vae_weights_for_wrappers = {
            f"vae.{name}": value for name, value in vae_state_dict.items()
        }
        del vae_weights

        # -- Graph 2: image encode ---------------------------------------------

        with F.lazy():
            self.image_encode = ImageEncodeModule(self.vae)
        self._image_encode_compiled = self.image_encode.compile(
            *self.image_encode.input_types(),
            weights=vae_weights_for_wrappers,
            auto_cast=auto_cast_weights_from_env(),
            session=session,
        )

        # -- Graph 3a: denoise compute ----------------------------------------

        transformer_config_dict = (
            transformer_config.huggingface_config.to_dict()
        )
        flux2_config = Flux2Config.initialize_from_config(
            transformer_config_dict, encoding, model_devices
        )

        # Load weights and map them onto the transformer's.
        paths = transformer_config.resolved_weight_paths(
            resolved_transformer_weight_path
        )
        weights = load_weights(paths)
        raw_state_dict = adapt_transformer_state_dict(
            {key: value.data() for key, value in weights.items()}
        )
        del weights

        # Detect the per-Linear NVFP4 plan from the checkpoint's
        # ``_quantization_metadata`` safetensors header: the metadata names BFL
        # submodules (``double_blocks.<i>.img_attn.qkv``), which is what
        # ``Flux2BlockQuant.resolve`` matches against. Inferring from the
        # converted state dict instead would require inverting both
        # ``BFL_TO_MAX_MAPPING`` and the QKV split, and got the names wrong.
        nvfp4_layers_bfl = _parse_nvfp4_quantization_metadata(paths)
        if nvfp4_layers_bfl:
            flux2_config = flux2_config.model_copy(
                update={"nvfp4_layers_bfl": nvfp4_layers_bfl}
            )

        # Klein checkpoints carry no guidance embedder; honor the
        # config's ``guidance_embeds`` flag against the state dict.
        has_guidance_embedder = any(
            "time_guidance_embed.guidance_embedder." in k
            for k in raw_state_dict
        )
        if not has_guidance_embedder and flux2_config.guidance_embeds:
            flux2_config = flux2_config.model_copy(
                update={"guidance_embeds": False}
            )

        with F.lazy():
            transformer = Flux2Transformer2DModel(flux2_config)
            transformer.to(self._model_device)
            self.denoise_compute = DenoiseComputeModule(
                transformer, self._model_dtype, self._model_device_ref
            )
        denoiser_state_dict = {
            f"transformer.{k}": v for k, v in raw_state_dict.items()
        }
        self.denoise_compute_compiled = self.denoise_compute.compile(
            *self.denoise_compute.input_types(),
            weights=denoiser_state_dict,
            auto_cast=auto_cast_weights_from_env(),
            session=session,
        )

        # -- Graph 3b: denoise predict -----------------------------------------

        with F.lazy():
            self.denoise_predict = DenoisePredictModule(
                self._model_dtype, self._model_device_ref
            )
        self.denoise_predict_compiled = self.denoise_predict.compile(
            *self.denoise_predict.input_types(),
            session=session,
        )

        # -- Graph 3c: cfg combine ---------------------------------------------

        with F.lazy():
            self.cfg_combine = CfgCombineModule(
                self._model_dtype, self._model_device_ref
            )
        self._cfg_combine_compiled = self.cfg_combine.compile(
            *self.cfg_combine.input_types(),
            session=session,
        )

        # -- TaylorSeer predict and update graphs ------------------------------

        cache_config = runtime_config.denoising_cache
        self._taylorseer: TaylorSeerSteps | None = (
            TaylorSeerSteps(
                self._denoise_compute,
                TaylorSeerCache(
                    config=cache_config,
                    dtype=self._model_dtype,
                    device=self._model_device,
                    session=session,
                ),
            )
            if cache_config.taylorseer
            else None
        )

        # -- Graph 4: vae decode ------------------------------------------------

        with F.lazy():
            self.vae_decode = VaeDecodeModule(
                self.vae, latents_in_dtype=self._model_dtype
            )
        self.vae_decode_compiled = self.vae_decode.compile(
            *self.vae_decode.input_types(),
            weights=vae_weights_for_wrappers,
            auto_cast=auto_cast_weights_from_env(),
            session=session,
        )

    # -- PipelineExecutor interface -------------------------------------------

    @traced(message="Flux2KleinExecutor.prepare_inputs")
    def prepare_inputs(
        self, contexts: list[PixelContext]
    ) -> Flux2KleinExecutorInputs:
        """Builds the executor's inputs from the request contexts."""
        if len(contexts) != 1:
            raise ValueError(
                "Flux2KleinExecutor currently supports batch_size=1. "
                f"Got {len(contexts)} contexts."
            )
        context = contexts[0]

        if context.latents.size == 0:
            raise ValueError(
                "Flux2KleinExecutor requires non-empty latents in PixelContext"
            )
        if context.latent_image_ids.size == 0:
            raise ValueError(
                "Flux2KleinExecutor requires non-empty latent_image_ids "
                "in PixelContext"
            )
        if context.sigmas.size == 0:
            raise ValueError(
                "Flux2KleinExecutor requires non-empty sigmas in PixelContext"
            )

        latent_h = context.height // self._vae_scale_factor
        latent_w = context.width // self._vae_scale_factor
        packed_h = latent_h // 2
        packed_w = latent_w // 2
        image_seq_len = packed_h * packed_w

        tokens_np = context.tokens.array
        if tokens_np.ndim == 2:
            if tokens_np.shape[0] != 1:
                raise ValueError(
                    "Flux2KleinExecutor expects batch_size=1 for 2D tokens."
                )
            tokens_np = tokens_np[0]
        tokens = Buffer.from_dlpack(tokens_np)
        text_ids = Buffer.from_dlpack(context.text_ids)
        attention_bias = self._build_attention_bias(context.mask, tokens_np)

        latents = self._patchify_and_pack(context.latents)
        latent_image_ids = Buffer.from_dlpack(context.latent_image_ids)
        timesteps, dts = self._prepare_scheduler(context.sigmas)

        guidance = Buffer.from_dlpack(
            np.full(
                [context.num_images_per_prompt],
                context.guidance_scale,
                dtype=np.float32,
            )
        )

        h_carrier = Buffer.from_dlpack(np.empty(packed_h, dtype=np.float32))
        w_carrier = Buffer.from_dlpack(np.empty(packed_w, dtype=np.float32))

        height = Buffer.from_dlpack(np.array([context.height], dtype=np.int64))
        width = Buffer.from_dlpack(np.array([context.width], dtype=np.int64))
        num_inference_steps = Buffer.from_dlpack(
            np.array([context.num_inference_steps], dtype=np.int64)
        )
        num_images_per_prompt = Buffer.from_dlpack(
            np.array([context.num_images_per_prompt], dtype=np.int64)
        )
        image_seq_len_buf = Buffer.from_dlpack(
            np.array([image_seq_len], dtype=np.int64)
        )

        input_image: Buffer | None = None
        if context.input_image is not None:
            input_image = Buffer.from_dlpack(context.input_image)

        negative_tokens: Buffer | None = None
        negative_text_ids: Buffer | None = None
        negative_attention_bias: Buffer | None = None
        guidance_scale_buf: Buffer | None = None

        has_negative = context.negative_tokens is not None
        want_cfg = context.guidance_scale > 1.0
        if self._is_distilled and want_cfg and context.explicit_negative_prompt:
            logger.warning(
                "Guidance scale %s is ignored for distilled Klein models.",
                context.guidance_scale,
            )
        enable_cfg = has_negative and want_cfg and not self._is_distilled
        if enable_cfg:
            assert context.negative_tokens is not None
            negative_tokens_np = context.negative_tokens.array
            if negative_tokens_np.ndim == 2:
                if negative_tokens_np.shape[0] != 1:
                    raise ValueError(
                        "Flux2KleinExecutor expects batch_size=1 for 2D "
                        "negative tokens."
                    )
                negative_tokens_np = negative_tokens_np[0]
            negative_tokens = Buffer.from_dlpack(negative_tokens_np)
            if context.negative_text_ids.size > 0:
                negative_text_ids = Buffer.from_dlpack(
                    context.negative_text_ids
                )
            negative_attention_bias = self._build_attention_bias(
                context.negative_mask, negative_tokens_np
            )
            guidance_scale_buf = Buffer.from_dlpack(
                np.array(context.guidance_scale, dtype=np.float32)
            )
        elif (
            not has_negative
            and want_cfg
            and not self._is_distilled
            and context.explicit_negative_prompt
        ):
            logger.warning(
                "CFG requested (guidance_scale=%s) but no negative prompt "
                "was supplied; running without CFG.",
                context.guidance_scale,
            )

        return Flux2KleinExecutorInputs(
            tokens=tokens,
            text_ids=text_ids,
            attention_bias=attention_bias,
            latents=latents,
            latent_image_ids=latent_image_ids,
            timesteps=timesteps,
            dts=dts,
            guidance=guidance,
            image_seq_len=image_seq_len_buf,
            h_carrier=h_carrier,
            w_carrier=w_carrier,
            height=height,
            width=width,
            num_inference_steps=num_inference_steps,
            num_images_per_prompt=num_images_per_prompt,
            input_image=input_image,
            negative_tokens=negative_tokens,
            negative_text_ids=negative_text_ids,
            negative_attention_bias=negative_attention_bias,
            guidance_scale=guidance_scale_buf,
        )

    @traced(message="Flux2KleinExecutor.execute")
    def execute(self, inputs: Flux2KleinExecutorInputs) -> Flux2ExecutorOutputs:
        """Runs the component graphs over the prepared inputs."""
        inputs = inputs.to(
            transformer_device=self._model_device,
            text_encoder_device=self._text_encoder_device,
        )

        do_cfg = inputs.guidance_scale is not None
        num_images = inputs.latents.shape[0]

        prompt_embeds = repeat_per_image(
            self._encode_prompt(inputs.tokens, inputs.attention_bias),
            num_images,
        )

        negative_prompt_embeds: Buffer | None = None
        if do_cfg:
            assert inputs.negative_tokens is not None
            assert inputs.negative_attention_bias is not None
            negative_prompt_embeds = repeat_per_image(
                self._encode_prompt(
                    inputs.negative_tokens, inputs.negative_attention_bias
                ),
                num_images,
            )

        if inputs.input_image is not None:
            image_buf = inputs.input_image.to(self._vae_device)
            image_latents = as_buffer(self._image_encode_compiled(image_buf))
            image_latent_ids = self._build_image_ids(
                inputs.input_image.shape[0] // (self._vae_scale_factor * 2),
                inputs.input_image.shape[1] // (self._vae_scale_factor * 2),
            ).to(self._model_device)
        else:
            image_latents = self._empty_image_latents()
            image_latent_ids = self._empty_image_latent_ids()
        image_latents = repeat_per_image(image_latents, num_images)
        image_latent_ids = repeat_per_image(image_latent_ids, num_images)

        latents = self._run_denoising_loop(
            latents=inputs.latents,
            image_latents=image_latents,
            image_latent_ids=image_latent_ids,
            prompt_embeds=prompt_embeds,
            negative_prompt_embeds=negative_prompt_embeds,
            text_ids=inputs.text_ids,
            negative_text_ids=inputs.negative_text_ids,
            latent_image_ids=inputs.latent_image_ids,
            timesteps=inputs.timesteps,
            dts=inputs.dts,
            guidance=inputs.guidance,
            guidance_scale=inputs.guidance_scale,
            num_inference_steps=inputs.num_inference_steps,
            do_cfg=do_cfg,
        )

        images = as_buffer(
            self.vae_decode_compiled(
                latents, inputs.h_carrier, inputs.w_carrier
            )
        )
        return Flux2ExecutorOutputs(images=images)

    # -- Component drivers ------------------------------------------------------

    def _encode_prompt(self, tokens: Buffer, attention_bias: Buffer) -> Buffer:
        """Execute the compiled Qwen3 text encoder with a pre-built bias."""
        return as_buffer(self.text_encode_compiled(tokens, attention_bias))

    @traced(message="Flux2KleinExecutor.run_denoising_loop")
    def _run_denoising_loop(
        self,
        latents: Buffer,
        image_latents: Buffer,
        image_latent_ids: Buffer,
        prompt_embeds: Buffer,
        negative_prompt_embeds: Buffer | None,
        text_ids: Buffer,
        negative_text_ids: Buffer | None,
        latent_image_ids: Buffer,
        timesteps: Buffer,
        dts: Buffer,
        guidance: Buffer,
        guidance_scale: Buffer | None,
        num_inference_steps: Buffer,
        do_cfg: bool,
    ) -> Buffer:
        """Host-driven denoising step loop."""
        num_steps: int = np.from_dlpack(num_inference_steps).item()  # type: ignore[assignment]

        noise_pred_pos = self._start_stream(latents)
        noise_pred_neg = self._start_stream(latents) if do_cfg else None

        for i in range(num_steps):
            timestep_i = timesteps[i : i + 1]
            dt_i = dts[i : i + 1]

            noise_pred = noise_pred_pos(
                i,
                latents,
                image_latents,
                prompt_embeds,
                timestep_i,
                guidance,
                latent_image_ids,
                image_latent_ids,
                text_ids,
            )

            if do_cfg:
                assert noise_pred_neg is not None
                assert negative_prompt_embeds is not None
                assert negative_text_ids is not None
                assert guidance_scale is not None
                neg_noise_pred = noise_pred_neg(
                    i,
                    latents,
                    image_latents,
                    negative_prompt_embeds,
                    timestep_i,
                    guidance,
                    latent_image_ids,
                    image_latent_ids,
                    negative_text_ids,
                )
                noise_pred = as_buffer(
                    self._cfg_combine_compiled(
                        noise_pred, neg_noise_pred, guidance_scale
                    )
                )

            latents = as_buffer(
                self.denoise_predict_compiled(latents, noise_pred, dt_i)
            )

        return latents

    def _start_stream(self, latents: Buffer) -> NoisePredictor:
        """One CFG stream's ``noise_pred``, honoring TaylorSeer.

        With TaylorSeer on, the stream keeps its own factors: on a step the
        schedule skips they predict ``noise_pred``, and otherwise the
        transformer runs and its output updates them.
        """
        if self._taylorseer is not None:
            return self._taylorseer.start(latents)

        def noise_pred(step: int, *compute_args: Buffer) -> Buffer:
            del step
            return self._denoise_compute(*compute_args)

        return noise_pred

    def _denoise_compute(
        self,
        latents: Buffer,
        image_latents: Buffer,
        prompt_embeds: Buffer,
        timestep: Buffer,
        guidance: Buffer,
        latent_image_ids: Buffer,
        image_latent_ids: Buffer,
        text_ids: Buffer,
    ) -> Buffer:
        """Runs the transformer on one CFG stream's step."""
        return as_buffer(
            self.denoise_compute_compiled(
                latents,
                image_latents,
                prompt_embeds,
                repeat_per_image(timestep, latents.shape[0]),
                guidance,
                latent_image_ids,
                image_latent_ids,
                text_ids,
            )
        )

    # -- Static helpers -----------------------------------------------------------

    @staticmethod
    def _build_attention_bias(
        mask: npt.NDArray[np.bool_] | None,
        tokens_np: npt.NDArray[np.int64],
    ) -> Buffer:
        """Build the ``(1, 1, S, S)`` causal + padding additive bias."""
        seq_len = int(tokens_np.shape[0])
        attention_mask_np = (
            np.asarray(mask)
            if mask is not None
            else np.ones((seq_len,), dtype=np.bool_)
        )
        additive_mask = causal_attention_mask_with_token_mask(
            [0], attention_mask_np
        )
        if additive_mask.shape[:2] != (1, seq_len):
            raise ValueError(
                "Klein prompt mask must be one row of the token length "
                f"{seq_len}, got additive mask shape {additive_mask.shape}."
            )
        bias_np = additive_mask[:, np.newaxis, :, :].astype(
            np.float32, copy=False
        )
        return Buffer.from_dlpack(np.ascontiguousarray(bias_np))

    @staticmethod
    def _build_image_ids(
        packed_h: int,
        packed_w: int,
        scale: int = 10,
    ) -> Buffer:
        """Create 4D image position IDs in (T, H, W, L) format."""
        t_coords = np.full((packed_h, packed_w), scale, dtype=np.int64)
        h_coords, w_coords = np.meshgrid(
            np.arange(packed_h, dtype=np.int64),
            np.arange(packed_w, dtype=np.int64),
            indexing="ij",
        )
        l_coords = np.zeros((packed_h, packed_w), dtype=np.int64)

        coords = np.stack(
            [t_coords, h_coords, w_coords, l_coords], axis=-1
        )  # (packed_h, packed_w, 4)
        coords = coords.reshape(1, -1, 4)  # (1, seq, 4)
        return Buffer.from_dlpack(np.ascontiguousarray(coords))

    def _patchify_and_pack(
        self,
        latents: npt.NDArray[np.float32],
    ) -> Buffer:
        """Patchify ``(B, C, H, W)`` -> ``(B, H//2 * W//2, C*4)`` latents."""
        arr = latents
        b, c, h, w = arr.shape
        h2, w2 = h // 2, w // 2
        arr = arr.reshape(b, c, h2, 2, w2, 2)
        arr = arr.transpose(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h2, w2)
        arr = arr.reshape(b, c * 4, h2 * w2).transpose(0, 2, 1)
        arr = np.ascontiguousarray(arr)
        return float32_array_to_buffer(
            arr, dtype=self._model_dtype, device=self._model_device
        )

    def _empty_image_latents(self) -> Buffer:
        """Zero-seq image latent placeholder for text-to-image."""
        return float32_array_to_buffer(
            np.zeros((1, 0, self._in_channels), dtype=np.float32),
            dtype=self._model_dtype,
            device=self._model_device,
        )

    def _empty_image_latent_ids(self) -> Buffer:
        """Zero-seq image latent-ID placeholder for text-to-image."""
        return Buffer.from_dlpack(np.zeros((1, 0, 4), dtype=np.int64)).to(
            self._model_device
        )

    def _prepare_scheduler(
        self,
        sigmas: npt.NDArray[np.float32],
    ) -> tuple[Buffer, Buffer]:
        """Precompute ``(timesteps, dts)`` from the sigma schedule."""
        timesteps = np.ascontiguousarray(sigmas[:-1])
        dts = np.ascontiguousarray(sigmas[1:] - sigmas[:-1])
        return (
            Buffer.from_dlpack(timesteps),
            Buffer.from_dlpack(dts),
        )


def _parse_nvfp4_quantization_metadata(
    paths: Sequence[Path],
) -> frozenset[str]:
    """Return BFL-named layers tagged ``nvfp4`` in the checkpoint metadata.

    modelopt/BFL NVFP4 single-file exports embed a
    ``_quantization_metadata`` JSON blob in the safetensors header listing
    each Linear's format; entries with ``"format": "nvfp4"`` are
    block-scaled FP4, and layers absent from the list stay in BF16.
    Returns an empty set when no path carries the metadata, in which case
    the caller falls back to the legacy uniform-NVFP4 assumption.
    """
    out: set[str] = set()
    for path in paths:
        with safe_open(path) as f:
            md = f.metadata()
        raw = md.get("_quantization_metadata")
        if not raw:
            continue
        for name, spec in json.loads(raw).get("layers", {}).items():
            if isinstance(spec, dict) and spec.get("format") == "nvfp4":
                out.add(name)
    return frozenset(out)


def _weights_state_dict(weights: Any) -> dict[str, Any]:
    """Materialize a loaded ``Weights`` into a flat state dict."""
    return {name: value.data() for name, value in weights.items()}
