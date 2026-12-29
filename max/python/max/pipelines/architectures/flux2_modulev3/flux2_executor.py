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
"""FLUX.2-dev: the single-``Module`` model and its executor."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt
from max import functional
from max import functional as F
from max.driver import CPU, Buffer, Device, load_devices
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.pipelines.context import PixelContext
from max.pipelines.diffusion.cache import TaylorSeerCache
from max.pipelines.diffusion.config import DenoisingCacheConfig
from max.pipelines.diffusion.first_block_cache import FirstBlockCache
from max.pipelines.diffusion.vae import Vae
from max.pipelines.lib import float32_array_to_buffer
from max.pipelines.lib.config.model_config import (
    _resolve_component_encoding_and_weights,
)
from max.pipelines.lib.interfaces.pipeline_model import (
    _cast_to_parameter_dtypes,
)
from max.pipelines.lib.model_manifest import ModelManifest
from max.pipelines.lib.pipeline_executor import PipelineExecutor
from max.pipelines.lib.pipeline_runtime_config import PipelineRuntimeConfig
from max.pipelines.lib.weight_loader import (
    WeightLoader,
    adapt_module_loader,
    dict_loader,
    rename,
    swap_prefix,
)
from max.pipelines.modeling.config_enums import supported_encoding_dtype
from max.pipelines.weights.weight_loading import auto_cast_weights_from_env
from max.profiler import traced
from max.tensor import Tensor

from .buffers import as_buffer, repeat_per_image
from .components import (
    DenoiseComputeFirstBlockCacheModule,
    DenoiseComputeModule,
    DenoisePredictModule,
    Denoiser,
    ImageEncodeModule,
    TextEncoder,
    VaeDecodeModule,
)
from .flux2_inputs import Flux2ModelInputs
from .flux2_outputs import Flux2ExecutorOutputs
from .weight_adapters import convert_bfl_nvfp4

logger = logging.getLogger("max.pipelines")


class FLUXModule(Module[..., Tensor]):
    """Single-``Module`` implementation of the FLUX.2 pipeline.

    Expresses the entire FLUX.2 forward pass -- text encode, optional
    image encode, denoising loop, and VAE decode -- inside a single
    :class:`~max.nn.Module` tree, with sub-Modules placed
    on the device specified by their corresponding manifest entry (for
    example, ``text_encoder`` on
    ``manifest["text_encoder"].device_specs[0]``).

    No graph construction, weight binding, or session compilation lives
    on this class.  :class:`Flux2Executor` wraps construction in
    :func:`max.functional.lazy`, binds the weights through
    :func:`~max.pipelines.lib.weight_loader.adapt_module_loader` (which
    descends into every ``HasLoaderAdapter`` sub-Module), and compiles
    its stages as separate graphs.
    """

    # Fallback VAE scale factor when not derivable from the manifest.
    _DEFAULT_VAE_SCALE_FACTOR: int = 8

    def __init__(self, manifest: ModelManifest) -> None:
        self._manifest = manifest

        # Derive VAE scale factor from manifest config, falling back to 8.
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
        # Latent channel count for the pre-patchify noise tensor.  The
        # 2x2 patchify done in :meth:`_patchify_and_pack` produces a
        # ``num_channels = latent_channels * 4`` sequence that the
        # denoiser consumes.
        self._latent_channels: int = int(vae_config.get("latent_channels", 32))

        # Extract transformer config for input-staging dtype.
        transformer_config = manifest["transformer"]
        resolved_transformer_encoding, _ = (
            _resolve_component_encoding_and_weights(transformer_config)
        )
        encoding = resolved_transformer_encoding or "bfloat16"
        # For NVFP4, weights are stored as FP4 but compute stays bfloat16.
        self._model_dtype: DType = (
            DType.bfloat16
            if encoding == "float4_e2m1fnx2"
            else supported_encoding_dtype(encoding)
        )

        # Sub-Modules: built up component-by-component.  Each component
        # receives its own ``device_specs`` from the corresponding
        # manifest entry and is responsible for placing itself on the
        # appropriate device inside its own constructor.  Their
        # devices are also cached on this Module so :meth:`prepare_inputs`
        # can stage Buffers onto the matching device before the
        # compiled graph runs.
        text_encoder_config = manifest["text_encoder"]
        self._text_encoder_device: Device = load_devices(
            text_encoder_config.device_specs
        )[0]
        resolved_te_encoding, _ = _resolve_component_encoding_and_weights(
            text_encoder_config
        )
        self.text_encoder = TextEncoder(
            huggingface_config=text_encoder_config.huggingface_config.to_dict(),
            quantization_encoding=resolved_te_encoding,
            device_specs=text_encoder_config.device_specs,
        )

        vae_manifest_config = manifest["vae"]
        self._vae_device: Device = load_devices(
            vae_manifest_config.device_specs
        )[0]
        resolved_vae_encoding, _ = _resolve_component_encoding_and_weights(
            vae_manifest_config
        )
        self.vae = Vae(
            huggingface_config=vae_manifest_config.huggingface_config.to_dict(),
            quantization_encoding=resolved_vae_encoding,
            device_specs=vae_manifest_config.device_specs,
        )
        transformer_config = manifest["transformer"]
        self._transformer_device: Device = load_devices(
            transformer_config.device_specs
        )[0]
        self.denoiser = Denoiser(
            huggingface_config=transformer_config.huggingface_config.to_dict(),
            quantization_encoding=resolved_transformer_encoding,
            device_specs=transformer_config.device_specs,
        )

    # -- Module forward + compile surface -------------------------------------

    def forward(
        self,
        tokens: Tensor,
        input_image: Tensor,
        latents: Tensor,
        num_inference_steps: Tensor,
        h_carrier: Tensor,
        w_carrier: Tensor,
        timesteps: Tensor,
        dts: Tensor,
        guidance: Tensor,
        text_ids: Tensor,
        latent_image_ids: Tensor,
        image_latent_ids: Tensor,
    ) -> Tensor:
        """The whole pipeline as one graph, the denoising loop inside it.

        :class:`Flux2Executor` doesn't call this: it compiles the
        sub-Modules as separate graphs and loops on the host. This is for
        a caller that compiles the pipeline as one graph.

        Runs the text encoder and VAE image encoder unconditionally,
        threads the caller-supplied ``latents`` through the denoising
        loop via :func:`~max.graph.ops.while_loop` for exactly
        ``num_inference_steps`` iterations.

        Initial noise is pre-generated on CPU by :meth:`prepare_inputs`
        using ``np.random.RandomState(seed).standard_normal()``, the
        noise the FLUX.2 tokenizer samples for the same seed.  Sampling
        in the graph (via ``ops.random``) would give other noise: MAX's
        in-graph RNG produces different values than numpy's
        ``RandomState`` for the same seed.

        ``h_carrier`` and ``w_carrier`` carry the latent grid shape:
        ``packed_h = h_carrier.shape[0]``,
        ``packed_w = w_carrier.shape[0]``.  Their contents are
        irrelevant -- only their dimensions are read.

        ``timesteps`` and ``dts`` carry the full sigma schedule; the
        loop body gathers a single element from each per iteration
        using the carried ``step`` index.  ``guidance``, ``text_ids``,
        and ``latent_image_ids`` are loop-invariant denoiser conditioning
        captured by closure.

        Returns:
            The decoded ``(B, H, W, 3)`` uint8 image.
        """
        text_embeddings = self.text_encoder(tokens)
        image_latents = self.vae.encode(input_image)

        # Use ``guidance``'s symbolic ``"batch"`` dim, which resolves to
        # ``num_images_per_prompt`` at runtime, as the canonical batch dim
        # for the whole pipeline.  The text encoder and VAE encoder both
        # produce one row per prompt (their ``unsqueeze(0)`` adds a literal
        # batch dim), so broadcast both to one row per image here.  This
        # matches the broadcast inside :class:`Flux2TimestepGuidanceEmbeddings`
        # (timestep emb is ``[1, embed_dim]``, guidance emb is
        # ``[batch, embed_dim]``; their sum is ``[batch, embed_dim]``),
        # so every downstream tensor that touches modulation params plus
        # the concat with ``image_latents`` inside the denoiser sees a
        # consistent batch dim.
        #
        # The VAE encoder runs unconditionally even for text-to-image
        # requests: the pipeline feeds a ``(0, 0, 3)`` placeholder image
        # whose zero spatial dims propagate through ``group_norm_gpu``,
        # ``conv_gpu``, and ``flash_attention`` (all hardened with
        # zero-size early-return guards) and end up as a
        # ``(1, 0, num_channels)`` packed-latent output that the
        # denoiser concats onto its noise latents as a no-op.
        batch = guidance.shape[0]
        text_embeddings = text_embeddings.broadcast_to(
            [batch, text_embeddings.shape[1], text_embeddings.shape[2]]
        )
        # The encoder lives on ``self._vae_device``; the denoiser's
        # ``F.concat([latents, image_latents], axis=1)`` runs on
        # ``self._transformer_device``.  Move the one row across, then
        # broadcast it.
        image_latents = image_latents.to(self._transformer_device)
        image_latents = image_latents.broadcast_to(
            [batch, image_latents.shape[1], image_latents.shape[2]]
        )

        # Use the caller-supplied initial latents.  Pre-generated on
        # CPU by :meth:`prepare_inputs` using
        # ``np.random.RandomState(seed).standard_normal()`` and then
        # patchified + packed.  The ``rebind`` pins the batch dim to the
        # canonical ``batch`` (from ``guidance``) and the sequence dim
        # to the symbolic ``image_seq`` declared in :meth:`input_types`
        # so MOGG's Mojo-kernel lowering pass can resolve dynamic dims
        # via a single ``ParamDeclRef`` rather than a compound expression.
        seq = latent_image_ids.shape[1]
        initial_latents = F.rebind(
            latents,
            [batch, seq, self.vae.num_channels],
        )

        # Denoising loop.  Every tensor the body or predicate touches is
        # threaded through the carry explicitly -- closure-captured
        # TensorValues don't survive MOGG->MGP lowering when a Mojo
        # kernel inside the loop body (flash-attention, RoPE) tries to
        # resolve their symbolic dims (the lowering pass crashes in
        # ``getTensorDynamicDimensions`` because the dim was defined in
        # the parent graph scope, not the loop region).  Step lives on
        # CPU so the predicate's bool scalar lands on CPU as
        # ``ops.while_loop`` requires.  Per-iteration ``timestep`` and
        # ``dt`` are gathered from the schedule arrays (on the
        # transformer device) using ``step`` transferred to the same
        # device.  ``functional.while_loop`` exposes a Tensor-only
        # surface: predicate and body take and return experimental
        # Tensors; the wrapper handles the underlying TensorValue
        # plumbing.
        zero_step = Tensor.zeros([1], dtype=DType.int64, device=CPU())

        def predicate(
            latents: Tensor,
            step: Tensor,
            num_inference_steps: Tensor,
            text_embeddings: Tensor,
            image_latents: Tensor,
            guidance: Tensor,
            text_ids: Tensor,
            latent_image_ids: Tensor,
            image_latent_ids: Tensor,
            timesteps: Tensor,
            dts: Tensor,
        ) -> Tensor:
            return step[0] < num_inference_steps[0]

        denoiser = convert_bfl_nvfp4(self.denoiser)

        def body(
            latents: Tensor,
            step: Tensor,
            num_inference_steps: Tensor,
            text_embeddings: Tensor,
            image_latents: Tensor,
            guidance: Tensor,
            text_ids: Tensor,
            latent_image_ids: Tensor,
            image_latent_ids: Tensor,
            timesteps: Tensor,
            dts: Tensor,
        ) -> list[Tensor]:
            step_device = step.to(self._transformer_device)
            timestep = F.gather(timesteps, step_device, axis=0)
            dt = F.gather(dts, step_device, axis=0)
            updated = denoiser(
                latents,
                image_latents,
                text_embeddings,
                timestep,
                dt,
                guidance,
                latent_image_ids,
                image_latent_ids,
                text_ids,
            )
            return [
                updated,
                step + 1,
                num_inference_steps,
                text_embeddings,
                image_latents,
                guidance,
                text_ids,
                latent_image_ids,
                image_latent_ids,
                timesteps,
                dts,
            ]

        results = functional.while_loop(
            initial_values=[
                initial_latents,
                zero_step,
                num_inference_steps,
                text_embeddings,
                image_latents,
                guidance,
                text_ids,
                latent_image_ids,
                image_latent_ids,
                timesteps,
                dts,
            ],
            predicate=predicate,
            body=body,
        )
        # ``functional.while_loop`` returns experimental Tensors; the
        # wrapper handles the underlying TensorValue plumbing on both
        # the callback and result sides.
        final_latents = results[0]

        return self.vae.decode(final_latents, h_carrier, w_carrier)

    def input_types(self) -> tuple[TensorType, ...]:
        """:meth:`forward`'s input types, sourced from sub-Modules."""
        transformer_ref = DeviceRef.from_device(self._transformer_device)
        return (
            *self.text_encoder.input_types(),
            *self.vae.input_types(),
            # latents: pre-generated initial noise, shape
            # ``(batch, image_seq, num_channels)`` in the model dtype.
            # Pre-generated on CPU by :meth:`prepare_inputs` using
            # ``np.random.RandomState(seed).standard_normal()``.
            TensorType(
                self._model_dtype,
                ["batch", "image_seq", self.denoiser.transformer.in_channels],
                device=transformer_ref,
            ),
            # num_inference_steps (int64, [1]) on CPU for the predicate.
            TensorType(DType.int64, [1], device=DeviceRef.CPU()),
            # h_carrier, w_carrier: shape carriers on the transformer device.
            TensorType(DType.float32, ["packed_h"], device=transformer_ref),
            TensorType(DType.float32, ["packed_w"], device=transformer_ref),
            # timesteps, dts: full sigma schedule on the transformer
            # device; the loop body gathers one element per iteration.
            TensorType(DType.float32, ["num_steps"], device=transformer_ref),
            TensorType(DType.float32, ["num_steps"], device=transformer_ref),
            # guidance: per-batch guidance scale, loop-invariant.
            TensorType(DType.float32, ["batch"], device=transformer_ref),
            # text_ids, latent_image_ids: position IDs on the transformer
            # device, loop-invariant.
            TensorType(
                DType.int64,
                ["batch", "text_seq", 4],
                device=transformer_ref,
            ),
            TensorType(
                DType.int64,
                ["batch", "image_seq", 4],
                device=transformer_ref,
            ),
            # image_latent_ids: image-latent position IDs on the
            # transformer device, loop-invariant.  ``(batch, 0, 4)``
            # for text-to-image so the denoiser's ID concat is a no-op.
            TensorType(
                DType.int64,
                ["batch", "img_seq", 4],
                device=transformer_ref,
            ),
        )

    # -- Pipeline I/O contract -----------------------------------------------

    @traced(message="prepare_inputs")
    def prepare_inputs(self, contexts: list[PixelContext]) -> Flux2ModelInputs:
        """Build the device buffers the graph consumes from one pixel context."""
        if len(contexts) != 1:
            raise ValueError(
                "FLUXModule currently supports batch_size=1. "
                f"Got {len(contexts)} contexts."
            )
        context = contexts[0]

        if context.latent_image_ids.size == 0:
            raise ValueError(
                "FLUXModule requires non-empty latent_image_ids in PixelContext"
            )
        if context.sigmas.size == 0:
            raise ValueError(
                "FLUXModule requires non-empty sigmas in PixelContext"
            )

        latent_h = context.height // self._vae_scale_factor
        latent_w = context.width // self._vae_scale_factor
        packed_h = latent_h // 2
        packed_w = latent_w // 2
        image_seq_len = packed_h * packed_w

        tokens = Buffer.from_dlpack(context.tokens.array).to(
            self._text_encoder_device
        )
        # ``text_ids`` and ``latent_image_ids`` are denoiser conditioning
        # consumed inside the loop body, so they land on the transformer
        # device alongside the schedule and guidance buffers.
        text_ids = Buffer.from_dlpack(context.text_ids).to(
            self._transformer_device
        )
        # Generate initial noise on CPU:
        # ``np.random.RandomState(seed).standard_normal()`` matches the
        # FLUX.2 tokenizer's ``_randn_tensor`` for the same seed.  The
        # MAX in-graph RNG produces different values for the same seed.
        latents = self._patchify_and_pack(
            self._sample_latents(context),
        )
        latent_image_ids = Buffer.from_dlpack(context.latent_image_ids).to(
            self._transformer_device
        )
        timesteps, dts = self._prepare_scheduler(context.sigmas)
        timesteps = timesteps.to(self._transformer_device)
        dts = dts.to(self._transformer_device)

        guidance = Buffer.from_dlpack(
            np.full(
                [context.num_images_per_prompt],
                context.guidance_scale,
                dtype=np.float32,
            )
        ).to(self._transformer_device)

        # ``h_carrier`` / ``w_carrier`` give the graph the latent grid
        # shape via their dimensions; placed on the transformer device
        # because ``initial_latents`` is sampled there.
        h_carrier = Buffer.from_dlpack(np.empty(packed_h, dtype=np.float32)).to(
            self._transformer_device
        )
        w_carrier = Buffer.from_dlpack(np.empty(packed_w, dtype=np.float32)).to(
            self._transformer_device
        )

        height = Buffer.from_dlpack(np.array([context.height], dtype=np.int64))
        width = Buffer.from_dlpack(np.array([context.width], dtype=np.int64))
        # ``num_inference_steps`` stays on CPU because the while-loop
        # predicate compares CPU bool tensors.
        num_inference_steps = Buffer.from_dlpack(
            np.array([context.num_inference_steps], dtype=np.int64)
        )
        num_images_per_prompt = Buffer.from_dlpack(
            np.array([context.num_images_per_prompt], dtype=np.int64)
        )
        image_seq_len_buf = Buffer.from_dlpack(
            np.array([image_seq_len], dtype=np.int64)
        )

        # Always stage an input_image buffer on the VAE's device.  When
        # the request is text-only the placeholder has shape ``(0, 0, 3)``
        # so the encoder runs without contributing to the denoiser.
        if context.input_image is not None:
            input_image_array = context.input_image
        else:
            input_image_array = np.empty((0, 0, 3), dtype=np.uint8)
        input_image = Buffer.from_dlpack(input_image_array).to(self._vae_device)

        # Image-latent position IDs, one row per image like the other
        # conditioning: a real ID grid for image-to-image, ``(B, 0, 4)``
        # for text-to-image so the denoiser's ID concat is a no-op.
        if context.input_image is not None:
            img_packed_h = context.input_image.shape[0] // (
                self._vae_scale_factor * 2
            )
            img_packed_w = context.input_image.shape[1] // (
                self._vae_scale_factor * 2
            )
            image_latent_ids = self._build_image_ids(
                img_packed_h, img_packed_w
            ).to(self._transformer_device)
        else:
            image_latent_ids = Buffer.from_dlpack(
                np.zeros((1, 0, 4), dtype=np.int64)
            ).to(self._transformer_device)
        image_latent_ids = repeat_per_image(
            image_latent_ids, context.num_images_per_prompt
        )

        return Flux2ModelInputs(
            tokens=tokens,
            text_ids=text_ids,
            latents=latents,
            latent_image_ids=latent_image_ids,
            image_latent_ids=image_latent_ids,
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
        )

    @staticmethod
    def _build_image_ids(
        packed_h: int,
        packed_w: int,
        scale: int = 10,
    ) -> Buffer:
        """Create 4D image position IDs in ``(T, H, W, L)`` format.

        ``T=scale``, ``H=arange(packed_h)``, ``W=arange(packed_w)``,
        ``L=0``.

        Returns:
            Buffer of shape ``(1, packed_h * packed_w, 4)`` int64.
        """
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

    @staticmethod
    def adapt_loader(loader: WeightLoader) -> WeightLoader:
        """Rebase the ``transformer`` role onto the ``denoiser`` attribute.

        The :func:`~max.pipelines.lib.weight_loader.adapt_module_loader`
        walker scopes each sub-Module's adapter by its attribute path.
        The ``transformer.*`` manifest role does not line up with the
        denoiser sub-Module's attribute name (:attr:`FLUXModule.denoiser`),
        so we swap the prefix here.  :func:`swap_prefix` keeps ``keys``
        faithful to the outward ``denoiser.`` namespace so the denoiser's
        own adapter can enumerate its source keys; the denoiser then maps
        each key under ``transformer.`` to match ``Denoiser.transformer``
        (:class:`Flux2Transformer2DModel`).

        The ``vae.*`` role lands directly on :attr:`FLUXModule.vae`
        without alias surgery: a single
        :class:`~max.pipelines.diffusion.vae.Vae`
        Module owns both encoder and decoder, with the shared BN
        parameters shared by construction rather than duplicated across
        sibling Modules.

        Renaming reuses the same ``WeightData`` handles -- no underlying
        weight bytes are copied.
        """
        return swap_prefix(loader, outer="denoiser", inner="transformer")

    # -- Input staging helpers ------------------------------------------------

    def _prepare_scheduler(
        self,
        sigmas: npt.NDArray[np.float32],
    ) -> tuple[Buffer, Buffer]:
        """Precompute ``(timesteps, dts)`` buffers from the sigma schedule."""
        timesteps = np.ascontiguousarray(sigmas[:-1])
        dts = np.ascontiguousarray(sigmas[1:] - sigmas[:-1])
        return (
            Buffer.from_dlpack(timesteps),
            Buffer.from_dlpack(dts),
        )

    def _sample_latents(self, context: PixelContext) -> npt.NDArray[np.float32]:
        """Sample initial Gaussian noise on CPU using the request seed.

        Prefers the latents already cooked by the FLUX.2 tokenizer
        (``context.latents``), the noise :class:`Flux2Tokenizer` samples
        for the request seed.  Falls back to seeding a
        ``np.random.RandomState`` locally when the tokenizer hasn't
        populated the field (defensive: every production call site
        currently sets it).
        """
        if context.latents.size != 0:
            return np.ascontiguousarray(context.latents)

        latent_h = context.height // self._vae_scale_factor
        latent_w = context.width // self._vae_scale_factor
        shape = (
            context.num_images_per_prompt,
            self._latent_channels,
            latent_h,
            latent_w,
        )
        rng = np.random.RandomState(context.seed)
        return rng.standard_normal(shape).astype(np.float32)

    def _patchify_and_pack(self, latents: npt.NDArray[np.float32]) -> Buffer:
        """Patchify and pack raw latents for the transformer.

        Reshapes ``(B, C, H, W)`` -> ``(B, H//2 * W//2, C*4)`` via 2x2
        patchification followed by sequence packing, then casts to
        the model dtype and uploads to the transformer device.
        """
        arr = latents
        b, c, h, w = arr.shape
        h2, w2 = h // 2, w // 2
        arr = arr.reshape(b, c, h2, 2, w2, 2)
        arr = arr.transpose(0, 1, 3, 5, 2, 4).reshape(b, c * 4, h2, w2)
        arr = arr.reshape(b, c * 4, h2 * w2).transpose(0, 2, 1)
        arr = np.ascontiguousarray(arr)
        return float32_array_to_buffer(
            arr,
            dtype=self._model_dtype,
            device=self._transformer_device,
        )


class Flux2Executor(
    PipelineExecutor[PixelContext, Flux2ModelInputs, Flux2ExecutorOutputs]
):
    """FLUX.2-dev pipeline executor.

    :class:`FLUXModule`'s sub-Modules compile as separate graphs (text
    encode, image encode, denoise compute, the Euler step and VAE decode),
    the component graphs :class:`Flux2KleinExecutor` also drives, and the
    denoising loop runs on the host. With TaylorSeer or the First-Block
    Cache, each step's ``noise_pred`` depends on state the previous steps
    left behind; without one, the transformer runs on every step.

    The loop stays out of the graph because the graph compiler moves the
    work a layer derives from its weights alone, such as interleaving the
    NVFP4 block scales, to initialization only outside a ``while_loop``.
    Inside :class:`FLUXModule`'s loop that work ran on every step.
    """

    default_num_inference_steps: int = 28
    """Denoising steps when the request does not set them."""

    default_residual_threshold: float = 0.05
    """First-Block Cache threshold on block 0's relative residual change."""

    def __init__(
        self,
        manifest: ModelManifest,
        session: InferenceSession,
        runtime_config: PipelineRuntimeConfig,
    ) -> None:
        with F.lazy():
            self._module = FLUXModule(manifest)
        weights = _checkpoint_weights(
            self._module, adapt_module_loader(self._module, manifest.loader())
        )
        self._run = _HostLoop(
            self._module, weights, session, runtime_config.denoising_cache
        )

    @traced(message="Flux2Executor.prepare_inputs")
    def prepare_inputs(self, contexts: list[PixelContext]) -> Flux2ModelInputs:
        """Builds the executor's inputs from the request contexts."""
        return self._module.prepare_inputs(contexts)

    @traced(message="Flux2Executor.execute")
    def execute(self, inputs: Flux2ModelInputs) -> Flux2ExecutorOutputs:
        """Generates the request's images."""
        return Flux2ExecutorOutputs(images=self._run(inputs))


def _checkpoint_weights(
    module: Module[..., Any], loader: WeightLoader
) -> dict[str, Any]:
    """Resolves ``module``'s weights from ``loader`` at its parameter dtypes.

    FLUX.2-dev's VAE checkpoint is float32 and the pipeline runs it in
    bfloat16. The cast runs here, in this process: ``compile(auto_cast=True)``
    would cast eagerly, and an eager graph compiles in a child process that
    MAX Serve's daemonic model worker can't start.
    """
    return _cast_to_parameter_dtypes(
        module, {name: loader(name) for name, _ in module.parameters}
    )


def _compile_stage(
    stage: Module[..., Any],
    input_types: tuple[TensorType, ...],
    weights: Mapping[str, Any],
    session: InferenceSession,
    outer: str = "",
    inner: str = "",
) -> Callable[..., Any]:
    """Compiles ``stage`` on the weights named ``outer*``, renamed ``inner*``.

    The stages share :class:`FLUXModule`'s sub-Modules, so they bind the
    weights its loader resolved, under each stage's own names.
    """
    # swap_prefix needs a prefix on both sides, and the text encoder's
    # stage has none, so this renames with the primitive it wraps.
    loader = rename(
        dict_loader(dict(weights)),
        lambda name: outer + name.removeprefix(inner),
    )
    return stage.compile(
        *input_types,
        weights={name: loader(name) for name, _ in stage.parameters},
        auto_cast=auto_cast_weights_from_env(),
        session=session,
    )


class NoisePredictor(Protocol):
    """One denoising step's ``noise_pred``, given the transformer's inputs."""

    def __call__(self, step: int, *compute_args: Buffer) -> Buffer:
        """Returns ``noise_pred`` for step ``step``."""
        ...


class TaylorSeerSteps:
    """Runs the transformer on the steps TaylorSeer keeps, predicts the rest.

    ``denoise_compute`` runs the transformer on one step's inputs. Each
    :meth:`start` keeps its own factors, so FLUX.2-klein starts one per
    CFG stream.
    """

    def __init__(
        self, denoise_compute: Callable[..., Any], cache: TaylorSeerCache
    ) -> None:
        self._denoise_compute = denoise_compute
        self._cache = cache

    def start(self, latents: Buffer) -> NoisePredictor:
        """Fresh TaylorSeer factors for one request or CFG stream."""
        cache = self._cache
        state = cache.create_state(*latents.shape)

        def noise_pred(step: int, *compute_args: Buffer) -> Buffer:
            if cache.should_skip(step):
                return cache.predict(state, step)
            computed = as_buffer(self._denoise_compute(*compute_args))
            cache.update(state, computed, step)
            return computed

        return noise_pred


class _EverySteps:
    """Runs the transformer on every step: no denoising cache."""

    def __init__(self, denoise_compute: Callable[..., Any]) -> None:
        self._denoise_compute = denoise_compute

    def start(self, latents: Buffer) -> NoisePredictor:
        """The noise predictor for one request, which keeps no state."""
        del latents

        def noise_pred(step: int, *compute_args: Buffer) -> Buffer:
            del step
            return as_buffer(self._denoise_compute(*compute_args))

        return noise_pred


def _denoise_compute(
    module: FLUXModule, weights: Mapping[str, Any], session: InferenceSession
) -> Callable[..., Any]:
    """:class:`FLUXModule`'s transformer, compiled for one step's inputs."""
    with F.lazy():
        denoise_compute = DenoiseComputeModule(
            module.denoiser.transformer,
            module._model_dtype,
            DeviceRef.from_device(module._transformer_device),
        )
    return _compile_stage(
        denoise_compute,
        denoise_compute.input_types(),
        weights,
        session,
        "denoiser.transformer.",
        "transformer.",
    )


def _taylorseer_steps(
    module: FLUXModule,
    weights: Mapping[str, Any],
    session: InferenceSession,
    cache_config: DenoisingCacheConfig,
) -> TaylorSeerSteps:
    """TaylorSeer steps over :class:`FLUXModule`'s transformer."""
    return TaylorSeerSteps(
        _denoise_compute(module, weights, session),
        TaylorSeerCache(
            config=cache_config,
            dtype=module._model_dtype,
            device=module._transformer_device,
            session=session,
        ),
    )


class _FirstBlockCacheSteps:
    """Runs the transformer behind a First-Block Cache.

    Each step compares its first dual-stream block's residual with the
    previous step's; when it barely moved, the previous ``noise_pred`` is
    reused and the transformer's remaining blocks do not run.
    """

    def __init__(
        self,
        module: FLUXModule,
        weights: Mapping[str, Any],
        session: InferenceSession,
        cache_config: DenoisingCacheConfig,
    ) -> None:
        del cache_config
        dtype = module._model_dtype
        device = module._transformer_device
        transformer = module.denoiser.transformer
        self._inner_dim = transformer.inner_dim
        self._cache = FirstBlockCache(dtype, device)
        with F.lazy():
            denoise_compute = DenoiseComputeFirstBlockCacheModule(
                transformer, dtype, DeviceRef.from_device(device)
            )
        self._denoise_compute = _compile_stage(
            denoise_compute,
            denoise_compute.input_types(),
            weights,
            session,
            "denoiser.transformer.",
            "transformer.",
        )
        self._residual_threshold = Buffer.from_dlpack(
            np.array(Flux2Executor.default_residual_threshold, dtype=np.float32)
        ).to(device)

    def start(self, latents: Buffer) -> NoisePredictor:
        """An empty cache for one request.

        The first step's previous residual is all zeros, so its relative
        change is large and the step runs every block.
        """
        batch_size, seq_len, channels = latents.shape
        state = self._cache.create_state(
            batch_size, seq_len, self._inner_dim, channels
        )
        previous = [
            as_buffer(state.prev_residual),
            as_buffer(state.prev_output),
        ]

        def noise_pred(step: int, *compute_args: Buffer) -> Buffer:
            del step
            previous[:] = [
                as_buffer(out)
                for out in self._denoise_compute(
                    *compute_args, *previous, self._residual_threshold
                )
            ]
            return previous[1]

        return noise_pred


class _HostLoop:
    """:class:`FLUXModule`'s stages as separate graphs, looped on the host."""

    def __init__(
        self,
        module: FLUXModule,
        weights: Mapping[str, Any],
        session: InferenceSession,
        cache_config: DenoisingCacheConfig,
    ) -> None:
        dtype = module._model_dtype
        self._device = module._transformer_device
        device_ref = DeviceRef.from_device(self._device)
        with F.lazy():
            image_encode = ImageEncodeModule(module.vae)
            denoise_predict = DenoisePredictModule(dtype, device_ref)
            vae_decode = VaeDecodeModule(module.vae, latents_in_dtype=dtype)

        text_encoder = module.text_encoder
        self._text_encode = _compile_stage(
            text_encoder,
            text_encoder.input_types(),
            weights,
            session,
            "text_encoder.",
        )
        self._image_encode = _compile_stage(
            image_encode,
            image_encode.input_types(),
            weights,
            session,
            "vae.",
            "vae.",
        )
        self._denoise_predict = _compile_stage(
            denoise_predict, denoise_predict.input_types(), weights, session
        )
        self._vae_decode = _compile_stage(
            vae_decode,
            vae_decode.input_types(),
            weights,
            session,
            "vae.",
            "vae.",
        )
        self._steps: _FirstBlockCacheSteps | TaylorSeerSteps | _EverySteps = (
            _FirstBlockCacheSteps(module, weights, session, cache_config)
            if cache_config.first_block_caching
            else _taylorseer_steps(module, weights, session, cache_config)
            if cache_config.taylorseer
            else _EverySteps(_denoise_compute(module, weights, session))
        )

    def __call__(self, inputs: Flux2ModelInputs) -> Buffer:
        num_images = inputs.latents.shape[0]
        prompt_embeds = repeat_per_image(
            as_buffer(self._text_encode(inputs.tokens)).to(self._device),
            num_images,
        )
        # A text-to-image request carries a ``(0, 0, 3)`` image, which
        # encodes to zero image tokens.
        image_latents = repeat_per_image(
            as_buffer(self._image_encode(inputs.input_image)).to(self._device),
            num_images,
        )

        num_steps = int(np.from_dlpack(inputs.num_inference_steps)[0])
        latents = inputs.latents
        noise_pred = self._steps.start(latents)
        for step in range(num_steps):
            timestep = repeat_per_image(
                inputs.timesteps[step : step + 1], num_images
            )
            step_noise = noise_pred(
                step,
                latents,
                image_latents,
                prompt_embeds,
                timestep,
                inputs.guidance,
                inputs.latent_image_ids,
                inputs.image_latent_ids,
                inputs.text_ids,
            )
            latents = as_buffer(
                self._denoise_predict(
                    latents, step_noise, inputs.dts[step : step + 1]
                )
            )

        # The decode graph takes its shape carriers on the host.
        return as_buffer(
            self._vae_decode(
                latents, inputs.h_carrier.to(CPU()), inputs.w_carrier.to(CPU())
            )
        )
