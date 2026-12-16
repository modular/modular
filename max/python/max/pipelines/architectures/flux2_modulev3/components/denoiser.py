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

import re
from collections.abc import Sequence
from itertools import pairwise
from typing import Any

from max import functional as F
from max.driver import DeviceSpec, load_devices
from max.dtype import DType
from max.graph import Shape
from max.graph.weights import WeightData
from max.nn import Module
from max.pipelines.lib.weight_loader import WeightLoader, precompute
from max.pipelines.modeling.config_enums import SupportedEncoding
from max.tensor import Tensor

from ..model_config import Flux2Config
from ..nvfp4_weight_adapter import convert_nvfp4_state_dict
from ..transformer import Flux2Transformer2DModel
from ..weight_adapters import _split_stacked_qkv

_SINGLE_BLOCK_FUSED = re.compile(
    r"^(single_transformer_blocks\.\d+\.attn\.)to_qkv_mlp_proj\.(\w+)$"
)
_FEED_FORWARD_FUSED = re.compile(
    r"^(transformer_blocks\.\d+\.ff(?:_context)?\.)linear_in\.(\w+)$"
)

# Block-scaled tensors are split like their weight. A per-tensor scale stays
# valid for every part.
_SPLIT_SUFFIXES = ("weight", "bias", "weight_scale")
_SHARED_SUFFIXES = ("weight_scale_2", "input_scale")


def _split_rows(
    value: WeightData, sizes: Sequence[int], names: Sequence[str]
) -> dict[str, WeightData]:
    """Splits ``value`` by rows into parts in the ratio of ``sizes``.

    A row slice of a contiguous buffer is a view, so no bytes move.
    """
    width = int(value.shape[0])
    total = sum(sizes)
    bounds = [0]
    for size in sizes:
        end = bounds[-1] + size
        if (end * width) % total:
            raise ValueError(
                f"Cannot split {value.name} of shape {value.shape} by rows"
                f" into parts of sizes {list(sizes)}."
            )
        bounds.append(end)
    bounds = [b * width // total for b in bounds]

    buf = value.to_buffer()
    rest = [slice(None)] * (len(buf.shape) - 1)
    pieces = [buf[[slice(lo, hi), *rest]] for lo, hi in pairwise(bounds)]
    return {
        name: WeightData(piece, name, value.dtype, Shape(piece.shape))
        for name, piece in zip(names, pieces, strict=True)
    }


def _logical_columns(weight: WeightData) -> int:
    # NVFP4 checkpoints pack two FP4 values into each uint8 element.
    packing = 2 if weight.dtype == DType.uint8 else 1
    return int(weight.shape[1]) * packing


def _split_fused_projections(
    state_dict: dict[str, WeightData],
) -> dict[str, WeightData]:
    """Splits the fused projections that the ModuleV3 layers hold apart.

    Each single-stream block's ``attn.to_qkv_mlp_proj`` becomes ``to_q``,
    ``to_k``, ``to_v``, ``to_mlp_gate`` and ``to_mlp_up``. Each dual-stream
    feed-forward ``linear_in`` becomes ``linear_gate`` and ``linear_up``.
    """
    out: dict[str, WeightData] = {}
    for key, value in state_dict.items():
        if match := _SINGLE_BLOCK_FUSED.match(key):
            prefix, suffix = match.groups()
            # The fused input projection has 3 * inner + 2 * mlp rows and
            # the output projection has inner + mlp logical columns.
            qkv_rows = int(
                state_dict[f"{prefix}to_qkv_mlp_proj.weight"].shape[0]
            )
            out_columns = _logical_columns(state_dict[f"{prefix}to_out.weight"])
            inner = qkv_rows - 2 * out_columns
            mlp = out_columns - inner
            parts = ["to_q", "to_k", "to_v", "to_mlp_gate", "to_mlp_up"]
            sizes = [inner, inner, inner, mlp, mlp]
        elif match := _FEED_FORWARD_FUSED.match(key):
            prefix, suffix = match.groups()
            parts = ["linear_gate", "linear_up"]
            sizes = [1, 1]
        else:
            out[key] = value
            continue

        names = [f"{prefix}{part}.{suffix}" for part in parts]
        if suffix in _SHARED_SUFFIXES:
            out.update(dict.fromkeys(names, value))
        elif suffix in _SPLIT_SUFFIXES:
            out.update(_split_rows(value, sizes, names))
        else:
            raise ValueError(f"Cannot split the fused checkpoint entry {key}.")
    return out


class Denoiser(Module[..., Tensor]):
    """Fused FLUX.2 denoiser: concat + transformer + Euler step.

    Mirrors the legacy
    :class:`max.pipelines.architectures.flux2.components.denoiser.DenoiseStep`
    body inside a single :class:`~max.nn.Module`: concatenates
    optional image latents onto noise latents along the sequence axis,
    runs the FLUX.2 transformer, slices the predicted noise to the noise
    sequence length, and applies a single float32 Euler update.  The
    enclosing :class:`FLUXModule` drives the per-step ``timestep`` / ``dt``
    gather and ``ops.while_loop`` carry.

    Single-device only; multi-device (``Allreduce`` / ``Signals``) is a
    follow-up (HWB-967).  The NVFP4 quantization-aware Linear path is
    wired through ``Flux2BlockQuant.resolve`` in the transformer.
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
        self.transformer = Flux2Transformer2DModel(flux2_config)
        self.to(devices[0])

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
        # same way, matching the Klein path's ``DenoiseComputeModule``
        # and the legacy ``DenoiseStep``.  For text-to-image both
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

        # Euler update in float32 for numerical stability, matching the
        # legacy ``DenoiseStep`` Euler path.  The rebind pins the sliced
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

        Reuses the legacy :func:`adapt_weights` logic (NVFP4 layout
        conversion + stacked-QKV split), expressed as an eager loader
        transform: the source transformer checkpoint is materialised as
        a group and translated up front, because both transforms reshape
        the namespace (weight + ``weight_scale`` pairing, fused-QKV
        split) and so don't line up key-for-key.  The NVFP4 branch is
        gated on the presence of ``*.weight_scale`` keys in the source,
        and the stacked-QKV branch on ``.attn.qkv_proj.`` /
        ``.attn.add_qkv_proj.`` infixes.  Both detections are pure key
        inspection -- no ``quant_config`` argument is needed at this
        layer.  Last, the fused single-stream input projections and
        feed-forward input projections are split into the separate
        Linears the ModuleV3 layers hold, so that tensor parallelism can
        shard each one evenly.

        Output keys are re-prefixed under ``transformer.`` to match the
        Module hierarchy (``Denoiser.transformer`` ->
        :class:`Flux2Transformer2DModel`).
        """

        def transform(
            state_dict: dict[str, WeightData],
        ) -> dict[str, WeightData]:
            if any(k.endswith(".weight_scale") for k in state_dict):
                state_dict = convert_nvfp4_state_dict(state_dict)
            if any(
                ".attn.qkv_proj." in k or ".attn.add_qkv_proj." in k
                for k in state_dict
            ):
                state_dict = _split_stacked_qkv(state_dict)
            state_dict = _split_fused_projections(state_dict)
            return {f"transformer.{k}": v for k, v in state_dict.items()}

        return precompute(loader, list(loader.keys()), transform)
